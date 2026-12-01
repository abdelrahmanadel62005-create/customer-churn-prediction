import argparse
import json
import os
import sys
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from common import (CATEGORICAL_INPUTS, DATA_DIR, INPUT_FIELDS, LOG_DIR, file_sha256, load_model, load_model_info,
                    load_pipeline, predict_proba, setup_mlflow, MODEL_DIR)

HERE = Path(__file__).resolve().parent
REPORTS = HERE / "reports"
ALERT_LOG = HERE / "alerts.log"
REFERENCE_CACHE = HERE / "reference" / "reference_scored.csv"

THRESHOLDS = {
    "min_predictions": 200,
    "psi_warning": 0.10,
    "psi_alert": 0.20,
    "churn_rate_change": 0.10,
    "min_labeled": 200,
    "roc_auc_drop": 0.05,
    "recall_drop": 0.15,
    "invalid_rate": 0.10,
    "volume_change": 0.50,
}


def read_jsonl(path):
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_json(path, lines=True, dtype=False)
    if "ts" in df:
        df["ts"] = pd.to_datetime(df["ts"], utc=True, format="ISO8601")
    return df


def reference_data():
    sha = file_sha256(MODEL_DIR / "final_model.json")
    sha_file = REFERENCE_CACHE.with_suffix(".sha")
    if REFERENCE_CACHE.exists() and sha_file.exists() and sha_file.read_text() == sha:
        return pd.read_csv(REFERENCE_CACHE)
    info, model, pipeline = load_model_info(), load_model(), load_pipeline()
    val = pd.read_csv(DATA_DIR / "validation_v2.csv")
    val = val[val[INPUT_FIELDS].notna().all(axis=1)].copy()
    raw = val.copy()
    other = [c for c in raw.columns if c not in INPUT_FIELDS + ["churn", "customer_id"]]
    raw[other] = np.nan
    val["churn_probability"] = predict_proba(model, pipeline, info["features"], raw)
    val["prediction"] = (val["churn_probability"] >= info["threshold"]).astype(int)
    ref = val[INPUT_FIELDS + ["churn_probability", "prediction", "churn"]]
    REFERENCE_CACHE.parent.mkdir(exist_ok=True)
    ref.to_csv(REFERENCE_CACHE, index=False)
    REFERENCE_CACHE.with_suffix(".sha").write_text(sha)
    return ref


def psi(reference, current, categorical, bins=10):
    ref, cur = pd.Series(reference).dropna(), pd.Series(current).dropna()
    if categorical:
        cats = sorted(set(ref.astype(str)) | set(cur.astype(str)))
        r = ref.astype(str).value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
        c = cur.astype(str).value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    else:
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
        if len(edges) < 3:
            return psi(ref, cur, categorical=True)
        edges[0], edges[-1] = -np.inf, np.inf
        r = np.histogram(ref, edges)[0] / len(ref)
        c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def level(value):
    return "alert" if value > THRESHOLDS["psi_alert"] else "warning" if value > THRESHOLDS["psi_warning"] else "ok"


def run_checks(log_dir, window_days, now):
    info = load_model_info()
    preds = read_jsonl(log_dir / "predictions.jsonl")
    feedback = read_jsonl(log_dir / "feedback.jsonl")
    invalid = read_jsonl(log_dir / "invalid_requests.jsonl")
    start = now - timedelta(days=window_days)
    prev_start = start - timedelta(days=window_days)

    def in_window(df, a, b):
        return df[(df["ts"] >= a) & (df["ts"] < b)] if len(df) else df

    cur = in_window(preds, start, now + timedelta(seconds=1))
    prev = in_window(preds, prev_start, start)
    cur_invalid = in_window(invalid, start, now + timedelta(seconds=1))

    ref = reference_data()
    ref_rate = float(ref["prediction"].mean())
    ref_perf = {
        "roc_auc": roc_auc_score(ref["churn"], ref["churn_probability"]),
        "pr_auc": average_precision_score(ref["churn"], ref["churn_probability"]),
        "recall": recall_score(ref["churn"], ref["prediction"]),
        "precision": precision_score(ref["churn"], ref["prediction"]),
    }

    checks, alerts = [], []

    def add(name, value, status, detail, threshold=None):
        checks.append({"check": name, "value": None if value is None else round(float(value), 4),
                       "threshold": threshold, "status": status, "detail": detail})
        if status == "alert":
            alerts.append(f"{name}: {detail}")

    n = len(cur)
    summary = {"generated_at": now.isoformat(timespec="seconds"), "window_start": start.isoformat(timespec="seconds"),
               "window_days": window_days, "log_dir": str(log_dir), "model": info["model_name"],
               "model_version": info.get("registry_version", "unregistered"), "n_predictions": n,
               "n_invalid_requests": len(cur_invalid), "reference": "validation_v2.csv scored by the deployed model",
               "reference_size": len(ref)}

    if len(prev) >= 100:
        change = (n - len(prev)) / len(prev)
        add("request_volume_change", change, "alert" if abs(change) > THRESHOLDS["volume_change"] else "ok",
            f"{n} predictions vs {len(prev)} in the previous {window_days} days ({change:+.0%})",
            THRESHOLDS["volume_change"])
    else:
        add("request_volume_change", None, "skipped", f"previous window has only {len(prev)} predictions")
    total_requests = len(cur_invalid) + (cur["request_id"].nunique() if n else 0)
    if total_requests:
        rate = len(cur_invalid) / total_requests
        fields = (cur_invalid.explode("fields")["fields"].value_counts().head(3).to_dict() if len(cur_invalid) else {})
        add("invalid_request_rate", rate, "alert" if rate > THRESHOLDS["invalid_rate"] else "ok",
            f"{len(cur_invalid)} of {total_requests} requests rejected ({rate:.1%}); most common fields: {fields}",
            THRESHOLDS["invalid_rate"])

    if n < THRESHOLDS["min_predictions"]:
        add("data_drift", None, "skipped", f"only {n} predictions in the window (need {THRESHOLDS['min_predictions']})")
        return summary, checks, alerts, cur, ref, ref_perf

    drifted = []
    for col in INPUT_FIELDS:
        v = psi(ref[col], cur[col], categorical=col in CATEGORICAL_INPUTS)
        status = level(v)
        if status == "alert":
            drifted.append(col)
        checks.append({"check": f"psi_{col}", "value": round(v, 4), "threshold": THRESHOLDS["psi_alert"],
                       "status": status,
                       "detail": f"reference mean/share {_describe(ref[col], col)} -> current {_describe(cur[col], col)}"})
    add("data_drift", len(drifted), "alert" if drifted else "ok",
        f"{len(drifted)} of {len(INPUT_FIELDS)} inputs changed significantly (PSI > {THRESHOLDS['psi_alert']})"
        + (f": {', '.join(drifted)}" if drifted else ""), 0)

    v = psi(ref["churn_probability"], cur["churn_probability"], categorical=False)
    add("prediction_drift_psi", v, level(v), f"PSI of churn_probability = {v:.3f}", THRESHOLDS["psi_alert"])
    rate = float(cur["prediction"].mean())
    add("predicted_churn_rate", rate, "alert" if abs(rate - ref_rate) > THRESHOLDS["churn_rate_change"] else "ok",
        f"{rate:.1%} of customers predicted to churn vs {ref_rate:.1%} in the reference",
        THRESHOLDS["churn_rate_change"])

    labeled = cur.merge(feedback.drop_duplicates("prediction_id", keep="last")[["prediction_id", "churned"]],
                        on="prediction_id") if len(feedback) else cur.iloc[0:0].assign(churned=[])
    summary["n_labeled"] = len(labeled)
    if len(labeled) >= THRESHOLDS["min_labeled"] and labeled["churned"].nunique() == 2:
        y, p, yhat = labeled["churned"], labeled["churn_probability"], labeled["prediction"]
        perf = {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
                "recall": recall_score(y, yhat), "precision": precision_score(y, yhat, zero_division=0),
                "f1": f1_score(y, yhat), "actual_churn_rate": float(y.mean())}
        summary["performance"] = {k: round(v, 4) for k, v in perf.items()}
        drop = ref_perf["roc_auc"] - perf["roc_auc"]
        add("roc_auc", perf["roc_auc"], "alert" if drop > THRESHOLDS["roc_auc_drop"] else "ok",
            f"ROC-AUC {perf['roc_auc']:.3f} vs reference {ref_perf['roc_auc']:.3f} on {len(labeled)} customers "
            f"with known outcome", round(ref_perf["roc_auc"] - THRESHOLDS["roc_auc_drop"], 4))
        rdrop = ref_perf["recall"] - perf["recall"]
        add("recall", perf["recall"], "alert" if rdrop > THRESHOLDS["recall_drop"] else "ok",
            f"recall {perf['recall']:.3f} vs reference {ref_perf['recall']:.3f}",
            round(ref_perf["recall"] - THRESHOLDS["recall_drop"], 4))
        add("pr_auc", perf["pr_auc"], "ok", f"PR-AUC {perf['pr_auc']:.3f} vs reference {ref_perf['pr_auc']:.3f} "
            f"(actual churn rate {perf['actual_churn_rate']:.1%})")
    else:
        add("performance", None, "skipped",
            f"{len(labeled)} predictions with a known outcome (need {THRESHOLDS['min_labeled']}, both classes)")
    return summary, checks, alerts, cur, ref, ref_perf


def _describe(series, col):
    if col in CATEGORICAL_INPUTS:
        top = series.astype(str).value_counts(normalize=True)
        return "{" + ", ".join(f"{k}: {v:.0%}" for k, v in top.head(3).items()) + "}"
    return f"{series.mean():.2f}"


def evidently_report(ref, cur, path):
    try:
        from evidently import DataDefinition, Dataset, Report
        from evidently.presets import DataDriftPreset
        cols = INPUT_FIELDS + ["churn_probability"]
        num = [c for c in cols if c not in CATEGORICAL_INPUTS]
        dd = DataDefinition(numerical_columns=num, categorical_columns=CATEGORICAL_INPUTS)
        sample = ref[cols].sample(min(len(ref), 20000), random_state=42)
        snap = Report([DataDriftPreset()]).run(Dataset.from_pandas(cur[cols].reset_index(drop=True), data_definition=dd),
                                               Dataset.from_pandas(sample.reset_index(drop=True), data_definition=dd))
        snap.save_html(str(path))
        count = next(m["value"] for m in snap.dict()["metrics"] if "DriftedColumnsCount" in str(m.get("metric_name")))
        return {"evidently_drifted_columns": count["count"], "evidently_drifted_share": round(count["share"], 4)}
    except Exception as exc:
        return {"evidently_error": f"{type(exc).__name__}: {exc}"}


def write_markdown(summary, checks, alerts, path):
    icon = {"ok": "OK", "warning": "WARNING", "alert": "ALERT", "skipped": "skipped"}
    lines = [f"# Monitoring report: {summary['generated_at']}", "",
             f"- Model: {summary['model']} (registry version {summary['model_version']})",
             f"- Window: last {summary['window_days']} days, {summary['n_predictions']} predictions, "
             f"{summary.get('n_labeled', 0)} with known outcome, {summary['n_invalid_requests']} invalid requests",
             f"- Reference: {summary['reference']} ({summary['reference_size']:,} customers)",
             f"- **Result: {'ALERT (' + str(len(alerts)) + ')' if alerts else 'no alerts'}**", ""]
    if alerts:
        lines += ["## Alerts", ""] + [f"- {a}" for a in alerts] + [""]
    lines += ["## Checks", "", "| Check | Value | Threshold | Status | Detail |", "|---|---|---|---|---|"]
    for c in checks:
        lines.append(f"| {c['check']} | {'' if c['value'] is None else c['value']} | "
                     f"{'' if c['threshold'] is None else c['threshold']} | {icon[c['status']]} | {c['detail']} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def send_webhook(url, summary, alerts):
    body = json.dumps({"text": f"Churn model monitoring: {len(alerts)} alert(s)\n" + "\n".join(alerts),
                       "summary": summary}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=10)
    except Exception as exc:
        print(f"WARNING: webhook failed: {exc}")


def main():
    ap = argparse.ArgumentParser(description="Monitor the deployed churn model.")
    ap.add_argument("--log-dir", type=Path, default=LOG_DIR)
    ap.add_argument("--window-days", type=float, default=7)
    ap.add_argument("--name", default="", help="label added to the report folder name")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    now = datetime.now(timezone.utc)
    summary, checks, alerts, cur, ref, _ = run_checks(args.log_dir, args.window_days, now)
    out = REPORTS / (now.strftime("%Y%m%d-%H%M%S") + (f"-{args.name}" if args.name else ""))
    out.mkdir(parents=True, exist_ok=True)
    if len(cur) >= THRESHOLDS["min_predictions"]:
        summary.update(evidently_report(ref, cur, out / "evidently_data_drift.html"))
    summary["alerts"] = alerts
    summary["status"] = "alert" if alerts else "ok"
    (out / "summary.json").write_text(json.dumps({"summary": summary, "checks": checks}, indent=2, default=str))
    write_markdown(summary, checks, alerts, out / "report.md")

    if alerts:
        with open(ALERT_LOG, "a", encoding="utf-8") as f:
            for a in alerts:
                f.write(f"{summary['generated_at']}  model v{summary['model_version']}  ALERT  {a}\n")
        if os.getenv("CHURN_ALERT_WEBHOOK"):
            send_webhook(os.environ["CHURN_ALERT_WEBHOOK"], summary, alerts)

    if not args.no_mlflow:
        mlflow = setup_mlflow()
        with mlflow.start_run(run_name="phase4-monitoring" + (f"-{args.name}" if args.name else "")):
            mlflow.set_tags({"phase": "4", "stage": "monitoring", "status": summary["status"],
                             "model_version": summary["model_version"]})
            mlflow.log_params({"window_days": args.window_days, "log_dir": str(args.log_dir),
                               **{f"threshold_{k}": v for k, v in THRESHOLDS.items()}})
            mlflow.log_metrics({c["check"]: c["value"] for c in checks if c["value"] is not None}
                               | {"n_predictions": summary["n_predictions"], "n_alerts": len(alerts)})
            mlflow.log_artifacts(str(out), artifact_path="monitoring_report")

    print(f"Report: {out}")
    print("Result:", f"{len(alerts)} ALERT(S)" if alerts else "no alerts")
    for a in alerts:
        print("  ALERT", a)
    sys.exit(1 if alerts else 0)


if __name__ == "__main__":
    main()
