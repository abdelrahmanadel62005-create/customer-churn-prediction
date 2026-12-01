import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, recall_score, roc_auc_score

from common import (DATA_DIR, INPUT_FIELDS, LOG_DIR, MODEL_DIR, add_features, load_model, load_model_info,
                    load_pipeline, setup_mlflow, to_model_features)

HERE = Path(__file__).resolve().parent
RULES = {
    "min_new_rows": 500,
    "min_gain_recent": 0.01,
    "max_loss_validation": 0.01,
}


def labelled_rows_from_logs(log_dir):
    preds = pd.read_json(log_dir / "predictions.jsonl", lines=True, dtype=False)
    fb = pd.read_json(log_dir / "feedback.jsonl", lines=True, dtype=False).drop_duplicates("prediction_id", keep="last")
    rows = preds.merge(fb[["prediction_id", "churned"]], on="prediction_id")
    return rows[INPUT_FIELDS].assign(churn=rows["churned"].astype(int))


def features(raw, pipeline, cols):
    raw = raw.copy()
    template = pd.read_csv(DATA_DIR / "validation_v2.csv", nrows=1)
    for c in template.columns:
        if c not in raw.columns:
            raw[c] = np.nan
    return to_model_features(add_features(raw), pipeline)[cols]


def scores(y, p, threshold):
    yhat = (p >= threshold).astype(int)
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "recall": recall_score(y, yhat), "f1": f1_score(y, yhat)}


def best_f1_threshold(y, p):
    precision, recall, thr = precision_recall_curve(y, p)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thr[np.argmax(f1[:-1])])


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--from-logs", type=Path, nargs="?", const=LOG_DIR, help="API log folder (default churn_api/logs)")
    src.add_argument("--new-data", type=Path, help="CSV with the Phase 1 columns and churn")
    ap.add_argument("--promote", action="store_true", help="replace the API's model if the candidate wins")
    ap.add_argument("--name", default="")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    info, pipeline, prod = load_model_info(), load_pipeline(), load_model()
    cols = info["features"]
    new = labelled_rows_from_logs(args.from_logs) if args.from_logs else pd.read_csv(args.new_data)
    new = new[new[INPUT_FIELDS + ["churn"]].notna().all(axis=1)]
    print(f"New labelled rows: {len(new)} (churn rate {new['churn'].mean():.1%})")
    if len(new) < RULES["min_new_rows"]:
        print(f"Not enough new data (need {RULES['min_new_rows']}). Nothing to do.")
        return

    rng = np.random.default_rng(args.seed)
    is_holdout = rng.random(len(new)) < 0.3
    new_train, recent = new[~is_holdout], new[is_holdout]

    train = pd.read_csv(DATA_DIR / "train_v2.csv")
    val = pd.read_csv(DATA_DIR / "validation_v2.csv")
    X_train = pd.concat([features(train, pipeline, cols), features(new_train, pipeline, cols)], ignore_index=True)
    y_train = pd.concat([train["churn"], new_train["churn"]], ignore_index=True)
    X_val, X_recent = features(val, pipeline, cols), features(recent, pipeline, cols)

    keep = {k: v for k, v in info.get("hyperparameters", {}).items() if k not in ("scale_pos_weight", "random_state")}
    if not keep:
        raise SystemExit("model_info.json has no hyperparameters: run churn_api/export_model.py first")
    n_estimators = keep.pop("n_estimators", int(prod.get_booster().num_boosted_rounds()))
    spw = float((y_train == 0).sum() / (y_train == 1).sum())
    cand = xgb.XGBClassifier(n_estimators=n_estimators, scale_pos_weight=spw, random_state=args.seed, n_jobs=-1,
                             **keep)
    print(f"Training candidate on {len(X_train):,} rows (n_estimators={n_estimators}, {keep}, "
          f"scale_pos_weight={spw:.2f})...")
    cand.fit(X_train, y_train)
    cand_threshold = best_f1_threshold(val["churn"], cand.predict_proba(X_val)[:, 1])

    result = {}
    for label, model, thr in [("production", prod, info["threshold"]), ("candidate", cand, cand_threshold)]:
        result[label] = {"validation": scores(val["churn"], model.predict_proba(X_val)[:, 1], thr),
                         "recent": scores(recent["churn"], model.predict_proba(X_recent)[:, 1], thr),
                         "threshold": thr}
    gain = result["candidate"]["recent"]["roc_auc"] - result["production"]["recent"]["roc_auc"]
    loss = result["production"]["validation"]["roc_auc"] - result["candidate"]["validation"]["roc_auc"]
    wins = gain >= RULES["min_gain_recent"] and loss <= RULES["max_loss_validation"]
    reason = (f"recent ROC-AUC {gain:+.4f} (need >= +{RULES['min_gain_recent']}), "
              f"validation ROC-AUC {-loss:+.4f} (may not drop more than {RULES['max_loss_validation']})")
    decision = "promote" if wins else "keep production"

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + (f"-{args.name}" if args.name else "")
    out = HERE / "candidates" / stamp
    out.mkdir(parents=True)
    cand.save_model(out / "final_model.json")
    cand_info = {"model_name": f"{info['model_name']} (retrained {stamp})", "features": cols,
                 "threshold": cand_threshold,
                 "hyperparameters": {**keep, "n_estimators": n_estimators, "scale_pos_weight": spw,
                                     "random_state": args.seed},
                 "source": f"mlops/retrain.py, {len(new_train)} new rows",
                 "parent_version": info.get("registry_version")}
    (out / "model_info.json").write_text(json.dumps(cand_info, indent=2))
    report = {"decision": decision, "reason": reason, "rules": RULES, "new_rows": len(new),
              "new_rows_in_training": len(new_train), "recent_holdout": len(recent),
              "comparison": {m: {s: ({k: round(v, 4) for k, v in d.items()} if isinstance(d, dict) else round(d, 4))
                                 for s, d in r.items()} for m, r in result.items()}}
    (out / "comparison.json").write_text(json.dumps(report, indent=2))

    mlflow = setup_mlflow()
    with mlflow.start_run(run_name="phase4-retraining" + (f"-{args.name}" if args.name else "")):
        mlflow.set_tags({"phase": "4", "stage": "retraining", "decision": decision,
                         "parent_version": str(info.get("registry_version"))})
        mlflow.log_params({"new_rows": len(new), "new_rows_in_training": len(new_train), "recent_holdout": len(recent),
                           "n_estimators": n_estimators, "scale_pos_weight": round(spw, 4),
                           "candidate_threshold": round(cand_threshold, 6), **{f"rule_{k}": v for k, v in RULES.items()},
                           **{f"xgb_{k}": v for k, v in keep.items()}})
        for m, r in result.items():
            for split in ("validation", "recent"):
                mlflow.log_metrics({f"{m}_{split}_{k}": v for k, v in r[split].items()})
        mlflow.log_artifacts(str(out), artifact_path="candidate")

    print(json.dumps(report["comparison"], indent=2))
    print(f"Decision: {decision.upper()}  ({reason})")
    print(f"Candidate saved in {out}")
    if wins and args.promote:
        backup = HERE / "candidates" / f"{stamp}-replaced-production"
        backup.mkdir()
        for f in ("final_model.json", "model_info.json"):
            shutil.copy2(MODEL_DIR / f, backup / f)
        shutil.copy2(out / "final_model.json", MODEL_DIR / "final_model.json")
        shutil.copy2(out / "model_info.json", MODEL_DIR / "model_info.json")
        import register_model
        register_model.main()
        print(f"PROMOTED. Old production files kept in {backup}. Restart the API to serve the new model.")
    elif wins:
        print("The candidate would be promoted. Run again with --promote to replace the API's model.")


if __name__ == "__main__":
    main()
