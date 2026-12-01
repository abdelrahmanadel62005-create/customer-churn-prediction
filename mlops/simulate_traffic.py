import argparse
import json
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

from common import DATA_DIR, INPUT_FIELDS


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def customers(scenario, n, rng):
    test = pd.read_csv(DATA_DIR / "test_v2.csv")
    test = test[test[INPUT_FIELDS].notna().all(axis=1)]
    if scenario == "normal":
        rows = test.sample(n, random_state=int(rng.integers(1e9)))
        return rows[INPUT_FIELDS].copy(), rows["churn"].to_numpy()
    weights = np.where(test["contract"] == "month_to_month", 25.0, 1.0)
    rows = test.sample(n, weights=weights, random_state=int(rng.integers(1e9)))
    x = rows[INPUT_FIELDS].copy()
    x["customer_satisfaction"] = (x["customer_satisfaction"] - 2).clip(lower=1)
    x["num_complaints"] = (x["num_complaints"] + rng.integers(0, 3, n)).clip(upper=1000)
    churned = (rng.random(n) < 0.25).astype(int)
    return x, churned


def invalid_request(rng):
    bad = [{"contract": "weekly"}, {"has_tech_support": 2}, {"customer_satisfaction": 0},
           {"num_complaints": "three"}, {"late_payments": -1}]
    body = {"contract": "one_year", "customer_satisfaction": 7, "num_complaints": 0, "num_service_calls": 1,
            "late_payments": 0, "num_services": 2, "has_tech_support": 1, "has_online_security": 0}
    body.update(bad[int(rng.integers(len(bad)))])
    return body


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=["normal", "drift"], required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--feedback-share", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    x, outcome = customers(args.scenario, args.n, rng)
    records = [{k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()} for r in x.to_dict("records")]
    invalid_share = 0.02 if args.scenario == "normal" else 0.15
    n_requests = n_invalid = n_feedback = 0
    ids, outcomes = [], []
    singles_per_batch = 5
    for start in range(0, len(records), args.batch):
        status, body = post(args.url + "/predict/batch", records[start:start + args.batch])
        assert status == 200, body
        ids += [p["prediction_id"] for p in body]
        outcomes += list(outcome[start:start + args.batch])
        n_requests += 1
        for _ in range(singles_per_batch):
            if rng.random() < invalid_share * (singles_per_batch + 1) / singles_per_batch:
                status, _ = post(args.url + "/predict", invalid_request(rng))
                n_invalid += status == 422
            else:
                i = int(rng.integers(len(records)))
                status, body = post(args.url + "/predict", records[i])
                assert status == 200, body
                ids.append(body["prediction_id"])
                outcomes.append(outcome[i])
            n_requests += 1
    for pid, y in zip(ids, outcomes):
        if rng.random() < args.feedback_share:
            status, _ = post(args.url + "/feedback", {"prediction_id": pid, "churned": int(y)})
            assert status == 202
            n_feedback += 1
    print(f"{args.scenario}: {len(ids)} predictions in {n_requests} requests ({n_invalid} invalid), "
          f"{n_feedback} outcomes sent to /feedback")


if __name__ == "__main__":
    main()
