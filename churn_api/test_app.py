import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import app as api
from app import app

client = TestClient(app)
PROJECT = Path(__file__).resolve().parent.parent

HIGH_RISK = {"contract": "month_to_month", "customer_satisfaction": 2, "num_complaints": 5,
             "num_service_calls": 7, "late_payments": 4, "num_services": 1,
             "has_tech_support": 0, "has_online_security": 0}
LOW_RISK = {"contract": "two_year", "customer_satisfaction": 9, "num_complaints": 0,
            "num_service_calls": 0, "late_payments": 0, "num_services": 5,
            "has_tech_support": 1, "has_online_security": 1}


@pytest.fixture(autouse=True)
def temp_logs(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "LOG_DIR", tmp_path)
    monkeypatch.setattr(api, "LOGGING_ON", True)
    return tmp_path


def read_log(folder, name):
    path = folder / name
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def result_of(resp):
    body = resp.json()
    assert len(body.pop("prediction_id")) == 32
    return body


def error_for(resp, field):
    assert resp.status_code == 422, resp.text
    body = resp.json()
    assert body["error"] == "Invalid input"
    assert body["required_fields"] == list(HIGH_RISK)
    matches = [d for d in body["details"] if d.get("field") == field]
    assert matches, f"no error for {field}: {body['details']}"
    return matches[0]


def test_model_matches_phase3_test_metrics():
    test_csv = PROJECT / "phase2" / "data" / "processed" / "test_v2.csv"
    if not test_csv.exists():
        pytest.skip("phase2 test data not present")
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
    test = pd.read_csv(test_csv)
    customers = [api.Customer.model_validate(r) for r in
                 test[list(HIGH_RISK)].fillna(test[list(HIGH_RISK)].median(numeric_only=True)).to_dict("records")]
    complete = test[list(HIGH_RISK)].notna().all(axis=1).to_numpy()
    raw = test.loc[complete]
    monkeypatch_logging_off = api.LOGGING_ON
    api.LOGGING_ON = False
    try:
        preds = api._predict([c for c, ok in zip(customers, complete) if ok], source="test")
    finally:
        api.LOGGING_ON = monkeypatch_logging_off
    proba = [p.churn_probability for p in preds]
    from phase2_features import add_features, to_model_features
    full = api.model.predict_proba(to_model_features(add_features(raw), api.pipeline)[api.FEATURES])[:, 1]
    assert max(abs(a - float(b)) for a, b in zip(proba, full)) <= 0.00005 + 1e-7
    all_p = api.model.predict_proba(to_model_features(add_features(test), api.pipeline)[api.FEATURES])[:, 1]
    ref = pd.read_csv(PROJECT / "phase3_outputs" / "test_metrics.csv").iloc[0]
    assert roc_auc_score(test["churn"], all_p) == pytest.approx(ref["test_roc_auc"], abs=1e-9)
    assert average_precision_score(test["churn"], all_p) == pytest.approx(ref["test_pr_auc"], abs=1e-9)
    assert f1_score(test["churn"], all_p >= api.THRESHOLD) == pytest.approx(ref["test_f1"], abs=1e-9)


def test_form_page():
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "Customer Churn Prediction" in r.text
    assert 'fetch("/predict"' in r.text


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] is True
    assert body["model"] == "XGBoost (tuned)"
    assert body["threshold"] == 0.5782
    assert body["required_fields"] == list(HIGH_RISK)


def test_predict_examples():
    assert result_of(client.post("/predict", json=HIGH_RISK)) == \
        {"churn_probability": 0.9683, "prediction": 1, "result": "Churn"}
    assert result_of(client.post("/predict", json=LOW_RISK)) == \
        {"churn_probability": 0.1335, "prediction": 0, "result": "No Churn"}


def test_threshold_is_phase3_threshold_not_half():
    mid = {"contract": "one_year", "customer_satisfaction": 6, "num_complaints": 1, "num_service_calls": 2,
           "late_payments": 0, "num_services": 3, "has_tech_support": 0, "has_online_security": 1}
    p = client.post("/predict", json=mid).json()
    assert 0.5 <= p["churn_probability"] < 0.5782
    assert p["result"] == "No Churn"


def test_result_shape_and_consistency():
    for c in (HIGH_RISK, LOW_RISK):
        p = client.post("/predict", json=c).json()
        assert set(p) == {"churn_probability", "prediction", "result", "prediction_id"}
        assert 0.0 <= p["churn_probability"] <= 1.0
        assert p["prediction"] == int(p["churn_probability"] >= api.THRESHOLD)
        assert p["result"] == ("Churn" if p["prediction"] == 1 else "No Churn")


def test_predict_batch_keeps_order():
    r = client.post("/predict/batch", json=[HIGH_RISK, LOW_RISK])
    assert r.status_code == 200
    assert [p["result"] for p in r.json()] == ["Churn", "No Churn"]


def test_extra_fields_and_key_order_ignored():
    shuffled = dict(reversed(list(HIGH_RISK.items())))
    shuffled.update(customer_id="C-001", age=40, gender="female", tenure=12)
    assert client.post("/predict", json=shuffled).json()["churn_probability"] == 0.9683


@pytest.mark.parametrize("spelling", ["Month-to-month", "month to month", " MONTH_TO_MONTH "])
def test_contract_spellings_accepted(spelling):
    r = client.post("/predict", json={**HIGH_RISK, "contract": spelling})
    assert r.status_code == 200 and r.json()["churn_probability"] == 0.9683


def test_contract_changes_prediction():
    probs = [client.post("/predict", json={**HIGH_RISK, "contract": c}).json()["churn_probability"]
             for c in ("month_to_month", "one_year", "two_year")]
    assert probs[0] > probs[2]


def test_whole_floats_accepted_for_counts():
    r = client.post("/predict", json={**HIGH_RISK, "num_complaints": 5.0, "num_services": 1.0})
    assert r.status_code == 200 and r.json()["churn_probability"] == 0.9683


def test_boundary_values_accepted():
    edge = {**LOW_RISK, "customer_satisfaction": 1, "num_complaints": 0, "has_tech_support": 0}
    assert client.post("/predict", json=edge).status_code == 200


def test_predictions_are_logged(temp_logs):
    r1 = client.post("/predict", json=HIGH_RISK).json()
    r2 = client.post("/predict/batch", json=[LOW_RISK, HIGH_RISK]).json()
    rows = read_log(temp_logs, "predictions.jsonl")
    assert [r["prediction_id"] for r in rows] == [r1["prediction_id"]] + [p["prediction_id"] for p in r2]
    assert [r["source"] for r in rows] == ["predict", "batch", "batch"]
    assert rows[1]["request_id"] == rows[2]["request_id"] != rows[0]["request_id"]
    first = rows[0]
    assert {k: first[k] for k in HIGH_RISK} == HIGH_RISK
    assert first["churn_probability"] == 0.9683 and first["prediction"] == 1
    assert first["threshold"] == api.THRESHOLD and "model_version" in first and "ts" in first


def test_feedback_recorded(temp_logs):
    pid = client.post("/predict", json=HIGH_RISK).json()["prediction_id"]
    r = client.post("/feedback", json={"prediction_id": pid, "churned": 1})
    assert r.status_code == 202 and r.json() == {"status": "recorded", "prediction_id": pid}
    fb = read_log(temp_logs, "feedback.jsonl")
    assert len(fb) == 1 and fb[0]["prediction_id"] == pid and fb[0]["churned"] == 1


@pytest.mark.parametrize("body,field", [
    ({"prediction_id": "not-an-id", "churned": 1}, "prediction_id"),
    ({"prediction_id": "a" * 32, "churned": 2}, "churned"),
    ({"churned": 1}, "prediction_id"),
])
def test_feedback_rejects_bad_input(body, field):
    r = client.post("/feedback", json=body)
    assert r.status_code == 422
    assert any(d.get("field") == field for d in r.json()["details"])


def test_invalid_requests_are_logged(temp_logs):
    client.post("/predict", json={**HIGH_RISK, "has_tech_support": 5, "contract": "weekly"})
    rows = read_log(temp_logs, "invalid_requests.jsonl")
    assert len(rows) == 1
    assert rows[0]["path"] == "/predict" and rows[0]["fields"] == ["contract", "has_tech_support"]
    assert read_log(temp_logs, "predictions.jsonl") == []


def test_logging_can_be_switched_off(temp_logs, monkeypatch):
    monkeypatch.setattr(api, "LOGGING_ON", False)
    client.post("/predict", json=HIGH_RISK)
    assert not (temp_logs / "predictions.jsonl").exists()


def test_missing_field():
    bad = {k: v for k, v in HIGH_RISK.items() if k != "contract"}
    assert error_for(client.post("/predict", json=bad), "contract")["message"] == "This field is required."


def test_all_missing_listed_at_once():
    r = client.post("/predict", json={})
    assert r.status_code == 422
    assert {d["field"] for d in r.json()["details"]} == set(HIGH_RISK)


@pytest.mark.parametrize("field,value,message", [
    ("contract", "weekly", "Must be one of: month_to_month, one_year, two_year."),
    ("contract", 1, "Must be text: month_to_month, one_year, two_year."),
    ("has_tech_support", 2, "Must be at most 1."),
    ("has_online_security", -1, "Must be at least 0."),
    ("customer_satisfaction", 0, "Must be at least 1."),
    ("customer_satisfaction", 11, "Must be at most 10."),
    ("late_payments", -3, "Must be at least 0."),
    ("num_complaints", 2.5, "Must be a whole number."),
    ("num_services", "abc", "Must be a number (not text, true/false or null)."),
    ("num_service_calls", "12", "Must be a number (not text, true/false or null)."),
    ("has_tech_support", True, "Must be a number (not text, true/false or null)."),
    ("customer_satisfaction", None, "Must be a number (not text, true/false or null)."),
])
def test_invalid_values(field, value, message):
    d = error_for(client.post("/predict", json={**HIGH_RISK, field: value}), field)
    assert d["message"] == message
    if value is not None:
        assert d["received"] == value


def test_invalid_json_body():
    r = client.post("/predict", content="{not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422
    assert r.json()["details"][0]["message"] == "Request body is not valid JSON."


def test_wrong_body_shape():
    r = client.post("/predict", json=[HIGH_RISK])
    assert r.status_code == 422 and "JSON object" in r.json()["details"][0]["message"]
    r = client.post("/predict/batch", json=HIGH_RISK)
    assert r.status_code == 422 and "JSON list" in r.json()["details"][0]["message"]


def test_batch_errors_point_to_customer():
    r = client.post("/predict/batch", json=[HIGH_RISK, {**LOW_RISK, "has_tech_support": 3}])
    assert r.status_code == 422
    assert r.json()["details"][0] == {"customer_index": 1, "field": "has_tech_support",
                                      "message": "Must be at most 1.", "received": 3}


def test_batch_size_limits():
    assert client.post("/predict/batch", json=[]).json()["details"][0]["message"] == "Send at least one customer."
    r = client.post("/predict/batch", json=[LOW_RISK] * 1001)
    assert r.status_code == 422
    assert r.json()["details"][0]["message"] == "Send at most 1000 customers per request."
