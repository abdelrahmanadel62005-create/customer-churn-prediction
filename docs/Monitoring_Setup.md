# Monitoring Setup

How the deployed churn model is monitored: what is recorded, what is checked, when an alert fires, how to run and
schedule the checks, and what to do when an alert arrives.

## 1. What the API records

`churn_api` appends one JSON line per event to the folder `CHURN_LOG_DIR` (default `churn_api/logs/`). Set
`CHURN_LOGGING=0` to switch this off. Logging errors never block a prediction.

| File | One line per | Fields |
|---|---|---|
| `predictions.jsonl` | prediction (each customer in a batch counts separately) | `ts` (UTC), `request_id`, `prediction_id`, `source` (predict / batch), `model_version`, `threshold`, the 8 inputs, `churn_probability`, `prediction` |
| `feedback.jsonl` | outcome sent to `POST /feedback` | `ts`, `prediction_id`, `churned` (1 = left, 0 = stayed) |
| `invalid_requests.jsonl` | request rejected with HTTP 422 | `ts`, `path`, `fields` with errors, `n_errors` |

**Getting real outcomes:** the system that calls the API keeps the `prediction_id` from each response. Once it knows
whether that customer left (for example, at the end of the billing period), it sends:

```json
POST /feedback
{"prediction_id": "<id from the prediction>", "churned": 1}
```

In a cloud deployment, put `CHURN_LOG_DIR` on persistent storage (a mounted volume or file share). Otherwise the
logs are lost when the container restarts.

## 2. Reference data

The monitor compares recent traffic with the **validation split** (`phase2/data/processed/validation_v2.csv`). It
uses the 142,659 customers whose 8 inputs are all present, scored by the deployed model exactly as the API scores
them. These customers were never used for training. The scored reference is cached in
`mlops/reference/reference_scored.csv` and rebuilt automatically when the model file changes (the cache is keyed by
the model file's SHA-256).

Reference values:

| Measure | Value |
|---|---|
| ROC-AUC | 0.687 |
| Recall at threshold 0.5782 | 0.459 |
| Share predicted to churn | 23.7% |
| Actual churn rate | 9.9% |

## 3. Checks and thresholds

The thresholds are defined in `THRESHOLDS` in `mlops/monitor.py`.

| Area | Check | Alert when | Why |
|---|---|---|---|
| Data drift | PSI of each of the 8 inputs vs the reference | PSI > 0.20 for any input (0.10 – 0.20 = warning) | Shows customers changing before outcomes are known. PSI measures *how much* a distribution moved, so it doesn't fire on tiny differences the way significance tests do with large samples |
| Prediction drift | PSI of `churn_probability` | PSI > 0.20 | The model sees a different population |
| Prediction drift | Share predicted to churn | more than ±10 points from 23.7% | Directly affects how many customers get retention offers |
| Performance | ROC-AUC on predictions with a known outcome | below reference − 0.05 (0.637) | Main quality measure; doesn't depend on the threshold |
| Performance | Recall at the threshold | below reference − 0.15 (0.309) | The model misses more churners |
| User interactions | Invalid-request rate (422s ÷ all requests) | > 10% | A client sending broken data, or a change in how the API is used |
| User interactions | Request volume vs the previous window | up or down by more than 50% | An outage or a new integration |

Rules for when a check runs:

- **Drift checks:** they need at least **200 predictions** in the window. Otherwise they are marked "skipped".
- **Performance checks:** they need at least **200 predictions with a known outcome**, and both outcomes must be
  present.

**Evidently:** each run also writes an Evidently `DataDriftPreset` report (`evidently_data_drift.html`) for visual
inspection. It compares the inputs and the churn probability with a 20,000-row sample of the reference. Its drift
count goes into `summary.json`, but the alerts don't depend on it.

## 4. Running the monitor

```powershell
mlops\.venv\Scripts\python.exe mlops\monitor.py                       # last 7 days of churn_api/logs
mlops\.venv\Scripts\python.exe mlops\monitor.py --window-days 30      # other window
mlops\.venv\Scripts\python.exe mlops\monitor.py --log-dir path\to\logs --name label --no-mlflow
```

Each run writes to `mlops/reports/<UTC time>[-name]/`:

| File | Contents |
|---|---|
| `report.md` | Readable summary: alerts first, then every check with its value, threshold and status |
| `summary.json` | The same, machine-readable, plus the performance figures |
| `evidently_data_drift.html` | Evidently visual report (open in a browser) |

## 5. Alerts

When at least one check is in ALERT:

1. Each alert is appended as one line to `mlops/alerts.log`, with the time and model version.
2. The MLflow run `phase4-monitoring*` is tagged `status = alert`, and every check value is logged as a metric, so
   the trend can be followed in the MLflow UI.
3. The script **exits with code 1** (0 when there are no alerts). A scheduler, CI job or wrapper script can use this
   to send an e-mail or open a ticket.
4. **Optional webhook:** if the environment variable `CHURN_ALERT_WEBHOOK` is set to a URL (for example a Slack or
   Microsoft Teams incoming webhook), the alerts are POSTed there as JSON with a `text` field. It's off by default.

## 6. Scheduling

The monitor should run once a day; each run checks the last 7 days.

On Windows, with Task Scheduler (run once in an administrator PowerShell, adjust the path):

```powershell
schtasks /Create /TN "ChurnModelMonitoring" /SC DAILY /ST 07:00 /TR "cmd /c cd /d C:\path\to\Customer_Churn_Final && mlops\.venv\Scripts\python.exe mlops\monitor.py"
```

On Linux, with cron:

```
0 7 * * * cd /path/to/Customer_Churn_Final && mlops/.venv/bin/python mlops/monitor.py
```

In a cloud deployment, run the same command as a scheduled job (for example a Cloud Run job or an Azure Container
Apps job) that can read the log storage.

## 7. What to do when an alert arrives

| Alert | First step | Then |
|---|---|---|
| `invalid_request_rate` | Look at the most common fields named in the alert | Usually a bug or a format change in the calling system. Fix the client; the model is fine |
| `request_volume_change` | Check whether the service or a client was down, or a new client started | No model action unless the traffic mix also changed |
| `data_drift` (one or more inputs) | Open `report.md` and the Evidently report to see which inputs moved and how | One-off (a campaign, a data error)? Wait for the next run. A real, lasting change (two weekly runs in a row)? Retrain (section 8) |
| `prediction_drift_psi` / `predicted_churn_rate` | Usually follows data drift; check that first | If the inputs didn't drift, check the model files and the threshold in `/health` |
| `roc_auc` / `recall` | Make sure enough outcomes are in (the alert names the count) and that they are correct | Run `retrain.py` (dry run). If the candidate doesn't help either, the relationship between inputs and churn has changed (concept drift), so rerun Phases 2 and 3 with recent data |

## 8. Link to retraining

`mlops/retrain.py --from-logs churn_api/logs` uses the same logs: it joins predictions with their outcomes,
trains a candidate, and promotes it only if it beats production on recent data without losing on validation. See
`docs/MLOps_Report.md`, section 5.

## 9. Tested behaviour

With the two simulated scenarios in `mlops/demo_logs/` (about 3,100 predictions each):

- **Normal traffic:** no alerts, exit code 0.
- **Drifted traffic:** five alerts, exit code 1: invalid-request rate, data drift (contract, satisfaction,
  complaints), prediction drift, predicted churn rate, and ROC-AUC.

Full results are in `docs/MLOps_Report.md`, section 4.1, and in `mlops/reports/`.
