# Customer Churn API (Phase 3 model)

A small web service that serves the Phase 3 model (tuned XGBoost on the 9 RFE features, threshold 0.5782). It has:

- an **English form page** at `/`: enter a customer's details and see *Likely to churn* or *Likely to stay*;
- an **API** that other programs can call (`/predict`, `/predict/batch`, `/health`);
- interactive API docs at `/docs`.

## Run it (Windows, no Docker)

Needs Python 3.11 or newer. From the `churn_api` folder:

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

The first run creates `.venv` and installs the pinned libraries, which takes a few minutes. Every run then runs the tests and starts the server.
Open **http://127.0.0.1:8000** in a browser. Stop the server with `Ctrl+C`.
Options: `-Port 9000` uses another port, and `-SkipTests` starts the server without running the tests.

## Run it with Docker

```powershell
docker compose up --build -d
```

The service is on http://127.0.0.1:8000. Stop it with `docker compose down`.

## Inputs

The model uses only 8 of the customer's columns, so these are the inputs. The other Phase 1 columns (age, tenure, payment method and so on) had no effect on the model's output when tested on the test split, so they aren't asked for. If they are sent, they are ignored.

| Field | Allowed values |
|---|---|
| `contract` | `month_to_month`, `one_year`, `two_year` (spellings like `Month-to-month` are accepted) |
| `customer_satisfaction` | 1 – 10 |
| `num_complaints`, `num_service_calls`, `late_payments` | whole number 0 – 1000 |
| `num_services` | whole number 0 – 100 |
| `has_tech_support`, `has_online_security` | 0 or 1 |

Numbers must be JSON numbers. Text (`"12"`), `true`/`false` and `null` are rejected. Whole numbers may also be sent as `5.0`.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Form page |
| GET | `/health` | Is the service up and the model loaded? Also returns the model name, threshold and required fields |
| POST | `/predict` | One customer → result |
| POST | `/predict/batch` | List of 1 – 1000 customers → list of results, in the same order |
| POST | `/feedback` | The real outcome for an earlier prediction: `{"prediction_id": "...", "churned": 1}`, used for monitoring |

Example request and response:

```python
import requests
customer = {"contract": "month_to_month", "customer_satisfaction": 2, "num_complaints": 5,
            "num_service_calls": 7, "late_payments": 4, "num_services": 1,
            "has_tech_support": 0, "has_online_security": 0}
print(requests.post("http://127.0.0.1:8000/predict", json=customer).json())
# {'churn_probability': 0.9683, 'prediction': 1, 'result': 'Churn', 'prediction_id': '3f2b...'}
```

## Monitoring logs

Every prediction, every outcome sent to `/feedback`, and every rejected request is appended as one JSON line to `logs/`:

- `logs/predictions.jsonl`
- `logs/feedback.jsonl`
- `logs/invalid_requests.jsonl`

`mlops/monitor.py` reads these files. Use the environment variable `CHURN_LOG_DIR` to change the folder, and set `CHURN_LOGGING=0` to switch logging off. See `docs/Monitoring_Setup.md`.

`prediction` is 1 when `churn_probability` is at or above the Phase 3 threshold (0.5782, chosen on validation for the best F1), not 0.5.

**Errors:** invalid input returns HTTP 422 and lists every problem at once, each with its field, a message and the value received. In a batch, `customer_index` (counting from 0) shows which customer has the problem. If the model files can't be loaded, the service returns HTTP 503.

## How a prediction is made

These are the same steps as `predict_churn()` in the Phase 3 notebook:

`raw row → add_features() → pipeline_v2 (Phase 2, transform only) → 9 features → XGBoost → threshold`

The columns that aren't inputs are passed to the pipeline as missing values, and its imputers fill them in. The test `test_model_matches_phase3_test_metrics` checks this on the real 150,000-row test split. It reproduces `phase3_outputs/test_metrics.csv` exactly (ROC-AUC 0.6868, PR-AUC 0.2047, F1 0.2702).

## Files

| File | Purpose |
|---|---|
| `app.py` | The API |
| `static/index.html` | The form page |
| `phase2_features.py` | Copy of `phase2/src/phase2_features.py` (`add_features`, `to_model_features`) |
| `models/final_model.json` | The Phase 3 XGBoost model, in xgboost's own portable format |
| `models/model_info.json` | Model name, the 9 features, the threshold, training hyperparameters, MLflow registry version |
| `models/pipeline_v2.pkl` | Copy of the Phase 2 preprocessing pipeline |
| `export_model.py` | Rebuilds the three `models/` files from `../phase3_outputs/final_model.pkl` |
| `test_app.py` | 39 tests |
| `requirements.txt`, `requirements-dev.txt` | Pinned libraries (runtime, and runtime + tests) |
| `run.ps1`, `Dockerfile`, `docker-compose.yml` | Ways to run it |

## After re-running the Phase 3 notebook

```powershell
.venv\Scripts\python.exe export_model.py
.venv\Scripts\python.exe -m pytest -q
```

If the model changed, update the expected probabilities in `test_predict_examples` and the related tests.

The model is stored in xgboost's JSON format, which loads on any operating system.
