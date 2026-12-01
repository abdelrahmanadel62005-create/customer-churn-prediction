# MLOps tools (Phase 4)

Scripts for the model registry, monitoring and retraining of the churn model served by `churn_api`.
Full write-up: `docs/MLOps_Report.md` and `docs/Monitoring_Setup.md`.

## Setup (once)

From the project folder:

```powershell
python -m venv mlops\.venv
mlops\.venv\Scripts\python.exe -m pip install -r mlops\requirements.txt
```

## Scripts

Run them from the project folder.

| Script | What it does |
|---|---|
| `register_model.py` | Logs the API's model to MLflow, registers it as `churn-model` (new version) with alias `production`, and writes the version into `churn_api/models/model_info.json` |
| `monitor.py` | Checks the API logs for data drift, prediction drift, performance and invalid requests; writes `reports/<time>/`, appends to `alerts.log`, logs to MLflow; exit code 1 when there are alerts |
| `retrain.py` | Trains a candidate on train data + new labelled data, compares it with production, promotes only if it's better (`--promote`) |
| `simulate_traffic.py` | Sends realistic `normal` or `drift` traffic to a running API, for demos and tests |
| `list_runs.py` | Lists the MLflow runs and model versions |
| `common.py` | Shared paths and helpers |

```powershell
mlops\.venv\Scripts\python.exe mlops\register_model.py
mlops\.venv\Scripts\python.exe mlops\monitor.py --window-days 7
mlops\.venv\Scripts\python.exe mlops\retrain.py --from-logs churn_api\logs
mlops\.venv\Scripts\python.exe mlops\list_runs.py
```

MLflow UI, which shows the runs, metrics, artifacts and the registry:

```powershell
mlops\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db
```

Then open http://127.0.0.1:5000.

## Folders

| Folder or file | Contents |
|---|---|
| `demo_logs/normal`, `demo_logs/drift` | API logs from the two simulated scenarios (used in the report) |
| `reports/` | Monitoring reports: `report.md`, `summary.json`, `evidently_data_drift.html` |
| `alerts.log` | Every alert raised, one line each |
| `candidates/` | Retrained candidate models and their `comparison.json` |
| `reference/` | Cached reference data (validation split scored by the deployed model), rebuilt automatically when the model changes |
