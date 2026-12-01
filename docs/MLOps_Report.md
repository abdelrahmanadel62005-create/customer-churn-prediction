# Milestone 4: MLOps, Deployment and Monitoring Report

**Project:** Customer churn prediction
**Model in production:** XGBoost (tuned) on the 9 RFE features, threshold 0.5782 (`churn-model` version 1)
**Date:** 1 December 2026

This report covers the four Milestone 4 tasks: MLOps implementation, model deployment, model monitoring, and the
retraining strategy. Every number in it comes from a run of the code in this folder, and the commands to reproduce
them are given in each section.

---

## 1. Overview

```mermaid
flowchart LR
    subgraph Training ["Phases 1-3 (notebooks)"]
        D[Data: train / validation / test<br/>phase2/data/processed] --> P[pipeline_v2.pkl<br/>preprocessing]
        P --> M[Phase 3 notebook<br/>8 models compared, XGBoost tuned]
    end
    M -- "export_model.py" --> A[churn_api/models<br/>final_model.json + model_info.json]
    A -- "register_model.py" --> R[(MLflow registry<br/>churn-model v1, alias production)]
    A --> API[FastAPI service<br/>/predict /predict/batch /feedback /health<br/>+ form page]
    U[Users and other systems] --> API
    API --> L[Logs: predictions, outcomes,<br/>invalid requests]
    L --> MON[monitor.py<br/>drift, performance, user behaviour]
    MON --> AL[alerts.log, exit code 1,<br/>optional webhook]
    MON --> MF[(MLflow runs)]
    L --> RT[retrain.py<br/>candidate vs production]
    RT -- "promote only if better" --> A
    RT --> MF
```

| Folder | Contents |
|---|---|
| `customer_churn_ML.ipynb`, `phase2/`, `phase3_outputs/` | Model development (Phases 2 and 3; unchanged) |
| `churn_api/` | The deployed service: FastAPI app, form page, model files, tests, Docker files |
| `mlops/` | Registry, monitoring, retraining and traffic-simulation scripts, plus their outputs |
| `docs/` | This report and `Monitoring_Setup.md` |
| `mlflow.db`, `mlruns/` | MLflow tracking store and artifacts |

---

## 2. MLOps implementation: experiment tracking, versioning and reproducibility

### 2.1 Tool choice

**MLflow** is used for experiment tracking and the model registry. It was already used in Phases 1 to 3, and it
covers both needs with one local store (`mlflow.db` plus `mlruns/`) that the whole team can open with `mlflow ui`.
DVC and Kubeflow were not needed:

- **Data versioning:** the processed data is versioned in Git with Git LFS (Phase 2 handover). Each Phase 2 run is
  tagged `dataset_version = v2-phase2-features`.
- **Pipeline orchestration:** the pipeline is small enough to run as scripts.

### 2.2 What is logged

All runs go to the experiment **`customer-churn-prediction`**, the same experiment as Phases 1 to 3, using the same
metric names.

| Run | Logged by | Parameters | Metrics | Artifacts |
|---|---|---|---|---|
| Phase 3 model runs (one per model) | last cell of the Phase 3 notebook | model settings, feature set, imbalance strategy | `cv_*`, `val_*` ROC-AUC, PR-AUC, precision, recall, F1 | models, comparison table |
| `phase4-register-deployed-model` | `mlops/register_model.py` | model name, threshold, 9 features, all XGBoost hyperparameters | `test_roc_auc` 0.6868, `test_pr_auc` 0.2047, `test_accuracy` 0.7556, `test_precision` 0.1920, `test_recall` 0.4559, `test_f1` 0.2702 | the MLflow XGBoost model, the full API bundle (model JSON, `model_info.json`, `pipeline_v2.pkl`, feature code, `requirements.txt`), Phase 3 evaluation tables |
| `phase4-monitoring-*` | `mlops/monitor.py` | window, every alert threshold | every check value (PSI per input, prediction drift, predicted churn rate, ROC-AUC, recall, invalid-request rate), number of alerts | the monitoring report folder, including the Evidently HTML |
| `phase4-retraining-*` | `mlops/retrain.py` | amount of new data, hyperparameters, promotion rules | production and candidate metrics on validation and on recent data | candidate model, `comparison.json` |

Tags on each run: `phase`, `stage` (deployment, monitoring or retraining), plus `status` or `decision`, and the
model version.

### 2.3 Model registry and versions

- Registered model **`churn-model`**. Version 1 is the Phase 3 tuned XGBoost, and the alias **`production`** points
  to it.
- Each version carries the tags `model_sha256` (hash of the model file) and `threshold`. Running
  `register_model.py` again with the same file is detected by the hash and doesn't create a duplicate version.
- The API reads the version from `model_info.json`. It reports it in `/health` and stamps it on every logged
  prediction, so each prediction can be traced back to the exact model version.
- Promoting a retrained model creates a new version, moves the `production` alias to it, and keeps the old model
  files as a backup.

### 2.4 Reproducibility

- **Pinned environments:** `churn_api/requirements.txt` pins every package, including sub-dependencies.
  `mlops/requirements.txt` pins the MLOps tools. The model files require scikit-learn 1.9.1 and
  sklearn-features 0.0.2.
- **Seeds:** the data split, RFE, model training and the simulation all use `random_state` / `seed` = 42.
- **Model file format:** the deployed model is stored in XGBoost's own JSON format, which loads on any operating
  system. `churn_api/export_model.py` converts `phase3_outputs/final_model.pkl` to this format. On the full
  150,000-row test split, the converted model reproduces `phase3_outputs/test_metrics.csv` exactly.
- **Automated check:** `test_model_matches_phase3_test_metrics` in `churn_api/test_app.py` re-checks this every time
  the tests run.

---

## 3. Model deployment

### 3.1 The service

The model is deployed as a **FastAPI** web service (`churn_api/app.py`).

| Method | Path | Purpose |
|---|---|---|
| POST | `/predict` | One customer → `churn_probability`, `prediction` (0/1), `result` (Churn / No Churn), `prediction_id` |
| POST | `/predict/batch` | 1 to 1000 customers in one request (batch scoring) |
| POST | `/feedback` | The real outcome for an earlier `prediction_id` (used for performance monitoring) |
| GET | `/health` | Service and model status, model version, threshold, required fields |
| GET | `/` | Interactive web form for real-time predictions (white, English) |
| GET | `/docs` | Interactive API documentation |

**Prediction path:** this is the same path as `predict_churn()` in the Phase 3 notebook:

`raw input → add_features() → pipeline_v2 (transform only) → 9 features → XGBoost → threshold 0.5782`

**Inputs:** the model uses only 8 raw columns:

- `contract`
- `customer_satisfaction`
- `num_complaints`
- `num_service_calls`
- `late_payments`
- `num_services`
- `has_tech_support`
- `has_online_security`

Shuffling any of the other 21 Phase 1 columns on the test split changed no prediction (maximum difference 0), so
the API asks only for these 8. It passes the rest to the pipeline as missing values, and the pipeline's imputers
fill them in.

**Input validation:** every field is checked against its allowed range or values. Invalid requests get HTTP 422 with
the field, a readable message and the value received, all problems listed at once. If the model files can't be
loaded, the service returns HTTP 503 instead of crashing.

**Tests:** `churn_api/test_app.py` has **39 tests**, and all pass. They cover:

- the match with the Phase 3 test metrics;
- the example predictions;
- the threshold;
- the batch endpoint;
- the validation rules;
- the logging and `/feedback`.

### 3.2 How it runs

| Way | Command | Status |
|---|---|---|
| Local, Windows | `churn_api\run.ps1`: creates the environment, installs pinned packages, runs the tests, starts the server | Tested |
| Docker | `docker compose up --build -d` in `churn_api/`: `python:3.14-slim`, non-root user, health check on `/health`, auto-restart | Files written, but **not built**: Docker isn't installed on the development machine |
| Cloud (optional) | The Docker image can run on any container platform (e.g. Google Cloud Run, Azure Container Apps, AWS App Runner). For monitoring, the log folder `CHURN_LOG_DIR` must be on persistent storage | **Not done**: no platform chosen yet |

Performance: one prediction takes a few milliseconds. The batch endpoint scored 3,000 customers in 30 requests
during the simulation below.

---

## 4. Model monitoring

Details, thresholds and the alert runbook are in **`docs/Monitoring_Setup.md`**. In short:

- **What the API records:** every prediction (inputs, probability, result, model version, time), every real outcome
  sent to `/feedback`, and every rejected request.
- **What the monitor checks:** `mlops/monitor.py` compares a time window (default 7 days) with a reference. The
  reference is the validation split, scored by the deployed model: 142,659 customers that were never used for
  training. It checks:
  - **data drift**: PSI for each of the 8 inputs;
  - **prediction drift**: PSI of the churn probability, and the share predicted to churn;
  - **performance**: ROC-AUC and recall on customers whose real outcome is known;
  - **user interactions**: the invalid-request rate and the change in request volume.
- **How it alerts:** alerts are appended to `mlops/alerts.log`, the script exits with code 1 (for a scheduler or CI
  job), the run is tagged `status = alert` in MLflow, and an optional webhook can post to a chat channel.
- **Reports:** each run writes `report.md`, `summary.json`, and an **Evidently** data-drift report (HTML).

### 4.1 Demonstration

Two scenarios were sent to the real API with `mlops/simulate_traffic.py`. Both used customers from the test split,
which the model never trained on.

- **Normal:** customers as they are. The real outcome was sent for 70% of them, and 2% of requests were invalid.
- **Drift:** a changed population:
  - month-to-month contracts went from 2% to 31%;
  - average satisfaction fell from 6.15 to 4.32;
  - average complaints rose from 0.71 to 1.70;
  - outcomes no longer followed the old pattern (concept drift);
  - 11% of requests were invalid.

| Check | Threshold | Normal | Drift |
|---|---|---|---|
| Predictions / with known outcome | | 3,149 / 2,207 | 3,130 / 2,181 |
| Invalid-request rate | > 10% | 0.6% OK | **11.1% ALERT** |
| Inputs with PSI > 0.2 | any | 0 of 8 OK | **3 of 8 ALERT** (contract 0.87, satisfaction 3.15, complaints 0.89) |
| Prediction drift (PSI) | > 0.2 | 0.004 OK | **0.863 ALERT** |
| Share predicted to churn (reference 23.7%) | ± 10 points | 23.5% OK | **61.1% ALERT** |
| ROC-AUC (reference 0.687) | < 0.637 | 0.670 OK | **0.492 ALERT** |
| Recall (reference 0.459) | < 0.309 | 0.451 OK | 0.602 OK |
| Evidently: drifted columns | | 0 of 9 | 4 of 9 |
| **Result** | | **no alerts (exit 0)** | **5 alerts (exit 1)** |

Normal traffic raised no false alarms. The drifted month raised every alert it should have. Recall rose in the drift
scenario because the model now flags 61% of customers, which is why ROC-AUC, not recall, is the primary performance
check. The reports are in `mlops/reports/` and the alert lines in `mlops/alerts.log`.

---

## 5. Model retraining strategy

### 5.1 When to retrain

| Trigger | Condition |
|---|---|
| **Scheduled** | Once a month, if at least 500 new customers with a known outcome have been collected |
| **Performance alert** | ROC-AUC more than 0.05 below the reference, or recall more than 15 points below it, on at least 200 labelled customers |
| **Drift alert** | Data or prediction drift (PSI > 0.2) that persists for two consecutive weekly checks; one window can be a one-off campaign or a data error |
| **Change in the data** | New customer types or columns, for example contracts longer than two years, which the model has never seen. This needs a full Phase 2/3 rerun, not only `retrain.py` |

Before retraining after a drift alert, check the data first. A sudden jump in invalid requests or in one field often
means a bug in the system that calls the API, not a real change in customers.

### 5.2 How: `mlops/retrain.py`

1. **New labelled data:** taken from the API logs (predictions joined with the outcomes sent to `/feedback`), or from
   a CSV export. 70% is added to the training data, and 30% is kept as a **recent hold-out** that represents today's
   customers.
2. **Candidate model:** trained on `train_v2` plus the new rows, with the same 9 features and the same
   hyperparameters as production (learning rate 0.05, max depth 3, 200 trees), and the class weight recomputed.
   `pipeline_v2` is reused as it is.
3. **Threshold:** chosen on the validation split for the best F1, as in Phase 3.
4. **Comparison:** candidate vs production, on both the validation split and the recent hold-out.
5. **Promotion rule:** promote only if the candidate's ROC-AUC on recent data is **at least 0.01 higher** *and* its
   ROC-AUC on validation is **at most 0.01 lower**. Otherwise production stays as it is.
6. **Promotion** (`--promote`):
   - copies the candidate into `churn_api/models` and keeps the old files as a backup;
   - registers a new MLflow version and moves the `production` alias to it.

   The API serves the new model after a restart.
7. **Rollback:** copy the backup files back (or the files of an earlier version from MLflow), re-run
   `register_model.py`, and restart the API.

Every run is logged to MLflow (`phase4-retraining-*`), and the candidate is saved in `mlops/candidates/`.

### 5.3 Demonstration

`retrain.py` was run on the labelled data from both scenarios, without `--promote`:

| Scenario | New rows (training / hold-out) | Production ROC-AUC (validation / recent) | Candidate ROC-AUC (validation / recent) | Decision |
|---|---|---|---|---|
| Normal | 1,539 / 668 | 0.6871 / 0.6744 | 0.6871 / 0.6744 | keep production (no gain) |
| Drift | 1,522 / 659 | 0.6871 / 0.4877 | 0.6870 / 0.4879 | keep production (gain +0.0003) |

Both decisions are correct:

- **Normal:** a few thousand new rows of the same kind of customers add nothing to 700,000 training rows.
- **Drift:** retraining could not recover performance, because the outcomes no longer depend on the inputs.

The rule prevented a pointless model change in both cases. In the drift case the right response is to investigate
the cause and, if the change is real, rerun Phases 2 and 3 with data from the new period. A routine retrain isn't
enough.

---

## 6. Limitations and next steps

- **Cloud deployment:** not done yet. The Docker image is ready but hasn't been built on this machine.
- **Feedback delay:** performance can only be measured once outcomes are known, which may be weeks after the
  prediction. Until then, data drift and prediction drift are the early warnings.
- **Preprocessing:** `pipeline_v2` is reused as it is, and it is never refitted on new data. A large data shift calls
  for re-running Phase 2.
- **Rare and unseen categories:** month-to-month contracts are only 2% of the data, and contracts longer than two
  years don't exist in it. The API rejects contract types it doesn't know rather than guessing.
- **Model strength:** the model is modest (test ROC-AUC 0.687), so its predictions are best used to rank customers
  for retention offers, not as certain answers.

## Appendix: reproduce everything

From the project folder, with the two environments set up as described in `churn_api/README.md` and
`mlops/README.md`:

```powershell
churn_api\.venv\Scripts\python.exe churn_api\export_model.py       # model from the Phase 3 output
mlops\.venv\Scripts\python.exe mlops\register_model.py              # MLflow registry (version 1, production)
cd churn_api; .venv\Scripts\python.exe -m pytest -q; cd ..          # 39 tests
# start two test instances of the API with separate log folders, then:
mlops\.venv\Scripts\python.exe mlops\simulate_traffic.py --scenario normal --url http://127.0.0.1:8781
mlops\.venv\Scripts\python.exe mlops\simulate_traffic.py --scenario drift --url http://127.0.0.1:8782 --seed 7
mlops\.venv\Scripts\python.exe mlops\monitor.py --log-dir mlops\demo_logs\normal --name demo-normal
mlops\.venv\Scripts\python.exe mlops\monitor.py --log-dir mlops\demo_logs\drift --name demo-drift
mlops\.venv\Scripts\python.exe mlops\retrain.py --from-logs mlops\demo_logs\normal --name demo-normal
mlops\.venv\Scripts\python.exe mlops\retrain.py --from-logs mlops\demo_logs\drift --name demo-drift
mlops\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db
```
