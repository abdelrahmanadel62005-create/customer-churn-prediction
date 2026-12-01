# Customer Churn Prediction

Predicts whether a customer will leave (churn), and serves the model through an API with a web form, MLflow tracking,
monitoring and a retraining process.

**Live app:** https://elshafay-churn-prediction.streamlit.app

## Folder structure

```
Customer_Churn_Final/
├── customer_churn_ML.ipynb        Phase 3 notebook: model development and optimization (run in full, outputs shown)
├── requirements.txt               Libraries for the notebook
├── README.md
├── phase2/                        Phase 2 outputs used by the notebook and the API
│   ├── data/processed/            train_v2.csv (700,000 customers), validation_v2.csv and test_v2.csv (150,000 each)
│   ├── models/pipeline_v2.pkl     Preprocessing pipeline
│   ├── src/phase2_features.py     add_features and to_model_features
│   ├── results/                   The 9 RFE-selected features and the baseline metrics
│   ├── requirements.txt
│   └── HANDOVER_PHASE3.md         Phase 2 summary
├── phase3_outputs/                Notebook outputs (rewritten when the notebook runs)
│   ├── final_model.pkl            Final model
│   ├── model_comparison.csv
│   └── test_metrics.csv
├── churn_api/                     Prediction service: FastAPI + web form (see churn_api/README.md)
├── mlops/                         MLflow registry, monitoring and alerts, retraining (see mlops/README.md)
├── docs/                          MLOps_Report.md and Monitoring_Setup.md
└── mlflow.db, mlruns/             MLflow tracking store (runs and the registered model churn-model)
```

## The prediction service

From the `churn_api` folder (Windows):

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

Open http://127.0.0.1:8000, enter the customer's details and click **Predict**. The result is **Likely to churn** or
**Likely to stay**, with the churn probability. The API documentation is at http://127.0.0.1:8000/docs. The first run
takes a few minutes to install the libraries.

## Streamlit web app

`web_app/streamlit_app.py` is a Streamlit version of the form. It uses the same model files as the API
(`churn_api/models/`) and gives the same predictions. To run it locally, from the project folder:

```powershell
py -m pip install -r web_app/requirements.txt
py -m streamlit run web_app/streamlit_app.py
```

To publish it, deploy `web_app/streamlit_app.py` from this repository on Streamlit Community Cloud.

## MLOps (Milestone 4)

| Requirement | Where |
|---|---|
| MLflow tracking and model registry | `mlops/register_model.py`; runs in `mlflow.db` |
| API (FastAPI) and web form | `churn_api/` |
| Drift and performance monitoring, alerts | `mlops/monitor.py`, `docs/Monitoring_Setup.md` |
| Retraining strategy | `mlops/retrain.py`, `docs/MLOps_Report.md` section 5 |
| MLOps report | `docs/MLOps_Report.md` |

MLflow UI, from the project folder:

```powershell
mlops\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db
```

Then open http://127.0.0.1:5000. Setting up `mlops\.venv` is described in `mlops/README.md`.

## Running the notebook

1. Python 3.11 or newer.
2. Open the whole folder in VS Code (File > Open Folder) or Jupyter.
3. Install the libraries once:
   - Windows: `py -m pip install -r requirements.txt`
   - Mac or Linux: `python3 -m pip install -r requirements.txt`
4. Open `customer_churn_ML.ipynb`, select the same Python under **Select Kernel**, and click **Run All**.

Keep the notebook in this folder: it looks for the `phase2` folder next to it.

## Results

- **Final model:** XGBoost (tuned) on the 9 RFE features.
  - Settings: learning_rate = 0.05, max_depth = 3, n_estimators = 200.
  - Threshold 0.5782, chosen on validation for the best F1.
- **Validation:** ROC-AUC 0.6871 and PR-AUC 0.2019. The Phase 2 baseline was 0.6865 and 0.2015.
- **Test** (evaluated once, at the end):

| ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| 0.6868 | 0.2047 | 0.7556 | 0.1920 | 0.4559 | 0.2702 |

All models tried scored close to each other: validation ROC-AUC between 0.6836 and 0.6871. The full comparison is in
`phase3_outputs/model_comparison.csv`.

## Notebook outputs

- `phase3_outputs/` is rewritten on each run: the final model, the comparison table and the test results.
- The last cell logs every model to MLflow, in the experiment `customer-churn-prediction` (stored in `mlflow.db` and
  `mlruns/` in this folder).

## Troubleshooting

- **`FileNotFoundError` for `train_v2.csv`:** the data files aren't in `phase2/data/processed/`. They are too large
  for GitHub (train_v2.csv is 181 MB), so the repository doesn't include them: copy `train_v2.csv`,
  `validation_v2.csv` and `test_v2.csv` into `phase2/data/processed/`. The API, the web form and the MLflow store
  don't need them.
- **`ModuleNotFoundError: No module named 'sklearn_features'`** (or another library): step 3 wasn't run with the same
  Python as the notebook kernel.
- **Mac: XGBoost error mentioning `libomp.dylib`:** XGBoost needs OpenMP on macOS. Install it with
  `brew install libomp`, then restart the kernel.
- **`InconsistentVersionWarning` when loading `pipeline_v2.pkl`:** your scikit-learn version is different. Install
  1.9.1, as listed in `requirements.txt`.
- If `xgboost` isn't installed, the imports cell installs it.
