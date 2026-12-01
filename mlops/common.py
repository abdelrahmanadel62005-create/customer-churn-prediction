import hashlib
import json
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")

PROJECT = Path(__file__).resolve().parent.parent
PHASE2 = PROJECT / "phase2"
API_DIR = PROJECT / "churn_api"
MODEL_DIR = API_DIR / "models"
LOG_DIR = Path(os.getenv("CHURN_LOG_DIR", API_DIR / "logs"))
DATA_DIR = PHASE2 / "data" / "processed"

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///" + (PROJECT / "mlflow.db").as_posix())
ARTIFACT_ROOT = (PROJECT / "mlruns").as_uri()
EXPERIMENT = "customer-churn-prediction"
REGISTERED_MODEL = "churn-model"

INPUT_FIELDS = ["contract", "customer_satisfaction", "num_complaints", "num_service_calls", "late_payments",
                "num_services", "has_tech_support", "has_online_security"]
CATEGORICAL_INPUTS = ["contract", "has_tech_support", "has_online_security"]

sys.path.insert(0, str(PHASE2))
from src.phase2_features import add_features, to_model_features


def load_pipeline():
    with open(MODEL_DIR / "pipeline_v2.pkl", "rb") as f:
        return pickle.load(f)


def load_model_info():
    return json.loads((MODEL_DIR / "model_info.json").read_text())


def load_model(path=None):
    import xgboost as xgb
    m = xgb.XGBClassifier()
    m.load_model(path or (MODEL_DIR / "final_model.json"))
    return m


def predict_proba(model, pipeline, features, raw):
    return model.predict_proba(to_model_features(add_features(raw), pipeline)[features])[:, 1]


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def setup_mlflow():
    import mlflow
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=ARTIFACT_ROOT)
    mlflow.set_experiment(EXPERIMENT)
    return mlflow
