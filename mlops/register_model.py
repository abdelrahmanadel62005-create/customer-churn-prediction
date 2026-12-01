import json
import shutil
import tempfile

import pandas as pd
from mlflow import MlflowClient

from common import (API_DIR, MODEL_DIR, PROJECT, REGISTERED_MODEL, file_sha256, load_model, load_model_info,
                    setup_mlflow)


def main():
    mlflow = setup_mlflow()
    client = MlflowClient()
    info = load_model_info()
    sha = file_sha256(MODEL_DIR / "final_model.json")

    existing = []
    if client.search_registered_models(filter_string=f"name='{REGISTERED_MODEL}'"):
        existing = [v for v in client.search_model_versions(f"name='{REGISTERED_MODEL}'")
                    if v.tags.get("model_sha256") == sha]
    if existing:
        version = existing[0].version
        print(f"Model already registered as {REGISTERED_MODEL} version {version}")
    else:
        model = load_model()
        metrics = pd.read_csv(PROJECT / "phase3_outputs" / "test_metrics.csv").iloc[0]
        xgb_params = {k: v for k, v in model.get_xgb_params().items() if v is not None}
        with mlflow.start_run(run_name="phase4-register-deployed-model") as run:
            mlflow.set_tags({"phase": "4", "stage": "deployment", "model_sha256": sha,
                             "source": info.get("source", "")})
            mlflow.log_params({"model_name": info["model_name"], "threshold": round(info["threshold"], 6),
                               "n_features": len(info["features"]), "features": ",".join(info["features"]),
                               **{f"xgb_{k}": v for k, v in xgb_params.items()}})
            mlflow.log_metrics({k: float(metrics[k]) for k in metrics.index if k.startswith("test_")})
            with tempfile.TemporaryDirectory() as tmp:
                for f in ["final_model.json", "model_info.json", "pipeline_v2.pkl"]:
                    shutil.copy2(MODEL_DIR / f, tmp)
                shutil.copy2(API_DIR / "phase2_features.py", tmp)
                shutil.copy2(API_DIR / "requirements.txt", tmp)
                mlflow.log_artifacts(tmp, artifact_path="api_bundle")
            mlflow.log_artifact(str(PROJECT / "phase3_outputs" / "test_metrics.csv"), artifact_path="evaluation")
            mlflow.log_artifact(str(PROJECT / "phase3_outputs" / "model_comparison.csv"), artifact_path="evaluation")
            mv = mlflow.xgboost.log_model(model, name="model", registered_model_name=REGISTERED_MODEL)
            run_id = run.info.run_id
        version = mv.registered_model_version
        client.set_model_version_tag(REGISTERED_MODEL, version, "model_sha256", sha)
        client.set_model_version_tag(REGISTERED_MODEL, version, "threshold", str(round(info["threshold"], 6)))
        client.update_model_version(REGISTERED_MODEL, version,
                                    description=f"{info['model_name']} on {len(info['features'])} features, "
                                                f"threshold {info['threshold']:.4f}. Served by churn_api.")
        print(f"Registered {REGISTERED_MODEL} version {version} (run {run_id})")

    client.set_registered_model_alias(REGISTERED_MODEL, "production", version)
    info["registry_version"] = str(version)
    info["registry_model"] = REGISTERED_MODEL
    (MODEL_DIR / "model_info.json").write_text(json.dumps(info, indent=2))
    print(f'Alias "production" -> version {version}; model_info.json updated (restart the API to pick it up)')


if __name__ == "__main__":
    main()
