import pandas as pd

from common import EXPERIMENT, REGISTERED_MODEL, setup_mlflow
from mlflow import MlflowClient

mlflow = setup_mlflow()
runs = mlflow.search_runs(experiment_names=[EXPERIMENT], order_by=["start_time ASC"])
cols = ["run_id", "start_time", "tags.mlflow.runName", "tags.stage", "tags.status", "tags.decision"]
pd.set_option("display.width", 200)
print(runs[[c for c in cols if c in runs.columns]].to_string(index=False) if len(runs) else "no runs")
client = MlflowClient()
for v in client.search_model_versions(f"name='{REGISTERED_MODEL}'"):
    print(f"{REGISTERED_MODEL} version {v.version}: run={v.run_id}")
try:
    prod = client.get_model_version_by_alias(REGISTERED_MODEL, "production")
    print(f'alias "production" -> version {prod.version}')
except Exception as exc:
    print(f'no "production" alias ({exc})')
