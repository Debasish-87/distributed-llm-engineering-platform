from pathlib import Path

import mlflow
import yaml

from mlflow.tracking import MlflowClient


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "mlops/configs/mlflow.yaml"


def load_config():
    with open(CONFIG_PATH, "r") as file:
        return yaml.safe_load(file)


def get_client():
    config = load_config()

    tracking_uri = config["tracking"]["uri"]

    mlflow.set_tracking_uri(tracking_uri)

    return MlflowClient(tracking_uri=tracking_uri)


def list_model_versions():
    config = load_config()
    model_name = config["registry"]["model_name"]

    client = get_client()

    versions = client.search_model_versions(
        filter_string=f"name='{model_name}'"
    )

    for version in versions:
        print(f"Model: {version.name}")
        print(f"Version: {version.version}")
        print(f"Status: {version.status}")
        print(f"Source: {version.source}")
        print("-" * 40)


if __name__ == "__main__":
    list_model_versions()
    