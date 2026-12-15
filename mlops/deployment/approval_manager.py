from pathlib import Path

import mlflow
import yaml

from mlflow.tracking import MlflowClient


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "mlops/configs/mlflow.yaml"


def load_config():
    with open(CONFIG_PATH, "r") as file:
        return yaml.safe_load(file)


def approve_model_version():
    config = load_config()

    tracking_uri = config["tracking"]["uri"]
    model_name = config["registry"]["model_name"]
    alias = config["deployment"]["approved_alias"]
    version = config["deployment"]["approved_version"]

    mlflow.set_tracking_uri(tracking_uri)

    client = MlflowClient(tracking_uri=tracking_uri)

    model_version = client.get_model_version(
        name=model_name,
        version=version,
    )

    if model_version.status != "READY":
        raise RuntimeError(f"Model version {version} is not READY.")

    client.set_registered_model_alias(
        name=model_name,
        alias=alias,
        version=version,
    )

    print("Deployment approval successful!")
    print(f"Model: {model_name}")
    print(f"Approved Version: {version}")
    print(f"Alias: {alias}")


if __name__ == "__main__":
    approve_model_version()
