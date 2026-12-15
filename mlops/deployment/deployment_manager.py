from pathlib import Path

import mlflow
import yaml

from mlflow.tracking import MlflowClient


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEPLOYMENT_CONFIG = PROJECT_ROOT / "mlops/configs/deployment.yaml"
MLFLOW_CONFIG = PROJECT_ROOT / "mlops/configs/mlflow.yaml"


def load_yaml(path):
    with open(path, "r") as file:
        return yaml.safe_load(file)


def load_deployment_config():
    config = load_yaml(DEPLOYMENT_CONFIG)

    required_sections = ["model", "serving"]

    for section in required_sections:
        if section not in config:
            raise ValueError(
                f"Missing configuration section: {section}"
            )

    if config["serving"]["engine"] != "vllm":
        raise ValueError("Unsupported serving engine.")

    if "optimization_config" not in config:
        raise ValueError("Missing optimization configuration path.")

    optimization_path = PROJECT_ROOT / config["optimization_config"]

    config["optimization_config"] = optimization_path

    return config


def resolve_approved_model():
    deployment_config = load_deployment_config()
    mlflow_config = load_yaml(MLFLOW_CONFIG)

    tracking_uri = mlflow_config["tracking"]["uri"]
    model_name = deployment_config["model"]["registry_name"]
    alias = deployment_config["model"]["alias"]

    mlflow.set_tracking_uri(tracking_uri)

    client = MlflowClient(tracking_uri=tracking_uri)

    model_version = client.get_model_version_by_alias(
        name=model_name,
        alias=alias,
    )

    if model_version.status != "READY":
        raise RuntimeError("Approved model is not READY.")

    return model_version


if __name__ == "__main__":
    model = resolve_approved_model()

    print("Approved model resolved successfully!")
    print(f"Model: {model.name}")
    print(f"Version: {model.version}")
    print(f"Status: {model.status}")
    print(f"Artifact Source: {model.source}")
