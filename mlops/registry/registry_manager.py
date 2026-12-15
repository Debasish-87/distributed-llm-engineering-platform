from pathlib import Path

import mlflow
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "mlops/configs/mlflow.yaml"


def load_config():
    with open(CONFIG_PATH, "r") as file:
        return yaml.safe_load(file)


def initialize_registry():
    config = load_config()

    tracking_uri = config["tracking"]["uri"]
    experiment_name = config["tracking"]["experiment_name"]

    mlflow.set_tracking_uri(tracking_uri)

    mlflow.set_experiment(experiment_name)

    print("MLflow Registry initialized")
    print(f"Tracking URI: {tracking_uri}")
    print(f"Experiment: {experiment_name}")


if __name__ == "__main__":
    initialize_registry()
    