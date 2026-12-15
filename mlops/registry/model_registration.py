from pathlib import Path

import mlflow
import yaml

from mlflow.tracking import MlflowClient


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "mlops/configs/mlflow.yaml"


def load_config():
    with open(CONFIG_PATH, "r") as file:
        return yaml.safe_load(file)


def register_model():
    config = load_config()

    tracking_uri = config["tracking"]["uri"]
    model_name = config["registry"]["model_name"]
    model_path = PROJECT_ROOT / config["model"]["path"]

    if not model_path.is_dir():
        raise FileNotFoundError(f"Model directory not found: {model_path}")

    mlflow.set_tracking_uri(tracking_uri)

    client = MlflowClient(tracking_uri=tracking_uri)

    experiment = mlflow.set_experiment(
        config["tracking"]["experiment_name"]
    )

    with mlflow.start_run(
        experiment_id=experiment.experiment_id,
        run_name="gptq-int8-model-registration",
    ) as run:

        mlflow.log_params({
            "model_format": config["model"]["format"],
            "quantization": config["model"]["quantization"],
        })

        mlflow.log_artifacts(
            str(model_path),
            artifact_path="model",
        )

        model_source = f"{run.info.artifact_uri}/model"

        try:
            client.get_registered_model(model_name)
        except mlflow.exceptions.MlflowException:
            client.create_registered_model(model_name)

        model_version = client.create_model_version(
            name=model_name,
            source=model_source,
            run_id=run.info.run_id,
        )

    print("Model registered successfully!")
    print(f"Model: {model_name}")
    print(f"Version: {model_version.version}")
    print(f"Source: {model_source}")


if __name__ == "__main__":
    register_model()
    