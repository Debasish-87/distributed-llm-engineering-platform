import subprocess
import sys

import yaml

from mlops.deployment.deployment_manager import (
    load_deployment_config,
    resolve_approved_model,
)


def load_optimized_config(config_path):
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Optimized configuration not found: {config_path}"
        )

    with open(config_path, "r") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("Invalid optimized configuration.")

    parameters = config.get("parameters")

    if not isinstance(parameters, dict):
        raise ValueError(
            "Optimized configuration must contain a parameters mapping."
        )

    return parameters


def build_server_command(model, deployment_config, parameters):
    serving = deployment_config["serving"]

    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model.source,
        "--served-model-name",
        model.name,
        "--host",
        serving["host"],
        "--port",
        str(serving["port"]),
    ]

    for key, value in parameters.items():
        option = f"--{key.replace('_', '-')}"

        if isinstance(value, bool):
            if value:
                command.append(option)
        elif value is not None:
            command.extend([option, str(value)])

    return command


def launch_server():
    deployment_config = load_deployment_config()
    model = resolve_approved_model()

    parameters = load_optimized_config(
        deployment_config["optimization_config"]
    )

    command = build_server_command(
        model,
        deployment_config,
        parameters,
    )

    print("Starting vLLM deployment...")
    print(f"Model: {model.name}")
    print(f"Version: {model.version}")
    print("Command:", " ".join(command))

    subprocess.run(command, check=True)


if __name__ == "__main__":
    launch_server()
    