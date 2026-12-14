import argparse
import subprocess
import sys

from inference.benchmarking.config_validator import load_and_validate_config


def start_server(config_path, host="0.0.0.0", port=8000):
    config = load_and_validate_config(config_path)

    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        config["model"]["path"],
        "--served-model-name",
        config["model"]["name"],
        "--host",
        host,
        "--port",
        str(port),
    ]

    for key, value in config["engine"]["parameters"].items():
        option = f"--{key.replace('_', '-')}"

        if isinstance(value, bool):
            if value:
                command.append(option)
        elif value is not None:
            command.extend([option, str(value)])

    print("Starting vLLM server...")
    print(" ".join(command))

    subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/inference.yaml")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    start_server(args.config, args.host, args.port)


if __name__ == "__main__":
    main()
