import argparse
import json

from inference.benchmarking.benchmark_runner import run_benchmark
from inference.benchmarking.config_validator import load_and_validate_config
from inference.benchmarking.workload import load_prompts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/inference.yaml")
    args = parser.parse_args()

    config = load_and_validate_config(args.config)
    prompts = load_prompts(config)

    metrics = run_benchmark(args.config, prompts)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
