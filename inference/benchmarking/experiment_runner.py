import argparse
import json
import tempfile
from pathlib import Path

import yaml

from inference.benchmarking.benchmark_runner import run_benchmark
from inference.benchmarking.workload import load_prompts


def run_experiments(base_config_path, experiment_config_path):
    with open(base_config_path, "r", encoding="utf-8") as file:
        base_config = yaml.safe_load(file)

    with open(experiment_config_path, "r", encoding="utf-8") as file:
        experiment_config = yaml.safe_load(file)

    prompts = load_prompts(base_config)
    results = []

    for experiment in experiment_config["experiments"]:
        name = experiment["name"]
        parameters = experiment.get("parameters", {})

        config = {
            **base_config,
            "engine": {
                **base_config.get("engine", {}),
                "parameters": {
                    **base_config.get("engine", {}).get("parameters", {}),
                    **parameters,
                },
            },
        }

        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".yaml",
            encoding="utf-8",
            delete=False,
        ) as file:
            yaml.safe_dump(config, file)
            temporary_config = Path(file.name)

        try:
            metrics = run_benchmark(
                temporary_config,
                prompts,
                result_name=name,
            )
            results.append(metrics)
            print(f"Completed experiment: {name}")

        finally:
            temporary_config.unlink(missing_ok=True)

    output_dir = Path(base_config["output"]["results_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "all_experiments.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(results, file, indent=2)

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/inference.yaml")
    parser.add_argument(
        "--experiments",
        default="configs/inference_optimization.yaml",
    )
    args = parser.parse_args()

    results = run_experiments(args.config, args.experiments)
    print(json.dumps(results, indent=2))
