from pathlib import Path

import yaml


def load_and_validate_config(config_path):
    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("Configuration must be a YAML mapping.")

    required_sections = ["model", "engine", "benchmark", "output"]

    for section in required_sections:
        if not isinstance(config.get(section), dict):
            raise ValueError(f"Missing or invalid configuration section: {section}")

    if not config["model"].get("path"):
        raise ValueError("Model path is required.")

    if not config["model"].get("name"):
        raise ValueError("Model name is required.")

    if config["engine"].get("name") != "vllm":
        raise ValueError("Only vLLM engine is supported.")

    parameters = config["engine"].get("parameters", {})

    if not isinstance(parameters, dict):
        raise ValueError("Engine parameters must be a mapping.")

    benchmark = config["benchmark"]

    for key in ["warmup_runs", "test_runs", "max_new_tokens"]:
        if not isinstance(benchmark.get(key), int) or isinstance(
            benchmark.get(key), bool
        ):
            raise ValueError(f"{key} must be an integer.")

    if benchmark["warmup_runs"] < 0:
        raise ValueError("warmup_runs cannot be negative.")

    if benchmark["test_runs"] < 1:
        raise ValueError("test_runs must be at least 1.")

    if benchmark["max_new_tokens"] < 1:
        raise ValueError("max_new_tokens must be at least 1.")

    if not config["output"].get("results_dir"):
        raise ValueError("Output results directory is required.")

    cost = config.get("cost", {})
    hourly_cost = cost.get("gpu_hourly_cost_usd")

    if hourly_cost is not None and (
        not isinstance(hourly_cost, (int, float))
        or isinstance(hourly_cost, bool)
        or hourly_cost < 0
    ):
        raise ValueError("gpu_hourly_cost_usd must be a non-negative number.")

    return config
