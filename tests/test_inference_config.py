import pytest
import yaml

from inference.benchmarking.config_validator import load_and_validate_config


def test_valid_config(tmp_path):
    config = {
        "model": {
            "path": "model/quantized_models/gptq_int8",
            "name": "Qwen2.5-3B-Instruct-GPTQ-INT8",
        },
        "engine": {
            "name": "vllm",
            "parameters": {},
        },
        "benchmark": {
            "warmup_runs": 3,
            "test_runs": 10,
            "max_new_tokens": 128,
        },
        "output": {
            "results_dir": "inference/outputs/benchmarks",
        },
    }

    config_path = tmp_path / "inference.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    result = load_and_validate_config(config_path)

    assert result["engine"]["name"] == "vllm"
    assert result["benchmark"]["test_runs"] == 10


def test_missing_config(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_and_validate_config(tmp_path / "missing.yaml")


def test_invalid_engine(tmp_path):
    config = {
        "model": {"path": "model"},
        "engine": {"name": "transformers"},
        "benchmark": {
            "warmup_runs": 1,
            "test_runs": 5,
            "max_new_tokens": 128,
        },
        "output": {"results_dir": "results"},
    }

    config_path = tmp_path / "inference.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(ValueError):
        load_and_validate_config(config_path)
