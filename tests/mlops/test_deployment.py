from unittest.mock import MagicMock

from mlops.deployment.deployment_manager import (
    load_deployment_config,
    resolve_approved_model,
)
from mlops.deployment.vllm_launcher import build_server_command


def test_load_deployment_config():
    config = load_deployment_config()

    assert config["model"]["registry_name"] == "Qwen2.5-3B-GPTQ-INT8"
    assert config["model"]["alias"] == "champion"
    assert config["serving"]["engine"] == "vllm"
    assert config["serving"]["port"] == 8000
    assert config["optimization_config"].name == "optimized_vllm.yaml"


def test_resolve_approved_model():
    model = resolve_approved_model()

    assert model.name == "Qwen2.5-3B-GPTQ-INT8"
    assert model.version == 1
    assert model.status == "READY"


def test_build_server_command():
    model = MagicMock()
    model.name = "Qwen2.5-3B-GPTQ-INT8"
    model.source = "/tmp/test-model"

    deployment_config = {
        "serving": {
            "host": "0.0.0.0",
            "port": 8000,
        }
    }

    parameters = {
        "max_num_seqs": 16,
        "max_num_batched_tokens": 2048,
        "enable_chunked_prefill": True,
        "gpu_memory_utilization": 0.90,
    }

    command = build_server_command(
        model,
        deployment_config,
        parameters,
    )

    assert "--model" in command
    assert "/tmp/test-model" in command
    assert "--max-num-seqs" in command
    assert "--max-num-batched-tokens" in command
    assert "--enable-chunked-prefill" in command
    assert "--gpu-memory-utilization" in command