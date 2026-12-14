from inference.serving.vllm_server import start_server


def test_start_server_builds_command(tmp_path, monkeypatch):
    import yaml
    import inference.serving.vllm_server as server

    config = {
        "model": {
            "path": "model/gptq_int8",
            "name": "Qwen2.5-3B-INT8",
        },
        "engine": {
            "name": "vllm",
            "parameters": {
                "tensor_parallel_size": 1,
                "gpu_memory_utilization": 0.8,
            },
        },
        "benchmark": {
            "warmup_runs": 1,
            "test_runs": 2,
            "max_new_tokens": 32,
        },
        "output": {
            "results_dir": "results",
        },
    }

    config_path = tmp_path / "inference.yaml"
    config_path.write_text(yaml.safe_dump(config))

    captured = {}

    def fake_run(command, check):
        captured["command"] = command
        captured["check"] = check

    monkeypatch.setattr(server.subprocess, "run", fake_run)

    start_server(config_path, host="127.0.0.1", port=9000)

    command = captured["command"]

    assert "--model" in command
    assert "model/gptq_int8" in command
    assert "--port" in command
    assert "9000" in command
    assert "--tensor-parallel-size" in command
    assert captured["check"] is True
