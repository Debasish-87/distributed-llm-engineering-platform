import yaml

from inference.benchmarking import experiment_runner


def test_run_experiments(tmp_path, monkeypatch):
    base_config = {
        "model": {
            "path": "model/gptq_int8",
            "name": "Qwen2.5-3B-INT8",
        },
        "engine": {
            "name": "vllm",
            "parameters": {
                "tensor_parallel_size": 1,
            },
        },
        "benchmark": {
            "warmup_runs": 1,
            "test_runs": 2,
            "max_new_tokens": 32,
        },
        "output": {
            "results_dir": str(tmp_path / "results"),
        },
    }

    experiment_config = {
        "experiments": [
            {"name": "baseline", "parameters": {}},
            {
                "name": "optimized",
                "parameters": {"max_num_seqs": 16},
            },
        ]
    }

    base_path = tmp_path / "inference.yaml"
    experiment_path = tmp_path / "optimization.yaml"

    base_path.write_text(yaml.safe_dump(base_config))
    experiment_path.write_text(yaml.safe_dump(experiment_config))

    def fake_benchmark(config_path, prompts, result_name):
        return {
            "experiment": result_name,
            "throughput_tokens_per_second": 100.0,
        }

    monkeypatch.setattr(
        experiment_runner,
        "run_benchmark",
        fake_benchmark,
    )

    results = experiment_runner.run_experiments(
        base_path,
        experiment_path,
    )

    assert len(results) == 2
    assert results[0]["experiment"] == "baseline"
    assert results[1]["experiment"] == "optimized"

    output_path = tmp_path / "results" / "all_experiments.json"
    assert output_path.exists()
