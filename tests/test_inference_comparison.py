import json

from inference.benchmarking.compare_results import compare_results


def test_compare_results(tmp_path):
    baseline = {
        "average_latency_seconds": 0.40,
        "throughput_tokens_per_second": 300.0,
        "peak_gpu_memory_mb": 10000,
    }

    optimized = {
        "average_latency_seconds": 0.25,
        "throughput_tokens_per_second": 500.0,
        "peak_gpu_memory_mb": 8000,
    }

    baseline_path = tmp_path / "baseline.json"
    optimized_path = tmp_path / "optimized.json"

    baseline_path.write_text(json.dumps(baseline))
    optimized_path.write_text(json.dumps(optimized))

    result = compare_results(baseline_path, optimized_path)

    assert result["average_latency_seconds"]["change_percent"] < 0
    assert result["throughput_tokens_per_second"]["change_percent"] > 0
    assert result["peak_gpu_memory_mb"]["change_percent"] < 0
