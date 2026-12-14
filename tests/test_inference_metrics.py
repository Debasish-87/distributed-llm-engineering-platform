import pytest

from inference.benchmarking.metrics import calculate_metrics, percentile


def test_percentile():
    assert percentile([1, 2, 3, 4, 5], 50) == 3
    assert percentile([1, 2, 3, 4, 5], 95) == 4.8
    assert percentile([], 95) == 0.0


def test_calculate_metrics():
    metrics = calculate_metrics(
        latencies=[1.0, 2.0, 3.0],
        generated_tokens=[100, 150, 200],
        total_duration=6.0,
        ttft_values=[0.2, 0.3, 0.4],
        itl_values=[0.01, 0.02, 0.03],
        gpu_memory_mb=8000,
        gpu_hourly_cost_usd=2.0,
    )

    assert metrics["total_requests"] == 3
    assert metrics["total_generated_tokens"] == 450
    assert metrics["average_latency_seconds"] == 2.0
    assert metrics["throughput_tokens_per_second"] == 75.0
    assert metrics["gpu_memory_mb"] == 8000
    assert metrics["total_cost_usd"] == pytest.approx(6 * 2 / 3600)
    assert metrics["cost_per_1m_tokens_usd"] > 0
    assert metrics["tokens_per_dollar"] > 0


def test_invalid_duration():
    with pytest.raises(ValueError):
        calculate_metrics(
            latencies=[1.0],
            generated_tokens=[100],
            total_duration=0,
        )


def test_mismatched_inputs():
    with pytest.raises(ValueError):
        calculate_metrics(
            latencies=[1.0],
            generated_tokens=[100, 200],
            total_duration=2.0,
        )
