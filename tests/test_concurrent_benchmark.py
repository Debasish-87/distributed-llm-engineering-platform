import pytest

from inference.benchmarking.concurrent_benchmark import (
    run_concurrent_benchmark,
)


class MockClient:
    def generate(self, prompt, max_tokens=128):
        return {
            "prompt": prompt,
            "response": "Test response",
            "latency_seconds": 0.1,
            "generated_tokens": 20,
            "prompt_tokens": 10,
        }


def test_concurrent_benchmark():
    result = run_concurrent_benchmark(
        client=MockClient(),
        prompts=["Explain vLLM.", "Explain CUDA."],
        concurrency=2,
        test_runs=4,
    )

    assert result["concurrency"] == 2
    assert result["total_requests"] == 4
    assert result["total_generated_tokens"] == 80
    assert result["throughput_tokens_per_second"] > 0
    assert len(result["results"]) == 4


def test_empty_prompts():
    with pytest.raises(ValueError):
        run_concurrent_benchmark(
            MockClient(),
            [],
            concurrency=2,
            test_runs=4,
        )


def test_invalid_concurrency():
    with pytest.raises(ValueError):
        run_concurrent_benchmark(
            MockClient(),
            ["Explain vLLM."],
            concurrency=0,
            test_runs=4,
        )


def test_invalid_test_runs():
    with pytest.raises(ValueError):
        run_concurrent_benchmark(
            MockClient(),
            ["Explain vLLM."],
            concurrency=2,
            test_runs=0,
        )