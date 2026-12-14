import json
import sys
from pathlib import Path


METRICS = [
    "average_latency_seconds",
    "p95_latency_seconds",
    "p99_latency_seconds",
    "average_ttft_seconds",
    "p95_ttft_seconds",
    "average_itl_seconds",
    "p95_itl_seconds",
    "throughput_tokens_per_second",
    "requests_per_second",
    "peak_gpu_memory_mb",
    "average_gpu_utilization_percent",
    "cost_per_1m_tokens_usd",
    "tokens_per_dollar",
]


def load_results(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def compare_results(baseline_path, optimized_path):
    baseline = load_results(baseline_path)
    optimized = load_results(optimized_path)

    comparison = {}

    for metric in METRICS:
        baseline_value = baseline.get(metric)
        optimized_value = optimized.get(metric)

        if baseline_value is None or optimized_value is None:
            continue

        if baseline_value == 0:
            change_percent = None
        else:
            change_percent = (
                (optimized_value - baseline_value)
                / abs(baseline_value)
            ) * 100

        comparison[metric] = {
            "baseline": baseline_value,
            "optimized": optimized_value,
            "change_percent": change_percent,
        }

    return comparison


def main():
    if len(sys.argv) != 3:
        raise SystemExit(
            "Usage: python -m inference.benchmarking.compare_results "
            "<baseline.json> <optimized.json>"
        )

    comparison = compare_results(sys.argv[1], sys.argv[2])

    output_path = Path("inference/outputs/benchmarks/comparison.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(comparison, file, indent=2)

    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
