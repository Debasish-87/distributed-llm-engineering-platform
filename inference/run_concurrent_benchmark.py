import argparse
import csv
import json
from pathlib import Path

from inference.benchmarking.config_validator import load_and_validate_config
from inference.benchmarking.concurrent_benchmark import run_concurrent_benchmark
from inference.benchmarking.gpu_monitor import GPUMonitor
from inference.benchmarking.workload import load_prompts
from inference.serving.vllm_client import VLLMClient


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/inference.yaml")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument(
        "--concurrency",
        nargs="+",
        type=int,
        default=[1, 2, 4, 8, 16],
    )
    args = parser.parse_args()

    config = load_and_validate_config(args.config)
    prompts = load_prompts(config)
    benchmark_config = config["benchmark"]

    client = VLLMClient(
        base_url=args.base_url,
        model_name=config["model"]["name"],
    )

    client.health_check()

    results = []

    for concurrency in args.concurrency:
        print(f"Running concurrency: {concurrency}")

        monitor = GPUMonitor()

        try:
            monitor.start()

            result = run_concurrent_benchmark(
                client=client,
                prompts=prompts,
                concurrency=concurrency,
                test_runs=benchmark_config["test_runs"],
                max_tokens=benchmark_config["max_new_tokens"],
            )

        finally:
            gpu_metrics = monitor.stop()

        result.update(gpu_metrics)
        results.append(result)

        print(
            f"Completed: concurrency={concurrency}, "
            f"throughput={result['throughput_tokens_per_second']:.2f} tokens/sec"
        )

    output_dir = Path(config["output"]["results_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "concurrent_benchmark.json"
    csv_path = output_dir / "concurrent_benchmark.csv"

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    fields = [
        "concurrency",
        "total_requests",
        "total_generated_tokens",
        "total_duration_seconds",
        "average_latency_seconds",
        "p50_latency_seconds",
        "p95_latency_seconds",
        "p99_latency_seconds",
        "average_ttft_seconds",
        "average_itl_seconds",
        "throughput_tokens_per_second",
        "requests_per_second",
        "gpu_count",
        "average_gpu_utilization_percent",
        "peak_gpu_utilization_percent",
        "peak_gpu_memory_mb",
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        for result in results:
            writer.writerow({
                key: result.get(key)
                for key in fields
            })

    print(f"JSON results: {json_path}")
    print(f"CSV results: {csv_path}")


if __name__ == "__main__":
    main()
