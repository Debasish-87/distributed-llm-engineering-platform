import csv
import json
from pathlib import Path


REPORT_METRICS = [
    "experiment",
    "average_latency_seconds",
    "p95_latency_seconds",
    "p99_latency_seconds",
    "average_ttft_seconds",
    "p95_ttft_seconds",
    "average_itl_seconds",
    "p95_itl_seconds",
    "throughput_tokens_per_second",
    "requests_per_second",
    "average_gpu_utilization_percent",
    "peak_gpu_memory_mb",
    "cost_per_1m_tokens_usd",
    "tokens_per_dollar",
]


def generate_report(results_path):
    results_path = Path(results_path)

    with results_path.open("r", encoding="utf-8") as file:
        results = json.load(file)

    if not results:
        raise ValueError("No experiment results found.")

    rows = [
        {
            metric: result.get(metric)
            for metric in REPORT_METRICS
        }
        for result in results
    ]

    rows.sort(
        key=lambda row: row.get("throughput_tokens_per_second") or 0,
        reverse=True,
    )

    output_dir = results_path.parent

    csv_path = output_dir / "experiment_comparison.csv"
    json_path = output_dir / "experiment_comparison.json"

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=REPORT_METRICS,
        )
        writer.writeheader()
        writer.writerows(rows)

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(rows, file, indent=2)

    return {
        "comparison_csv": str(csv_path),
        "comparison_json": str(json_path),
        "experiments_count": len(rows),
        "highest_throughput_experiment": rows[0]["experiment"],
    }


if __name__ == "__main__":
    report = generate_report(
        "inference/outputs/benchmarks/all_experiments.json"
    )
    print(json.dumps(report, indent=2))
