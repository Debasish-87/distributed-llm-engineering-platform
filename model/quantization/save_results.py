import csv
import json
from pathlib import Path
from datetime import datetime


def save_results(results, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results["timestamp"] = datetime.now().isoformat()

    json_path = output_dir / "all_results.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    fieldnames = [
        "method",
        "status",
        "benchmark_type",
        "average_latency_seconds",
        "total_latency_seconds",
        "min_latency_seconds",
        "max_latency_seconds",
        "throughput_tokens_per_second",
        "average_generated_tokens",
        "total_generated_tokens",
        "peak_gpu_memory_mb",
        "test_runs",
        "error",
    ]

    rows = []

    for method, metrics in results["methods"].items():
        rows.append({
            "method": method,
            **{
                field: metrics.get(field)
                for field in fieldnames
                if field != "method"
            },
        })

    csv_path = output_dir / "comparison.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return json_path, csv_path
