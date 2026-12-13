import csv
import json
from pathlib import Path
from datetime import datetime, timezone


def save_results(results, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved_results = {
        **results,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    json_path = output_dir / "all_results.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(saved_results, file, indent=4, ensure_ascii=False)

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
        "baseline_gpu_memory_mb",
        "peak_gpu_memory_mb",
        "test_runs",
        "error",
    ]

    rows = []

    for method, metrics in saved_results.get("methods", {}).items():
        row = {"method": method}

        for field in fieldnames:
            if field != "method":
                row[field] = metrics.get(field)

        rows.append(row)

    csv_path = output_dir / "comparison.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)

    return json_path, csv_path
