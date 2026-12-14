import csv
import json
from pathlib import Path


def save_results(metrics, output_dir, filename="baseline"):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / f"{filename}.json"
    csv_path = output_dir / f"{filename}.csv"

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, ensure_ascii=False)

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=metrics.keys(),
        )
        writer.writeheader()
        writer.writerow(metrics)

    return {
        "json": str(json_path),
        "csv": str(csv_path),
    }
