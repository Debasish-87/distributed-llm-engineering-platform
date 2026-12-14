import json

from inference.benchmarking.experiment_report import generate_report


def test_generate_report(tmp_path):
    results = [
        {
            "experiment": "baseline",
            "throughput_tokens_per_second": 300.0,
            "average_latency_seconds": 0.4,
        },
        {
            "experiment": "optimized",
            "throughput_tokens_per_second": 500.0,
            "average_latency_seconds": 0.25,
        },
    ]

    results_path = tmp_path / "all_experiments.json"
    results_path.write_text(json.dumps(results), encoding="utf-8")

    report = generate_report(results_path)

    csv_path = tmp_path / "experiment_comparison.csv"
    json_path = tmp_path / "experiment_comparison.json"

    assert csv_path.exists()
    assert json_path.exists()
    assert report["experiments_count"] == 2
    assert report["highest_throughput_experiment"] == "optimized"
