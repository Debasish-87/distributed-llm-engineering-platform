import json

from inference.benchmarking.save_results import save_results


def test_save_results(tmp_path):
    metrics = {
        "total_requests": 5,
        "throughput_tokens_per_second": 250.5,
        "average_latency_seconds": 0.25,
    }

    paths = save_results(metrics, tmp_path, filename="test_results")

    json_path = tmp_path / "test_results.json"
    csv_path = tmp_path / "test_results.csv"

    assert json_path.exists()
    assert csv_path.exists()

    with json_path.open("r", encoding="utf-8") as file:
        saved_metrics = json.load(file)

    assert saved_metrics == metrics
    assert paths["json"] == str(json_path)
    assert paths["csv"] == str(csv_path)
