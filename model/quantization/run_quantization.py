import gc
import yaml
from pathlib import Path

from quantizers import quantize_model
from benchmark import benchmark_model
from save_results import save_results


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def run():
    config_path = PROJECT_ROOT / "configs" / "quantization.yaml"

    with open(config_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    model_path = PROJECT_ROOT / config["model"]["path"]
    model_output = PROJECT_ROOT / config["output"]["model_dir"]
    results_output = PROJECT_ROOT / config["output"]["results_dir"]

    if not model_path.is_dir():
        raise FileNotFoundError(f"Model not found: {model_path}")

    benchmark_config = config["benchmark"]

    model_output.mkdir(parents=True, exist_ok=True)
    results_output.mkdir(parents=True, exist_ok=True)

    results = {"methods": {}}

    for method in config["quantization"]["methods"]:
        print(f"\nRunning: {method}")

        quantized_path = (
            model_path if method == "fp16"
            else model_output / method
        )

        try:
            quantized_path = quantize_model(
                method=method,
                model_path=model_path,
                output_path=quantized_path,
            )

            metrics = benchmark_model(
                model_path=quantized_path,
                warmup_runs=benchmark_config["warmup_runs"],
                test_runs=benchmark_config["test_runs"],
                max_new_tokens=benchmark_config["max_new_tokens"],
                gpu_memory_utilization=benchmark_config.get(
                    "gpu_memory_utilization", 0.80
                ),
            )

            results["methods"][method] = {
                "status": "SUCCESS",
                **metrics,
            }

            print(f"{method} completed successfully.")

        except Exception as error:
            results["methods"][method] = {
                "status": "FAILED",
                "error": f"{type(error).__name__}: {error}",
            }

            print(f"{method} failed: {error}")

        finally:
            gc.collect()

            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

            save_results(results, results_output)

    successful = sum(
        result["status"] == "SUCCESS"
        for result in results["methods"].values()
    )

    failed = len(results["methods"]) - successful

    print("\nAll quantization runs completed.")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Results saved to: {results_output}")


if __name__ == "__main__":
    run()
    