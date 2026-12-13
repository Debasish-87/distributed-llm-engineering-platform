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

    model_output.mkdir(parents=True, exist_ok=True)
    results_output.mkdir(parents=True, exist_ok=True)

    results = {"methods": {}}

    for method in config["quantization"]["methods"]:
        print(f"\nRunning: {method}")

        try:
            if method == "fp16":
                quantized_path = model_path
            else:
                quantized_path = model_output / method
                quantize_model(method, model_path, quantized_path)

            metrics = benchmark_model(
                quantized_path,
                warmup_runs=config["benchmark"]["warmup_runs"],
                test_runs=config["benchmark"]["test_runs"],
                max_new_tokens=config["benchmark"]["max_new_tokens"],
            )

            results["methods"][method] = {
                "status": "SUCCESS",
                **metrics,
            }

        except Exception as error:
            results["methods"][method] = {
                "status": "FAILED",
                "error": str(error),
            }

        finally:
            gc.collect()

            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

        save_results(results, results_output)

    print("\nAll quantization runs completed.")


if __name__ == "__main__":
    run()
    