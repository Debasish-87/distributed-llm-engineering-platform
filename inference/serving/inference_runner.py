import json
from pathlib import Path

from inference.benchmarking.config_validator import load_and_validate_config
from inference.serving.vllm_engine import VLLMEngine


def run_inference(config_path, prompts):
    config = load_and_validate_config(config_path)

    if not prompts:
        raise ValueError("Inference prompts cannot be empty.")

    engine = VLLMEngine(
        model_path=config["model"]["path"],
        engine_config=config.get("engine", {}).get("parameters", {}),
    )

    try:
        results = engine.generate(
            prompts=prompts,
            max_new_tokens=config["benchmark"]["max_new_tokens"],
        )
    finally:
        engine.shutdown()

    output_dir = Path(config["output"]["results_dir"]).parent / "responses"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "inference_results.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, ensure_ascii=False)

    return results
