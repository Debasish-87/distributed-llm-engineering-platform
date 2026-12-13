from pathlib import Path

import torch
import yaml

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


PROJECT_ROOT = Path(__file__).resolve().parents[3]

MODEL_CONFIG_PATH = PROJECT_ROOT / "configs" / "model.yaml"
ADAPTER_PATH = PROJECT_ROOT / "model" / "Model_outputs" / "final_model"
OUTPUT_PATH = PROJECT_ROOT / "model" / "Model_outputs" / "merged_model"

def load_config():
    with open(MODEL_CONFIG_PATH, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)

def merge_model():
    config = load_config()
    base_model_name = config["model"]["name"]

    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

    print("Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(base_model_name)

    print("Loading base model...")

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.float16,
        device_map="auto"
    )

    print("Loading trained LoRA adapter...")

    model = PeftModel.from_pretrained(
        base_model,
        ADAPTER_PATH
    )

    print("Merging LoRA adapter into base model...")

    merged_model = model.merge_and_unload()

    print("Saving merged model...")

    merged_model.save_pretrained(
        OUTPUT_PATH,
        safe_serialization=True
    )

    tokenizer.save_pretrained(OUTPUT_PATH)

    print(f"Merged model saved at: {OUTPUT_PATH}")


if __name__ == "__main__":
    merge_model()