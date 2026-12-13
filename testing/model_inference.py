from pathlib import Path

import json
import torch
import yaml

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer
)

from peft import PeftModel


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_CONFIG_PATH = PROJECT_ROOT / "configs" / "model.yaml"
FINAL_MODEL_PATH = PROJECT_ROOT / "model" / "Model_outputs" / "final_model"

RESULTS_PATH = PROJECT_ROOT / "inference" / "outputs" / "responses" / "inference_results.json"


def load_model_config():

    if not MODEL_CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Model configuration not found: {MODEL_CONFIG_PATH}"
        )

    with open(MODEL_CONFIG_PATH, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("Invalid model configuration.")

    return config


def load_trained_model():

    if not FINAL_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {FINAL_MODEL_PATH}"
        )

    config = load_model_config()

    model_name = config["model"]["name"]
    trust_remote_code = config["model"]["trust_remote_code"]

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    dtype = (
        torch.float16
        if device.type == "cuda"
        else torch.float32
    )

    print("\nLoading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        str(FINAL_MODEL_PATH),
        trust_remote_code=trust_remote_code
    )

    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is None:
            raise ValueError("Tokenizer has no valid padding or EOS token.")

        tokenizer.pad_token = tokenizer.eos_token

    print("\nLoading base model...")

    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=dtype,
        trust_remote_code=trust_remote_code
    )

    print("\nLoading trained LoRA adapter...")

    model = PeftModel.from_pretrained(
        base_model,
        str(FINAL_MODEL_PATH)
    )

    model.config.use_cache = True

    model.to(device)
    model.eval()

    print("\nModel loaded successfully.")
    print("Inference device:", device)
    print("Inference precision:", dtype)

    return model, tokenizer, device


def generate_response(
    model,
    tokenizer,
    device,
    prompt,
    max_new_tokens=200
):

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt must be a non-empty string.")

    messages = [
        {
            "role": "user",
            "content": prompt
        }
    ]

    formatted_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        formatted_prompt,
        return_tensors="pt"
    ).to(device)

    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    generated_tokens = outputs[
        0
    ][inputs["input_ids"].shape[1]:]

    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )

    return response.strip()


def run_inference_tests():

    print("\nLoading trained model...")

    model, tokenizer, device = load_trained_model()

    test_prompts = [
        "Where is my order?",
        "I want to cancel my order.",
        "How can I request a refund?",
        "I cannot access my account.",
        "How do I update my payment method?"
    ]

    results = []

    print("\nRunning inference tests...")

    for prompt in test_prompts:

        response = generate_response(
            model,
            tokenizer,
            device,
            prompt
        )

        result = {
            "prompt": prompt,
            "response": response
        }

        results.append(result)

        print("\nPrompt:", prompt)
        print("Response:", response)

    RESULTS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        RESULTS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nInference results saved:", RESULTS_PATH)

    del model
    del tokenizer

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return results


if __name__ == "__main__":
    run_inference_tests()
