import argparse
import gc
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer
from gptqmodel import GPTQModel


def evaluate_model(name, model_path, dataset, model_type):
    print(f"\nEvaluating: {name}")

    if model_type == "gptq":
        model = GPTQModel.load(model_path, device="cuda:0")
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map={"": 0},
            local_files_only=True
        )

    model.eval()

    total_loss = 0.0
    total_tokens = 0
    correct_tokens = 0

    for index, row in enumerate(dataset):
        input_ids = torch.tensor(
            row["input_ids"], dtype=torch.long, device="cuda:0"
        ).unsqueeze(0)

        labels = torch.tensor(
            row["labels"], dtype=torch.long, device="cuda:0"
        ).unsqueeze(0)

        with torch.inference_mode():
            outputs = model(input_ids=input_ids)
            logits = outputs.logits[:, :-1, :].float()
            targets = labels[:, 1:]

            mask = targets != -100

            if mask.any():
                selected_logits = logits[mask]
                selected_targets = targets[mask]

                loss = F.cross_entropy(
                    selected_logits,
                    selected_targets,
                    reduction="sum"
                )

                predictions = selected_logits.argmax(dim=-1)

                total_loss += loss.item()
                total_tokens += selected_targets.numel()
                correct_tokens += (
                    predictions == selected_targets
                ).sum().item()

        del input_ids, labels, outputs, logits

        if (index + 1) % 32 == 0:
            print(f"Processed: {index + 1}/{len(dataset)}")

    average_loss = total_loss / total_tokens

    result = {
        "model": name,
        "examples": len(dataset),
        "response_tokens": total_tokens,
        "average_loss": average_loss,
        "perplexity": math.exp(min(average_loss, 20)),
        "token_accuracy": correct_tokens / total_tokens
    }

    del model
    gc.collect()
    torch.cuda.empty_cache()

    print(json.dumps(result, indent=4))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True)
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args()

    project = Path(args.project)
    dataset = load_from_disk(args.dataset)

    models = [
        ("FP16", project / "model/Model_outputs/merged_model", "fp16"),
        ("GPTQ_INT8", project / "model/Model_outputs/quantized_models/gptq_int8", "gptq"),
        ("GPTQ_INT4", project / "model/Model_outputs/quantized_models/gptq_int4", "gptq")
    ]

    results = []

    for name, model_path, model_type in models:
        results.append(
            evaluate_model(name, str(model_path), dataset, model_type)
        )

    baseline = results[0]["average_loss"]

    for result in results:
        result["loss_degradation_percent"] = (
            (result["average_loss"] - baseline) / baseline * 100
            if baseline else 0
        )

    output_path = (
        project / "model/Model_outputs/quantized_models/accuracy_results.json"
    )

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\nEvaluation saved:", output_path)


if __name__ == "__main__":
    main()
