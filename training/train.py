from pathlib import Path

import gc
import json
import torch
import yaml

from datasets import load_from_disk
from transformers import Trainer

from model.fine_tuning.model_loader import (
    load_tokenizer,
    load_training_model
)

from training.trainer.training_arguments import (
    create_training_arguments
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "datasets" / "tokenized"
OUTPUT_PATH = PROJECT_ROOT / "model" / "Model_outputs"
METRICS_PATH = OUTPUT_PATH / "metrics"


def load_project_config():

    model_path = PROJECT_ROOT / "configs" / "model.yaml"
    training_path = PROJECT_ROOT / "configs" / "training.yaml"

    with open(model_path, "r", encoding="utf-8") as file:
        model_config = yaml.safe_load(file)

    with open(training_path, "r", encoding="utf-8") as file:
        training_config = yaml.safe_load(file)

    if not isinstance(model_config, dict):
        raise ValueError("Invalid model configuration.")

    if not isinstance(training_config, dict):
        raise ValueError("Invalid training configuration.")

    return {
        "model": model_config,
        "training": training_config
    }


def load_datasets():

    print("\nLoading tokenized dataset...")

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Tokenized dataset not found: {DATASET_PATH}"
        )

    dataset = load_from_disk(str(DATASET_PATH))

    required_columns = {
        "input_ids",
        "attention_mask",
        "labels"
    }

    if not required_columns.issubset(dataset.column_names):
        raise ValueError("Tokenized dataset has missing columns.")

    if len(dataset) < 10:
        raise ValueError("Dataset must contain at least 10 records.")

    first_split = dataset.train_test_split(
        test_size=0.20,
        seed=42,
        shuffle=True
    )

    second_split = first_split["test"].train_test_split(
        test_size=0.50,
        seed=42,
        shuffle=True
    )

    train_dataset = first_split["train"]
    eval_dataset = second_split["train"]
    test_dataset = second_split["test"]

    print("\nDataset split completed.")

    print("Total records:", len(dataset))
    print("Training records:", len(train_dataset))
    print("Evaluation records:", len(eval_dataset))
    print("Testing records:", len(test_dataset))

    return train_dataset, eval_dataset, test_dataset


def create_data_collator(tokenizer):

    pad_token_id = tokenizer.pad_token_id

    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id

    if pad_token_id is None:
        raise ValueError("Tokenizer has no valid padding token.")

    def collate(features):

        if not features:
            raise ValueError("Empty batch received.")

        max_length = max(
            len(feature["input_ids"])
            for feature in features
        )

        batch_input_ids = []
        batch_attention_mask = []
        batch_labels = []

        for feature in features:

            input_ids = feature["input_ids"]
            attention_mask = feature["attention_mask"]
            labels = feature["labels"]

            if not (
                len(input_ids)
                == len(attention_mask)
                == len(labels)
            ):
                raise ValueError(
                    "Input IDs, attention mask and labels length mismatch."
                )

            padding_length = max_length - len(input_ids)

            batch_input_ids.append(
                input_ids + [pad_token_id] * padding_length
            )

            batch_attention_mask.append(
                attention_mask + [0] * padding_length
            )

            batch_labels.append(
                labels + [-100] * padding_length
            )

        return {
            "input_ids": torch.tensor(
                batch_input_ids,
                dtype=torch.long
            ),
            "attention_mask": torch.tensor(
                batch_attention_mask,
                dtype=torch.long
            ),
            "labels": torch.tensor(
                batch_labels,
                dtype=torch.long
            )
        }

    return collate


def prepare_training():

    print("\nLoading project configuration...")

    config = load_project_config()

    model_config = config["model"]
    training_config = config["training"]

    train_dataset, eval_dataset, test_dataset = load_datasets()

    print("\nLoading tokenizer...")

    tokenizer = load_tokenizer(model_config)

    print("\nLoading model and applying LoRA...")

    model = load_training_model(
        model_config,
        training_config
    )

    print("\nCreating data collator...")

    data_collator = create_data_collator(tokenizer)

    print("\nCreating training arguments...")

    training_arguments = create_training_arguments(
        training_config
    )

    print("\nInitializing Hugging Face Trainer...")

    trainer = Trainer(
        model=model,
        args=training_arguments,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        processing_class=tokenizer
    )

    print("\nTraining preparation completed.")

    return {
        "config": config,
        "model": model,
        "tokenizer": tokenizer,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "test_dataset": test_dataset,
        "data_collator": data_collator,
        "training_arguments": training_arguments,
        "trainer": trainer
    }


def run_training():

    results = prepare_training()

    trainer = results["trainer"]
    tokenizer = results["tokenizer"]
    test_dataset = results["test_dataset"]
    eval_dataset = results["eval_dataset"]

    final_model_path = OUTPUT_PATH / "final_model"

    print("\nStarting model training...")

    train_result = trainer.train()

    print("\nTraining completed.")

    trainer.save_model(str(final_model_path))
    trainer.save_state()

    if trainer.is_world_process_zero():

        tokenizer.save_pretrained(
            str(final_model_path)
        )

    print("\nRunning evaluation...")

    eval_metrics = trainer.evaluate(
        eval_dataset=eval_dataset,
        metric_key_prefix="eval"
    )

    print("\nRunning final test evaluation...")

    test_metrics = trainer.evaluate(
        eval_dataset=test_dataset,
        metric_key_prefix="test"
    )

    if trainer.is_world_process_zero():

        METRICS_PATH.mkdir(
            parents=True,
            exist_ok=True
        )

        metrics_files = {
            "train_results.json": train_result.metrics,
            "eval_results.json": eval_metrics,
            "test_results.json": test_metrics
        }

        for filename, metrics in metrics_files.items():
            with open(
                METRICS_PATH / filename,
                "w",
                encoding="utf-8"
            ) as file:
                json.dump(metrics, file, indent=4)

        all_metrics = {
            "training_metrics": train_result.metrics,
            "evaluation_metrics": eval_metrics,
            "testing_metrics": test_metrics
        }

        with open(
            METRICS_PATH / "all_metrics.json",
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(all_metrics, file, indent=4)

        print("\nFinal model saved:", final_model_path)
        print("Training, evaluation and testing metrics saved.")

    training_results = {
        "training_metrics": train_result.metrics,
        "evaluation_metrics": eval_metrics,
        "testing_metrics": test_metrics,
        "model_path": str(final_model_path)
    }

    del results
    del trainer
    del tokenizer

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("\nTraining resources released.")

    return training_results


def main():

    return run_training()


if __name__ == "__main__":
    main()
