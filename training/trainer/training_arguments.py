from pathlib import Path
import os

import torch

from transformers import TrainingArguments


def validate_distributed_config(config):

    distributed = config["distributed"]

    if distributed["backend"] != "nccl":
        raise ValueError("This project requires NCCL backend.")

    if distributed["accelerator"] != "cuda":
        raise ValueError("This project requires CUDA accelerator.")

    if distributed["strategy"] != "ddp":
        raise ValueError("This project requires DDP strategy.")

    expected_devices = distributed["expected_devices"]

    if expected_devices != 2:
        raise ValueError(
            "Expected exactly 2 GPU devices for this configuration."
        )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    if torch.cuda.device_count() != expected_devices:
        raise RuntimeError(
            f"Expected {expected_devices} GPUs, "
            f"found {torch.cuda.device_count()}."
        )

    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    if world_size != expected_devices:
        raise RuntimeError(
            f"Expected DDP WORLD_SIZE={expected_devices}, "
            f"found WORLD_SIZE={world_size}. "
            "Launch using torchrun."
        )


def create_training_arguments(config):

    training = config["training"]
    checkpoint = config["checkpoint"]
    reproducibility = config["reproducibility"]

    validate_distributed_config(config)

    optimizer_map = {
        "adamw": "adamw_torch"
    }

    optimizer_name = training["optimizer"]

    if optimizer_name not in optimizer_map:
        raise ValueError(
            f"Unsupported optimizer: {optimizer_name}"
        )

    project_root = Path(__file__).resolve().parents[2]
    output_dir = project_root / "model" / "Model_outputs" / "checkpoints"

    arguments = TrainingArguments(
        output_dir=str(output_dir),

        num_train_epochs=training["epochs"],

        per_device_train_batch_size=training[
            "per_device_train_batch_size"
        ],

        per_device_eval_batch_size=training[
            "per_device_eval_batch_size"
        ],

        gradient_accumulation_steps=training[
            "gradient_accumulation_steps"
        ],

        learning_rate=training["learning_rate"],

        warmup_steps=training["warmup_steps"],

        max_grad_norm=training["max_grad_norm"],

        logging_steps=training["logging_steps"],

        save_steps=training["save_steps"],

        save_strategy=checkpoint["save_strategy"],

        save_total_limit=checkpoint["save_total_limit"],

        eval_strategy="no",

        lr_scheduler_type=training["scheduler"],

        optim=optimizer_map[optimizer_name],

        fp16=True,
        bf16=False,

        gradient_checkpointing=True,

        gradient_checkpointing_kwargs={
            "use_reentrant": False
        },

        ddp_backend="nccl",
        ddp_find_unused_parameters=False,

        seed=reproducibility["seed"],

        report_to="none",

        remove_unused_columns=False
    )

    return arguments
