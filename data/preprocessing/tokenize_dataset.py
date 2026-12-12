from pathlib import Path

from datasets import load_from_disk
from transformers import AutoTokenizer


MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"

INPUT_PATH = "data/datasets/processed"
OUTPUT_PATH = "data/datasets/tokenized"

MAX_LENGTH = 2048


def tokenize_dataset():

    print("\n========== DATASET LOADING ==========")

    dataset = load_from_disk(INPUT_PATH)

    print("Total records:", len(dataset))

    required_columns = {"instruction", "response"}

    if not required_columns.issubset(dataset.column_names):
        raise ValueError(
            f"Dataset must contain columns: {required_columns}"
        )

    print("\nLoading Qwen tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=False
    )

    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer EOS token is missing!")

    print("Tokenizer loaded successfully.")
    print("EOS token:", tokenizer.eos_token)
    print("Maximum sequence length:", MAX_LENGTH)

    def tokenize_example(example):

        instruction = example["instruction"]
        response = example["response"]

        full_messages = [
            {
                "role": "user",
                "content": instruction
            },
            {
                "role": "assistant",
                "content": response
            }
        ]

        full_result = tokenizer.apply_chat_template(
            full_messages,
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True
        )

        full_ids = full_result["input_ids"]

        prompt_messages = [
            {
                "role": "user",
                "content": instruction
            }
        ]

        prompt_result = tokenizer.apply_chat_template(
            prompt_messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True
        )

        prompt_ids = prompt_result["input_ids"]

        if full_ids[:len(prompt_ids)] != prompt_ids:
            raise ValueError(
                "Prompt and full conversation token mismatch!"
            )

        if len(prompt_ids) >= MAX_LENGTH:
            return {
                "input_ids": [],
                "attention_mask": [],
                "labels": []
            }

        full_ids = full_ids[:MAX_LENGTH]

        prompt_length = len(prompt_ids)

        labels = (
            [-100] * prompt_length
            + full_ids[prompt_length:]
        )

        return {
            "input_ids": full_ids,
            "attention_mask": [1] * len(full_ids),
            "labels": labels
        }

    print("\n========== TOKENIZATION STARTED ==========")

    tokenized_data = dataset.map(
        tokenize_example,
        remove_columns=dataset.column_names,
        desc="Tokenizing dataset"
    )

    original_count = len(tokenized_data)

    tokenized_data = tokenized_data.filter(
        lambda example: (
            len(example["input_ids"]) > 0
            and any(label != -100 for label in example["labels"])
        ),
        desc="Filtering invalid examples"
    )

    removed_count = original_count - len(tokenized_data)

    print("\n========== VALIDATION ==========")

    for index, example in enumerate(tokenized_data):

        input_ids = example["input_ids"]
        attention_mask = example["attention_mask"]
        labels = example["labels"]

        if not (
            len(input_ids)
            == len(attention_mask)
            == len(labels)
        ):
            raise ValueError(
                f"Length mismatch in example {index}"
            )

        if len(input_ids) > MAX_LENGTH:
            raise ValueError(
                f"Sequence exceeds MAX_LENGTH at example {index}"
            )

        if not any(label != -100 for label in labels):
            raise ValueError(
                f"No trainable tokens in example {index}"
            )

    print("\n========== TOKENIZATION REPORT ==========")

    print("Original records:", original_count)
    print("Tokenized records:", len(tokenized_data))
    print("Removed records:", removed_count)
    print("Columns:", tokenized_data.column_names)

    print("\n========== SAMPLE INSPECTION ==========")

    sample = tokenized_data[0]

    print("Input IDs:", len(sample["input_ids"]))
    print("Attention Mask:", len(sample["attention_mask"]))
    print("Labels:", len(sample["labels"]))

    print(
        "Ignored tokens:",
        sample["labels"].count(-100)
    )

    print(
        "Trainable tokens:",
        sum(label != -100 for label in sample["labels"])
    )

    print(
        "Maximum sequence length:",
        max(
            len(row["input_ids"])
            for row in tokenized_data
        )
    )

    print("\n========== SAVING DATASET ==========")

    output_dir = Path(OUTPUT_PATH)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenized_data.save_to_disk(str(output_dir))

    print("Tokenized dataset saved at:", OUTPUT_PATH)

    print("\n========== TOKENIZATION COMPLETED ==========")


if __name__ == "__main__":
    tokenize_dataset()