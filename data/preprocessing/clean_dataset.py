import re
from datasets import load_from_disk

RAW_PATH = "data/datasets/raw"
PROCESSED_PATH = "data/datasets/processed"


def clean_text(text):
    if not isinstance(text, str):
        return ""

    text = text.strip()
    text = re.sub(r"\s+", " ", text)

    return text


def clean_dataset():

    print("Loading raw dataset...")

    dataset = load_from_disk(RAW_PATH)
    train_data = dataset["train"]

    original_count = len(train_data)

    print("Original records:", original_count)

    def clean_row(example):

        example["instruction"] = clean_text(example["instruction"])

        example["response"] = clean_text(example["response"])

        return example

    cleaned_data = train_data.map(clean_row)

    cleaned_data = cleaned_data.filter(
        lambda row:
        bool(row["instruction"]) and
        bool(row["response"])
    )

    print("\n========== CLEANING REPORT ==========")

    print("Original records:", original_count)
    print("Cleaned records:", len(cleaned_data))
    print("Removed records:", original_count - len(cleaned_data))

    cleaned_data.save_to_disk(PROCESSED_PATH)

    print("\nCleaned dataset saved at:", PROCESSED_PATH)


if __name__ == "__main__":
    clean_dataset()
