from pathlib import Path

from data.download.download_dataset import download_dataset
from data.preprocessing.clean_dataset import clean_dataset
from data.preprocessing.tokenize_dataset import tokenize_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_PATH = PROJECT_ROOT / "data" / "datasets" / "raw"
PROCESSED_PATH = PROJECT_ROOT / "data" / "datasets" / "processed"
TOKENIZED_PATH = PROJECT_ROOT / "data" / "datasets" / "tokenized"


def prepare_dataset():

    print("\nStarting dataset preparation pipeline.")

    if not RAW_PATH.exists():
        print("\nRaw dataset not found. Downloading...")
        download_dataset()
    else:
        print("\nRaw dataset already exists. Skipping download.")

    if not PROCESSED_PATH.exists():
        print("\nProcessed dataset not found. Cleaning...")
        clean_dataset()
    else:
        print("\nProcessed dataset already exists. Skipping cleaning.")

    if not TOKENIZED_PATH.exists():
        print("\nTokenized dataset not found. Tokenizing...")
        tokenize_dataset()
    else:
        print("\nTokenized dataset already exists. Skipping tokenization.")

    print("\nDataset preparation completed.")
    print("Tokenized dataset:", TOKENIZED_PATH)

    return TOKENIZED_PATH


if __name__ == "__main__":
    prepare_dataset()
