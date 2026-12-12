from datasets import load_dataset
from pathlib import Path


DATASET_NAME = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"

OUTPUT_DIR = Path("data/datasets/raw")


def download_dataset():

    print("Starting dataset download...")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(DATASET_NAME)

    print("\nDataset downloaded successfully!")

    print("\nDataset information:")
    print(dataset)

    dataset.save_to_disk(str(OUTPUT_DIR))

    print(f"\nDataset saved at: {OUTPUT_DIR}")


if __name__ == "__main__":
    download_dataset()
