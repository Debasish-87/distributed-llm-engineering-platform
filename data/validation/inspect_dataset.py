from datasets import load_from_disk

DATASET_PATH = "data/datasets/raw"


def inspect_dataset():

    dataset = load_from_disk(DATASET_PATH)

    train_data = dataset["train"]

    print("\n========== DATASET INFO ==========")

    print("Total rows:", len(train_data))
    print("Columns:", train_data.column_names)

    print("\n========== FIRST 3 SAMPLES ==========")

    for i in range(3):

        sample = train_data[i]

        print(f"\nSample {i + 1}")

        print("Instruction:", sample["instruction"])
        print("Category:", sample["category"])
        print("Intent:", sample["intent"])
        print("Response:", sample["response"])
        print("Flags:", sample["flags"])


if __name__ == "__main__":
    inspect_dataset()