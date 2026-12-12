from datasets import load_from_disk
from collections import Counter

DATASET_PATH = "data/datasets/raw"

def analyze_data():

    dataset = load_from_disk(DATASET_PATH)
    data = dataset["train"]

    print("\n========== BASIC STATISTICS ==========")

    print("Total rows:", len(data))

    print("\n========== MISSING VALUES ==========")

    for column in data.column_names:
        missing = sum(
            1 for value in data[column]
            if value is None
        )
        print(f"{column}: {missing}")

    print("\n========== EMPTY VALUES ==========")

    for column in ["instruction", "response"]:
        empty = sum(
            1 for value in data[column]
            if isinstance(value, str) and not value.strip()
        )
        print(f"{column}: {empty}")

    print("\n========== DUPLICATES ==========")

    pairs = [
        (row["instruction"], row["response"])
        for row in data
    ]

    print("Duplicate instruction-response pairs:", len(pairs) - len(set(pairs)))

    print("\n========== CATEGORIES ==========")

    categories = Counter(data["category"])

    for name, count in categories.items():
        print(name, ":", count)

    print("\n========== TOP 10 INTENTS ==========")

    intents = Counter(data["intent"])

    for name, count in intents.most_common(10):
        print(name, ":", count)

    print("\n========== TEXT LENGTH ==========")


    instruction_lengths = [
        len(row["instruction"]) for row in data
    ]

    response_lengths = [
        len(row["response"]) for row in data
    ]

    print("Average instruction characters:", sum(instruction_lengths) / len(data))
    print("Average response characters:", sum(response_lengths) / len(data))

if __name__ == "__main__":
    analyze_data()