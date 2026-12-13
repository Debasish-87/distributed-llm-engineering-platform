from pathlib import Path

import json


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_PATH = PROJECT_ROOT / "inference" / "outputs" / "responses" / "inference_results.json"

VALIDATION_PATH = PROJECT_ROOT / "testing" / "outputs" / "validation" / "test_validation.json"


def load_test_results():

    if not RESULTS_PATH.exists():
        raise FileNotFoundError(
            f"Inference results not found: {RESULTS_PATH}"
        )

    with open(RESULTS_PATH, "r", encoding="utf-8") as file:
        results = json.load(file)

    if not isinstance(results, list):
        raise ValueError("Invalid inference results format.")

    return results


def validate_test_results(results):

    if not results:
        raise ValueError("No inference results available.")

    validated_results = []

    successful_tests = 0
    failed_tests = 0

    for index, result in enumerate(results, start=1):

        if not isinstance(result, dict):
            result = {}

        prompt = result.get("prompt", "")
        response = result.get("response", "")

        prompt_valid = (
            isinstance(prompt, str)
            and bool(prompt.strip())
        )

        response_valid = (
            isinstance(response, str)
            and bool(response.strip())
        )

        status = (
            "passed"
            if prompt_valid and response_valid
            else "failed"
        )

        if status == "passed":
            successful_tests += 1
        else:
            failed_tests += 1

        validated_results.append({
            "test_id": index,
            "prompt": prompt,
            "response": response,
            "status": status
        })

    total_tests = len(validated_results)

    summary = {
        "total_tests": total_tests,
        "successful_tests": successful_tests,
        "failed_tests": failed_tests,
        "success_rate": round(
            successful_tests / total_tests * 100,
            2
        )
    }

    return {
        "summary": summary,
        "results": validated_results
    }


def save_validation_results(validation):

    VALIDATION_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        VALIDATION_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            validation,
            file,
            indent=4,
            ensure_ascii=False
        )


def run_validation():

    print("\nLoading inference results...")

    results = load_test_results()

    print("\nValidating inference outputs...")

    validation = validate_test_results(results)

    save_validation_results(validation)

    print("\nTesting Summary:")

    for key, value in validation["summary"].items():
        print(f"{key}: {value}")

    print("\nValidation results saved:", VALIDATION_PATH)

    return validation


if __name__ == "__main__":
    run_validation()
