from testing.model_inference import run_inference_tests
from testing.test_validation import run_validation


def run_testing_pipeline():

    print("\nStarting Model Testing Pipeline")

    print("\nStep 1: Running model inference...")

    inference_results = run_inference_tests()

    if not inference_results:
        raise RuntimeError(
            "Model inference produced no results."
        )

    print("\nStep 2: Validating inference results...")

    validation_results = run_validation()

    summary = validation_results["summary"]

    print("\nTesting Pipeline Completed.")

    print("\nTesting Summary:")

    for key, value in summary.items():
        print(f"{key}: {value}")

    testing_status = (
        "passed"
        if summary["failed_tests"] == 0
        else "failed"
    )

    if testing_status == "failed":
        print("\nWarning: Some inference tests failed.")

    print("\nOverall Testing Status:", testing_status)

    return {
        "inference_results": inference_results,
        "validation_results": validation_results,
        "testing_status": testing_status
    }


if __name__ == "__main__":
    run_testing_pipeline()
