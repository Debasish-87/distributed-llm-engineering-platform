import os

import torch.distributed as dist

from training.train import main
from testing.run_tests import run_testing_pipeline


def run_pipeline():

    rank = int(os.environ.get("RANK", "0"))

    print("\nStarting Distributed LLM Engineering Pipeline")

    print("\nStep 1: Training and evaluation...")

    training_results = main()

    testing_results = None
    testing_error = None

    if rank == 0:

        print("\nTraining completed.")

        print("\nTraining Metrics:")
        for key, value in training_results["training_metrics"].items():
            print(f"{key}: {value}")

        print("\nEvaluation Metrics:")
        for key, value in training_results["evaluation_metrics"].items():
            print(f"{key}: {value}")

        print("\nTesting Metrics:")
        for key, value in training_results["testing_metrics"].items():
            print(f"{key}: {value}")

        print("\nFinal Model:", training_results["model_path"])

        print("\nStep 2: Running inference testing...")

        try:
            testing_results = run_testing_pipeline()

            print("\nInference testing completed.")

        except Exception as error:
            testing_error = error

            print("\nInference testing failed.")
            print(f"{type(error).__name__}: {error}")

    if dist.is_available() and dist.is_initialized():
        dist.barrier()

    if testing_error is not None:
        raise RuntimeError(
            "Inference testing failed. "
            "Check the error reported above."
        ) from testing_error

    if rank == 0:
        print("\nDistributed LLM Engineering Pipeline Completed.")

    return {
        "training_results": training_results,
        "testing_results": testing_results
    }


if __name__ == "__main__":
    run_pipeline()
