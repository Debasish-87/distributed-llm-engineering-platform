# Inference Outputs

This directory stores outputs generated during model inference,
benchmarking, monitoring, and validation.

## Directory Structure

- benchmarks/: Historical experiments and final benchmark results.
- logs/: vLLM server logs and experiment logs.
- metrics/: GPU and inference monitoring metrics.
- responses/: Generated inference responses and evaluation outputs.
- archives/: Packaged experiment artifacts.

## Benchmark Results

See benchmarks/README.md for benchmark organization.

Final controlled validation:
- Baseline GPU memory utilization: 0.80
- Maximum model length: 2048
- Mean throughput: 738.49 tokens/sec

## Data Management

- Historical experiment outputs are preserved.
- Final validation results are stored separately.
- Large model weights are maintained outside this directory.
- Raw benchmark exports should be stored in benchmarks/final_validation/raw.
