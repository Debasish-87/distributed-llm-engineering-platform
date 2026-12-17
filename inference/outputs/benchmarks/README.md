# Inference Benchmark Results

This directory stores historical vLLM experiments and final controlled benchmark results.

## Structure

- historical/sweep_01: First optimization sweep.
- historical/sweep_02: Second optimization sweep.
- historical/legacy_root_outputs: Earlier benchmark JSON files.
- final_validation/summary: Controlled run-level metrics.
- final_validation/charts: Benchmark comparison charts.
- final_validation/reports: Final benchmark report.
- final_validation/raw: Reserved for raw benchmark exports.

## Final Validation

Three independent runs were conducted for each configuration.

| Configuration | Mean Throughput |
|---|---:|
| Baseline 0.80 | 738.49 tok/s |
| Candidate 0.95 | 737.45 tok/s |

The 0.95 candidate did not improve throughput.

## Selected Configuration

- gpu_memory_utilization: 0.80
- max_model_len: 2048

See final_validation/reports/FINAL_BENCHMARK_REPORT.md for details.

## Notes

- Historical experiments are preserved for reference.
- controlled_runs.csv contains run-level aggregate metrics, not per-request raw measurements.
- Results depend on hardware and runtime environment.
