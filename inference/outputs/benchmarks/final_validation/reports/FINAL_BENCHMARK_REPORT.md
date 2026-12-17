# Final vLLM Inference Benchmark Report

## 1. Objective

Compare the baseline GPU memory utilization (0.80) against
the candidate configuration (0.95) under controlled conditions.

## 2. Test Environment

- Model: Qwen2.5-3B-Instruct GPTQ INT8
- GPU: NVIDIA Tesla T4
- Inference engine: vLLM
- Concurrency: 16
- Requests per run: 64
- Warmup requests: 3
- Maximum generated tokens: 128
- Independent runs: 3 per configuration

## 3. Results

| Metric | Baseline 0.80 | Candidate 0.95 |
|---|---:|---:|
| Throughput (tok/s) | 738.49 | 737.45 |
| Average latency (s) | 2.7184 | 2.7297 |
| P50 latency (s) | 2.7333 | 2.7471 |
| P95 latency (s) | 2.7811 | 2.7948 |
| P99 latency (s) | 2.7889 | 2.8007 |
| TTFT (s) | 0.1084 | 0.1077 |
| ITL (s) | 0.02072 | 0.02078 |

## 4. Conclusion

The 0.95 GPU memory utilization candidate did not produce
a measurable throughput improvement over the 0.80 baseline.

Baseline throughput was 738.49 tok/s, compared with
737.45 tok/s for the candidate.

The baseline was approximately 0.14% faster in mean throughput.

Therefore, retain gpu_memory_utilization=0.80.

## 5. Final Configuration

- gpu_memory_utilization: 0.80
- max_model_len: 2048
- dtype: auto
- tensor_parallel_size: 1

## 6. Limitations

- Results are based on a Tesla T4 environment.
- Three independent runs were conducted per configuration.
- Workload used 64 requests at concurrency 16.
- Results may vary with GPU, driver, CUDA, vLLM version,
  workload, and system load.
- These results do not establish performance on other hardware.

## 7. Artifacts

- ../summary/controlled_runs.csv
- ../charts/throughput_comparison.png
