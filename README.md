# Distributed LLM Engineering Platform

End-to-end LLM pipeline for customer-support chat: **LoRA fine-tune Qwen2.5-3B-Instruct on 2×T4 (DDP) → merge → GPTQ quantize → serve and benchmark with vLLM → register and approve in MLflow.**

The **architecture** shows what the system is made of. The **workflow** shows how a model moves through it, and the two decision points where a measurement decided the outcome.

## Architecture

![System architecture: data, distributed training, model optimization, MLOps, serving and benchmarking](architecture.png)

| Layer | Folder | Tech | Output |
|---|---|---|---|
| ① Data | `data/` | Hugging Face `datasets`, chat template | tokenized dataset |
| ② Train | `training/`, `pipeline/` | PyTorch DDP, NCCL, HF Trainer, PEFT (LoRA) | adapter, checkpoints, loss metrics |
| ③ Optimize | `model/quantization/` | LoRA merge, GPTQ INT8 / INT4 | quantized models and comparison |
| ④ MLOps | `mlops/` | MLflow registry (SQLite), alias-based approval | approved model version |
| ⑤ Serve | `inference/` | vLLM OpenAI-compatible server, concurrent client, GPU monitor | throughput, TTFT, ITL, P50/P95/P99 |

## Workflow

![End-to-end workflow in three phases (build, optimize, ship) with two decision gates](workflow.png)

Two of the eight steps are decisions, and both were made on measured numbers:

- **Gate A:** INT4 is smaller and faster, but its loss rises 10.57% against 0.03% for INT8, so INT8 ships.
- **Gate B:** a 0.95 GPU-memory setting looked 14% faster than a 0.90 baseline in a single early run. Tested against 0.80 in three controlled runs, the gain disappeared (737.45 vs 738.49 tok/s), so the 0.80 baseline stays.

## Results

Every number comes from a file in this repo. Check the *Evidence* column.

| Stage | Result | Evidence |
|---|---|---|
| **Data** | 26,872 Bitext customer-support examples, 80/10/10 split, seed 42 | `data/datasets/processed/dataset_info.json`, `configs/training.yaml` |
| **Training** | 1 epoch = 1,344 steps on 2×T4 (DDP, FP16, LoRA r=16 α=32 on all 7 projection layers) in 6,740 s (~1 h 52 m). Train loss 1.71 → 0.55 | `model/Model_outputs/metrics/train_results.json`, `model/Model_outputs/checkpoints/trainer_state.json`, `model/Model_outputs/final_model/adapter_config.json` |
| **Held-out loss** | Validation 0.588, test 0.586 | `model/Model_outputs/metrics/eval_results.json`, `model/Model_outputs/metrics/test_results.json` |
| **Quantization** | INT8: 5.75 → 3.23 GB (−43.9%), 1.58× throughput, only +0.03% loss. INT4: 1.93 GB, 1.97×, but +10.6% loss. **INT8 selected.** | `model/Model_outputs/quantized_models/comparison.csv`, `model/Model_outputs/quantized_models/accuracy_results.json` |
| **Serving** | 62 tok/s sequential → **738 tok/s** at 16 concurrent requests (~11.8×). P95 latency 2.78 s, TTFT 0.108 s | `all_benchmarks_combined.csv` (row `baseline_metrics_v2`), `inference/outputs/benchmarks/final_validation/summary/controlled_runs.csv` |
| **Tuning (negative results)** | `gpu_memory_utilization` 0.95 vs 0.80: 737.45 vs 738.49 tok/s (mean of 3 runs each), no gain, so 0.80 stays. Speculative decoding (0.5B draft model): 376 vs 713 tok/s, slower | `inference/outputs/benchmarks/final_validation/reports/FINAL_BENCHMARK_REPORT.md`, `all_benchmarks_combined.csv` (rows `baseline_gpu090`, `speculative_decoding`), `configs/experiments/speculative_decoding.yaml` |
| **MLOps** | `Qwen2.5-3B-GPTQ-INT8` v1 is `READY` with alias `champion` | `mlops/mlflow.db` |
| **Tests** | 34 pytest tests pass (re-run on 2026-12-16 with `mlflow==3.18.1`) | `tests/` |

### Training

![Training, evaluation and test results after 1 epoch](training_results.png)

*Source: `model/Model_outputs/metrics/*.json`. Validation and test loss are within 0.002 of each other.*

### Quantization

![Quantization benchmark: FP16 vs GPTQ INT8 vs GPTQ INT4](quantization_benchmark.png)

*Source: `model/Model_outputs/quantized_models/comparison.csv`. INT4 generated fewer tokens (110 vs 128), so its latency is not like-for-like.*

### Serving and tuning

![vLLM benchmark results: final controlled runs and earlier single-run tests](benchmark_results_table.png)

*Source: `inference/outputs/benchmarks/final_validation/summary/controlled_runs.csv` (top table) and `all_benchmarks_combined.csv` (earlier single runs, not confirmed).*

## Quick start

Run from the repo root. Training and serving need GPUs.

```bash
pip install -r requirements.txt          # plus torch, vllm, gptqmodel (not pinned here)
python -m data.prepare_dataset
torchrun --standalone --nnodes=1 --nproc_per_node=2 -m pipeline.complete_pipeline   # train + eval + inference check
python -m model.quantization.merging.merge_lora
python -m model.quantization.run_quantization                          # configs/quantization.yaml
python -m inference.serving.vllm_server --config configs/inference.yaml
python -m inference.run_concurrent_benchmark --concurrency 1 4 16
python -m mlops.registry.model_registration && python -m mlops.deployment.approval_manager
pytest tests
```

## Known limitations

- **No weights in the repo.** Only configs, tokenizer files and metrics are included. Adapter, merged and GPTQ weights are not.
- **Quality is only measured by loss and token accuracy** on 256 examples. The inference check only tests that responses are non-empty. Sample outputs still contain unfilled `{{placeholders}}` (`testing/outputs/validation/test_validation.json`).
- **Early sweeps are not reliable.** 21 of 39 rows in `all_benchmarks_combined.csv` are flagged `suspect_wrong_server`. An earlier single-run gain for 0.95 (801–813 tok/s vs 713) did not reproduce in the controlled 3-run test. The ~11.8× speed-up also compares a sequential run from an earlier session with the controlled concurrent runs.
- **Quantization comparison caveats.** INT4 generated 110 tokens on average vs 128 for FP16 and INT8, so its throughput is not strictly comparable. Peak GPU memory is about 12 GB for all three because vLLM pre-allocates, so it is not a real footprint.
- **Deployment gap.** `mlops/configs/deployment.yaml` points to `configs/optimized_vllm.yaml`, which does not exist, so `vllm_launcher` would raise `FileNotFoundError`. The registered model's source path is also a local path from the author's machine.
- **Scope.** Single T4 for serving, 1 epoch, 1 seed, 3 benchmark runs per configuration. Results may differ on other hardware.