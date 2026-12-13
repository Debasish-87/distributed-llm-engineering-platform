import time


def benchmark_vllm_model(
    model_path,
    warmup_runs=3,
    test_runs=10,
    max_new_tokens=128,
):
    import gc
    import torch
    from vllm import LLM, SamplingParams

    if warmup_runs < 0 or test_runs < 1 or max_new_tokens < 1:
        raise ValueError("Invalid benchmark configuration.")

    llm = LLM(
        model=str(model_path),
        dtype="auto",
        tensor_parallel_size=1,
        gpu_memory_utilization=0.90,
    )

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=max_new_tokens,
    )

    prompt = "Explain how large language model inference works."

    for _ in range(warmup_runs):
        llm.generate([prompt], sampling_params)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    prompts = [prompt] * test_runs

    start = time.perf_counter()
    outputs = llm.generate(prompts, sampling_params)
    total_time = time.perf_counter() - start

    generated_tokens = [
        len(output.outputs[0].token_ids)
        for output in outputs
    ]

    total_tokens = sum(generated_tokens)

    metrics = {
        "benchmark_type": "vLLM",
        "average_latency_seconds": total_time / test_runs,
        "total_latency_seconds": total_time,
        "throughput_tokens_per_second": (
            total_tokens / total_time if total_time else 0
        ),
        "average_generated_tokens": total_tokens / test_runs,
        "total_generated_tokens": total_tokens,
        "peak_gpu_memory_mb": (
            torch.cuda.max_memory_allocated() / (1024 ** 2)
            if torch.cuda.is_available()
            else None
        ),
        "test_runs": test_runs,
    }

    del llm, outputs
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return metrics


def benchmark_model(
    model_path,
    warmup_runs=3,
    test_runs=10,
    max_new_tokens=128,
):
    return benchmark_vllm_model(
        model_path,
        warmup_runs,
        test_runs,
        max_new_tokens,
    )
