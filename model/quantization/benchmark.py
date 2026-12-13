import gc
import threading
import time


def benchmark_vllm_model(
    model_path,
    warmup_runs=3,
    test_runs=10,
    max_new_tokens=128,
    gpu_memory_utilization=0.80,
):
    import torch
    import pynvml
    from vllm import LLM, SamplingParams

    if warmup_runs < 0 or test_runs < 1 or max_new_tokens < 1:
        raise ValueError("Invalid benchmark configuration.")

    if not 0 < gpu_memory_utilization <= 1:
        raise ValueError("Invalid GPU memory utilization.")

    pynvml.nvmlInit()
    nvml_initialized = True

    gpu_handles = [
        pynvml.nvmlDeviceGetHandleByIndex(i)
        for i in range(pynvml.nvmlDeviceGetCount())
    ]

    peak_gpu_memory_mb = [0.0]
    baseline_gpu_memory_mb = [0.0]
    monitoring = threading.Event()

    def read_gpu_memory():
        return [
            pynvml.nvmlDeviceGetMemoryInfo(handle).used / (1024 ** 2)
            for handle in gpu_handles
        ]

    def monitor_gpu():
        while monitoring.is_set():
            try:
                current_memory = read_gpu_memory()

                peak_gpu_memory_mb[0] = max(
                    peak_gpu_memory_mb[0],
                    max(current_memory, default=0.0),
                )
            except Exception:
                pass

            time.sleep(0.1)

    monitor = threading.Thread(
        target=monitor_gpu,
        daemon=True,
    )

    llm = None
    monitor_started = False

    try:
        llm = LLM(
            model=str(model_path),
            dtype="auto",
            tensor_parallel_size=1,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=2048,
        )

        sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=max_new_tokens,
        )

        prompt = "Explain how large language model inference works."

        for _ in range(warmup_runs):
            llm.generate([prompt], sampling_params)

        baseline = read_gpu_memory()
        baseline_gpu_memory_mb[0] = max(baseline, default=0.0)
        peak_gpu_memory_mb[0] = baseline_gpu_memory_mb[0]

        monitoring.set()
        monitor.start()
        monitor_started = True

        prompts = [prompt] * test_runs

        start = time.perf_counter()
        outputs = llm.generate(prompts, sampling_params)
        total_time = time.perf_counter() - start

        generated_tokens = [
            len(output.outputs[0].token_ids)
            for output in outputs
        ]

        total_tokens = sum(generated_tokens)

        final_memory = read_gpu_memory()
        peak_gpu_memory_mb[0] = max(
            peak_gpu_memory_mb[0],
            max(final_memory, default=0.0),
        )

        metrics = {
            "benchmark_type": "vLLM",
            "average_latency_seconds": total_time / test_runs,
            "total_latency_seconds": total_time,
            "throughput_tokens_per_second": (
                total_tokens / total_time if total_time else 0
            ),
            "average_generated_tokens": total_tokens / test_runs,
            "total_generated_tokens": total_tokens,
            "baseline_gpu_memory_mb": baseline_gpu_memory_mb[0],
            "peak_gpu_memory_mb": peak_gpu_memory_mb[0],
            "test_runs": test_runs,
        }

        del outputs
        return metrics

    finally:
        monitoring.clear()

        if monitor_started:
            monitor.join(timeout=2)

        if llm is not None:
            del llm

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if nvml_initialized:
            pynvml.nvmlShutdown()


def benchmark_model(
    model_path,
    warmup_runs=3,
    test_runs=10,
    max_new_tokens=128,
    gpu_memory_utilization=0.80,
):
    return benchmark_vllm_model(
        model_path=model_path,
        warmup_runs=warmup_runs,
        test_runs=test_runs,
        max_new_tokens=max_new_tokens,
        gpu_memory_utilization=gpu_memory_utilization,
    )
