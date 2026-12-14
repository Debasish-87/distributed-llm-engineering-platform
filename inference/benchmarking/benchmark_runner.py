import time

from inference.benchmarking.config_validator import load_and_validate_config
from inference.benchmarking.gpu_monitor import GPUMonitor
from inference.benchmarking.metrics import calculate_metrics
from inference.benchmarking.save_results import save_results
from inference.serving.vllm_engine import VLLMEngine


def run_benchmark(config_path, prompts, result_name="baseline_metrics"):
    config = load_and_validate_config(config_path)

    if not prompts:
        raise ValueError("Benchmark prompts cannot be empty.")

    benchmark_config = config["benchmark"]
    test_runs = benchmark_config["test_runs"]

    engine = VLLMEngine(
        model_path=config["model"]["path"],
        engine_config=config.get("engine", {}).get("parameters", {}),
    )

    monitor = GPUMonitor()
    latencies = []
    generated_tokens = []
    ttft_values = []
    itl_values = []
    gpu_metrics = {}
    total_duration = 0.0

    try:
        for _ in range(benchmark_config["warmup_runs"]):
            engine.generate(
                prompts[:1],
                max_new_tokens=benchmark_config["max_new_tokens"],
            )

        monitor.start()
        start_time = time.perf_counter()

        for index in range(test_runs):
            prompt = prompts[index % len(prompts)]
            request_start = time.perf_counter()

            result = engine.generate(
                [prompt],
                max_new_tokens=benchmark_config["max_new_tokens"],
            )

            latencies.append(time.perf_counter() - request_start)
            generated_tokens.append(result[0]["generated_tokens"])

            if result[0]["ttft_seconds"] is not None:
                ttft_values.append(result[0]["ttft_seconds"])

            if result[0]["itl_seconds"] is not None:
                itl_values.append(result[0]["itl_seconds"])

        total_duration = time.perf_counter() - start_time

    finally:
        if monitor.initialized:
            gpu_metrics = monitor.stop()

        engine.shutdown()

    metrics = calculate_metrics(
        latencies=latencies,
        generated_tokens=generated_tokens,
        total_duration=total_duration,
        ttft_values=ttft_values,
        itl_values=itl_values,
        gpu_memory_mb=gpu_metrics.get("peak_gpu_memory_mb"),
        gpu_hourly_cost_usd=config.get("cost", {}).get("gpu_hourly_cost_usd"),
    )

    metrics.update(gpu_metrics)
    metrics["benchmark_type"] = "vLLM"
    metrics["model"] = config["model"]["name"]
    metrics["experiment"] = result_name

    save_results(
        metrics,
        config["output"]["results_dir"],
        filename=result_name,
    )

    return metrics
