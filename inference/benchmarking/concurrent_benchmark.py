import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from inference.benchmarking.metrics import percentile


def run_concurrent_benchmark(
    client,
    prompts,
    concurrency,
    test_runs,
    max_tokens=128,
):
    if not prompts:
        raise ValueError("Prompts cannot be empty.")

    if not isinstance(concurrency, int) or isinstance(concurrency, bool) or concurrency < 1:
        raise ValueError("Concurrency must be a positive integer.")

    if not isinstance(test_runs, int) or isinstance(test_runs, bool) or test_runs < 1:
        raise ValueError("test_runs must be a positive integer.")

    requests = [
        prompts[index % len(prompts)]
        for index in range(test_runs)
    ]

    results = []
    start_time = time.perf_counter()

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [
            executor.submit(
                client.generate,
                prompt,
                max_tokens,
            )
            for prompt in requests
        ]

        for future in as_completed(futures):
            results.append(future.result())

    total_duration = time.perf_counter() - start_time

    total_tokens = sum(
        result["generated_tokens"]
        for result in results
    )

    latencies = [
        result["latency_seconds"]
        for result in results
    ]

    ttft_values = [
        result["ttft_seconds"]
        for result in results
        if result.get("ttft_seconds") is not None
    ]

    itl_values = [
        result["itl_seconds"]
        for result in results
        if result.get("itl_seconds") is not None
    ]

    return {
        "concurrency": concurrency,
        "total_requests": len(results),
        "total_generated_tokens": total_tokens,
        "total_duration_seconds": total_duration,
        "average_latency_seconds": sum(latencies) / len(latencies),
        "p50_latency_seconds": percentile(latencies, 50),
        "p95_latency_seconds": percentile(latencies, 95),
        "p99_latency_seconds": percentile(latencies, 99),
        "average_ttft_seconds": (
            sum(ttft_values) / len(ttft_values)
            if ttft_values else None
        ),
        "average_itl_seconds": (
            sum(itl_values) / len(itl_values)
            if itl_values else None
        ),
        "throughput_tokens_per_second": total_tokens / total_duration,
        "requests_per_second": len(results) / total_duration,
        "results": results,
    }
