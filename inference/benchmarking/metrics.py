import math


def percentile(values, percent):
    values = [value for value in values if value is not None]

    if not values:
        return 0.0

    sorted_values = sorted(values)
    index = (len(sorted_values) - 1) * percent / 100

    lower = math.floor(index)
    upper = math.ceil(index)

    if lower == upper:
        return sorted_values[lower]

    return (
        sorted_values[lower] * (upper - index)
        + sorted_values[upper] * (index - lower)
    )


def calculate_metrics(
    latencies,
    generated_tokens,
    total_duration,
    ttft_values=None,
    itl_values=None,
    gpu_memory_mb=None,
    gpu_hourly_cost_usd=None,
):
    if len(latencies) != len(generated_tokens):
        raise ValueError("Latencies and generated_tokens must have equal lengths.")

    if total_duration <= 0:
        raise ValueError("total_duration must be greater than zero.")

    if any(value < 0 for value in latencies):
        raise ValueError("Latencies cannot be negative.")

    if any(value < 0 for value in generated_tokens):
        raise ValueError("Generated tokens cannot be negative.")

    ttft_values = ttft_values or []
    itl_values = itl_values or []

    if any(value < 0 for value in ttft_values + itl_values):
        raise ValueError("TTFT and ITL values cannot be negative.")

    total_requests = len(latencies)
    total_tokens = sum(generated_tokens)

    metrics = {
        "total_requests": total_requests,
        "total_generated_tokens": total_tokens,
        "total_duration_seconds": total_duration,
        "average_latency_seconds": (
            sum(latencies) / total_requests if total_requests else 0.0
        ),
        "p50_latency_seconds": percentile(latencies, 50),
        "p95_latency_seconds": percentile(latencies, 95),
        "p99_latency_seconds": percentile(latencies, 99),
        "average_ttft_seconds": (
            sum(ttft_values) / len(ttft_values) if ttft_values else 0.0
        ),
        "p95_ttft_seconds": percentile(ttft_values, 95),
        "average_itl_seconds": (
            sum(itl_values) / len(itl_values) if itl_values else 0.0
        ),
        "p95_itl_seconds": percentile(itl_values, 95),
        "throughput_tokens_per_second": total_tokens / total_duration,
        "requests_per_second": total_requests / total_duration,
        "gpu_memory_mb": gpu_memory_mb,
    }

    if gpu_hourly_cost_usd is not None:
        if gpu_hourly_cost_usd < 0:
            raise ValueError("GPU hourly cost cannot be negative.")

        total_cost = total_duration * gpu_hourly_cost_usd / 3600

        metrics.update({
            "gpu_hourly_cost_usd": gpu_hourly_cost_usd,
            "total_cost_usd": total_cost,
            "cost_per_token_usd": (
                total_cost / total_tokens if total_tokens else 0.0
            ),
            "cost_per_1m_tokens_usd": (
                total_cost * 1_000_000 / total_tokens
                if total_tokens else 0.0
            ),
            "tokens_per_dollar": (
                total_tokens / total_cost if total_cost else 0.0
            ),
        })

    return metrics
