DEFAULT_PROMPTS = [
    "Explain how large language model inference works.",
    "What is GPU memory optimization and why is it important?",
    "Explain continuous batching in vLLM.",
    "What is KV cache and how does it improve inference?",
    "Compare FP16 and INT8 quantization.",
    "Explain tensor parallelism in distributed inference.",
    "What causes high time to first token in LLM serving?",
    "How can inference throughput be improved?",
    "Explain the relationship between batch size and GPU utilization.",
    "What are the main bottlenecks in GPU inference?",
]


def load_prompts(config):
    prompts = config.get("benchmark", {}).get("prompts")

    if prompts is None:
        return DEFAULT_PROMPTS.copy()

    if not isinstance(prompts, list) or not prompts:
        raise ValueError("Benchmark prompts must be a non-empty list.")

    if not all(isinstance(prompt, str) and prompt.strip() for prompt in prompts):
        raise ValueError("Every benchmark prompt must be a non-empty string.")

    return prompts
