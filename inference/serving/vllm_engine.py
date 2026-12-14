class VLLMEngine:
    def __init__(self, model_path, engine_config=None):
        if not model_path:
            raise ValueError("Model path is required.")

        from vllm import LLM

        self.model_path = str(model_path)
        self.engine_config = engine_config or {}

        self.llm = LLM(
            model=self.model_path,
            **self.engine_config,
        )

    def generate(
        self,
        prompts,
        max_new_tokens=128,
        temperature=0.0,
    ):
        if not isinstance(prompts, list) or not prompts:
            raise ValueError("Prompts must be a non-empty list.")

        if not all(isinstance(prompt, str) and prompt.strip() for prompt in prompts):
            raise ValueError("Every prompt must be a non-empty string.")

        if (
            not isinstance(max_new_tokens, int)
            or isinstance(max_new_tokens, bool)
            or max_new_tokens < 1
        ):
            raise ValueError("max_new_tokens must be a positive integer.")

        if (
            not isinstance(temperature, (int, float))
            or isinstance(temperature, bool)
            or temperature < 0
        ):
            raise ValueError("temperature must be a non-negative number.")

        from vllm import SamplingParams

        sampling_params = SamplingParams(
            temperature=temperature,
            max_tokens=max_new_tokens,
        )

        outputs = self.llm.generate(
            prompts,
            sampling_params,
        )

        results = []

        for output in outputs:
            request_metrics = getattr(output, "metrics", None)

            ttft = None
            itl = None

            if request_metrics is not None:
                arrival = getattr(request_metrics, "arrival_time", None)
                first_token = getattr(request_metrics, "first_token_time", None)
                time_per_output_token = getattr(
                    request_metrics,
                    "time_per_output_token",
                    None,
                )

                if arrival is not None and first_token is not None:
                    ttft = first_token - arrival

                if time_per_output_token is not None:
                    itl = time_per_output_token

            results.append({
                "prompt": output.prompt,
                "response": output.outputs[0].text,
                "generated_tokens": len(output.outputs[0].token_ids),
                "ttft_seconds": ttft,
                "itl_seconds": itl,
            })

        return results

    def shutdown(self):
        if self.llm is not None:
            del self.llm
            self.llm = None
