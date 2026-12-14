import json
import time

import requests


class VLLMClient:
    def __init__(
        self,
        base_url="http://localhost:8000/v1",
        model_name=None,
        timeout=300,
    ):
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.timeout = timeout

    def generate(
        self,
        prompt,
        max_tokens=128,
        temperature=0.0,
    ):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt must be a non-empty string.")

        if (
            not isinstance(max_tokens, int)
            or isinstance(max_tokens, bool)
            or max_tokens < 1
        ):
            raise ValueError("max_tokens must be a positive integer.")

        if (
            not isinstance(temperature, (int, float))
            or isinstance(temperature, bool)
            or temperature < 0
        ):
            raise ValueError("temperature must be a non-negative number.")

        if not self.model_name:
            raise ValueError("Model name is required.")

        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {
                "include_usage": True,
            },
        }

        start_time = time.perf_counter()
        first_token_time = None
        token_timestamps = []
        response_text = ""
        generated_tokens = 0
        prompt_tokens = 0

        with requests.post(
            f"{self.base_url}/completions",
            json=payload,
            stream=True,
            timeout=self.timeout,
        ) as response:
            response.raise_for_status()

            for line in response.iter_lines(decode_unicode=True):
                if not line:
                    continue

                if isinstance(line, bytes):
                    line = line.decode("utf-8")

                if not line.startswith("data:"):
                    continue

                data = line[5:].strip()

                if data == "[DONE]":
                    break

                chunk = json.loads(data)

                usage = chunk.get("usage")

                if usage:
                    generated_tokens = usage.get(
                        "completion_tokens",
                        generated_tokens,
                    )
                    prompt_tokens = usage.get(
                        "prompt_tokens",
                        prompt_tokens,
                    )

                choices = chunk.get("choices", [])

                if not choices:
                    continue

                text = choices[0].get("text", "")

                if text:
                    current_time = time.perf_counter()

                    if first_token_time is None:
                        first_token_time = current_time

                    token_timestamps.append(current_time)
                    response_text += text

        end_time = time.perf_counter()

        if generated_tokens == 0:
            generated_tokens = len(token_timestamps)

        inter_token_latencies = [
            token_timestamps[index] - token_timestamps[index - 1]
            for index in range(1, len(token_timestamps))
        ]

        return {
            "prompt": prompt,
            "response": response_text,
            "latency_seconds": end_time - start_time,
            "ttft_seconds": (
                first_token_time - start_time
                if first_token_time is not None
                else None
            ),
            "itl_seconds": (
                sum(inter_token_latencies) / len(inter_token_latencies)
                if inter_token_latencies
                else None
            ),
            "generated_tokens": generated_tokens,
            "prompt_tokens": prompt_tokens,
        }

    def health_check(self):
        response = requests.get(
            f"{self.base_url}/models",
            timeout=10,
        )
        response.raise_for_status()
        return response.json()
