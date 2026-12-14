import json

import pytest

from inference.serving.vllm_client import VLLMClient


@pytest.fixture
def client():
    return VLLMClient(model_name="test-model")


class MockResponse:
    def __init__(self, chunks):
        self.chunks = chunks

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def raise_for_status(self):
        pass

    def iter_lines(self, decode_unicode=True):
        return iter(self.chunks)


def test_empty_prompt(client):
    with pytest.raises(ValueError):
        client.generate("")


def test_invalid_max_tokens(client):
    with pytest.raises(ValueError):
        client.generate("Explain vLLM", max_tokens=0)


def test_invalid_temperature(client):
    with pytest.raises(ValueError):
        client.generate("Explain vLLM", temperature=-1)


def test_missing_model_name():
    client = VLLMClient()

    with pytest.raises(ValueError):
        client.generate("Explain vLLM")


def test_client_configuration(client):
    assert client.base_url == "http://localhost:8000/v1"
    assert client.model_name == "test-model"
    assert client.timeout == 300


def test_streaming_generation(client, monkeypatch):
    chunks = [
        "data: " + json.dumps({
            "choices": [{"text": "Hello"}],
        }),
        "data: " + json.dumps({
            "choices": [{"text": " world"}],
        }),
        "data: " + json.dumps({
            "choices": [],
            "usage": {
                "prompt_tokens": 5,
                "completion_tokens": 2,
            },
        }),
        "data: [DONE]",
    ]

    monkeypatch.setattr(
        "inference.serving.vllm_client.requests.post",
        lambda *args, **kwargs: MockResponse(chunks),
    )

    result = client.generate("Say hello")

    assert result["response"] == "Hello world"
    assert result["generated_tokens"] == 2
    assert result["prompt_tokens"] == 5
    assert result["ttft_seconds"] is not None
    assert result["itl_seconds"] is not None
    assert result["latency_seconds"] >= 0
