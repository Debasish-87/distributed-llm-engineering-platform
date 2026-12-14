import pytest

from inference.serving.vllm_engine import VLLMEngine


@pytest.fixture
def engine():
    instance = VLLMEngine.__new__(VLLMEngine)
    instance.llm = None
    instance.model_path = "test-model"
    instance.engine_config = {}
    return instance


def test_empty_prompts(engine):
    with pytest.raises(ValueError):
        engine.generate([])


def test_invalid_prompt(engine):
    with pytest.raises(ValueError):
        engine.generate(["Valid prompt", ""])


def test_invalid_token_limit(engine):
    with pytest.raises(ValueError):
        engine.generate(["Explain vLLM"], max_new_tokens=0)


def test_invalid_temperature(engine):
    with pytest.raises(ValueError):
        engine.generate(["Explain vLLM"], temperature=-1)


def test_shutdown(engine):
    engine.shutdown()
    assert engine.llm is None
