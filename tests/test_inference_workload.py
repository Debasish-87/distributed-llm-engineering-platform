import pytest

from inference.benchmarking.workload import DEFAULT_PROMPTS, load_prompts


def test_default_prompts():
    prompts = load_prompts({})

    assert prompts == DEFAULT_PROMPTS
    assert len(prompts) > 0


def test_custom_prompts():
    config = {
        "benchmark": {
            "prompts": [
                "Explain vLLM.",
                "Explain GPU optimization.",
            ]
        }
    }

    prompts = load_prompts(config)

    assert len(prompts) == 2
    assert prompts[0] == "Explain vLLM."


def test_empty_prompts():
    with pytest.raises(ValueError):
        load_prompts({"benchmark": {"prompts": []}})


def test_invalid_prompts():
    with pytest.raises(ValueError):
        load_prompts({"benchmark": {"prompts": ["Valid", ""]}})
