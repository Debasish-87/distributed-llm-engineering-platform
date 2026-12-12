import torch

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import get_peft_model

from model.lora.lora_config import create_lora_config


def load_tokenizer(model_config):

    tokenizer_config = model_config["tokenizer"]
    model_settings = model_config["model"]

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_config["name"],
        trust_remote_code=model_settings["trust_remote_code"]
    )

    tokenizer.padding_side = tokenizer_config["padding_side"]

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    return tokenizer


def load_base_model(model_config):

    model_settings = model_config["model"]
    dtype_name = model_config["precision"]["dtype"]

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32
    }

    if dtype_name not in dtype_map:
        raise ValueError(
            f"Unsupported precision: {dtype_name}"
        )

    model = AutoModelForCausalLM.from_pretrained(
        model_settings["name"],
        dtype=dtype_map[dtype_name],
        trust_remote_code=model_settings["trust_remote_code"]
    )

    model.config.use_cache = False

    return model


def load_training_model(model_config, training_config):

    model = load_base_model(model_config)

    lora_config = create_lora_config(training_config)

    if lora_config is not None:

        model = get_peft_model(
            model,
            lora_config
        )

        model.enable_input_require_grads()

        model.print_trainable_parameters()

    return model
