from pathlib import Path


def quantize_bitsandbytes(model_path, output_path, bits):
    import gc
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
    )

    if bits == 4:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    elif bits == 8:
        quant_config = BitsAndBytesConfig(
            load_in_8bit=True,
        )
    else:
        raise ValueError(f"Unsupported bitsandbytes precision: {bits}")

    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=quant_config,
        device_map="auto",
    )

    tokenizer = AutoTokenizer.from_pretrained(model_path)

    model.save_pretrained(
        output_path,
        safe_serialization=True,
    )
    tokenizer.save_pretrained(output_path)

    del model, tokenizer
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def quantize_gptq(model_path, output_path, bits):
    from gptqmodel import GPTQModel, QuantizeConfig

    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    quant_config = QuantizeConfig(
        bits=bits,
        group_size=128,
    )

    calibration_data = [
        "Explain how large language model inference works.",
        "Describe GPU memory optimization for neural networks.",
        "Explain the difference between prefill and decode.",
        "Describe distributed inference and tensor parallelism.",
        "Explain quantization and its effect on model accuracy.",
        "Describe how KV cache improves inference performance.",
        "Explain attention mechanisms in transformer models.",
        "Describe methods for improving token generation throughput.",
    ]

    model = GPTQModel.load(
        str(model_path),
        quant_config,
    )

    model.quantize(calibration_data)
    model.save(str(output_path))


def quantize_model(method, model_path, output_path):
    output_path = Path(output_path)

    methods = {
        "bitsandbytes_nf4": lambda: quantize_bitsandbytes(
            model_path, output_path, 4
        ),
        "bitsandbytes_int8": lambda: quantize_bitsandbytes(
            model_path, output_path, 8
        ),
        "gptq_int8": lambda: quantize_gptq(
            model_path, output_path, 8
        ),
        "gptq_int4": lambda: quantize_gptq(
            model_path, output_path, 4
        ),
    }

    if method == "fp16":
        return

    if method not in methods:
        raise ValueError(f"Unknown quantization method: {method}")

    methods[method]()
    