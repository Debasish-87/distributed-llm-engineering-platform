import gc
import shutil
from pathlib import Path


CALIBRATION_DATA = [
    "Explain how large language model inference works.",
    "Describe GPU memory optimization for neural networks.",
    "Explain the difference between prefill and decode.",
    "Describe distributed inference and tensor parallelism.",
    "Explain quantization and its effect on model accuracy.",
    "Describe how KV cache improves inference performance.",
    "Explain attention mechanisms in transformer models.",
    "Describe methods for improving token generation throughput.",
]


def quantize_gptq(model_path, output_path, bits):
    import torch
    from gptqmodel import GPTQModel, QuantizeConfig, CalibrationConfig

    if bits not in (4, 8):
        raise ValueError(f"Unsupported GPTQ precision: {bits}")

    model_path = Path(model_path)
    output_path = Path(output_path)

    if not model_path.is_dir():
        raise FileNotFoundError(f"Model not found: {model_path}")

    if output_path.exists():
        shutil.rmtree(output_path)

    output_path.mkdir(parents=True, exist_ok=True)

    quant_config = QuantizeConfig(
        bits=bits,
        group_size=128,
    )

    calibration_config = CalibrationConfig(
        dataset=CALIBRATION_DATA
    )

    model = None

    try:
        model = GPTQModel.load(
            str(model_path),
            quant_config,
        )

        model.quantize(calibration_config)
        model.save(str(output_path))

        if not any(output_path.iterdir()):
            raise RuntimeError("GPTQ quantization produced no model files.")

    except Exception:
        if output_path.exists():
            shutil.rmtree(output_path)
        raise

    finally:
        if model is not None:
            del model

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def quantize_model(method, model_path, output_path):
    model_path = Path(model_path)
    output_path = Path(output_path)

    if method == "fp16":
        if not model_path.is_dir():
            raise FileNotFoundError(f"Model not found: {model_path}")

        return model_path

    methods = {
        "gptq_int8": 8,
        "gptq_int4": 4,
    }

    if method not in methods:
        raise ValueError(f"Unsupported vLLM quantization method: {method}")

    quantize_gptq(
        model_path=model_path,
        output_path=output_path,
        bits=methods[method],
    )

    return output_path
