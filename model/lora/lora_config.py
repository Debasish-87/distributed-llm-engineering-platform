from peft import LoraConfig, TaskType


def create_lora_config(training_config):

    lora_settings = training_config["lora"]

    if not lora_settings["enabled"]:
        return None

    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,

        r=lora_settings["rank"],
        lora_alpha=lora_settings["alpha"],
        lora_dropout=lora_settings["dropout"],

        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj"
        ],

        bias="none",
        inference_mode=False
    )
