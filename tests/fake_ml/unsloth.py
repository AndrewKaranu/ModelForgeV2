import json
import os
from pathlib import Path
from types import SimpleNamespace

from _fake import Model, imported, plan, record

imported("unsloth")


class FastLanguageModel:
    @staticmethod
    def from_pretrained(*, model_name, max_seq_length, dtype, load_in_4bit, on_model_resolved=None, **options):
        import torch
        record("load_model", name=model_name, max_seq_length=max_seq_length, dtype=dtype, load_in_4bit=load_in_4bit, options={
            key: value for key, value in sorted(options.items())}, offline=os.environ.get("HF_HUB_OFFLINE"),
            gpus=os.environ.get("CUDA_VISIBLE_DEVICES"))
        if plan("out_of_memory"):
            raise torch.OutOfMemoryError("CUDA out of memory: private details")
        if problem := plan("base_load_error"):
            kind = ValueError if problem == "value" else OSError
            raise kind(f"Couldn't load cached weights in {model_name}")
        chosen = [plan("other_model", model_name)]
        # With an adapter config in the folder, Unsloth loads the base model it names, with no revision.
        adapter = Path(model_name) / "adapter_config.json"
        if adapter.exists():
            chosen.append(json.loads(adapter.read_text())["base_model_name_or_path"])
        for name in [] if plan("silent_model") else chosen:
            on_model_resolved(name)
        record("loaded", name=chosen[-1])
        in_4bit = plan("in_4bit", load_in_4bit)
        # Unsloth returns a tokenizer that it may have changed, so the stages must not use it.
        return Model(chosen[-1], plan("max_seq_length", max_seq_length), in_4bit), None

    @staticmethod
    def get_peft_model(model, *, r, lora_alpha, lora_dropout, target_modules, random_state, **options):
        values = {"r": r, "lora_alpha": lora_alpha, "lora_dropout": lora_dropout, "target_modules": set(target_modules)}
        values.update(plan("lora", {}))
        model.peft_config["default"] = SimpleNamespace(**values)
        model.weight = random_state / 1000
        return model

    @staticmethod
    def for_inference(model):
        record("for_inference")
