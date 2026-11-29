from types import SimpleNamespace

from _fake import imported

imported("peft")


class PeftModel:
    @staticmethod
    def from_pretrained(model, folder, is_trainable, strict_adapter_check="warn"):
        model.peft_config = {"default": SimpleNamespace(r=0)}
        model._load(folder, strict_adapter_check)
        return model
