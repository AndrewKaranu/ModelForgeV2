"""Shared state for the stand-in ML libraries. They load no real models, and only tests use them.

They copy how the pinned libraries behave where the training stages depend on it. That
includes the problems that the stages must avoid. I read these in the locked packages:
Unsloth 2026.11.12, transformers 5.17.0, and PEFT 0.22.0.
"""

import json
import os
import sys
from pathlib import Path

CONTROL = Path(os.environ["MODELFORGE_FAKE_ML"])


def plan(name, default=None):
    path = CONTROL / "ml.json"
    return json.loads(path.read_text()).get(name, default) if path.exists() else default


def record(event, **values):
    with (CONTROL / "ml.jsonl").open("a") as log:
        log.write(json.dumps({"event": event, "pid": os.getpid(), **values}) + "\n")


def imported(name):
    record("import", name=name, after=sorted({"unsloth", "transformers", "peft"} & set(sys.modules) - {name}),
           offline=[os.environ.get("HF_HUB_OFFLINE"), os.environ.get("TRANSFORMERS_OFFLINE")])


class Model:
    """One trained number. Each step's update depends on the optimizer's state."""

    def __init__(self, name_or_path, max_seq_length, in_4bit):
        self.name_or_path, self.max_seq_length, self.is_loaded_in_4bit = name_or_path, max_seq_length, in_4bit
        self.weight, self.peft_config = 0.0, {}

    def forward(self, batch, step):
        """Pair each label with a model output, and return how many pairs are wrong.

        Unsloth cuts the inputs at max_seq_length, but not the labels. Its loss flattens both,
        then uses the positions of the labels to choose outputs. It never compares their lengths,
        so a longer batch pairs labels in every row after the first with the wrong outputs.
        """
        outputs = [token for row in batch["input_ids"].values for token in row[:self.max_seq_length]]
        labels = [label for row in batch["labels"].values for label in row]
        wrong = sum(
            label != -100 and (outputs[position] if position < len(outputs) else None) != label
            for position, label in enumerate(labels))
        if wrong:
            record("wrong_labels", step=step, count=wrong)
        return wrong

    def save_pretrained(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        # PEFT saves the path that the base model was loaded from, and no revision.
        (folder / "adapter_config.json").write_text(json.dumps({
            "base_model_name_or_path": self.name_or_path, "revision": None, "r": self.peft_config["default"].r}))
        tensors = {"lora": self.weight, **plan("extra_saved_tensors", {})}
        (folder / "adapter_model.safetensors").write_text(json.dumps(tensors))
        (folder / "README.md").write_text(f"base_model: {self.name_or_path}")

    def load_adapter(self, folder, name, is_trainable=False, strict_adapter_check="warn"):
        if name not in self.peft_config:
            raise ValueError(f"Unknown adapter {name}")
        self._load(folder, strict_adapter_check)

    def _load(self, folder, strict_adapter_check):
        if plan("adapter_out_of_memory"):
            import torch
            raise torch.OutOfMemoryError("CUDA out of memory")
        tensors = json.loads((Path(folder) / "adapter_model.safetensors").read_text())
        if set(tensors) != {"lora"} and strict_adapter_check == "error":
            raise RuntimeError(f"Error(s) in loading adapter from {folder}")
        # By default, PEFT only warns, and leaves missing tensors at their initial values.
        self.weight = tensors.get("lora", 0.0)
        record("load_adapter", folder=str(folder), strict=strict_adapter_check)

    def generate(self, *, input_ids, max_new_tokens, **options):
        # Unsloth cuts a long prompt to max_seq_length and only logs a warning. Its own check
        # uses the base model's limit, which is much longer. The result still has the whole prompt.
        record("generate", options=sorted(options), weight=self.weight, max_seq_length=self.max_seq_length,
               max_new_tokens=max_new_tokens, input_ids=input_ids.values[0][:self.max_seq_length])
        new = [ord(letter) for letter in plan("generated", f"Hi {self.weight:.3f}")][:max_new_tokens]
        from torch import Tensor
        scores = [float("nan")] if plan("bad_output") else [0.5]

        class Result:
            sequences = Tensor([[*input_ids.values[0], *new]])
            logits = tuple(Tensor(scores) for _ in new)

        return Result()
