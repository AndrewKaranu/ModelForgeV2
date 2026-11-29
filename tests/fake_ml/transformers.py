import json
import math
import os
import shutil
import signal
import time
from pathlib import Path
from types import SimpleNamespace

from _fake import CONTROL, imported, plan, record

imported("transformers")


# ==================== Tokenizer ====================


class Batch(dict):
    def to(self, device):
        return self


class Tokenizer:
    """Each character is a token."""

    pad_token_id = 0

    def __init__(self, folder):
        self.chat_template = (folder / "chat_template.jinja").read_text()
        self.shift = json.loads((folder / "tokenizer.json").read_text()).get("shift", 0)

    def apply_chat_template(self, messages, *, tools, tokenize, add_generation_prompt, date_string):
        parts = [f"<{date_string}>", *(json.dumps(tool) for tool in tools or ())]
        for message in messages:
            calls = "".join(json.dumps(call["function"]) for call in message.get("tool_calls", ()))
            parts.append(f"<{message['role']}>{message['content'].strip()}{calls}<end>")
        return "".join(parts) + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping=False, return_tensors=None):
        assert not add_special_tokens
        ids = [ord(letter) + self.shift for letter in text]
        if plan("different_prompts") and not return_offsets_mapping:
            # As if a prompt had different tokens on its own than it does in a training row.
            ids = [*ids[:-1], 1]
        if return_tensors:
            from torch import Tensor
            return Batch(input_ids=Tensor([ids]))
        return {"input_ids": ids, "offset_mapping": [(index, index + 1) for index in range(len(text))]}

    def decode(self, ids):
        return "".join(chr(token - self.shift) for token in ids)

    def save_pretrained(self, folder):
        Path(folder).mkdir(parents=True, exist_ok=True)
        (Path(folder) / "tokenizer.json").write_text(json.dumps({"shift": plan("saved_shift", 0)}))
        (Path(folder) / "tokenizer_config.json").write_text("{}")
        (Path(folder) / "chat_template.jinja").write_text(plan("saved_template", self.chat_template))


class AutoTokenizer:
    @staticmethod
    def from_pretrained(folder, **options):
        record("load_tokenizer", folder=folder, options=options)
        if not (Path(folder) / "tokenizer.json").exists():
            raise OSError(f"Can't load the tokenizer in {folder}")
        return Tokenizer(Path(folder))


# ==================== Trainer ====================


class TrainerCallback:
    def on_train_begin(self, args, state, control, **kwargs): ...
    def on_log(self, args, state, control, logs=None, **kwargs): ...
    def on_save(self, args, state, control, **kwargs): ...


class TrainerState(SimpleNamespace):
    @classmethod
    def load_from_json(cls, path):
        return cls(**json.loads(Path(path).read_text()))


class TrainingArguments(SimpleNamespace):
    def __init__(self, **values):
        unset = {"logging_nan_inf_filter": True, "n_gpu": 1, **values}
        super().__init__(**{**unset, **plan("arguments", {})})


class DataCollatorForSeq2Seq:
    """Pads inputs and labels to the longest row, then up to a multiple if one is set."""

    def __init__(self, tokenizer, *, padding, label_pad_token_id, pad_to_multiple_of=None):
        assert padding is True
        self.pad_to_multiple_of, self.label_pad_token_id = pad_to_multiple_of, label_pad_token_id

    def __call__(self, rows):
        from torch import Tensor
        width, multiple = max(len(row["input_ids"]) for row in rows), self.pad_to_multiple_of or 1
        width = math.ceil(width / multiple) * multiple

        def pad(name, value):
            return Tensor([[*row[name], *[value] * (width - len(row[name]))] for row in rows])

        return Batch(input_ids=pad("input_ids", 0), attention_mask=pad("attention_mask", 0),
                     labels=pad("labels", self.label_pad_token_id))


class Trainer:
    def __init__(self, *, model, args, train_dataset, eval_dataset, data_collator, processing_class, callbacks):
        self.model, self.args, self.callback, self.tokenizer = model, args, callbacks[0], processing_class
        self.train_dataset, self.eval_dataset, self.data_collator = train_dataset, eval_dataset, data_collator
        self.state = TrainerState(global_step=0, epoch=0.0, max_steps=0, log_history=[])
        self.momentum = 0.0

    def log(self, logs):
        logs = {**logs, "epoch": self.state.epoch}
        self.state.log_history.append({**logs, "step": self.state.global_step})
        self.callback.on_log(self.args, self.state, None, logs=logs)

    def _wrong_labels(self, rows, size):
        return sum(self.model.forward(self.data_collator(rows[start:start + size]), self.state.global_step)
                   for start in range(0, len(rows), size))

    def evaluate(self):
        record("evaluate", step=self.state.global_step)
        self._wrong_labels(self.eval_dataset, self.args.per_device_eval_batch_size)
        bad = plan("bad_eval_at") == self.state.global_step
        self.log({"eval_loss": math.inf if bad else abs(self.model.weight) / 10, "eval_runtime": 1.0})

    def train(self, resume_from_checkpoint=None):
        record("train", checkpoint=resume_from_checkpoint)
        args = self.args
        batches = math.ceil(len(self.train_dataset) / args.per_device_train_batch_size)
        per_epoch = max(1, math.ceil(batches / args.gradient_accumulation_steps))
        self.state.max_steps = args.max_steps if args.max_steps > 0 else args.num_train_epochs * per_epoch
        epochs = math.ceil(self.state.max_steps / per_epoch)
        self.state.global_step = 0
        if resume_from_checkpoint is not None:
            checkpoint = Path(resume_from_checkpoint)
            self.model.load_adapter(checkpoint, "default", is_trainable=True)
            self.momentum = json.loads((checkpoint / "optimizer.pt").read_text())
            max_steps = self.state.max_steps
            self.state = TrainerState.load_from_json(checkpoint / "trainer_state.json")
            self.state.max_steps = max_steps
        if (skipped := plan("resume_at")) is not None:
            self.state.global_step = skipped
        self.callback.on_train_begin(args, self.state, None)

        # As in Trainer, it decides whether to stop only after a step. Resuming from the last step
        # partway through an epoch adds an extra one.
        start, stop = self.state.global_step, False
        for epoch in range(start // per_epoch, epochs):
            for _ in range(start % per_epoch if epoch == start // per_epoch else 0, per_epoch):
                self._step(per_epoch)
                stop = self.state.global_step >= plan("stop_at", self.state.max_steps)
                if stop:
                    break
            if stop:
                break
        # Trainer's final log has an average loss, but no "loss" value.
        self.log({"train_loss": 123.0, "train_runtime": 1.0})

    def _step(self, per_epoch):
        step = self.state.global_step + 1
        self.momentum = self.momentum / 2 + 1 / step
        size = self.args.per_device_train_batch_size * self.args.gradient_accumulation_steps
        start = (step - 1) % per_epoch * size
        wrong = self._wrong_labels(self.train_dataset[start:start + size], self.args.per_device_train_batch_size)
        self.model.weight += self.momentum + wrong
        self.state.global_step, self.state.epoch = step, step / per_epoch
        loss = math.nan if plan("bad_loss_at") == step else 1 / step + self.model.weight / 100
        if not math.isfinite(loss) and self.args.logging_nan_inf_filter:
            # By default, Trainer hides these behind an average of earlier losses.
            loss = 0.5
        last = step >= self.state.max_steps
        # Trainer logs, then evaluates, then saves.
        self.log({"loss": loss, "learning_rate": 0.1, "grad_norm": math.inf if step == 1 else 1.0})
        if self.args.eval_strategy == "steps" and (step % self.args.eval_steps == 0 or last):
            self.evaluate()
        if step % self.args.save_steps == 0 or last:
            self._save(step)
            self.callback.on_save(self.args, self.state, None)
            if plan("change_after_save"):
                (Path(self.args.output_dir) / f"checkpoint-{step}" / "optimizer.pt").write_text("changed")
        if plan("kill_at") == step:
            os.kill(os.getpid(), signal.SIGKILL)
        if plan("wait_at") == step:
            (CONTROL / "step.waiting").touch()
            while not (CONTROL / "continue").exists():
                time.sleep(0.02)

    def _save(self, step):
        output = Path(self.args.output_dir)
        folder = output / f"checkpoint-{step}"
        self.model.save_pretrained(folder)
        self.tokenizer.save_pretrained(folder)
        (folder / "training_args.bin").write_text(f"output_dir: {output}")
        (folder / "optimizer.pt").write_text(json.dumps(self.momentum))
        for name in ("scheduler.pt", "rng_state.pth", *(["scaler.pt"] if self.args.fp16 and not plan("no_scaler") else [])):
            (folder / name).write_text("{}")
        (folder / "trainer_state.json").write_text(json.dumps(vars(self.state)))
        saved = sorted(output.glob("checkpoint-*"), key=lambda path: int(path.name.split("-")[1]))
        for old in saved[:-self.args.save_total_limit]:
            shutil.rmtree(old)
