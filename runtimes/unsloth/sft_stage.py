"""Run one stage of an Unsloth training attempt.

    python -P sft_stage.py {preflight,train,verify} ATTEMPT_FOLDER

The supervisor runs each stage in a new process, with this runtime's Python. Stages send typed
messages to the supervisor. Anything printed, including a traceback, goes to the attempt's
private output. Never put row text, paths, or exception text in a message.

ML libraries are imported only where they're needed. Import Unsloth before transformers and peft.
"""

import hashlib
import io
import json
import math
import os
import shutil
import struct
import sys
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from modelforge.base_snapshot import BaseModelUnavailableError, download_base_snapshot, find_base_snapshot
from modelforge.chat_rendering import (
    IGNORED_LABEL,
    EncodedRow,
    RecipeRefusedError,
    RenderError,
    encode_conversation,
    encode_row,
    prompt_sha256,
    render_chat,
    template_arguments,
)
from modelforge.dataset_contracts import ConversationRow
from modelforge.sft_preflight import pinned_candidate_encoder, prepare_split
from modelforge.training_contracts import (
    SETTING_FIELDS,
    ArtifactFile,
    ConfigIssue,
    DatasetSplit,
    LogLine,
    MetricPoint,
    ModelRecipe,
    Precision,
    ReloadVerification,
    ResolvedSftConfig,
    RunError,
    RuntimeFingerprint,
    SftSettings,
    TrainingMetrics,
)
from modelforge.unsloth_loading import (
    AdapterError,
    load_adapter,
    load_adapter_weights,
    load_base_model,
    load_tokenizer,
    pin_adapter_base,
)
from modelforge.worker_preflight import check_host, check_runtime, stage_runtime_dir
from modelforge.worker_protocol import (
    CHECKPOINTS,
    CONFIG,
    MODEL,
    OUTBOX,
    RUNTIME,
    SPEC,
    START_CHECKPOINT,
    AttemptSpec,
    CheckpointWritten,
    PreflightOutcome,
    StageChannel,
    StageFailed,
    TrainingDone,
    UnsafeFileError,
    VerificationDone,
    open_worker_file,
    read_json_file,
    write_new,
)


RUNTIME_DIR = stage_runtime_dir(__file__)
# Trainer's own output. It's in the outbox, so it's deleted when the attempt is released.
TRAINER_OUTPUT = f"{OUTBOX}/trainer"
TRAINER_STATE = "trainer_state.json"
SCALER = "scaler.pt"
# Resuming doesn't use these. They can contain paths on this machine, and the second is a pickle.
_UNUSED_FILES = ("README.md", "training_args.bin")
# Training saves the prompt check here for verification.
PROMPT_CHECK = f"{OUTBOX}/prompt-check.json"
_PAD_MULTIPLE = 8
_VERIFY_TOKENS = 16
# Keep the pre-existing tiny/smoke Trainer path; large splits use private indexed files.
_IN_MEMORY_SPLIT_BYTES = 2**20
# Fixed examples with no user data, so their tokens are safe to show. Neither is trained on.
_PLAIN_EXAMPLE = {
    "messages": [
        {"role": "user", "content": "Reply with a short greeting."},
        {"role": "assistant", "content": "Hello!"},
    ],
}
_TOOL_EXAMPLE = {
    "messages": [
        {"role": "user", "content": "Where is order 7?"},
        {"role": "assistant", "tool_calls": [
            {"id": "call_7", "name": "lookup_order", "arguments": {"order_id": 7}},
        ]},
        # Tool results stay strings, even when they contain JSON.
        {"role": "tool", "tool_call_id": "call_7", "content": '{"status": "in transit", "city": "Oslo"}'},
        {"role": "assistant", "content": "Order 7 is in transit in Oslo."},
    ],
    "tools": [{
        "name": "lookup_order", "description": "Look up an order",
        "parameters": {"type": "object", "properties": {"order_id": {"type": "integer"}}, "required": ["order_id"]},
    }],
}


class StageError(Exception):
    """A problem with a message that's safe to show."""

    def __init__(self, code: str, message: str, *, retryable: bool):
        super().__init__(message)
        self.error = RunError(code=code, message=message, retryable=retryable)


# ==================== Inputs ====================


def read_rows(folder: Path, files: Sequence[ArtifactFile]) -> Iterator[ConversationRow]:
    """Verify a private snapshot before exposing any row, without buffering an entire source."""
    for file in files:
        with (io.BytesIO() if file.artifact.size_bytes <= _IN_MEMORY_SPLIT_BYTES else tempfile.TemporaryFile(dir=folder)) as snapshot:
            digest = hashlib.sha256()
            size = 0
            try:
                with open_worker_file(folder, file.path) as stream:
                    while block := stream.read(256 * 1024):
                        size += len(block)
                        if size > file.artifact.size_bytes:
                            break
                        digest.update(block)
                        snapshot.write(block)
            except (UnsafeFileError, FileNotFoundError):
                size = -1
            if size != file.artifact.size_bytes or digest.hexdigest() != file.artifact.sha256:
                raise StageError(
                    "dataset_checksum_mismatch", retryable=True,
                    message="The worker's copy of a dataset is missing or damaged. Retry the run to make a new copy.",
                )
            snapshot.seek(0)
            for line in snapshot:
                yield ConversationRow.model_validate_json(line)


class DiskRows(Sequence):
    """Random-access examples and fixed-width offsets in private, automatically unlinked files."""

    def __init__(self, folder: Path, stack: ExitStack):
        self.data = stack.enter_context(tempfile.TemporaryFile(dir=folder))
        self.index = stack.enter_context(tempfile.TemporaryFile(dir=folder))
        self.count = 0

    def append(self, row: EncodedRow) -> None:
        self.index.write(struct.pack("<Q", self.data.tell()))
        self.data.write(json.dumps([row.row_id, row.input_ids, row.labels], separators=(",", ":")).encode() + b"\n")
        self.count += 1

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(self.count))]
        if index < 0:
            index += self.count
        if not 0 <= index < self.count:
            raise IndexError(index)
        self.index.seek(index * 8)
        self.data.seek(struct.unpack("<Q", self.index.read(8))[0])
        row_id, ids, labels = json.loads(self.data.readline())
        return EncodedRow(row_id=row_id, input_ids=tuple(ids), labels=tuple(labels))


def trainer_features(row):
    return {"input_ids": list(row.input_ids), "attention_mask": [1] * len(row.input_ids), "labels": list(row.labels)}


class TrainerRows(Sequence):
    """Map-style, not iterable-style: Trainer still owns ordering, seed, batch size and resume."""

    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [trainer_features(row) for row in self.rows[index]]
        return trainer_features(self.rows[index])


def _splits(spec: AttemptSpec) -> tuple[tuple[DatasetSplit, tuple[ArtifactFile, ...]], ...]:
    splits = (("train", spec.train), ("validation", spec.validation))
    return tuple((split, files) for split, files in splits if files)


def encode_datasets(
    folder: Path, spec: AttemptSpec, tokenizer: Any, *, discard: bool = False, stack: ExitStack | None = None,
) -> tuple[dict[DatasetSplit, Sequence[EncodedRow]], tuple[ConfigIssue, ...]]:
    """Check and encode every row. Preflight and training both use this, so they can't disagree."""
    encoded: dict[DatasetSplit, Sequence[EncodedRow]] = {}
    issues: list[ConfigIssue] = []
    for split, files in _splits(spec):
        use_disk = stack is not None and sum(f.artifact.size_bytes for f in files) > _IN_MEMORY_SPLIT_BYTES
        disk = DiskRows(folder, stack) if use_disk else None
        prepared = prepare_split(
            tokenizer, spec.config.recipe, spec.config.settings.max_seq_length, split, read_rows(folder, files),
            on_encoded=(lambda _: None) if discard else (disk.append if disk is not None else None),
        )
        encoded[split] = disk if disk is not None else prepared.rows
        issues.extend(prepared.issues)
    return encoded, tuple(issues)


def saved_values(folder: Path) -> tuple[ResolvedSftConfig, RuntimeFingerprint]:
    """The values this attempt saved before training. Reading the config also checks its fingerprint."""
    config = ResolvedSftConfig.model_validate_json((folder / CONFIG).read_bytes())
    template_arguments(config.recipe)
    return config, RuntimeFingerprint.model_validate_json((folder / RUNTIME).read_bytes())


def check_same_worker(torch: Any, config: ResolvedSftConfig, runtime: RuntimeFingerprint) -> None:
    """Stop if anything about this worker has changed since preflight."""
    measured = check_runtime(torch, config.recipe, RUNTIME_DIR)
    if measured.issues or (measured.runtime, measured.precision) != (runtime, config.precision):
        raise StageError(
            "worker_incompatible", retryable=True, message="The worker changed after preflight. Retry the run.",
        )


# ==================== Prompt check ====================


def example_row(recipe: ModelRecipe) -> ConversationRow:
    """An example that ends with an answer. If the recipe supports tools, the answer follows a tool result."""
    example = _TOOL_EXAMPLE if recipe.supports_tools else _PLAIN_EXAMPLE
    source = {"source_id": "prompt-check", "line_number": 1}
    return ConversationRow.model_validate_json(json.dumps({"row_id": "prompt-check", "source": source, **example}))


def served_prompt(tokenizer: Any, recipe: ModelRecipe) -> str:
    """The prompt for the example's answer, rendered as it is for inference."""
    row = example_row(recipe)
    return render_chat(tokenizer, recipe, row.messages[:-1], row.tools, add_generation_prompt=True)


def prompt_record(prompt: str, input_ids: Sequence[int]) -> dict[str, Any]:
    return {"prompt_sha256": prompt_sha256(prompt), "input_ids": list(input_ids)}


def trained_prompt(tokenizer: Any, recipe: ModelRecipe) -> dict[str, Any]:
    """The tokens before the example's answer, from the same encoding that's used for training rows.

    Inference encodes the prompt on its own. If it doesn't get these tokens, the model would be
    served something that it wasn't trained on.
    """
    # The same selection as prepare_split, so this check sees the masks that training rows get.
    pinned = pinned_candidate_encoder(recipe)
    try:
        encoded = encode_conversation(tokenizer, recipe, example_row(recipe), pinned or encode_row,
                                      allow_split=pinned is None)[-1]
        prompt = served_prompt(tokenizer, recipe)
    except RenderError:
        raise StageError(
            "config_invalid", retryable=False, message="This recipe can't render the test prompt.",
        ) from None
    # The answer is the last run of tokens that receive loss.
    labels = encoded.labels
    start = max(
        index for index, label in enumerate(labels)
        if label != IGNORED_LABEL and (index == 0 or labels[index - 1] == IGNORED_LABEL))
    trained = prompt_record(prompt, encoded.input_ids[:start])
    if trained != prompt_record(prompt, tokenizer(prompt, add_special_tokens=False)["input_ids"]):
        raise StageError(
            "config_invalid", retryable=False,
            message="This recipe's prompts aren't the same in training and inference, so it can't be used.",
        )
    return trained


def report_prompt(channel: StageChannel, stage: str, record: Mapping[str, Any]) -> None:
    """Record the example's prompt hash and tokens, so different processes can be compared."""
    channel.send(LogLine(
        type="log", stream="system",
        text=f"Prompt check ({stage}): {json.dumps(record, separators=(',', ':'))}",
    ))


# ==================== Preflight ====================


def preflight(folder: Path, spec: AttemptSpec, channel: StageChannel) -> None:
    """Report every worker and dataset problem that can be found. Only this stage uses the network."""
    recipe = spec.config.recipe
    template_arguments(recipe)
    worker_issues = list(check_host())
    if any(issue.code == "unsupported_platform" for issue in worker_issues):
        # The runtime can't be installed here, so nothing else can be checked.
        channel.send(PreflightOutcome(worker_issues=tuple(worker_issues)))
        return
    runtime: RuntimeFingerprint | None = None
    precision: Precision | None = None
    if not worker_issues:
        import torch

        measured = check_runtime(torch, recipe, RUNTIME_DIR)
        worker_issues.extend(measured.issues)
        runtime, precision = measured.runtime, measured.precision

    dataset_issues: tuple[ConfigIssue, ...] = ()
    try:
        if recipe.recipe_id.startswith("local-hf-") and worker_issues:
            channel.send(PreflightOutcome(worker_issues=tuple(worker_issues)))
            return
        snapshot = find_base_snapshot(recipe) if recipe.recipe_id.startswith("local-hf-") else download_base_snapshot(recipe)
        tokenizer = load_tokenizer(snapshot, recipe)
        _, dataset_issues = encode_datasets(folder, spec, tokenizer, discard=True)
    except BaseModelUnavailableError:
        # If the worker has problems too, report those first. The download can be tried again later.
        if not worker_issues:
            raise
    channel.send(PreflightOutcome(
        worker_issues=tuple(worker_issues), dataset_issues=dataset_issues, runtime=runtime, precision=precision,
    ))


# ==================== Training ====================


def total_steps(settings: SftSettings, rows: int) -> int:
    """How many optimizer steps the whole run has, counted the same way as Trainer."""
    if settings.max_steps is not None:
        return settings.max_steps
    batches = math.ceil(rows / settings.per_device_batch_size)
    return settings.epochs * max(1, math.ceil(batches / settings.gradient_accumulation_steps))


def last_value(history: Sequence[Mapping[str, Any]], step: int, name: str) -> float | None:
    """The last value Trainer logged at this step. A resumed run's history includes earlier attempts."""
    return next((entry[name] for entry in reversed(history) if entry.get("step") == step and name in entry), None)


def build_trainer(
    config: ResolvedSftConfig, model: Any, tokenizer: Any,
    rows: Mapping[DatasetSplit, Sequence[EncodedRow]], output: Path, callback: Any,
) -> Any:
    from unsloth import FastLanguageModel
    from datasets import Dataset
    from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments

    settings = config.settings
    model = FastLanguageModel.get_peft_model(
        model, r=settings.lora_r, lora_alpha=settings.lora_alpha, lora_dropout=settings.lora_dropout,
        target_modules=list(config.recipe.lora_target_modules), bias="none",
        use_gradient_checkpointing="unsloth", random_state=settings.seed, max_seq_length=settings.max_seq_length,
    )

    def dataset(split: DatasetSplit) -> Any:
        if isinstance(rows[split], DiskRows):
            return TrainerRows(rows[split])
        return Dataset.from_list([trainer_features(row) for row in rows[split]])

    arguments = TrainingArguments(
        output_dir=str(output),
        max_steps=settings.max_steps if settings.max_steps is not None else -1,
        num_train_epochs=settings.epochs if settings.epochs is not None else 1,
        per_device_train_batch_size=settings.per_device_batch_size,
        per_device_eval_batch_size=settings.per_device_batch_size,
        gradient_accumulation_steps=settings.gradient_accumulation_steps,
        learning_rate=settings.learning_rate, warmup_steps=settings.warmup_steps,
        lr_scheduler_type="linear", weight_decay=0.0, optim="adamw_8bit",
        # By default, Trainer logs an average of earlier losses in place of a NaN or infinite one.
        logging_strategy="steps", logging_steps=1, logging_nan_inf_filter=False,
        eval_strategy="steps" if settings.eval_every_steps is not None else "no",
        eval_steps=settings.eval_every_steps,
        save_strategy="steps", save_steps=settings.save_every_steps, save_total_limit=settings.keep_checkpoints,
        bf16=config.precision == "bf16", fp16=config.precision == "fp16",
        seed=settings.seed, data_seed=settings.seed,
        report_to="none", disable_tqdm=True, remove_unused_columns=False,
        # A stage must not leave other processes running.
        dataloader_num_workers=0,
    )
    return Trainer(
        model=model, args=arguments, train_dataset=dataset("train"),
        eval_dataset=dataset("validation") if "validation" in rows else None,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer, padding=True, label_pad_token_id=IGNORED_LABEL,
            # Unsloth cuts inputs that are longer than the limit, but not their labels. Its loss
            # doesn't compare their lengths, so it could use the wrong labels without an error.
            # If the limit isn't a multiple of this number, rounding up could go past it.
            pad_to_multiple_of=_PAD_MULTIPLE if settings.max_seq_length % _PAD_MULTIPLE == 0 else None,
        ),
        processing_class=tokenizer, callbacks=[callback],
    )


def _same_rows(dataset: Any, rows: Sequence[EncodedRow]) -> bool:
    return len(dataset) == len(rows) and all(
        tuple(item["input_ids"]) == row.input_ids and tuple(item["labels"]) == row.labels
        for item, row in zip(dataset, rows, strict=True)
    )


def _batches_fit(trainer: Any, limit: int) -> bool:
    """Pad the longest row in each dataset, and check that its batch fits with matching labels.

    Every other batch is the same length or shorter.
    """
    for dataset in (trainer.train_dataset, trainer.eval_dataset):
        # If a dataset should have rows but doesn't, the row comparison reports it.
        if dataset is not None and len(dataset) > 0:
            batch = trainer.data_collator([max(dataset, key=lambda item: len(item["input_ids"]))])
            length = batch["input_ids"].shape[1]
            if length > limit or {batch[name].shape[1] for name in ("attention_mask", "labels")} != {length}:
                return False
    return True


def _observed_lora_targets(model: Any, configured: Any, requested: Sequence[str]) -> list[str]:
    if not isinstance(configured, str):
        return sorted(configured)
    # Unsloth may turn an explicit list into a scoped PEFT regex. Check the
    # actual default adapter attachments, not the regex's string representation.
    matches = lambda path, target: path == target or path.endswith("." + target)
    expected_paths = set()
    attached_paths = set()
    found_targets = set()
    for path, module in model.named_modules():
        for target in requested:
            if matches(path, target):
                expected_paths.add(path)
                found_targets.add(target)
        if "default" in getattr(module, "lora_A", ()):
            attached_paths.add(path)
    if found_targets == set(requested) and expected_paths == attached_paths:
        return sorted(found_targets)
    return []


def changed_settings(
    config: ResolvedSftConfig, trainer: Any, rows: Mapping[DatasetSplit, Sequence[EncodedRow]],
) -> list[str]:
    """Read every setting back from the live trainer, and return the ones that don't match the config."""
    settings, arguments, model = config.settings, trainer.args, trainer.model
    lora = model.peft_config["default"]
    # Packing would join rows. Another loss target would change their labels.
    same_rows = _same_rows(trainer.train_dataset, rows["train"]) and (
        "validation" not in rows or _same_rows(trainer.eval_dataset, rows["validation"]))
    observed = {
        "epochs": arguments.num_train_epochs if arguments.max_steps <= 0 else None,
        "max_steps": arguments.max_steps if arguments.max_steps > 0 else None,
        "learning_rate": arguments.learning_rate,
        "per_device_batch_size": arguments.per_device_train_batch_size,
        "gradient_accumulation_steps": arguments.gradient_accumulation_steps,
        "warmup_steps": arguments.warmup_steps,
        "lora_r": lora.r,
        "lora_alpha": lora.lora_alpha,
        "lora_dropout": lora.lora_dropout,
        "quantization": "4bit" if getattr(model, "is_loaded_in_4bit", False) else "none",
        "max_seq_length": (
            getattr(model, "max_seq_length", None) if _batches_fit(trainer, settings.max_seq_length) else None
        ),
        "seed": arguments.seed if arguments.seed == arguments.data_seed else None,
        "loss_target": "assistant_only" if same_rows else None,
        "packing": not same_rows,
        "eval_every_steps": arguments.eval_steps if arguments.eval_strategy == "steps" else None,
        "save_every_steps": arguments.save_steps if arguments.save_strategy == "steps" else None,
        "keep_checkpoints": arguments.save_total_limit,
        "precision": "bf16" if arguments.bf16 else "fp16" if arguments.fp16 else None,
        "lora_target_modules": _observed_lora_targets(model, lora.target_modules, config.recipe.lora_target_modules),
        "effective_batch_size": (
            arguments.per_device_train_batch_size * arguments.gradient_accumulation_steps * max(1, arguments.n_gpu)
        ),
        "logging_nan_inf_filter": arguments.logging_nan_inf_filter,
    }
    expected = {
        **{name: getattr(settings, name) for name in SETTING_FIELDS},
        "precision": config.precision,
        "lora_target_modules": sorted(config.recipe.lora_target_modules),
        "effective_batch_size": config.effective_batch_size,
        "logging_nan_inf_filter": False,
    }
    # A setting that isn't read back counts as changed.
    return sorted(name for name in expected if name not in observed or observed[name] != expected[name])


def make_callback(
    torch: Any, folder: Path, config: ResolvedSftConfig, start_step: int, channel: StageChannel,
) -> Any:
    from transformers import TrainerCallback

    class Reporter(TrainerCallback):
        """Send progress and finished checkpoints to the supervisor."""

        def on_train_begin(self, args, state, control, **kwargs):
            if state.global_step != start_step:
                raise StageError(
                    "checkpoint_incompatible", retryable=True,
                    message=(
                        f"Training would continue from step {state.global_step} instead of step {start_step}. "
                        "Choose another checkpoint or start from the beginning."
                    ),
                )

        def on_log(self, args, state, control, logs=None, **kwargs):
            values = {name: logs[name] for name in ("loss", "eval_loss") if name in (logs or {})}
            if not values:
                return
            if not all(math.isfinite(value) for value in values.values()):
                # Trainer logs before it saves, so this step never becomes a checkpoint.
                raise StageError(
                    "non_finite_loss", retryable=False,
                    message=(
                        f"The loss at step {state.global_step} isn't a finite number. "
                        "Check the dataset or lower the learning rate, then start a new run."
                    ),
                )
            # With fp16, the gradient norm can be infinite for a few steps while the scaler adjusts.
            values.update({
                name: logs[name] for name in ("learning_rate", "grad_norm")
                if name in logs and math.isfinite(logs[name])
            })
            channel.send(MetricPoint(
                type="metric", step=state.global_step, epoch=state.epoch or 0.0,
                peak_vram_mib=torch.cuda.max_memory_reserved() // 2**20 or None, **values,
            ))

        def on_save(self, args, state, control, **kwargs):
            # Trainer calls this after it has written every file and deleted its old checkpoints.
            save_checkpoint(
                Path(args.output_dir) / f"checkpoint-{state.global_step}", folder, config, state.global_step)
            channel.send(CheckpointWritten(global_step=state.global_step))

    return Reporter()


def check_scaler(checkpoint: Path, config: ResolvedSftConfig) -> None:
    """Without this file, Trainer resumes fp16 training with a new gradient scaler and no error."""
    if config.precision == "fp16" and not (checkpoint / SCALER).is_file():
        raise StageError(
            "checkpoint_invalid", retryable=True,
            message="This checkpoint doesn't have the state that fp16 training needs to resume.",
        )


def save_checkpoint(source: Path, folder: Path, config: ResolvedSftConfig, step: int) -> None:
    """Copy a finished checkpoint to the outbox. Nothing changes the copy after this."""
    target = folder / OUTBOX / CHECKPOINTS / str(step)
    # This copies the files, so Trainer can delete its own checkpoint later.
    shutil.copytree(source, target, ignore=shutil.ignore_patterns(*_UNUSED_FILES))
    check_scaler(target, config)
    pin_adapter_base(target, config.recipe.base_model)


def train(folder: Path, spec: AttemptSpec, channel: StageChannel) -> None:
    with ExitStack() as stack:
        _train(folder, spec, channel, stack)


def _train(folder: Path, spec: AttemptSpec, channel: StageChannel, stack: ExitStack) -> None:
    import unsloth  # noqa: F401  Import this before transformers and peft.
    import torch

    config, runtime = saved_values(folder)
    check_same_worker(torch, config, runtime)
    snapshot = find_base_snapshot(config.recipe)
    tokenizer = load_tokenizer(snapshot, config.recipe)
    # Check this before loading the model. Verification must get exactly the same prompt.
    record = trained_prompt(tokenizer, config.recipe)
    write_new(folder / PROMPT_CHECK, json.dumps(record).encode("utf-8"))
    report_prompt(channel, "train", record)
    rows, issues = encode_datasets(folder, spec.model_copy(update={"config": config}), tokenizer, stack=stack)
    if issues:
        raise StageError(
            "dataset_incompatible", retryable=False,
            message="The dataset can't be used with this recipe, although it passed preflight. Start a new run.",
        )
    steps = total_steps(config.settings, len(rows["train"]))
    start = spec.start_checkpoint
    start_step = start.global_step if start is not None else 0

    torch.cuda.reset_peak_memory_stats()
    trainer = build_trainer(
        config, load_base_model(config, snapshot, max_seq_length=config.settings.max_seq_length),
        tokenizer, rows, folder / TRAINER_OUTPUT, make_callback(torch, folder, config, start_step, channel),
    )
    if changed := changed_settings(config, trainer, rows):
        raise StageError(
            "settings_not_applied", retryable=False,
            message=f"These settings didn't reach the trainer: {', '.join(changed)}.",
        )

    checkpoint = folder / START_CHECKPOINT
    if start is not None:
        check_scaler(checkpoint, config)
        try:
            load_adapter_weights(trainer.model, checkpoint)
        except AdapterError:
            raise StageError(
                "checkpoint_incompatible", retryable=True,
                message="This checkpoint's adapter doesn't match the model. Choose another checkpoint.",
            ) from None
        channel.send(LogLine(type="log", stream="system", text=f"Resuming from step {start_step} of {steps}."))
    if start_step >= steps:
        # Trainer checks whether to stop only after a step. If this step is partway through an
        # epoch, calling train() would add an extra one. The checkpoint already has the final adapter.
        from transformers import TrainerState

        trainer.state = TrainerState.load_from_json(str(checkpoint / TRAINER_STATE))
    else:
        trainer.train(resume_from_checkpoint=str(checkpoint) if start is not None else None)
    if trainer.state.global_step != steps:
        raise StageError(
            "runtime_error", retryable=True,
            message=f"Training ended at step {trainer.state.global_step} instead of step {steps}. Retry the run.",
        )

    final_eval_loss = None
    if "validation" in rows:
        if last_value(trainer.state.log_history, steps, "eval_loss") is None:
            trainer.evaluate()
        final_eval_loss = last_value(trainer.state.log_history, steps, "eval_loss")
    # Use the log, because Trainer's own average covers only the steps since the last resume.
    final_train_loss = last_value(trainer.state.log_history, steps, "loss")
    if final_train_loss is None or (final_eval_loss is None) != ("validation" not in rows):
        raise StageError(
            "runtime_error", retryable=True, message="Training finished without its final losses. Retry the run.",
        )
    save_model(trainer.model, tokenizer, folder / OUTBOX / MODEL, config)
    channel.send(TrainingDone(metrics=TrainingMetrics(
        global_steps=steps, supervised_tokens=sum(row.supervised_tokens for row in rows["train"]),
        final_train_loss=final_train_loss, final_eval_loss=final_eval_loss,
        peak_vram_mib=torch.cuda.max_memory_reserved() // 2**20 or None,
    )))


def save_model(model: Any, tokenizer: Any, target: Path, config: ResolvedSftConfig) -> None:
    """Save the final adapter and tokenizer, without training state or paths on this machine."""
    model.save_pretrained(str(target))
    tokenizer.save_pretrained(str(target))
    for name in _UNUSED_FILES:
        (target / name).unlink(missing_ok=True)
    pin_adapter_base(target, config.recipe.base_model)


# ==================== Verification ====================


def verify(folder: Path, spec: AttemptSpec | None, channel: StageChannel, *, rebuild_prompt_check: bool = False) -> None:
    """Load the saved adapter on the pinned base model in this new process, then generate from it."""
    from unsloth import FastLanguageModel  # Import this before transformers and peft.
    import torch

    def failed(message: str) -> StageError:
        return StageError("artifact_invalid", message, retryable=False)

    config, runtime = saved_values(folder)
    check_same_worker(torch, config, runtime)
    recipe, saved = config.recipe, folder / OUTBOX / MODEL
    snapshot = find_base_snapshot(recipe)
    try:
        tokenizer = load_tokenizer(saved, recipe)
    except (OSError, ValueError):
        # RecipeRefusedError is a ValueError. Here, it means the saved template has changed.
        raise failed("The saved tokenizer can't be loaded, or its chat template changed.") from None
    # The worker has the training record. An export can replay the training-side encoding
    # from the saved tokenizer, then check the resulting inference hashes against publication.
    if rebuild_prompt_check:
        expected = json.dumps(trained_prompt(tokenizer, recipe)).encode("utf-8")
    else:
        expected = read_json_file(folder, PROMPT_CHECK)
    prompt = served_prompt(tokenizer, recipe)
    inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
    record = prompt_record(prompt, inputs["input_ids"][0].tolist())
    report_prompt(channel, "verify", record)
    if expected != json.dumps(record).encode("utf-8"):
        raise failed("The saved tokenizer doesn't encode the test prompt in the same way as training did.")

    # The test prompt can be longer than the training limit. Unsloth would cut it without an
    # error, and the result would still include the whole prompt.
    needed = len(record["input_ids"]) + _VERIFY_TOKENS
    model = load_base_model(config, snapshot, max_seq_length=max(config.settings.max_seq_length, needed))
    try:
        model = load_adapter(model, saved)
    except AdapterError:
        raise failed("The saved adapter doesn't load completely on the base model.") from None
    FastLanguageModel.for_inference(model)
    if getattr(model, "max_seq_length", 0) < needed:
        raise StageError(
            "settings_not_applied", retryable=False,
            message="The model was loaded without enough room for the test prompt and reply, so it wasn't verified.",
        )

    inputs = inputs.to("cuda")
    with torch.no_grad():
        result = model.generate(
            **inputs, max_new_tokens=_VERIFY_TOKENS, do_sample=False, temperature=None, top_p=None,
            pad_token_id=tokenizer.pad_token_id, return_dict_in_generate=True, output_logits=True,
        )
    generated = result.sequences[0, inputs["input_ids"].shape[1]:]
    if len(generated) == 0 or (recipe.recipe_id.startswith("local-hf-") and not tokenizer.decode(
        generated, skip_special_tokens=True, clean_up_tokenization_spaces=False,
    ).strip()):
        raise failed("The saved model didn't generate any text.")
    if not result.logits or not all(bool(torch.isfinite(scores).all()) for scores in result.logits):
        raise failed("The saved model's output has values that aren't finite numbers.")
    channel.send(VerificationDone(verification=ReloadVerification(
        verified_at=datetime.now(UTC), method="clean_reload_generate", passed=True,
        prompt_sha256=prompt_sha256(prompt), output_sha256=prompt_sha256(tokenizer.decode(generated)),
    )))


# ==================== Process ====================


STAGES: Mapping[str, Callable[[Path, AttemptSpec, StageChannel], None]] = {
    "preflight": preflight, "train": train, "verify": verify,
}


def _is_out_of_memory(error: BaseException) -> bool:
    # If torch was never imported, this can't be a GPU error.
    torch = sys.modules.get("torch")
    return torch is not None and isinstance(error, torch.OutOfMemoryError)


def main(arguments: Sequence[str]) -> int:
    if len(arguments) != 2 or arguments[0] not in STAGES:
        print("Usage: python -P sft_stage.py {preflight,train,verify} ATTEMPT_FOLDER", file=sys.stderr)
        return 2
    # Jobs share one GPU lock, so use one GPU. With more, Trainer would also use larger batches.
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    folder = Path(arguments[1])
    spec = AttemptSpec.model_validate_json((folder / SPEC).read_bytes())
    channel = StageChannel()
    try:
        STAGES[arguments[0]](folder, spec, channel)
    except (StageError, RecipeRefusedError, BaseModelUnavailableError) as problem:
        channel.send(StageFailed(error=problem.error))
        return 1
    except Exception as error:
        if not _is_out_of_memory(error):
            # The traceback goes to the attempt's private output. The supervisor reports a crash,
            # which can be retried from a checkpoint.
            raise
        channel.send(StageFailed(error=RunError(
            code="out_of_memory", retryable=False,
            message="The GPU ran out of memory. Use a smaller batch size or sequence length, then start a new run.",
        )))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
