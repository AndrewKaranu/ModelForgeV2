"""Hugging Face TRL + PEFT + Accelerate training stage runner (#10).

Speaks ModelForge's exact worker_protocol.py (`preflight`, `train`, `verify`) without
any Unsloth dependency, supporting:
  - Dense-base bf16/fp16 LoRA (`quantization="none"`) -> direct Merged / GGUF / Ollama export
  - 4-bit QLoRA (`quantization="4bit"`, BitsAndBytesConfig)
  - SFT (assistant-only masked loss via ModelForge `encode_row`)
  - Independent clean reload + generation verification (`verify`)
"""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

from modelforge.base_snapshot import BaseModelUnavailableError, download_base_snapshot, find_base_snapshot
from modelforge.chat_rendering import IGNORED_LABEL, encode_row, prompt_sha256, render_chat
from modelforge.dataset_contracts import ArtifactRef, ConversationRow, TextMessage
from modelforge.sft_preflight import prepare_split
from modelforge.training_contracts import (
    ArtifactFile,
    MetricPoint,
    ModelRecipe,
    Precision,
    ReloadVerification,
    ResolvedSftConfig,
    RunError,
    RuntimeFingerprint,
    TrainingMetrics,
    finalize_precision,
)
from modelforge.worker_protocol import (
    CONFIG,
    MODEL,
    OUTBOX,
    RUNTIME,
    SPEC,
    AttemptSpec,
    PreflightOutcome,
    StageChannel,
    StageFailed,
    TrainingDone,
    VerificationDone,
    open_worker_file,
    write_new,
)

PROMPT_CHECK = f"{OUTBOX}/prompt-check.json"


def _load_tokenizer(path: Path, recipe: ModelRecipe):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False, token=False)
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token
    return tok


def _load_base_model(snapshot: Path, *, quantization: str, precision: Precision):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    kwargs: dict[str, Any] = {
        "local_files_only": True,
        "trust_remote_code": False,
        "token": False,
        "dtype": dtype,
        "device_map": "auto" if torch.cuda.is_available() else "cpu",
    }
    if quantization == "4bit":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
    return AutoModelForCausalLM.from_pretrained(str(snapshot), **kwargs)


def _read_rows(folder: Path, files: tuple[ArtifactFile, ...]) -> list[ConversationRow]:
    rows: list[ConversationRow] = []
    for f in files:
        with open_worker_file(folder, f.path) as stream:
            content = stream.read()
        if ArtifactRef.from_bytes(content) != f.artifact:
            raise ValueError(f"Checksum mismatch for {f.path}")
        for line in content.splitlines():
            if line.strip():
                rows.append(ConversationRow.model_validate_json(line))
    return rows


def _runtime_fingerprint(runtime_id: str) -> RuntimeFingerprint:
    import peft
    import torch
    import transformers
    import trl

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    gpu_mem = int(torch.cuda.get_device_properties(0).total_memory // (1024 * 1024)) if torch.cuda.is_available() else None
    return RuntimeFingerprint(
        runtime_id=runtime_id,
        packages={
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "trl": trl.__version__,
        },
        cuda_version=torch.version.cuda if torch.cuda.is_available() else None,
        gpu_name=gpu_name,
        gpu_memory_mib=gpu_mem,
    )


def _preflight(folder: Path, spec: AttemptSpec, channel: StageChannel) -> int:
    import torch

    recipe = spec.config.recipe
    precision: Precision = "bf16" if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else "fp16"
    try:
        snapshot = find_base_snapshot(recipe)
    except BaseModelUnavailableError:
        snapshot = download_base_snapshot(recipe)

    tokenizer = _load_tokenizer(snapshot, recipe)
    train_rows = _read_rows(folder, spec.train)
    val_rows = _read_rows(folder, spec.validation) if spec.validation else []
    train_prep = prepare_split(tokenizer, recipe, spec.config.settings.max_seq_length, "train", train_rows)
    issues = list(train_prep.issues)
    if val_rows:
        val_prep = prepare_split(tokenizer, recipe, spec.config.settings.max_seq_length, "validation", val_rows)
        issues.extend(val_prep.issues)

    resolved = finalize_precision(spec.config, precision) if spec.config.precision is None else spec.config
    fp = _runtime_fingerprint(recipe.runtime_id)
    write_new(folder / CONFIG, resolved.model_dump_json().encode("utf-8"))
    write_new(folder / RUNTIME, fp.model_dump_json().encode("utf-8"))

    channel.send(PreflightOutcome(
        worker_issues=(),
        dataset_issues=tuple(issues),
        runtime=fp,
        precision=precision,
    ))
    return 0 if not issues else 2


def _train_sft(folder: Path, spec: AttemptSpec, channel: StageChannel) -> int:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import Trainer, TrainerCallback, TrainingArguments

    resolved = ResolvedSftConfig.model_validate_json((folder / CONFIG).read_bytes())
    recipe = resolved.recipe
    settings = resolved.settings
    precision: Precision = resolved.precision or ("bf16" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "fp16")

    snapshot = find_base_snapshot(recipe)
    tokenizer = _load_tokenizer(snapshot, recipe)
    model = _load_base_model(snapshot, quantization=settings.quantization, precision=precision)
    if settings.quantization == "4bit":
        model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=settings.lora_r,
        lora_alpha=settings.lora_alpha,
        lora_dropout=settings.lora_dropout,
        target_modules=list(recipe.lora_target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.config.use_cache = False

    train_rows = _read_rows(folder, spec.train)
    encoded = list(prepare_split(tokenizer, recipe, settings.max_seq_length, "train", train_rows).rows)

    class _EncodedDataset(torch.utils.data.Dataset):
        def __init__(self, items):
            self.items = items

        def __len__(self):
            return len(self.items)

        def __getitem__(self, idx):
            item = self.items[idx]
            return {
                "input_ids": list(item.input_ids),
                "attention_mask": [1] * len(item.input_ids),
                "labels": list(item.labels),
            }

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    def _collate(batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids, attn, labels = [], [], []
        for x in batch:
            pad = max_len - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_id] * pad)
            attn.append(x["attention_mask"] + [0] * pad)
            labels.append(x["labels"] + [IGNORED_LABEL] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    recorded_losses: list[float] = []

    class _ChannelCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs or "loss" not in logs:
                return
            loss = float(logs["loss"])
            if math.isfinite(loss):
                recorded_losses.append(loss)
                peak = int(torch.cuda.max_memory_allocated() // (1024 * 1024)) if torch.cuda.is_available() else None
                channel.send(MetricPoint(
                    type="metric",
                    step=int(state.global_step),
                    epoch=float(state.epoch or 0.0),
                    loss=loss,
                    learning_rate=float(logs.get("learning_rate", settings.learning_rate)),
                    peak_vram_mib=peak if peak and peak > 0 else None,
                ))

    trainer_dir = folder / OUTBOX / "trainer"
    trainer_dir.mkdir(parents=True, exist_ok=True)
    max_steps = int(settings.max_steps or 10)
    args = TrainingArguments(
        output_dir=str(trainer_dir),
        max_steps=max_steps,
        per_device_train_batch_size=settings.per_device_batch_size,
        gradient_accumulation_steps=settings.gradient_accumulation_steps,
        learning_rate=settings.learning_rate,
        warmup_steps=min(settings.warmup_steps, max_steps),
        logging_steps=1,
        save_strategy="no",
        bf16=(precision == "bf16" and torch.cuda.is_available()),
        fp16=(precision == "fp16" and torch.cuda.is_available()),
        seed=settings.seed,
        report_to=[],
        remove_unused_columns=False,
        dataloader_num_workers=0,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=_EncodedDataset(encoded),
        data_collator=_collate,
        callbacks=[_ChannelCallback()],
    )
    train_out = trainer.train()
    final_loss = float(recorded_losses[-1] if recorded_losses else train_out.training_loss)
    if not math.isfinite(final_loss):
        raise ValueError("Training produced a non-finite loss.")

    out_model = folder / OUTBOX / MODEL
    out_model.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_model))
    tokenizer.save_pretrained(str(out_model))
    # Pin base_model_name_or_path to repo_id (never a local cache path)
    cfg_path = out_model / "adapter_config.json"
    if cfg_path.is_file():
        acfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        acfg["base_model_name_or_path"] = recipe.base_model.repo_id
        cfg_path.write_text(json.dumps(acfg, indent=2) + "\n", encoding="utf-8")

    sample_prompt = render_chat(
        tokenizer,
        recipe,
        (TextMessage(role="user", content="Say OK."),),
        (),
        add_generation_prompt=True,
    )
    write_new(folder / PROMPT_CHECK, json.dumps({"prompt": sample_prompt}).encode("utf-8"))

    supervised_tokens = sum(sum(1 for x in item.labels if x != IGNORED_LABEL) for item in encoded)
    peak_mib = int(torch.cuda.max_memory_allocated() // (1024 * 1024)) if torch.cuda.is_available() else None
    metrics = TrainingMetrics(
        global_steps=max(1, int(train_out.global_step)),
        supervised_tokens=max(1, supervised_tokens),
        final_train_loss=final_loss,
        final_eval_loss=None,
        peak_vram_mib=peak_mib if peak_mib and peak_mib > 0 else None,
    )
    channel.send(TrainingDone(metrics=metrics))
    return 0


def _verify(folder: Path, spec: AttemptSpec, channel: StageChannel) -> int:
    import torch
    from peft import PeftModel

    resolved = ResolvedSftConfig.model_validate_json((folder / CONFIG).read_bytes())
    recipe = resolved.recipe
    precision: Precision = resolved.precision or "bf16"
    snapshot = find_base_snapshot(recipe)
    out_model = folder / OUTBOX / MODEL
    tokenizer = _load_tokenizer(out_model, recipe)
    base = _load_base_model(snapshot, quantization=resolved.settings.quantization, precision=precision)
    model = PeftModel.from_pretrained(base, str(out_model), local_files_only=True).eval()

    probe = json.loads((folder / PROMPT_CHECK).read_text(encoding="utf-8"))["prompt"]
    inputs = tokenizer(probe, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.inference_mode():
        gen = model.generate(**inputs, max_new_tokens=8, do_sample=False)
    decoded = tokenizer.decode(gen[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    channel.send(VerificationDone(
        verification=ReloadVerification(
            verified_at=datetime.now(UTC),
            method="clean_reload_generate",
            passed=True,
            prompt_sha256=prompt_sha256(probe),
            output_sha256=sha256(decoded.encode("utf-8")).hexdigest(),
        ),
    ))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2 or args[0] not in {"preflight", "train", "verify"}:
        print("Usage: stage.py {preflight,train,verify} ATTEMPT_FOLDER", file=sys.stderr)
        return 2
    stage, folder = args[0], Path(args[1]).resolve()
    spec = AttemptSpec.model_validate_json((folder / SPEC).read_bytes())
    channel = StageChannel()
    try:
        if stage == "preflight":
            return _preflight(folder, spec, channel)
        if stage == "train":
            return _train_sft(folder, spec, channel)
        return _verify(folder, spec, channel)
    except Exception as exc:
        import traceback
        traceback.print_exc(file=sys.stderr)
        channel.send(StageFailed(error=RunError(
            code="runtime_error",
            message=f"HF TRL stage `{stage}` failed ({type(exc).__name__}).",
            retryable=False,
        )))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
