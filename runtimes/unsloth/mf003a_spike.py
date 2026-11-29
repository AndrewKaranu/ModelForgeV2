"""MF-003a Unsloth compatibility spike.

Run from runtimes/unsloth inside the pinned runtime on a Linux NVIDIA worker:

    uv run --locked python mf003a_spike.py prepare     # CPU: fixture rows + dataset manifests
    uv run --locked python mf003a_spike.py inspect     # tokenizer: template, masks, recipe draft
    uv run --locked python mf003a_spike.py train       # GPU: run A, checkpoints every 10 steps
    uv run --locked python mf003a_spike.py resume      # GPU: run B resumes run A at step 20
    uv run --locked python mf003a_spike.py reload      # GPU: fresh-process adapter reload + generate
    uv run --locked python mf003a_spike.py manifests   # checksum real files into MF-002c manifests
    uv run --locked python mf003a_spike.py probe       # GPU: peak VRAM at full sequence length

Evidence is written to out/evidence. Model weights stay in out/ and are not committed.
"""

import argparse
import hashlib
import json
import platform
import random
import subprocess
import sys
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from modelforge.dataset_contracts import (
    ArtifactRef,
    ConversationRow,
    DatasetManifest,
)
from modelforge.training_contracts import (
    ArtifactFile,
    CheckpointManifest,
    DatasetVersionRef,
    ModelArtifactManifest,
    ModelRecipe,
    ResolvedSftConfig,
    RuntimeFingerprint,
    SftRequest,
    can_resume,
    finalize_precision,
    resolve_sft_request,
)

HERE = Path(__file__).resolve().parent
FIXTURES = HERE / "fixtures"
RECIPES = HERE / "recipes"
OUT = HERE / "out"
EVIDENCE = OUT / "evidence"

BASE_REPO = "unsloth/Llama-3.2-1B-Instruct-bnb-4bit"
BASE_REVISION = "fcecd050a91025151bbf518e41a5577c356efdce"
RECIPE_ID = "llama-3.2-1b-instruct-qlora"
# Recipe version 1 was saved before recipes had chat_template_kwargs. Its GPU run passed these
# arguments from a constant, so its saved config has none. See template_arguments().
V1_TEMPLATE_SHA256 = "5816fce10444e03c2e9ee1ef8a4a1ea61ae7e69e438613f3b17b69d0426223a4"
V1_TEMPLATE_KWARGS = {"date_string": "26 Jul 2024"}
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
CREATED_AT = "2026-11-28T00:00:00+00:00"
RUNTIME_PACKAGES = (
    "unsloth", "unsloth_zoo", "torch", "transformers", "trl", "peft",
    "bitsandbytes", "datasets", "accelerate", "xformers", "triton",
)
SYSTEM = "You log customer support tickets as compact JSON with order, city, and issue."
CITIES = ["Lisbon", "Oslo", "Nairobi", "Toronto", "Kyoto", "Lima", "Accra", "Prague", "Perth", "Quito"]
ISSUES = {
    "damaged": "arrived damaged",
    "missing": "never arrived",
    "late": "is running late",
    "wrong_item": "contained the wrong item",
}
LOOKUP_TOOL = {
    "name": "lookup_order",
    "description": "Look up the shipping status of an order",
    "parameters": {
        "type": "object",
        "properties": {"order_id": {"type": "integer", "description": "Order number"}},
        "required": ["order_id"],
    },
}


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ==================== prepare: fixture rows and dataset manifests ====================


def ticket(rng: random.Random, used: set[int]) -> tuple[int, str, str]:
    while (order := rng.randint(100, 9999)) in used:
        pass
    used.add(order)
    return order, rng.choice(CITIES), rng.choice(list(ISSUES))


def answer(order: int, city: str, issue: str) -> str:
    return json.dumps({"order": order, "city": city, "issue": issue})


def make_messages(rng: random.Random, kind: str, used: set[int]) -> tuple[list[dict], list[dict]]:
    order, city, issue = ticket(rng, used)
    ask = f"Order {order} shipped to {city} {ISSUES[issue]}. Please log it."
    if kind == "single":
        return [{"role": "user", "content": ask}, {"role": "assistant", "content": answer(order, city, issue)}], []
    if kind == "system":
        return [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": ask},
            {"role": "assistant", "content": answer(order, city, issue)},
        ], []
    if kind == "multi":
        order2, city2, issue2 = ticket(rng, used)
        return [
            {"role": "user", "content": ask},
            {"role": "assistant", "content": answer(order, city, issue)},
            {"role": "user", "content": f"Also order {order2} to {city2} {ISSUES[issue2]}."},
            {"role": "assistant", "content": answer(order2, city2, issue2)},
        ], []
    status = rng.choice(["in transit", "delivered", "held at customs"])
    return [
        {"role": "user", "content": f"Where is order {order}?"},
        {"role": "assistant", "tool_calls": [
            {"id": f"call_{order}", "type": "function",
             "function": {"name": "lookup_order", "arguments": json.dumps({"order_id": order})}},
        ]},
        {"role": "tool", "tool_call_id": f"call_{order}", "content": json.dumps({"status": status, "city": city})},
        {"role": "assistant", "content": f"Order {order} is {status} in {city}."},
    ], [{"type": "function", "function": LOOKUP_TOOL}]


def build_split(name: str, seed: int, count: int, used: set[int]) -> tuple[bytes, bytes, int]:
    """Return (messages_jsonl source bytes, canonical ConversationRow shard bytes, row count)."""
    rng = random.Random(seed)
    kinds = ["single", "system", "multi", "tool"]
    source_lines, shard_lines = [], []
    for index in range(count):
        messages, tools = make_messages(rng, kinds[index % len(kinds)], used)
        source = {"messages": messages, **({"tools": tools} if tools else {})}
        source_lines.append(json.dumps(source, ensure_ascii=False))
        canonical = []
        for message in messages:
            m = {k: v for k, v in message.items() if k != "type"}
            if "tool_calls" in m:
                m["tool_calls"] = [{"id": c["id"], "name": c["function"]["name"],
                                    "arguments": json.loads(c["function"]["arguments"])}
                                   for c in m["tool_calls"]]
            canonical.append(m)
        row = ConversationRow.model_validate_json(json.dumps({
            "row_id": f"{name}-{index + 1}",
            "source": {"source_id": f"{name}-source", "line_number": index + 1},
            "messages": canonical,
            "tools": [t["function"] for t in tools],
        }))
        shard_lines.append(row.model_dump_json())
    as_bytes = lambda lines: ("\n".join(lines) + "\n").encode("utf-8")
    return as_bytes(source_lines), as_bytes(shard_lines), count


def prepare(_args) -> None:
    used: set[int] = set()
    for name, seed, count in (("train", 3407, 96), ("validation", 7, 16)):
        source, shard, rows = build_split(name, seed, count, used)
        (FIXTURES / f"spike-{name}.messages.jsonl").parent.mkdir(parents=True, exist_ok=True)
        (FIXTURES / f"spike-{name}.messages.jsonl").write_bytes(source)
        (FIXTURES / f"spike-{name}.rows.jsonl").write_bytes(shard)
        manifest = DatasetManifest.model_validate_json(json.dumps({
            "schema_version": 1,
            "dataset_id": f"ds_mf003a_{name}",
            "version_id": f"dsv_mf003a_{name}_1",
            "version_number": 1,
            "name": f"MF-003a spike {name}",
            "created_at": CREATED_AT,
            "sources": [{"source_id": f"{name}-source", "filename": f"spike-{name}.messages.jsonl",
                         "format": "messages_jsonl", "artifact": ArtifactRef.from_bytes(source).model_dump()}],
            "shards": [{"artifact": ArtifactRef.from_bytes(shard).model_dump(), "row_count": rows}],
            "validation": {"total_rows": rows, "accepted_rows": rows, "rejected_rows": 0},
        }))
        (FIXTURES / f"spike-{name}.manifest.json").write_text(manifest.model_dump_json(indent=2) + "\n")
        print(f"{name}: {rows} rows")


def dataset_ref(name: str) -> DatasetVersionRef:
    raw = (FIXTURES / f"spike-{name}.manifest.json").read_bytes()
    manifest = DatasetManifest.model_validate_json(raw)
    shard = (FIXTURES / f"spike-{name}.rows.jsonl").read_bytes()
    if ArtifactRef.from_bytes(shard) != manifest.shards[0].artifact:
        raise SystemExit(f"{name} shard bytes do not match the manifest")
    return DatasetVersionRef(dataset_id=manifest.dataset_id, version_id=manifest.version_id,
                             manifest=ArtifactRef.from_bytes(raw))


def load_rows(name: str) -> list[ConversationRow]:
    text = (FIXTURES / f"spike-{name}.rows.jsonl").read_text(encoding="utf-8")
    return [ConversationRow.model_validate_json(line) for line in text.splitlines() if line]


# ==================== chat template rendering and assistant-only masks ====================


def hf_messages(row: ConversationRow) -> list[dict]:
    out = []
    for m in row.messages:
        if m.role == "assistant":
            entry = {"role": "assistant", "content": m.content or ""}
            if m.tool_calls:
                entry["tool_calls"] = [{"type": "function", "id": c.id,
                                        "function": {"name": c.name, "arguments": c.arguments}}
                                       for c in m.tool_calls]
            out.append(entry)
        elif m.role == "tool":
            out.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content})
        else:
            out.append({"role": m.role, "content": m.content})
    return out


def hf_tools(row: ConversationRow) -> list[dict] | None:
    return [{"type": "function", "function": t.model_dump(exclude_none=True)} for t in row.tools] or None


def template_arguments(recipe: ModelRecipe) -> dict:
    """The arguments for every render: training, evaluation, resume, reload, and generation.

    Saved version 1 configs have no arguments, and their fingerprints must not change. An
    empty value would render today's date, and can_resume could not tell. So that exact
    recipe gets the date its GPU run used. Every other recipe gets only what it records.
    """
    rendering = (recipe.recipe_id, recipe.recipe_version, recipe.base_model.repo_id,
                 recipe.base_model.revision, recipe.tokenizer_revision, recipe.chat_template_sha256)
    v1 = (RECIPE_ID, 1, BASE_REPO, BASE_REVISION, BASE_REVISION, V1_TEMPLATE_SHA256)
    if rendering == v1 and not recipe.chat_template_kwargs:
        return dict(V1_TEMPLATE_KWARGS)
    return dict(recipe.chat_template_kwargs)


def render(tokenizer, row: ConversationRow, template_kwargs: dict, upto: int | None = None,
           generation_prompt=False) -> str:
    messages = hf_messages(row)[:upto]
    return tokenizer.apply_chat_template(messages, tools=hf_tools(row), tokenize=False,
                                         add_generation_prompt=generation_prompt, **template_kwargs)


class TemplateError(Exception):
    pass


def encode_row(tokenizer, row: ConversationRow, max_len: int, template_kwargs: dict) -> dict:
    """Tokenize a row and supervise only assistant messages (content, tool calls, end token).

    Spans come from rendering each prefix, so tool results, user, and system text stay
    masked whatever header the template uses for them. Raises TemplateError if the
    template does not render prefixes consistently.
    """
    full = render(tokenizer, row, template_kwargs)
    spans = []
    for i, message in enumerate(row.messages):
        if message.role != "assistant":
            continue
        prefix = render(tokenizer, row, template_kwargs, i, generation_prompt=True)
        through = render(tokenizer, row, template_kwargs, i + 1)
        if not through.startswith(prefix) or not full.startswith(through):
            raise TemplateError(f"{row.row_id}: template is not prefix-stable at message {i}")
        spans.append((len(prefix), len(through)))
    enc = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    labels = [tid if any(s <= a < e for s, e in spans) else -100 for tid, (a, _) in zip(ids, offsets)]
    # The supervised tokens must decode to exactly the assistant spans.
    for s, e in spans:
        picked = [tid for tid, (a, _) in zip(ids, offsets) if s <= a < e]
        if tokenizer.decode(picked) != full[s:e]:
            raise TemplateError(f"{row.row_id}: supervised tokens do not match the assistant span")
    truncated = len(ids) > max_len
    ids, labels = ids[:max_len], labels[:max_len]
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels,
            "row_id": row.row_id, "truncated": truncated, "text": full, "spans": spans}


def encode_split(tokenizer, name: str, max_len: int, template_kwargs: dict) -> tuple[list[dict], dict]:
    encoded, dropped = [], []
    for row in load_rows(name):
        item = encode_row(tokenizer, row, max_len, template_kwargs)
        if all(label == -100 for label in item["labels"]):
            dropped.append(row.row_id)
            continue
        encoded.append(item)
    stats = {
        "rows": len(encoded),
        "dropped_all_masked": dropped,
        "truncated": [i["row_id"] for i in encoded if i["truncated"]],
        "tokens": sum(len(i["input_ids"]) for i in encoded),
        "supervised_tokens": sum(sum(1 for t in i["labels"] if t != -100) for i in encoded),
        "max_row_tokens": max(len(i["input_ids"]) for i in encoded),
    }
    return encoded, stats


def show_masks(tokenizer, item: dict) -> str:
    """Render a row as text with supervised spans wrapped in ⟦ ⟧."""
    pieces = []
    supervised = False
    for tid, label in zip(item["input_ids"], item["labels"]):
        token = tokenizer.decode([tid])
        on = label != -100
        if on != supervised:
            pieces.append("⟦" if on else "⟧")
            supervised = on
        pieces.append(token)
    if supervised:
        pieces.append("⟧")
    return "".join(pieces)


# ==================== runtime, recipe, and resolved config ====================


def runtime_fingerprint() -> RuntimeFingerprint:
    import torch

    lock = (HERE / "uv.lock").read_bytes()
    driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                            capture_output=True, text=True).stdout.strip() or None
    props = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
    return RuntimeFingerprint(
        runtime_id=f"mf-unsloth-{version('unsloth')}-lock-{hashlib.sha256(lock).hexdigest()[:12]}",
        packages={name: version(name.replace("_", "-")) for name in RUNTIME_PACKAGES},
        cuda_version=torch.version.cuda,
        driver_version=driver,
        gpu_name=props.name if props else None,
        gpu_memory_mib=props.total_memory // 2**20 if props else None,
    )


def recipe_draft(tokenizer, runtime_id: str, status: str = "unverified") -> ModelRecipe:
    return ModelRecipe.model_validate_json(json.dumps({
        "schema_version": 1,
        "recipe_id": RECIPE_ID,
        "recipe_version": 2,
        "status": status,
        "display_name": "Llama 3.2 1B Instruct, QLoRA (8 GB GPU)",
        "base_model": {"repo_id": BASE_REPO, "revision": BASE_REVISION},
        "tokenizer_revision": BASE_REVISION,
        "chat_template_sha256": sha256_text(tokenizer.chat_template),
        # Llama 3.x templates insert today's date unless date_string is given, which would
        # make rendering (and therefore masks and checksums) depend on the wall clock.
        "chat_template_kwargs": {"date_string": "26 Jul 2024"},
        "supports_system_role": True,
        "supports_tools": True,
        "supports_packing": False,
        "lora_target_modules": TARGET_MODULES,
        "allowed_quantization": ["4bit"],
        "max_seq_length_limit": 2048,
        "runtime_id": runtime_id,
        "defaults": {
            "epochs": None, "max_steps": 30, "learning_rate": 2e-4, "per_device_batch_size": 4,
            "gradient_accumulation_steps": 2, "warmup_steps": 3, "lora_r": 16, "lora_alpha": 16,
            "lora_dropout": 0.0, "quantization": "4bit", "max_seq_length": 2048, "seed": 3407,
            "loss_target": "assistant_only", "packing": False, "eval_every_steps": 10,
            "save_every_steps": 10, "keep_checkpoints": 3,
        },
    }))


def resolved_config() -> tuple[ResolvedSftConfig, SftRequest]:
    recipe = ModelRecipe.model_validate_json((OUT / "recipe.json").read_text())
    request = SftRequest.model_validate_json(json.dumps({
        "schema_version": 1, "method": "sft_lora",
        "recipe": {"recipe_id": recipe.recipe_id, "recipe_version": recipe.recipe_version},
        "train_dataset": dataset_ref("train").model_dump(mode="json"),
        "validation_dataset": dataset_ref("validation").model_dump(mode="json"),
        "output_label": "mf-003a spike",
        "acknowledge_unverified_recipe": True,
    }))
    import torch
    precision = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    return finalize_precision(resolve_sft_request(request, {recipe.recipe_id: recipe}), precision), request


# ==================== pinned runs and resume ====================


def pin_run(run: str, config: ResolvedSftConfig, request: SftRequest, runtime: RuntimeFingerprint) -> None:
    """Save what a run used next to its outputs, so a later run cannot replace it."""
    for name, value in (("resolved-config", config), ("request", request), ("runtime", runtime)):
        write_json(OUT / run / f"{name}.json", json.loads(value.model_dump_json()))


def has_pins(run: str) -> bool:
    """Whether a run saved its own config and runtime. MF-003a runs predate both files."""
    found = [(OUT / run / name).exists() for name in ("resolved-config.json", "runtime.json")]
    if any(found) and not all(found):
        raise SystemExit(f"{run} is missing its saved config or runtime, so it cannot be used")
    return all(found)


def pinned_config(run: str) -> ResolvedSftConfig:
    """The config a run used. MF-003a kept it in OUT, where nothing writes it any more."""
    path = (OUT / run if has_pins(run) else OUT) / "resolved-config.json"
    if not path.exists():
        raise SystemExit(f"{run} has no saved config, so it cannot be used")
    return ResolvedSftConfig.model_validate_json(path.read_text())


def pinned_runtime(run: str) -> RuntimeFingerprint:
    """The runtime a run used.

    MF-003a recorded it only in the evidence. manifests.json comes first, but does not exist
    until `manifests` has run. Until then, use environment.json. Rerunning `environment`
    replaces that file, so it may describe a later runtime. A different lockfile is still
    refused, because its hash is part of the runtime ID pinned by the recipe.
    """
    if has_pins(run):
        return RuntimeFingerprint.model_validate_json((OUT / run / "runtime.json").read_text())
    for name in ("manifests.json", "environment.json"):
        path = EVIDENCE / name
        if path.exists():
            return RuntimeFingerprint.model_validate_json(json.dumps(json.loads(path.read_text())["runtime"]))
    raise SystemExit(f"{run} has no saved runtime, so it cannot be used")


def file_refs(directory: Path, include) -> list[ArtifactFile]:
    files = []
    for path in sorted(p for p in directory.rglob("*") if p.is_file()):
        rel = path.relative_to(directory).as_posix()
        if include(rel):
            files.append(ArtifactFile(path=rel, artifact=ArtifactRef.from_bytes(path.read_bytes())))
    return files


def checkpoint_manifest(run: str, step: int) -> CheckpointManifest:
    """Describe a checkpoint using the config and runtime pinned by the run that wrote it."""
    config, runtime = pinned_config(run), pinned_runtime(run)
    ckpt_dir = OUT / run / f"checkpoint-{step}"
    state_path = ckpt_dir / "trainer_state.json"
    if not state_path.exists():
        raise SystemExit(f"{run}/checkpoint-{step} has no trainer state, so it cannot be used")
    return CheckpointManifest(
        schema_version=1, checkpoint_id=f"{run}-checkpoint-{step}", run_id=run, attempt_id=f"{run}-1",
        global_step=step, epoch=json.loads(state_path.read_text())["epoch"],
        created_at=datetime.fromtimestamp(state_path.stat().st_mtime, UTC),
        kind="resumable", config_sha256=config.config_sha256, train_dataset=config.train_dataset,
        runtime=runtime, files=tuple(file_refs(ckpt_dir, lambda rel: True)),
    )


def check_resume(run: str, step: int, config: ResolvedSftConfig, worker: RuntimeFingerprint) -> None:
    """Stop unless this exact config, dataset, and runtime wrote the checkpoint."""
    checkpoint = checkpoint_manifest(run, step)
    if not can_resume(checkpoint, config, worker):
        raise SystemExit(
            f"Cannot resume {run}/checkpoint-{step}: its config, dataset, or runtime does not match. "
            f"Checkpoint config {checkpoint.config_sha256[:12]}, current config {config.config_sha256[:12]}. "
            "Start a new run instead.")


# ==================== inspect ====================


def inspect(_args) -> None:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(BASE_REPO, revision=BASE_REVISION)
    runtime_id = f"mf-unsloth-{version('unsloth')}-lock-{hashlib.sha256((HERE / 'uv.lock').read_bytes()).hexdigest()[:12]}"
    recipe = recipe_draft(tokenizer, runtime_id)
    write_json(OUT / "recipe.json", json.loads(recipe.model_dump_json()))
    report = {"chat_template_sha256": recipe.chat_template_sha256,
              "bos_token": tokenizer.bos_token, "eos_token": tokenizer.eos_token,
              "pad_token": tokenizer.pad_token, "template_kwargs": template_arguments(recipe)}
    examples = []
    for name in ("train", "validation"):
        encoded, stats = encode_split(tokenizer, name, recipe.defaults.max_seq_length,
                                      template_arguments(recipe))
        report[name] = stats
        if name == "train":
            report["starts_with_single_bos"] = all(
                i["input_ids"][0] == tokenizer.bos_token_id and i["input_ids"][1] != tokenizer.bos_token_id
                for i in encoded)
            examples = [encoded[0], encoded[2], encoded[3]]  # single, multi-turn, tool use
    write_json(EVIDENCE / "inspect.json", report)
    with open(EVIDENCE / "supervised-tokens.md", "w", encoding="utf-8") as f:
        f.write("# Supervised tokens (MF-003a)\n\nText inside ⟦ ⟧ receives loss. Everything else is context.\n")
        for item in examples:
            sup = sum(1 for t in item["labels"] if t != -100)
            f.write(f"\n## {item['row_id']} — {sup} of {len(item['input_ids'])} tokens supervised\n\n")
            f.write("```text\n" + show_masks(tokenizer, item) + "\n```\n")
    print(json.dumps(report, indent=2))


# ==================== GPU training ====================


def load_model(config: ResolvedSftConfig):
    from unsloth import FastLanguageModel
    import torch

    s = config.settings
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=config.recipe.base_model.repo_id,
        revision=config.recipe.base_model.revision,
        max_seq_length=s.max_seq_length,
        load_in_4bit=s.quantization == "4bit",
        dtype=torch.bfloat16 if config.precision == "bf16" else torch.float16,
    )
    return model, tokenizer


def build_trainer(config: ResolvedSftConfig, out_dir: Path, recorder):
    from unsloth import FastLanguageModel
    from datasets import Dataset
    from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments

    s = config.settings
    model, tokenizer = load_model(config)
    if sha256_text(tokenizer.chat_template) != config.recipe.chat_template_sha256:
        raise SystemExit("The loaded tokenizer's chat template does not match the recipe checksum")
    model = FastLanguageModel.get_peft_model(
        model, r=s.lora_r, lora_alpha=s.lora_alpha, lora_dropout=s.lora_dropout,
        target_modules=list(config.recipe.lora_target_modules), bias="none",
        use_gradient_checkpointing="unsloth", random_state=s.seed, max_seq_length=s.max_seq_length,
    )
    columns = ("input_ids", "attention_mask", "labels")
    template_kwargs = template_arguments(config.recipe)
    train_rows, train_stats = encode_split(tokenizer, "train", s.max_seq_length, template_kwargs)
    eval_rows, _ = encode_split(tokenizer, "validation", s.max_seq_length, template_kwargs)
    to_ds = lambda rows: Dataset.from_list([{k: r[k] for k in columns} for r in rows])
    args = TrainingArguments(
        output_dir=str(out_dir), max_steps=s.max_steps or -1, num_train_epochs=s.epochs or 1,
        per_device_train_batch_size=s.per_device_batch_size, per_device_eval_batch_size=s.per_device_batch_size,
        gradient_accumulation_steps=s.gradient_accumulation_steps, learning_rate=s.learning_rate,
        warmup_steps=s.warmup_steps, lr_scheduler_type="linear", weight_decay=0.0,
        logging_steps=1, eval_strategy="steps" if s.eval_every_steps else "no",
        eval_steps=s.eval_every_steps, save_strategy="steps", save_steps=s.save_every_steps,
        save_total_limit=s.keep_checkpoints, bf16=config.precision == "bf16",
        fp16=config.precision == "fp16", optim="adamw_8bit", seed=s.seed, data_seed=s.seed,
        report_to="none", remove_unused_columns=False, dataloader_num_workers=0,
    )
    trainer = Trainer(
        model=model, args=args, train_dataset=to_ds(train_rows), eval_dataset=to_ds(eval_rows),
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100,
                                             pad_to_multiple_of=8),
        processing_class=tokenizer, callbacks=[recorder],
    )
    return trainer, model, tokenizer, train_stats


def applied_settings(config: ResolvedSftConfig, trainer, model) -> dict:
    """Read settings back from the live runtime objects and compare with the resolved config."""
    s, a = config.settings, trainer.args
    peft = model.peft_config["default"]
    observed = {
        "max_steps": a.max_steps, "learning_rate": a.learning_rate,
        "per_device_batch_size": a.per_device_train_batch_size,
        "gradient_accumulation_steps": a.gradient_accumulation_steps, "warmup_steps": a.warmup_steps,
        "lora_r": peft.r, "lora_alpha": peft.lora_alpha, "lora_dropout": peft.lora_dropout,
        "quantization": "4bit" if getattr(model, "is_loaded_in_4bit", False) else "none",
        "max_seq_length": getattr(model, "max_seq_length", None), "seed": a.seed,
        "eval_every_steps": a.eval_steps, "save_every_steps": a.save_steps,
        "keep_checkpoints": a.save_total_limit, "precision": "bf16" if a.bf16 else ("fp16" if a.fp16 else None),
        "target_modules": sorted(peft.target_modules),
    }
    expected = {k: getattr(s, k) for k in observed if hasattr(s, k)}
    expected["precision"] = config.precision
    expected["target_modules"] = sorted(config.recipe.lora_target_modules)
    mismatches = {k: {"expected": expected[k], "observed": observed[k]}
                  for k in expected if expected[k] != observed[k]}
    return {"observed": observed, "mismatches": mismatches}


def make_recorder(path: Path):
    import torch
    from transformers import TrainerCallback

    class Recorder(TrainerCallback):
        def __init__(self):
            self.rows = []

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs:
                row = {"step": state.global_step, "epoch": state.epoch, **logs,
                       "peak_allocated_mib": torch.cuda.max_memory_allocated() // 2**20,
                       "peak_reserved_mib": torch.cuda.max_memory_reserved() // 2**20}
                self.rows.append(row)
                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    return Recorder()


def run_training(run: str, resume_from: tuple[str, int] | None = None) -> None:
    import unsloth  # noqa: F401  Unsloth must patch transformers and peft before they are imported.
    import math
    import torch

    config, request = resolved_config()
    runtime = runtime_fingerprint()
    out_dir = OUT / run
    if out_dir.exists():
        raise SystemExit(f"{out_dir} already exists; outputs are never overwritten")
    checkpoint = None
    if resume_from is not None:
        check_resume(*resume_from, config, runtime)
        checkpoint = "{}/checkpoint-{}".format(*resume_from)
    recorder = make_recorder(EVIDENCE / f"{run}-metrics.jsonl")
    torch.cuda.reset_peak_memory_stats()
    trainer, model, tokenizer, train_stats = build_trainer(config, out_dir, recorder)
    applied = applied_settings(config, trainer, model)
    if applied["mismatches"]:
        write_json(EVIDENCE / f"{run}-applied-settings.json", applied)
        raise SystemExit(f"Settings did not reach the runtime: {applied['mismatches']}")
    pin_run(run, config, request, runtime)
    started = time.time()
    result = trainer.train(resume_from_checkpoint=str(OUT / checkpoint) if checkpoint else None)
    elapsed = time.time() - started
    model.save_pretrained(out_dir / "adapter")
    tokenizer.save_pretrained(out_dir / "adapter")
    losses = [r["loss"] for r in recorder.rows if "loss" in r]
    evals = [r["eval_loss"] for r in recorder.rows if "eval_loss" in r]
    summary = {
        "run": run, "resumed_from": checkpoint, "elapsed_seconds": round(elapsed, 1),
        "global_step": result.global_step, "train_loss": result.training_loss,
        "first_logged_loss": losses[0] if losses else None, "last_logged_loss": losses[-1] if losses else None,
        "final_eval_loss": evals[-1] if evals else None,
        "all_losses_finite": all(math.isfinite(x) for x in losses + evals),
        "peak_allocated_mib": torch.cuda.max_memory_allocated() // 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() // 2**20,
        "train_dataset": train_stats, "config_sha256": config.config_sha256,
        "template_kwargs": template_arguments(config.recipe),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    write_json(EVIDENCE / f"{run}-applied-settings.json", applied)
    write_json(EVIDENCE / f"{run}-summary.json", summary)
    print(json.dumps(summary, indent=2))


def train(_args) -> None:
    run_training("run_a")


def resume(_args) -> None:
    from safetensors.torch import load_file

    run_training("run_b", resume_from=("run_a", 20))
    a = {r["step"]: r for r in map(json.loads, (EVIDENCE / "run_a-metrics.jsonl").read_text().splitlines())}
    b = {r["step"]: r for r in map(json.loads, (EVIDENCE / "run_b-metrics.jsonl").read_text().splitlines())}
    steps = sorted(s for s in b if "loss" in b[s] and "loss" in a.get(s, {}))
    loss_diffs = {s: abs(a[s]["loss"] - b[s]["loss"]) for s in steps}
    wa = load_file(OUT / "run_a" / "adapter" / "adapter_model.safetensors")
    wb = load_file(OUT / "run_b" / "adapter" / "adapter_model.safetensors")
    weight_diff = max((wa[k].float() - wb[k].float()).abs().max().item() for k in wa)
    weight_scale = max(wa[k].float().abs().max().item() for k in wa)
    report = {
        "resumed_at_step": 20,
        "compared_steps": steps,
        "loss_abs_diff_by_step": loss_diffs,
        "max_loss_abs_diff": max(loss_diffs.values()) if loss_diffs else None,
        "same_tensor_names": sorted(wa) == sorted(wb),
        "max_weight_abs_diff": weight_diff,
        "max_weight_abs": weight_scale,
        "bitwise_identical_adapter": all((wa[k] == wb[k]).all().item() for k in wa),
    }
    write_json(EVIDENCE / "resume-comparison.json", report)
    print(json.dumps(report, indent=2))


def generate(model, tokenizer, row: ConversationRow, template_kwargs: dict) -> str:
    import torch

    last_user = max(i for i, m in enumerate(row.messages) if m.role == "user")
    prompt = render(tokenizer, row, template_kwargs, last_user + 1, generation_prompt=True)
    inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=64, do_sample=False, temperature=None, top_p=None)
    return tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def reload(_args) -> None:
    """Fresh process: base model at the pinned revision plus the saved adapter."""
    from unsloth import FastLanguageModel
    from peft import PeftModel

    config = pinned_config("run_a")
    template_kwargs = template_arguments(config.recipe)
    adapter = OUT / "run_a" / "adapter"
    adapter_config = json.loads((adapter / "adapter_config.json").read_text())
    model, tokenizer = load_model(config)
    model = PeftModel.from_pretrained(model, str(adapter))
    FastLanguageModel.for_inference(model)
    rows = [r for r in load_rows("validation") if r.messages[-1].role == "assistant" and not r.tools]
    results = []
    for row in rows:
        expected = row.messages[-1].content
        tuned = generate(model, tokenizer, row, template_kwargs)
        with model.disable_adapter():
            base = generate(model, tokenizer, row, template_kwargs)
        parse = lambda text: json.loads(text) if text.startswith("{") else text
        def matches(text):
            try:
                return parse(text) == parse(expected)
            except json.JSONDecodeError:
                return False
        results.append({"row_id": row.row_id, "expected": expected, "tuned": tuned, "base": base,
                        "tuned_matches": matches(tuned), "base_matches": matches(base)})
    last_user = max(i for i, m in enumerate(rows[0].messages) if m.role == "user")
    prompt_text = render(tokenizer, rows[0], template_kwargs, last_user + 1, generation_prompt=True)
    report = {
        "adapter_config_base_model": adapter_config.get("base_model_name_or_path"),
        "adapter_config_revision": adapter_config.get("revision"),
        "loaded_base_revision": config.recipe.base_model.revision,
        "config_sha256": config.config_sha256,
        "template_kwargs": template_kwargs,
        "rows": len(results),
        "tuned_exact_match": sum(r["tuned_matches"] for r in results),
        "base_exact_match": sum(r["base_matches"] for r in results),
        "examples": results[:4],
        "verification": {
            "verified_at": datetime.now(UTC).isoformat(),
            "method": "clean_reload_generate",
            "passed": all(r["tuned"] for r in results),
            "prompt_sha256": sha256_text(prompt_text),
            "output_sha256": sha256_text(results[0]["tuned"]),
        },
    }
    write_json(EVIDENCE / "reload.json", report)
    print(json.dumps(report, indent=2))


# ==================== manifests from real files ====================


def manifests(_args) -> None:
    config, runtime = pinned_config("run_a"), pinned_runtime("run_a")
    worker = runtime_fingerprint()
    summary = json.loads((EVIDENCE / "run_a-summary.json").read_text())
    reload_report = json.loads((EVIDENCE / "reload.json").read_text())
    out = {"runtime": json.loads(runtime.model_dump_json())}
    for step in (10, 20, 30):
        manifest = checkpoint_manifest("run_a", step)
        write_json(EVIDENCE / f"checkpoint-{step}.manifest.json", json.loads(manifest.model_dump_json()))
        out[f"checkpoint_{step}_files"] = [f.path for f in manifest.files]
        out[f"checkpoint_{step}_can_resume"] = can_resume(manifest, config, worker)
    tokenizer_files = {"tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja"}
    artifact = ModelArtifactManifest.model_validate_json(json.dumps({
        "schema_version": 1, "artifact_id": "art_mf003a_run_a", "kind": "lora_adapter",
        "run_id": "run_a", "attempt_id": "run_a-1", "created_at": datetime.now(UTC).isoformat(),
        "resolved_config": json.loads(config.model_dump_json()),
        "runtime": json.loads(runtime.model_dump_json()),
        "metrics": {"global_steps": summary["global_step"],
                    "supervised_tokens": summary["train_dataset"]["supervised_tokens"],
                    "final_train_loss": summary["last_logged_loss"],
                    "final_eval_loss": summary["final_eval_loss"],
                    "peak_vram_mib": summary["peak_reserved_mib"]},
        "verification": reload_report["verification"],
        "files": [json.loads(f.model_dump_json()) for f in file_refs(
            OUT / "run_a" / "adapter",
            lambda rel: rel.startswith("adapter_") or rel in tokenizer_files)],
    }))
    write_json(EVIDENCE / "model-artifact.manifest.json", json.loads(artifact.model_dump_json()))
    out["artifact_files"] = [f.path for f in artifact.files]
    write_json(EVIDENCE / "manifests.json", out)
    print(json.dumps(out, indent=2))


def probe(_args) -> None:
    """Measure peak VRAM for full-length sequences at the recipe's batch size (3 optimizer steps)."""
    import unsloth  # noqa: F401
    import torch
    from unsloth import FastLanguageModel

    config, _ = resolved_config()
    s = config.settings
    results = []
    model, tokenizer = load_model(config)
    model = FastLanguageModel.get_peft_model(
        model, r=s.lora_r, lora_alpha=s.lora_alpha, lora_dropout=s.lora_dropout,
        target_modules=list(config.recipe.lora_target_modules), bias="none",
        use_gradient_checkpointing="unsloth", random_state=s.seed, max_seq_length=s.max_seq_length,
    )
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=s.learning_rate)
    model.train()
    for seq_len in (1024, s.max_seq_length):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        generator = torch.Generator().manual_seed(s.seed)
        try:
            for _ in range(3):
                ids = torch.randint(1000, 120000, (s.per_device_batch_size, seq_len), generator=generator).cuda()
                loss = model(input_ids=ids, labels=ids).loss
                loss.backward()
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            results.append({"seq_len": seq_len, "batch": s.per_device_batch_size, "ok": True,
                            "loss_finite": bool(torch.isfinite(loss).item()),
                            "peak_allocated_mib": torch.cuda.max_memory_allocated() // 2**20,
                            "peak_reserved_mib": torch.cuda.max_memory_reserved() // 2**20})
        except torch.OutOfMemoryError as exc:
            results.append({"seq_len": seq_len, "batch": s.per_device_batch_size, "ok": False, "error": str(exc)[:200]})
            break
    report = {"note": "Random tokens; optimizer is plain AdamW, not adamw_8bit, so this overstates optimizer memory.",
              "gpu_memory_mib": torch.cuda.get_device_properties(0).total_memory // 2**20, "results": results}
    write_json(EVIDENCE / "memory-probe.json", report)
    print(json.dumps(report, indent=2))


def environment(_args) -> None:
    import torch

    runtime = runtime_fingerprint()
    info = {
        "runtime": json.loads(runtime.model_dump_json()),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "kernel": platform.release(),
        "bf16_supported": torch.cuda.is_bf16_supported(),
        "compute_capability": ".".join(map(str, torch.cuda.get_device_capability(0))),
        "nvidia_smi": subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used", "--format=csv"],
            capture_output=True, text=True).stdout.strip().splitlines(),
    }
    write_json(EVIDENCE / "environment.json", info)
    print(json.dumps(info, indent=2))


def main() -> None:
    commands = {f.__name__: f for f in (prepare, inspect, environment, train, resume, reload, manifests, probe)}
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=commands)
    args = parser.parse_args()
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    commands[args.command](args)


if __name__ == "__main__":
    main()
