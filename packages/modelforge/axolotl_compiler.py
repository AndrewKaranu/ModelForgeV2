"""Deterministic Axolotl YAML Config Compiler for Scale & Multi-GPU Training (#14).

Compiles ModelForge pinned training specs into reproducible, schema-checked Axolotl YAML
configs for DeepSpeed ZeRO-2/3, FSDP, sample packing, and multimodal recipes — never
hand-interpolated strings.
"""

from __future__ import annotations

import json
from hashlib import sha256
from typing import Any, Literal

from pydantic import Field, NonNegativeFloat, PositiveFloat, PositiveInt

from .dataset_contracts import NonBlank, Sha256Digest, _Contract

DistributedStrategy = Literal["single_gpu", "deepspeed_zero2", "deepspeed_zero3", "fsdp"]


class AxolotlCompileRequest(_Contract):
    base_model_repo_id: NonBlank
    base_model_revision: NonBlank
    dataset_path: NonBlank = "/work/inputs/train.jsonl"
    output_dir: NonBlank = "/work/outbox/model"
    sequence_len: PositiveInt = Field(default=2048, ge=128, le=32768)
    micro_batch_size: PositiveInt = 2
    gradient_accumulation_steps: PositiveInt = 4
    num_epochs: PositiveInt = 1
    learning_rate: PositiveFloat = 2e-4
    lora_r: PositiveInt = 16
    lora_alpha: PositiveInt = 32
    lora_dropout: NonNegativeFloat = 0.05
    load_in_4bit: bool = True
    bf16: bool = True
    sample_packing: bool = False
    distributed: DistributedStrategy = "single_gpu"
    multimodal: bool = False
    seed: int = 3407


class CompiledAxolotlConfig(_Contract):
    config_sha256: Sha256Digest
    distributed: DistributedStrategy
    config_dict: dict[str, Any]
    yaml_text: NonBlank


def _to_yaml_lines(obj: Any, indent: int = 0) -> list[str]:
    """Minimal, deterministic YAML serializer (zero PyYAML dependency in controller)."""
    pad = " " * indent
    lines: list[str] = []
    if isinstance(obj, dict):
        for key, val in obj.items():
            if isinstance(val, dict):
                lines.append(f"{pad}{key}:")
                lines.extend(_to_yaml_lines(val, indent + 2))
            elif isinstance(val, list):
                lines.append(f"{pad}{key}:")
                for item in val:
                    if isinstance(item, dict):
                        first = True
                        for k2, v2 in item.items():
                            prefix = f"{pad}  - " if first else f"{pad}    "
                            first = False
                            lines.append(f"{prefix}{k2}: {json.dumps(v2)}")
                    else:
                        lines.append(f"{pad}  - {json.dumps(item)}")
            elif isinstance(val, bool):
                lines.append(f"{pad}{key}: {'true' if val else 'false'}")
            elif val is None:
                lines.append(f"{pad}{key}: null")
            elif isinstance(val, (int, float)):
                lines.append(f"{pad}{key}: {val}")
            else:
                lines.append(f"{pad}{key}: {json.dumps(str(val))}")
    return lines


def compile_axolotl_config(req: AxolotlCompileRequest) -> CompiledAxolotlConfig:
    """Compile a deterministic, pinned Axolotl training config."""
    cfg: dict[str, Any] = {
        "base_model": req.base_model_repo_id,
        "revision_of_model": req.base_model_revision,
        "trust_remote_code": False,
        "load_in_4bit": req.load_in_4bit,
        "adapter": "qlora" if req.load_in_4bit else "lora",
        "lora_r": req.lora_r,
        "lora_alpha": req.lora_alpha,
        "lora_dropout": req.lora_dropout,
        "lora_target_linear": True,
        "datasets": [{"path": req.dataset_path, "type": "chat_template"}],
        "sequence_len": req.sequence_len,
        "sample_packing": req.sample_packing,
        "pad_to_sequence_len": True,
        "micro_batch_size": req.micro_batch_size,
        "gradient_accumulation_steps": req.gradient_accumulation_steps,
        "num_epochs": req.num_epochs,
        "learning_rate": req.learning_rate,
        "optimizer": "adamw_bnb_8bit" if req.load_in_4bit else "adamw_torch",
        "lr_scheduler": "cosine",
        "bf16": "auto" if req.bf16 else False,
        "fp16": not req.bf16,
        "gradient_checkpointing": True,
        "output_dir": req.output_dir,
        "seed": req.seed,
    }
    if req.distributed == "deepspeed_zero2":
        cfg["deepspeed"] = "deepspeed_configs/zero2.json"
    elif req.distributed == "deepspeed_zero3":
        cfg["deepspeed"] = "deepspeed_configs/zero3_bf16.json"
    elif req.distributed == "fsdp":
        cfg["fsdp"] = ["full_shard", "auto_wrap"]
        cfg["fsdp_config"] = {"fsdp_offload_params": False, "fsdp_state_dict_type": "FULL_STATE_DICT"}
    if req.multimodal:
        cfg["processor_type"] = "AutoProcessor"
        cfg["skip_prepare_dataset"] = True

    yaml_text = "\n".join(_to_yaml_lines(cfg)) + "\n"
    digest = sha256(yaml_text.encode("utf-8")).hexdigest()
    return CompiledAxolotlConfig(
        config_sha256=digest,
        distributed=req.distributed,
        config_dict=cfg,
        yaml_text=yaml_text,
    )
