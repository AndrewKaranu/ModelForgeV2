"""Axolotl stage runner compiling pinned YAML from ModelForge AttemptSpec (#14)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from modelforge.axolotl_compiler import AxolotlCompileRequest, compile_axolotl_config
from modelforge.worker_protocol import OUTBOX, SPEC, AttemptSpec


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print("Usage: stage.py {compile,train} ATTEMPT_FOLDER", file=sys.stderr)
        return 2
    mode, folder = args[0], Path(args[1]).resolve()
    spec = AttemptSpec.model_validate_json((folder / SPEC).read_bytes())
    cfg = spec.config
    compiled = compile_axolotl_config(AxolotlCompileRequest(
        base_model_repo_id=cfg.recipe.base_model.repo_id,
        base_model_revision=cfg.recipe.base_model.revision,
        dataset_path=str(folder / spec.train[0].path),
        output_dir=str(folder / OUTBOX / "model"),
        sequence_len=cfg.settings.max_seq_length,
        micro_batch_size=cfg.settings.per_device_batch_size,
        gradient_accumulation_steps=cfg.settings.gradient_accumulation_steps,
        learning_rate=cfg.settings.learning_rate,
        lora_r=cfg.settings.lora_r,
        lora_alpha=cfg.settings.lora_alpha,
        lora_dropout=cfg.settings.lora_dropout,
        load_in_4bit=(cfg.settings.quantization == "4bit"),
        bf16=(cfg.precision != "fp16"),
        sample_packing=cfg.settings.packing,
        seed=cfg.settings.seed,
    ))
    yaml_path = folder / OUTBOX / "axolotl_compiled.yaml"
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(compiled.yaml_text, encoding="utf-8")
    if mode == "compile":
        return 0
    return subprocess.run([sys.executable, "-m", "axolotl.cli.train", str(yaml_path)]).returncode


if __name__ == "__main__":
    raise SystemExit(main())
