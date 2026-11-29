"""Generate the MF-002c training contract fixtures deterministically.

Model revisions, checksums, and runtime versions are placeholders. MF-003a records real
values from the GPU test host. Run from the repository root:

    uv run --locked python scripts/generate_training_fixtures.py
"""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from modelforge.dataset_contracts import ArtifactRef
from modelforge.training_contracts import (
    ArtifactFile,
    CheckpointManifest,
    ModelArtifactManifest,
    ModelRecipe,
    RunEvent,
    RuntimeFingerprint,
    SftConfigError,
    finalize_precision,
    parse_sft_request,
    resolve_sft_request,
)

OUT = Path(__file__).resolve().parents[1] / "contracts" / "fixtures" / "training"
START = datetime(2026, 11, 28, 10, 0, tzinfo=UTC)
PLACEHOLDER_REVISION = "0" * 39 + "1"


def placeholder(label: str) -> ArtifactRef:
    return ArtifactRef.from_bytes(f"placeholder: {label}".encode())


def pretty(model) -> str:
    return model.model_dump_json(indent=2) + "\n"


def ref(text: str) -> dict:
    return ArtifactRef.from_bytes(text.encode()).model_dump(mode="json")


RECIPE = ModelRecipe.model_validate_json(json.dumps({
    "schema_version": 1,
    "recipe_id": "llama-3.2-1b-instruct-qlora",
    "recipe_version": 1,
    "status": "unverified",
    "display_name": "Llama 3.2 1B Instruct, QLoRA (8 GB GPU)",
    "base_model": {"repo_id": "unsloth/Llama-3.2-1B-Instruct-bnb-4bit", "revision": PLACEHOLDER_REVISION},
    "tokenizer_revision": PLACEHOLDER_REVISION,
    "chat_template_sha256": placeholder("llama-3.2 chat template").sha256,
    "chat_template_kwargs": {"date_string": "26 Jul 2024"},
    "supports_system_role": True,
    "supports_tools": True,
    "supports_packing": False,
    "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "allowed_quantization": ["4bit"],
    "max_seq_length_limit": 4096,
    "runtime_id": "mf-train-placeholder",
    "defaults": {
        "epochs": 2, "max_steps": None, "learning_rate": 2e-4, "per_device_batch_size": 2,
        "gradient_accumulation_steps": 4, "warmup_steps": 5, "lora_r": 16, "lora_alpha": 16,
        "lora_dropout": 0.0, "quantization": "4bit", "max_seq_length": 2048, "seed": 3407,
        "loss_target": "assistant_only", "packing": False, "eval_every_steps": 50,
        "save_every_steps": 50, "keep_checkpoints": 2,
    },
}))
RECIPES = {RECIPE.recipe_id: RECIPE}

TRAIN = {"dataset_id": "ds_support", "version_id": "dsv_support_1", "manifest": placeholder("train manifest").model_dump(mode="json")}
VALIDATION = {"dataset_id": "ds_support_heldout", "version_id": "dsv_heldout_1", "manifest": placeholder("validation manifest").model_dump(mode="json")}
RECIPE_REF = {"recipe_id": RECIPE.recipe_id, "recipe_version": 1}

MINIMAL = {
    "schema_version": 1, "method": "sft_lora", "recipe": RECIPE_REF,
    "train_dataset": TRAIN, "acknowledge_unverified_recipe": True,
}
FULL = {
    "schema_version": 1, "method": "sft_lora", "recipe": RECIPE_REF,
    "train_dataset": TRAIN, "validation_dataset": VALIDATION,
    "settings": {
        "max_steps": 96, "learning_rate": 1e-4, "per_device_batch_size": 2,
        "gradient_accumulation_steps": 4, "warmup_steps": 10, "lora_r": 32, "lora_alpha": 32,
        "lora_dropout": 0.05, "quantization": "4bit", "max_seq_length": 2048, "seed": 7,
        "loss_target": "assistant_only", "packing": False, "eval_every_steps": 32,
        "save_every_steps": 32, "keep_checkpoints": 3,
    },
    "output_label": "support-assistant-r32",
    "acknowledge_unverified_recipe": True,
}
UNKNOWN = {**MINIMAL, "dataset_path": "/tmp/train.jsonl", "settings": {"use_qlora": True}}
UNSUPPORTED = {
    **MINIMAL, "acknowledge_unverified_recipe": False,
    "settings": {"quantization": "none", "max_seq_length": 8192, "packing": True},
}

RUNTIME = RuntimeFingerprint.model_validate_json(json.dumps({
    "runtime_id": RECIPE.runtime_id,
    "packages": {name: "placeholder" for name in ("unsloth", "trl", "transformers", "peft", "torch", "datasets")},
    "cuda_version": "placeholder",
    "driver_version": "placeholder",
    "gpu_name": "NVIDIA GeForce RTX 3070 Ti",
    "gpu_memory_mib": 8192,
}))


def rejected(payload: dict) -> str:
    try:
        resolve_sft_request(parse_sft_request(json.dumps(payload)), RECIPES)
    except SftConfigError as exc:
        issues = [issue.model_dump(mode="json") for issue in exc.issues]
        return json.dumps({"request": payload, "expected_issues": issues}, indent=2) + "\n"
    raise AssertionError("Fixture request was expected to be rejected")


def files(label: str, names: list[str]) -> list[ArtifactFile]:
    return [ArtifactFile(path=name, artifact=placeholder(f"{label}/{name}")) for name in names]


def checkpoint(run_id, attempt_id, step, kind, config) -> CheckpointManifest:
    names = ["adapter_config.json", "adapter_model.safetensors"]
    if kind == "resumable":
        names += ["optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json"]
    return CheckpointManifest(
        schema_version=1, checkpoint_id=f"ckpt_{run_id}_{step}", run_id=run_id, attempt_id=attempt_id,
        global_step=step, epoch=step / 32, created_at=START + timedelta(minutes=step), kind=kind,
        config_sha256=config.config_sha256, train_dataset=config.train_dataset, runtime=RUNTIME,
        files=tuple(files(f"{run_id}/{step}", names)),
    )


class EventLog:
    def __init__(self, run_id: str, attempt_id: str):
        self.run_id, self.attempt_id, self.events = run_id, attempt_id, []

    def add(self, payload: dict, attempt_id: str | None = None) -> None:
        if attempt_id:
            self.attempt_id = attempt_id
        self.events.append(RunEvent.model_validate_json(json.dumps({
            "schema_version": 1, "run_id": self.run_id, "attempt_id": self.attempt_id,
            "sequence": len(self.events) + 1,
            "at": (START + timedelta(seconds=30 * len(self.events))).isoformat(),
            "payload": payload,
        })))

    def change(self, from_state, to_state, error=None, attempt_id=None) -> None:
        payload = {"type": "state_changed", "from_state": from_state, "to_state": to_state}
        if error:
            payload["error"] = error
        self.add(payload, attempt_id)

    def jsonl(self) -> str:
        return "".join(event.model_dump_json() + "\n" for event in self.events)


def build_fixtures() -> dict[str, str]:
    config = finalize_precision(resolve_sft_request(parse_sft_request(json.dumps(FULL)), RECIPES), "bf16")
    out = {
        "recipe-llama32-1b-qlora.json": pretty(RECIPE),
        "sft-request-minimal.json": json.dumps(MINIMAL, indent=2) + "\n",
        "sft-request-full.json": json.dumps(FULL, indent=2) + "\n",
        "sft-request-unknown-field.json": rejected(UNKNOWN),
        "sft-request-unsupported.json": rejected(UNSUPPORTED),
        "resolved-config.json": pretty(config),
    }

    # Interrupted run: a resumable checkpoint survives a worker disconnect.
    resumable = checkpoint("run_b", "att_b1", 32, "resumable", config)
    out["checkpoint-resumable.json"] = pretty(resumable)
    out["checkpoint-weights-only.json"] = pretty(checkpoint("run_a", "att_a1", 96, "weights_only", config))

    artifact = ModelArtifactManifest.model_validate_json(json.dumps({
        "schema_version": 1, "artifact_id": "art_run_a", "kind": "lora_adapter", "run_id": "run_a",
        "attempt_id": "att_a1", "created_at": (START + timedelta(hours=1)).isoformat(),
        "resolved_config": config.model_dump(mode="json"),
        "runtime": RUNTIME.model_dump(mode="json"),
        "metrics": {"global_steps": 96, "supervised_tokens": 183412, "final_train_loss": 0.91,
                    "final_eval_loss": 1.12, "peak_vram_mib": 6650},
        "verification": {"verified_at": (START + timedelta(hours=1)).isoformat(),
                         "method": "clean_reload_generate", "passed": True,
                         "prompt_sha256": placeholder("reload prompt").sha256,
                         "output_sha256": placeholder("reload output").sha256},
        "files": [f.model_dump(mode="json") for f in files("art_run_a", [
            "adapter_config.json", "adapter_model.safetensors", "tokenizer.json",
            "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja",
        ])],
    }))
    out["model-artifact.json"] = pretty(artifact)

    # Succeeded run: validated, trained with evaluation, checkpointed, reloaded, ready.
    ok = EventLog("run_a", "att_a1")
    ok.change(None, "queued")
    ok.change("queued", "validating")
    ok.add({"type": "log", "stream": "system", "text": "Preflight passed: precision bf16, 7 LoRA modules"})
    ok.change("validating", "running")
    losses = {32: (1.84, 1.71), 64: (1.21, 1.30), 96: (0.91, 1.12)}
    for step, (loss, eval_loss) in losses.items():
        ok.add({"type": "metric", "step": step, "epoch": step / 32, "loss": loss, "eval_loss": eval_loss,
                "learning_rate": 1e-4 * (96 - step + 1) / 87, "supervised_tokens": 61137 * step // 32,
                "peak_vram_mib": 6650})
        manifest = pretty(checkpoint("run_a", "att_a1", step, "resumable", config))
        ok.add({"type": "checkpoint_saved", "checkpoint_id": f"ckpt_run_a_{step}", "global_step": step,
                "manifest": ref(manifest)})
    ok.change("running", "finalizing")
    ok.add({"type": "artifact_ready", "artifact_id": "art_run_a", "manifest": ref(out["model-artifact.json"])})
    ok.change("finalizing", "succeeded")
    out["run-events-succeeded.jsonl"] = ok.jsonl()

    oom = EventLog("run_c", "att_c1")
    oom.change(None, "queued")
    oom.change("queued", "validating")
    oom.change("validating", "running")
    oom.add({"type": "metric", "step": 4, "epoch": 0.125, "loss": 2.41, "peak_vram_mib": 8010})
    oom.change("running", "failed", error={
        "code": "out_of_memory", "retryable": False,
        "message": "CUDA ran out of memory at step 5 with batch 4 and 4096-token sequences",
    })
    out["run-events-oom.jsonl"] = oom.jsonl()

    cut = EventLog("run_b", "att_b1")
    cut.change(None, "queued")
    cut.change("queued", "validating")
    cut.change("validating", "running")
    cut.add({"type": "metric", "step": 16, "epoch": 0.5, "loss": 2.02, "peak_vram_mib": 6610})
    cut.add({"type": "checkpoint_saved", "checkpoint_id": resumable.checkpoint_id, "global_step": 32,
             "manifest": ref(out["checkpoint-resumable.json"])})
    cut.change("running", "interrupted", error={
        "code": "worker_disconnected", "retryable": True,
        "message": "Worker heartbeat missed for 5 minutes; last confirmed step 33",
    })
    cut.change("interrupted", "queued", attempt_id="att_b2")
    cut.change("queued", "validating")
    cut.add({"type": "log", "stream": "system", "text": f"Resuming from {resumable.checkpoint_id}"})
    cut.change("validating", "running")
    cut.add({"type": "metric", "step": 64, "epoch": 2.0, "loss": 1.25, "peak_vram_mib": 6650})
    out["run-events-interrupted.jsonl"] = cut.jsonl()
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, text in build_fixtures().items():
        (OUT / name).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
