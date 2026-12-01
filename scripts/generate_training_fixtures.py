"""Generate the training contract and run API fixtures deterministically.

These are contract examples, not results from real training. Model revisions, checksums, and runtime versions are placeholders. Run from the repository root:

    uv run --locked python scripts/generate_training_fixtures.py
"""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from modelforge.dataset_contracts import ArtifactRef
from modelforge.evaluation_contracts import EvalBaseModel, EvalCaseResult, EvalMetrics, EvalProtocol, EvalReport, EvalRequest, IncomparableEval
from modelforge.run_contracts import (
    AttemptPage,
    CheckpointPage,
    EventPage,
    JobPage,
    OutputPage,
    PreflightReport,
    RetryRunRequest,
    RunApiError,
    TrainingOptions,
)
from modelforge.training_contracts import (
    ArtifactFile,
    CheckpointManifest,
    DatasetVersionRef,
    ModelArtifactManifest,
    ModelRecipe,
    RunEvent,
    RuntimeFingerprint,
    SftConfigError,
    finalize_precision,
    parse_sft_request,
    resolve_sft_request,
)

FIXTURES = Path(__file__).resolve().parents[1] / "contracts" / "fixtures"
OUT = FIXTURES / "training"
RUNS_OUT = FIXTURES / "runs"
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

    # Preflight stops a run whose rows the recipe can't train on.
    blocked = EventLog("run_d", "att_d1")
    blocked.change(None, "queued")
    blocked.change("queued", "validating")
    blocked.add({"type": "preflight_completed", "passed": False, "dataset_issues": DATASET_ISSUES,
                 "total_dataset_issues": len(DATASET_ISSUES), "report": ref(preflight_report())})
    blocked.change("validating", "failed", error=DATASET_ERROR)
    out["run-events-preflight-failed.jsonl"] = blocked.jsonl()

    # A resumed attempt repeats steps after its checkpoint, so step 48 appears twice.
    saved = checkpoint("run_e", "att_e1", 32, "resumable", config)
    resumed = EventLog("run_e", "att_e1")
    for attempt, start in (("att_e1", {}), ("att_e2", {"start_checkpoint_id": saved.checkpoint_id, "start_step": 32})):
        resumed.change(*(("interrupted", "queued") if start else (None, "queued")), attempt_id=attempt)
        resumed.change("queued", "validating")
        resumed.add({"type": "preflight_completed", "passed": True, "report": ref(f"preflight report {attempt}")})
        resumed.add({"type": "attempt_pinned", "config_sha256": config.config_sha256,
                     "runtime_id": RUNTIME.runtime_id, **start})
        resumed.change("validating", "running")
        if not start:
            resumed.add({"type": "checkpoint_saved", "checkpoint_id": saved.checkpoint_id, "global_step": 32,
                         "manifest": ref(pretty(saved))})
        resumed.add({"type": "metric", "step": 48, "epoch": 1.5, "loss": 1.48, "peak_vram_mib": 6650})
        if not start:
            resumed.change("running", "interrupted", error=DISCONNECTED)
    out["run-events-resumed.jsonl"] = resumed.jsonl()
    return out


def row_issue(split: str, row_id: str, reason: str, message: str) -> dict:
    return {"code": "dataset_incompatible", "message": message,
            "row": {"split": split, "row_id": row_id, "reason": reason}}


DATASET_ISSUES = [
    row_issue("train", "train-12", "too_long", "The row has 2,310 tokens. The limit is 2,048."),
    row_issue("train", "train-40", "content_not_rendered", "The chat template leaves out text from message 3."),
    row_issue("validation", "validation-7", "no_supervised_tokens", "Nothing in the row would receive loss."),
]
DATASET_ERROR = {"code": "dataset_incompatible", "retryable": False,
                 "message": "3 rows can't be used with this recipe. Fix them, then start a new run."}
DISCONNECTED = {"code": "worker_disconnected", "retryable": True, "message": "The training worker stopped."}
WORKER_ERROR = {"code": "worker_incompatible", "retryable": True,
                "message": "The worker can't run this recipe. Fix the listed problems, then retry."}


def preflight_report() -> str:
    return pretty(PreflightReport.model_validate_json(json.dumps({
        "schema_version": 1, "run_id": "run_d", "attempt_id": "att_d1",
        "created_at": (START + timedelta(minutes=1)).isoformat(), "passed": False,
        "dataset_issues": DATASET_ISSUES,
    })))


def evaluation_example() -> EvalReport:
    suite = DatasetVersionRef(dataset_id="ds_held_out", version_id="dsv_held_out_1", manifest=placeholder("held-out suite"))
    request = EvalRequest.model_validate({
        "kind": "eval", "suite": suite, "target": {"kind": "base", "recipe": RECIPE.ref},
    })
    protocol = EvalProtocol(
        suite=suite, recipe=RECIPE.ref, base_model=RECIPE.base_model, tokenizer_revision=RECIPE.tokenizer_revision,
        chat_template_sha256=RECIPE.chat_template_sha256, chat_template_kwargs=RECIPE.chat_template_kwargs,
        quantization=RECIPE.defaults.quantization, precision="bf16", max_seq_length=RECIPE.max_seq_length_limit,
        max_new_tokens=request.max_new_tokens, runtime_id=RECIPE.runtime_id,
    )
    results = (EvalCaseResult(
        row_id="held-out:1", kind="text", prompt_sha256=placeholder("held-out prompt").sha256,
        prompt_tokens=21, output_tokens=5, output="The example order is in transit.",
        finish="stop", parse="not_applicable", correct=True,
    ),)
    return EvalReport(
        kind="eval_report", run_id="run_base_eval", attempt_id="att_base_eval1", request=request,
        protocol=protocol, protocol_sha256=protocol.fingerprint(), model=EvalBaseModel.from_recipe(RECIPE),
        runtime=RUNTIME, results=results, metrics=EvalMetrics.from_results(results), overlap=None,
    )


def build_run_fixtures() -> dict[str, str]:
    """Example run API responses for the run and model views."""
    config = finalize_precision(resolve_sft_request(parse_sft_request(json.dumps(FULL)), RECIPES), "bf16")
    time = lambda minutes: (START + timedelta(minutes=minutes)).isoformat()
    contact = lambda health, minutes: {"worker_id": "local", "health": health, "last_contact_at": time(minutes)}

    def run(run_id: str, state: str, sequence: int, **changes) -> dict:
        attempt = run_id.replace("run_", "att_") + str(changes.get("attempt_number", 1))
        return {
            "run_id": run_id, "attempt_id": attempt, "attempt_number": 1, "kind": "sft",
            "request": {"kind": "sft", "sft": FULL}, "state": state, "error": None, "worker": None,
            "worker_active": False, "created_at": time(0), "updated_at": time(sequence),
            "last_sequence": sequence, "artifact": None, **changes,
        }

    cpu = {"kind": "cpu_test", "request": {"kind": "cpu_test", "steps": 20}}
    runs = [
        run("run_queued", "queued", 1),
        run("run_training", "running", 12, worker=contact("connected", 12), worker_active=True),
        run("run_unreachable", "running", 12, worker=contact("disconnected", 9), worker_active=True),
        run("run_stopping", "cancelled", 13, worker=contact("stale", 12), worker_active=True, error={
            "code": "cancelled_by_user", "retryable": False, "message": "The run was cancelled."}),
        run("run_interrupted", "interrupted", 10, worker=contact("disconnected", 9), error=DISCONNECTED),
        run("run_e", "running", 15, attempt_number=2, worker=contact("connected", 15), worker_active=True),
        # The new attempt is queued, but the previous attempt's process hasn't exited yet.
        run("run_waiting", "queued", 11, attempt_number=2, worker_active=True),
        run("run_bad_worker", "interrupted", 4, worker=contact("disconnected", 3), error=WORKER_ERROR),
        run("run_d", "failed", 4, worker=contact("disconnected", 3), error=DATASET_ERROR),
        run("run_trained", "succeeded", 16, worker=contact("disconnected", 16),
            artifact=ref(build_fixtures()["model-artifact.json"])),
        run("run_cpu_active", "running", 12, **cpu),
        run("run_cpu", "succeeded", 24, **cpu, artifact=ref("cpu artifact")),
        run("run_unreadable", "failed", 2, request=None, error={
            "code": "config_invalid", "retryable": False,
            "message": "This ModelForge version cannot read the run request."}),
    ]
    saved = {"resolved_config": config.model_dump(mode="json"), "runtime": RUNTIME.model_dump(mode="json")}
    attempt = lambda number, **changes: {
        "run_id": "run_e", "attempt_id": f"att_e{number}", "number": number, "created_at": time(number * 5),
        "start_checkpoint_id": None, "launched_at": time(number * 5 + 1), "released_at": None, **saved, **changes}
    checkpoint_item = lambda step, available: {
        "checkpoint_id": f"ckpt_run_e_{step}", "run_id": "run_e", "attempt_id": "att_e1", "global_step": step,
        "created_at": time(step // 8), "available": available,
        "manifest": ref(pretty(checkpoint("run_e", "att_e1", step, "resumable", config)))}
    error = lambda code, message, **details: {"code": code, "message": message, **details}
    events = [json.loads(line) for line in build_fixtures()["run-events-resumed.jsonl"].splitlines()]
    examples = {
        "runs": (JobPage, {"runs": runs, "next_offset": None}),
        "attempts": (AttemptPage, {"next_offset": None, "attempts": [
            attempt(2, start_checkpoint_id="ckpt_run_e_32", worker=contact("connected", 15)),
            attempt(1, released_at=time(9), worker=contact("disconnected", 9)),
        ]}),
        "checkpoints": (CheckpointPage, {"next_offset": None, "checkpoints": [
            checkpoint_item(32, True), checkpoint_item(16, False)]}),
        "events": (EventPage, {
            "events": events, "next_after": len(events), "has_more": False}),
        "output": (OutputPage, {
            "run_id": "run_e", "attempt_id": "att_e2", "offset": 0, "next_offset": 33, "complete": False,
            "text": "Loading weights\nStep 48 of 96...\n"}),
        "retry_from_checkpoint": (RetryRunRequest, {
            "expected_attempt_id": "att_e2", "expected_event": events[-1],
            "start_from": "checkpoint", "checkpoint_id": "ckpt_run_e_32"}),
        "error_settings": (RunApiError, error(
            "config_invalid", "Check the training settings and try again.", total_issues=1, issues=[{
                "code": "unknown_setting", "message": "Unknown setting: settings.use_qlora",
                "field_path": ["settings", "use_qlora"]}])),
        "training_options": (TrainingOptions, {"available": True, "recipes": [RECIPE.model_dump(mode="json")]}),
        "training_options_unavailable": (TrainingOptions, {"available": False, "recipes": []}),
        "evaluation_report": (EvalReport, evaluation_example().model_dump(mode="json")),
        "evaluation_incomparable": (IncomparableEval, {
            "comparable": False, "reasons": ["The evaluation protocols differ."],
        }),
        "error_training_unavailable": (RunApiError, error(
            "training_unavailable", "Training isn't available on this controller yet.")),
        "error_attempt_changed": (RunApiError, error(
            "attempt_changed", "This run is on another attempt, so the request was not applied.")),
        "error_run_changed": (RunApiError, error(
            "run_changed", "This run has changed, so the request was not applied.")),
    }
    document = {"note": "Contract examples only. None of these are results from real runs."}
    for name, (model, example) in examples.items():
        document[name] = model.model_validate_json(json.dumps(example)).model_dump(mode="json")
    return {
        "run-api.json": json.dumps(document, indent=2) + "\n",
        "preflight-report.json": preflight_report(),
    }


def main() -> None:
    for directory, fixtures in ((OUT, build_fixtures()), (RUNS_OUT, build_run_fixtures())):
        directory.mkdir(parents=True, exist_ok=True)
        for name, text in fixtures.items():
            (directory / name).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
