"""Opt-in Gemma 3 1B text-only trial harness (ModelForge #28).

This drives the runtime's real `sft_stage.py` stages (preflight, train, verify) one at a time,
and the real `eval_stage.py` for the scored base/adapter comparison, so each phase has its own
report. It changes no recipe, stage, or shared module. The trial
recipe is the unverified candidate in `recipe_candidates/`, completed with trial settings and
written only into the scratch folder. `recipes/` is never touched, so the catalog is unchanged.

Nothing here reaches the network. Every phase sets HF_HUB_OFFLINE=1 and points the Hugging Face
cache at SCRATCH/hf, which `stage-assets` fills from a local, pinned copy of the model files.

Run from runtimes/unsloth. `stage-assets`, `prepare` and `report` need only the controller
environment. `preflight`, `train`, `resume`, `verify` and `compare` need the locked runtime's
Python and a GPU:

    python gemma3_trial.py stage-assets --scratch S --assets DIR [--weights-sha256 HEX]
    python gemma3_trial.py prepare      --scratch S
    python gemma3_trial.py preflight    --scratch S --python .venv/bin/python
    python gemma3_trial.py train        --scratch S --python .venv/bin/python
    python gemma3_trial.py resume       --scratch S --python .venv/bin/python --checkpoint-step 10
    python gemma3_trial.py verify       --scratch S --python .venv/bin/python   # fresh-process reload
    python gemma3_trial.py compare      --scratch S --python .venv/bin/python   # scored held-out base vs adapter
    python gemma3_trial.py compare-expanded --scratch S --python .venv/bin/python  # frozen 32-case suite only
    python gemma3_trial.py context      --scratch S --python .venv/bin/python   # long-sequence VRAM evidence
    python gemma3_trial.py report       --scratch S

Every output is written to a new file. A phase never overwrites an earlier report. `resume`
copies a verified checkpoint into a fresh attempt folder in the same scratch; it never writes to
the attempt that produced the checkpoint.

`context` is a separate, opt-in long-sequence evidence path. It needs its own fresh scratch folder
and never changes the ordinary smoke attempt. It generates deterministic synthetic text that is
independent of the fixtures, measures it with the pinned tokenizer, then trains three batch-1 steps
at the recipe's 1024-token ceiling. See `context_probe.py` for the CPU-only tokenizer measurement.
"""

import argparse
import hashlib
import io
import json
import math
import os
import queue
import random
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

from modelforge.chat_rendering import render_chat
from modelforge.checkpoint_store import checkpoint_id, matches
from modelforge.dataset_contracts import ArtifactRef, ConversationRow, DatasetManifest
from modelforge.eval_scoring import case_from_row, compare_reports, count_overlap, score_case, validate_report_suite
from modelforge.evaluation_contracts import (
    SCORER_VERSION,
    EvalAdapterModel,
    EvalAdapterTarget,
    EvalBaseModel,
    EvalBaseTarget,
    EvalCounts,
    EvalMetrics,
    EvalProtocol,
    EvalReport,
    EvalRequest,
    ResolvedEvalConfig,
)
from modelforge.local_attempt_host import input_files, worker_environment
from modelforge.process_lock import gpu_lock_path, try_lock
from modelforge.sft_preflight import prepare_split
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
    check_model_files,
    finalize_precision,
    resolve_sft_request,
)
from modelforge.worker_protocol import (
    CHECKPOINTS,
    CONFIG,
    EVAL_ADAPTER,
    EVAL_OUTPUT,
    INPUTS,
    MODEL,
    MODEL_MANIFEST,
    OUTBOX,
    RUNTIME,
    SPEC,
    START_CHECKPOINT,
    STAGE_CHANNEL,
    STAGE_MESSAGE,
    AttemptSpec,
    CheckpointWritten,
    EvalAttemptSpec,
    EvalRawCase,
    EvaluationDone,
    LogLine,
    MetricPoint,
    PreflightOutcome,
    StageFailed,
    TrainingDone,
    VerificationDone,
    copy_new,
    measure_files,
    open_worker_file,
    sync_directory,
    write_new,
)

HERE = Path(__file__).resolve().parent
CANDIDATE = HERE / "recipe_candidates" / "gemma-3-1b-it-4bit.json"
FIXTURES = HERE / "fixtures"
STAGE_FILE = HERE / "sft_stage.py"
EVAL_STAGE_FILE = HERE / "eval_stage.py"
LOCK_FILE = HERE / "uv.lock"

# Raw SHA-256 of the archived tokenizer files at the candidate revision. The same pins are used by
# tests/test_gemma3_recipe.py. Model weights have no pin in the repository (see stage_assets).
TOKENIZER_DIGESTS = {
    "config.json": "91ad9db2500cf0bce892e8683170942999155dba2c460acb48eccbf05b2799e6",
    "tokenizer_config.json": "a622f3103725cffe1f19deed01e8675cea4443bc3eff27680f9484e5dc4acf7b",
    "tokenizer.json": "4667f2089529e8e7657cfb6d1c19910ae71ff5f28aa7ab2ff2763330affad795",
}
# The same patterns that modelforge.base_snapshot downloads. Nothing else is staged.
SNAPSHOT_PATTERNS = ("*.json", "*.safetensors", "*.jinja", "*.model", "*.txt")
WEIGHTS = "model.safetensors"

RECIPE_ID = "gemma-3-1b-it-4bit"
RUN_ID = "gemma3-trial"
ATTEMPT_ID = "gemma3-trial-1"
# A retry is a new attempt in the same run, so the checkpoint keeps its original provenance.
RESUME_ATTEMPT_ID = "gemma3-trial-2"
RESUME_STEP = 10
# Candidate fields the trial completes. Gemma 3 has the same projection names as Llama. These
# values are a trial's starting point, not verified settings. Rows are short, so 1024 is a ceiling.
TRIAL_RECIPE_FIELDS = {
    "supports_packing": False,
    "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "max_seq_length_limit": 1024,
    "defaults": {
        "epochs": None, "max_steps": 30, "learning_rate": 0.0002, "per_device_batch_size": 2,
        "gradient_accumulation_steps": 4, "warmup_steps": 3, "lora_r": 16, "lora_alpha": 16,
        "lora_dropout": 0.0, "quantization": "4bit", "max_seq_length": 1024, "seed": 3407,
        "loss_target": "assistant_only", "packing": False, "eval_every_steps": 10,
        "save_every_steps": 10, "keep_checkpoints": 3,
    },
}
CREATED_AT = "2026-12-08T00:00:00+00:00"
SMI_SECONDS = 1.0
# A new scratch folder keeps every phase's outputs immutable, so changing these means a new trial.
EVAL_SUITE_ID = "ds_gemma3_heldout_text"
EVAL_SUITE_VERSION = "dsv_gemma3_heldout_text_1"
EVAL_MAX_NEW_TOKENS = 64
EVAL_BASE_RUN_ID = "gemma3-trial-eval-base"
EVAL_ADAPTER_RUN_ID = "gemma3-trial-eval-adapter"

# The expanded benchmark is a fixed 32-case test fixture. It is deliberately separate from the
# eight-case suite and from every scratch dataset/report path, so adding it cannot rewrite the
# recorded comparison. The digest pins the exact bytes; there is no command-line path selector.
EXPANDED_FIXTURE = HERE.parent.parent / "tests" / "fixtures" / "gemma3-expanded-heldout-text.rows.jsonl"
EXPANDED_FIXTURE_SHA256 = "61d9b1f262dbb4f4af96f58af8a86fff899e8dc11e106ea22b3c8492c1a43e45"
EXPANDED_SUITE_ID = "ds_gemma3_expanded_heldout_text"
EXPANDED_SUITE_VERSION = "dsv_gemma3_expanded_heldout_text_1"
EXPANDED_SUITE_SIZE = 32
EXPANDED_GROUP_NAMES = (
    "destination_city_no_system",
    "numeric_reference_no_system",
    "issue_label_no_system",
    "destination_city_with_system",
)
EXPANDED_GROUP_SIZE = 8
EXPANDED_MAX_NEW_TOKENS = 64
EXPANDED_EVAL_BASE_RUN_ID = "gemma3-trial-eval-expanded-base"
EXPANDED_EVAL_ADAPTER_RUN_ID = "gemma3-trial-eval-expanded-adapter"

# Long-sequence evidence is deliberately separate from the ordinary smoke attempt. It uses its own
# attempt, reports, datasets, and fresh scratch folder. The text is calibrated with the pinned
# tokenizer to land near the recipe's 1024-token ceiling, then trained for only a few batch-1 steps.
CONTEXT_PROBE_FILE = HERE / "context_probe.py"
CONTEXT_ATTEMPT_ID = "gemma3-context-1"
CONTEXT_RUN_ID = "gemma3-context"
CONTEXT_MAX_SEQ_LENGTH = 1024
CONTEXT_MIN_TOKENS = 960
CONTEXT_STEPS = 3
CONTEXT_BATCH_SIZE = 1
CONTEXT_TRAIN_ROWS = 3
CONTEXT_SEED = 20261208
CONTEXT_WORDS = (
    "amber", "basalt", "cinder", "dahlia", "ember", "fathom", "garnet", "harbor", "indigo",
    "juniper", "kelp", "lantern", "meadow", "nectar", "obsidian", "prairie", "quartz", "ripple",
    "saffron", "tundra", "umber", "vellum", "willow", "xenon", "yarrow", "zephyr", "alder",
    "birch", "cedar", "dune", "elm", "fern", "granite", "hazel", "ivory", "jasper", "kestrel",
    "lichen", "moss", "nickel", "onyx", "pebble", "quill", "raven", "slate", "thistle", "violet",
    "walnut", "yonder", "zircon",
)


class TrialError(SystemExit):
    """A refusal with a message for the person running the trial."""

    def __init__(self, message: str):
        super().__init__(f"gemma3_trial: {message}")


# ==================== Paths and small helpers ====================


class Layout:
    """Every path the trial uses, derived from the one scratch folder."""

    def __init__(self, scratch: Path):
        self.scratch = Path(os.path.abspath(scratch))
        self.hub = self.scratch / "hf" / "hub"
        self.snapshot = (
            self.hub / ("models--" + _candidate()["base_model"]["repo_id"].replace("/", "--"))
            / "snapshots" / _candidate()["base_model"]["revision"]
        )
        self.assets = self.scratch / "assets.json"
        self.datasets = self.scratch / "datasets"
        self.recipe = self.scratch / "trial-recipe.json"
        self.request = self.scratch / "request.json"
        self.plan = self.scratch / "plan.json"
        self.reports = self.scratch / "reports"
        self.folder = self.scratch / "attempts" / ATTEMPT_ID
        self.resume_folder = self.scratch / "attempts" / RESUME_ATTEMPT_ID
        self.evals = self.scratch / "evals"
        self.cache = self.scratch / "cache"
        # The expanded benchmark has its own suite, evaluations and reports so the eight-case
        # comparison already recorded in this scratch is never replaced.
        self.expanded = self.scratch / "expanded"
        self.expanded_datasets = self.expanded / "datasets"
        self.expanded_reports = self.expanded / "reports"
        self.expanded_evals = self.expanded / "evals"
        # Long-sequence evidence never shares the ordinary attempt, plan, or reports.
        self.context = self.scratch / "context"
        self.context_recipe = self.context / "recipe.json"
        self.context_plan = self.context / "plan.json"
        self.context_request = self.context / "request.json"
        self.context_datasets = self.context / "datasets"
        self.context_shard = self.context / "train.rows.jsonl"
        self.context_folder = self.scratch / "attempts" / CONTEXT_ATTEMPT_ID

    def report(self, phase: str) -> Path:
        return self.reports / f"{phase}.json"

    def eval_folder(self, target: str) -> Path:
        return self.evals / target

    def expanded_report(self, phase: str) -> Path:
        return self.expanded_reports / f"{phase}.json"

    def expanded_eval_folder(self, target: str) -> Path:
        return self.expanded_evals / target


def _candidate() -> dict:
    return json.loads(CANDIDATE.read_bytes())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def attempt_sha256(folder: Path) -> str:
    """A read-only content digest, used to show that a resume didn't write to its source attempt."""
    digest = hashlib.sha256()
    for path in sorted(folder.rglob("*")):
        if not stat.S_ISREG(path.lstat().st_mode):
            continue
        relative = path.relative_to(folder).as_posix()
        digest.update(relative.encode("utf-8") + b"\0" + sha256_file(path).encode("ascii") + b"\n")
    return digest.hexdigest()


def write_json_new(path: Path, value) -> None:
    """Save a report without replacing an earlier one."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        write_new(path, (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    except FileExistsError:
        raise TrialError(f"{path.name} already exists. Choose a new scratch folder instead of overwriting it.") from None


def read_json(path: Path, what: str):
    try:
        return json.loads(path.read_bytes())
    except (OSError, ValueError):
        raise TrialError(f"{what} is missing or unreadable. Run the earlier phase first.") from None


def require_absolute_scratch(scratch: Path) -> Path:
    if not scratch.is_absolute():
        raise TrialError("--scratch must be an absolute path, so every artifact location is explicit.")
    return scratch


# ==================== stage-assets: local pinned files into an offline cache ====================


def snapshot_file_names(source: Path) -> list[str]:
    """Regular, top-level files that match the snapshot patterns. Links and folders are refused."""
    from fnmatch import fnmatch

    names = []
    for entry in sorted(source.iterdir()):
        if not any(fnmatch(entry.name, pattern) for pattern in SNAPSHOT_PATTERNS):
            continue
        if not stat.S_ISREG(entry.lstat().st_mode):
            raise TrialError(f"{entry.name} is a link or special file. Supply regular files only.")
        names.append(entry.name)
    return names


def stage_assets(layout: Layout, source: Path, weights_sha256: str | None) -> dict:
    """Verify the pinned tokenizer files, then copy the model snapshot into SCRATCH/hf.

    The weights digest isn't recorded in the repository. Without --weights-sha256, the harness only
    records the digest it measured, and says so in assets.json: it isn't a verification.
    """
    if not source.is_dir():
        raise TrialError("--assets must be a folder with the pinned model files.")
    names = snapshot_file_names(source)
    missing = [name for name in (*TOKENIZER_DIGESTS, WEIGHTS) if name not in names]
    if missing:
        raise TrialError(f"--assets is missing {', '.join(missing)}. Sharded weights aren't supported by this trial.")
    digests = {name: sha256_file(source / name) for name in names}
    for name, expected in TOKENIZER_DIGESTS.items():
        if digests[name] != expected:
            raise TrialError(f"SHA-256 mismatch for {name}: expected {expected}, got {digests[name]}.")
    if weights_sha256 is not None and digests[WEIGHTS] != weights_sha256.lower():
        raise TrialError(f"SHA-256 mismatch for {WEIGHTS}: expected {weights_sha256.lower()}, got {digests[WEIGHTS]}.")
    if os.path.lexists(layout.snapshot):
        raise TrialError("The scratch cache already has this snapshot. Choose a new scratch folder.")
    layout.snapshot.mkdir(mode=0o700, parents=True)
    for name in names:
        with (source / name).open("rb") as stream:
            copy_new(stream, layout.snapshot / name)
        if sha256_file(layout.snapshot / name) != digests[name]:
            raise TrialError(f"{name} changed while it was copied.")
    refs = layout.snapshot.parent.parent / "refs"
    refs.mkdir(mode=0o700)
    (refs / "main").write_text(_candidate()["base_model"]["revision"], encoding="utf-8")
    record = {
        "repo_id": _candidate()["base_model"]["repo_id"], "revision": _candidate()["base_model"]["revision"],
        "files": digests, "verified_against_repository_pins": sorted(TOKENIZER_DIGESTS),
        "weights_sha256_verified": weights_sha256 is not None,
        "note": None if weights_sha256 is not None else (
            "model.safetensors has no pinned digest in the repository. Its digest was measured, not verified."),
    }
    write_json_new(layout.assets, record)
    return record


# ==================== prepare: recipe, synthetic text-only data, attempt folder ====================


def runtime_id(lock: bytes) -> str:
    """The runtime ID that worker preflight computes from this lock and the locked Unsloth version."""
    import tomllib

    unsloth = next(p["version"] for p in tomllib.loads(lock.decode("utf-8"))["package"] if p["name"] == "unsloth")
    return f"mf-unsloth-{unsloth}-lock-{hashlib.sha256(lock).hexdigest()[:12]}"


def trial_recipe(lock: bytes) -> ModelRecipe:
    """The candidate plus trial settings. The candidate's pins and status are kept as they are."""
    candidate = _candidate()
    return ModelRecipe.model_validate_json(json.dumps({**candidate, **TRIAL_RECIPE_FIELDS, "runtime_id": runtime_id(lock)}))


def text_only_rows(name: str) -> list[ConversationRow]:
    """Synthetic fixture rows without tool definitions, calls or results. Gemma 3 doesn't support tools."""
    rows = []
    for line in (FIXTURES / f"spike-{name}.rows.jsonl").read_text(encoding="utf-8").splitlines():
        row = ConversationRow.model_validate_json(line)
        if not row.tools and all(m.role in ("system", "user", "assistant") and not getattr(m, "tool_calls", ()) for m in row.messages):
            rows.append(row)
    return rows


def held_out_text_rows() -> tuple[ConversationRow, ...]:
    """Load the dedicated tool-free synthetic suite; never substitute tuning data."""
    eligible = tuple(ConversationRow.model_validate_json(line) for line in
                     (FIXTURES / "gemma3-held-out-text.rows.jsonl").read_text(encoding="utf-8").splitlines())
    cases = [case_from_row(row) for row in eligible]
    if not cases or any(case.kind != "text" or row.tools or any(
        msg.role not in ("system", "user", "assistant") or getattr(msg, "tool_calls", ())
        for msg in row.messages
    ) for row, case in zip(eligible, cases, strict=True)):
        raise TrialError("The held-out Gemma fixture must contain only tool-free text cases.")
    if len({row.row_id for row in eligible}) != len(eligible):
        raise TrialError("The held-out test fixture repeats a row ID. No rows were selected.")
    prior = [ConversationRow.model_validate_json(line)
             for name in ("train", "validation")
             for line in (FIXTURES / f"spike-{name}.rows.jsonl").read_text(encoding="utf-8").splitlines()]
    if overlap := count_overlap([case_from_row(row) for row in eligible], prior):
        raise TrialError(
            f"{overlap} held-out plain-text row(s) overlap the training or validation data. "
            "No rows were selected."
        )
    return tuple(sorted(eligible, key=lambda row: row.row_id))


def _dataset_payload(
    rows: list[ConversationRow] | tuple[ConversationRow, ...], *, dataset_id: str, version_id: str, name: str,
    source_id: str, filename: str,
) -> tuple[bytes, bytes, DatasetManifest]:
    shard = ("\n".join(row.model_dump_json() for row in rows) + "\n").encode("utf-8")
    manifest = DatasetManifest.model_validate_json(json.dumps({
        "schema_version": 1, "dataset_id": dataset_id, "version_id": version_id,
        "version_number": 1, "name": name, "created_at": CREATED_AT,
        "sources": [{"source_id": source_id, "filename": filename, "format": "messages_jsonl",
                     "artifact": ArtifactRef.from_bytes(shard).model_dump()}],
        "shards": [{"artifact": ArtifactRef.from_bytes(shard).model_dump(), "row_count": len(rows)}],
        "validation": {"total_rows": len(rows), "accepted_rows": len(rows), "rejected_rows": 0},
    }))
    return shard, (manifest.model_dump_json(indent=2) + "\n").encode("utf-8"), manifest


def build_dataset(layout: Layout, name: str) -> tuple[DatasetVersionRef, ArtifactRef]:
    rows = text_only_rows(name)
    if not rows:
        raise TrialError(f"No text-only {name} rows in the fixtures.")
    shard, raw, manifest = _dataset_payload(
        rows, dataset_id=f"ds_gemma3_trial_{name}", version_id=f"dsv_gemma3_trial_{name}_1",
        name=f"Gemma 3 trial {name} (synthetic, text only)", source_id=f"{name}-source",
        filename=f"gemma3-{name}.rows.jsonl",
    )
    folder = layout.datasets / name
    folder.mkdir(mode=0o700, parents=True)
    (folder / "shard.jsonl").write_bytes(shard)
    (folder / "manifest.json").write_bytes(raw)
    ref = DatasetVersionRef(dataset_id=manifest.dataset_id, version_id=manifest.version_id,
                            manifest=ArtifactRef.from_bytes(raw))
    return ref, ArtifactRef.from_bytes(shard)


def held_out_suite(layout: Layout) -> tuple[DatasetVersionRef, bytes, bytes]:
    """Pin the eight held-out text cases once per scratch folder, without replacing existing bytes."""
    rows = held_out_text_rows()
    shard, raw, manifest = _dataset_payload(
        rows, dataset_id=EVAL_SUITE_ID, version_id=EVAL_SUITE_VERSION,
        name="Gemma 3 held-out text answers (synthetic)", source_id="gemma-heldout",
        filename="gemma3-held-out-text.rows.jsonl",
    )
    folder = layout.datasets / "held-out"
    if os.path.lexists(folder):
        try:
            existing = ((folder / "shard.jsonl").read_bytes(), (folder / "manifest.json").read_bytes())
        except OSError:
            raise TrialError("The held-out evaluation dataset is incomplete. Choose a new scratch folder.") from None
        if existing != (shard, raw):
            raise TrialError("The held-out evaluation dataset in this scratch folder doesn't match the fixture.")
    else:
        folder.mkdir(mode=0o700, parents=True)
        write_new(folder / "shard.jsonl", shard)
        write_new(folder / "manifest.json", raw)
    ref = DatasetVersionRef(dataset_id=manifest.dataset_id, version_id=manifest.version_id,
                            manifest=ArtifactRef.from_bytes(raw))
    return ref, shard, raw


def expanded_held_out_text_rows() -> tuple[ConversationRow, ...]:
    """Load the pinned 32-case expanded suite. There is no way to choose another path."""
    try:
        raw = EXPANDED_FIXTURE.read_bytes()
    except OSError:
        raise TrialError("The expanded held-out fixture is missing. Restore the pinned test file.") from None
    if hashlib.sha256(raw).hexdigest() != EXPANDED_FIXTURE_SHA256:
        raise TrialError("The expanded held-out fixture doesn't match its pinned bytes. Nothing was evaluated.")
    rows = tuple(ConversationRow.model_validate_json(line) for line in raw.splitlines())
    expected_ids = tuple(f"gemma-expanded:{index}" for index in range(1, EXPANDED_SUITE_SIZE + 1))
    if len(rows) != EXPANDED_SUITE_SIZE or tuple(row.row_id for row in rows) != expected_ids:
        raise TrialError("The expanded held-out fixture must contain the frozen 32 cases in order.")
    for index, row in enumerate(rows):
        case = case_from_row(row)
        if case.kind != "text" or row.tools or any(
            message.role not in ("system", "user", "assistant") or getattr(message, "tool_calls", ())
            for message in row.messages
        ):
            raise TrialError("The expanded held-out fixture must contain only tool-free text cases.")
        has_system = row.messages[0].role == "system"
        if has_system != (index >= 3 * EXPANDED_GROUP_SIZE):
            raise TrialError("The expanded held-out fixture doesn't match its frozen groups.")
    prior = [ConversationRow.model_validate_json(line)
             for name in ("train", "validation", "test")
             for line in (FIXTURES / f"spike-{name}.rows.jsonl").read_text(encoding="utf-8").splitlines()]
    prior.extend(held_out_text_rows())
    if overlap := count_overlap([case_from_row(row) for row in rows], prior):
        raise TrialError(
            f"{overlap} expanded held-out case(s) overlap the fixtures. No cases were selected.")
    return rows


def expanded_held_out_suite(layout: Layout) -> tuple[DatasetVersionRef, bytes, bytes]:
    """Pin the 32 expanded cases under expanded/datasets, separate from the eight-case suite."""
    rows = expanded_held_out_text_rows()
    shard, raw, manifest = _dataset_payload(
        rows, dataset_id=EXPANDED_SUITE_ID, version_id=EXPANDED_SUITE_VERSION,
        name="Gemma 3 expanded held-out text (synthetic, test only)", source_id="gemma-expanded",
        filename="gemma3-expanded-heldout-text.rows.jsonl",
    )
    folder = layout.expanded_datasets / "held-out-expanded"
    if os.path.lexists(folder):
        try:
            existing = ((folder / "shard.jsonl").read_bytes(), (folder / "manifest.json").read_bytes())
        except OSError:
            raise TrialError("The expanded held-out dataset is incomplete. Choose a new scratch folder.") from None
        if existing != (shard, raw):
            raise TrialError("The expanded held-out dataset in this scratch folder doesn't match the fixture.")
    else:
        folder.mkdir(mode=0o700, parents=True)
        write_new(folder / "shard.jsonl", shard)
        write_new(folder / "manifest.json", raw)
    ref = DatasetVersionRef(dataset_id=manifest.dataset_id, version_id=manifest.version_id,
                            manifest=ArtifactRef.from_bytes(raw))
    return ref, shard, raw


def request_settings(max_steps: int | None, batch_size: int | None, max_seq_length: int | None) -> dict:
    """Only values the caller gave. Anything else resolves from the recipe and is recorded as such."""
    asked = {"max_steps": max_steps, "per_device_batch_size": batch_size, "max_seq_length": max_seq_length}
    return {name: value for name, value in asked.items() if value is not None}


def prepare(layout: Layout, max_steps: int | None, batch_size: int | None, max_seq_length: int | None) -> dict:
    if not layout.assets.exists():
        raise TrialError("Run stage-assets first. The pinned files must be in the scratch cache.")
    if os.path.lexists(layout.folder) or layout.plan.exists():
        raise TrialError("This scratch folder already has an attempt. Choose a new scratch folder.")
    recipe = trial_recipe(LOCK_FILE.read_bytes())
    train_ref, train_shard = build_dataset(layout, "train")
    validation_ref, validation_shard = build_dataset(layout, "validation")
    request = SftRequest.model_validate({
        "schema_version": 1, "method": "sft_lora", "recipe": {"recipe_id": recipe.recipe_id,
                                                              "recipe_version": recipe.recipe_version},
        "train_dataset": train_ref.model_dump(mode="json"), "validation_dataset": validation_ref.model_dump(mode="json"),
        "settings": request_settings(max_steps, batch_size, max_seq_length),
        "output_label": "gemma3 trial", "acknowledge_unverified_recipe": True,
    })
    config = resolve_sft_request(request, {recipe.recipe_id: recipe})
    spec = AttemptSpec(
        schema_version=1, run_id=RUN_ID, attempt_id=ATTEMPT_ID, fence="gemma3-trial", config=config,
        train=input_files("train", [train_shard]), validation=input_files("validation", [validation_shard]),
    )
    # Build the folder as LocalAttemptHost.prepare does: copy inputs, measure them, then write the spec.
    layout.folder.mkdir(mode=0o700, parents=True)
    for file, source in ((spec.train[0], "train"), (spec.validation[0], "validation")):
        with (layout.datasets / source / "shard.jsonl").open("rb") as stream:
            copy_new(stream, layout.folder / file.path)
    (layout.folder / OUTBOX / CHECKPOINTS).mkdir(mode=0o700, parents=True)
    measure_files(layout.folder, INPUTS)
    write_new(layout.folder / SPEC, spec.encode())
    sync_directory(layout.folder)
    write_json_new(layout.recipe, json.loads(recipe.model_dump_json()))
    write_json_new(layout.request, json.loads(request.model_dump_json()))
    plan = {
        "recipe_id": recipe.recipe_id, "recipe_status": recipe.status, "runtime_id": recipe.runtime_id,
        "config_sha256": config.config_sha256, "settings": json.loads(config.settings.model_dump_json()),
        "resolutions": [json.loads(r.model_dump_json()) for r in config.resolutions],
        "train_rows": len(text_only_rows("train")), "validation_rows": len(text_only_rows("validation")),
        "attempt_folder": str(layout.folder), "hf_hub_cache": str(layout.hub),
        "in_catalog": False,
    }
    write_json_new(layout.plan, plan)
    return plan


# ==================== Long-sequence evidence: deterministic text, real tokenizer, batch 1 ====================


def _context_fixture_rows() -> list[ConversationRow]:
    """Every fixture row the generated text must not overlap, including the held-out suite."""
    rows = []
    for name in ("train", "validation", "test"):
        rows.extend(ConversationRow.model_validate_json(line) for line in
                    (FIXTURES / f"spike-{name}.rows.jsonl").read_text(encoding="utf-8").splitlines())
    rows.extend(held_out_text_rows())
    return rows


def _context_row(row_id: str, index: int, word_count: int, seed: int) -> ConversationRow:
    """One deterministic synthetic row. The same seed, index, and word count produce the same text."""
    rng = random.Random(seed + index)
    words = [rng.choice(CONTEXT_WORDS) for _ in range(word_count)]
    split = max(1, (word_count * 3) // 5)
    user_text = f"Synthetic long note {index + 1}: {' '.join(words[:split])}."
    assistant_text = f"Summary: {' '.join(words[split:])}."
    return ConversationRow.model_validate({
        "row_id": row_id,
        "source": {"source_id": "gemma-context-synthetic", "line_number": index + 1},
        "messages": (
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": assistant_text},
        ),
    })


def _rendered_token_count(tokenizer, recipe: ModelRecipe, row: ConversationRow) -> int:
    """Count the tokens a row really renders to. This is calibration, not the evidence record."""
    try:
        rendered = render_chat(tokenizer, recipe, row.messages, row.tools)
        return len(tokenizer(rendered, add_special_tokens=False)["input_ids"])
    except Exception:
        raise TrialError("The pinned tokenizer couldn't render or count a long-context row.") from None


def _context_independence(rows: tuple[ConversationRow, ...]) -> dict:
    """Show that the generated rows are new text, not a copy of any fixture or held-out case."""
    prior = _context_fixture_rows()
    prior_ids = {row.row_id for row in prior}
    repeated = [row.row_id for row in rows if row.row_id in prior_ids]
    if repeated:
        raise TrialError("The long-context row IDs overlap an existing fixture. No training was started.")
    overlap = count_overlap([case_from_row(row) for row in rows], prior)
    if overlap:
        raise TrialError(
            f"{overlap} long-context row(s) overlap the fixtures or held-out text. No training was started.")
    return {"overlap": 0, "compared_fixture_rows": len(prior), "row_ids_unique": True}


def build_context_rows(
    tokenizer, recipe: ModelRecipe, *, max_seq_length: int = CONTEXT_MAX_SEQ_LENGTH,
    min_tokens: int = CONTEXT_MIN_TOKENS, row_count: int = CONTEXT_TRAIN_ROWS,
    seed: int = CONTEXT_SEED,
) -> tuple[tuple[ConversationRow, ...], dict]:
    """Build long synthetic rows near the limit and prove their rendered and supervised lengths.

    The text is deterministic. The pinned tokenizer picks the largest word prefix that still fits,
    so the evidence is a real near-limit row rather than a short row with a larger declared limit.
    """
    if not 0 < min_tokens <= max_seq_length:
        raise TrialError("The long-context token target must be positive and no larger than the sequence limit.")
    if row_count < 1:
        raise TrialError("At least one long-context training row is required.")

    rows: list[ConversationRow] = []
    for index in range(row_count):
        row_id = f"gemma-context-train-{index + 1}"
        low, high, best = 2, 4000, None
        while low <= high:
            middle = (low + high) // 2
            candidate = _context_row(row_id, index, middle, seed)
            tokens = _rendered_token_count(tokenizer, recipe, candidate)
            if tokens <= max_seq_length:
                best = (candidate, tokens)
                low = middle + 1
            else:
                high = middle - 1
        if best is None or best[1] < min_tokens:
            actual = "none" if best is None else f"{best[1]:,}"
            raise TrialError(
                f"Long-context row {row_id} fits only {actual} tokens, below the {min_tokens:,}-token target. "
                "No training was started.")
        rows.append(best[0])

    prepared = prepare_split(tokenizer, recipe, max_seq_length, "train", rows)
    if prepared.issues:
        reasons = ", ".join(sorted({issue.row.reason for issue in prepared.issues if issue.row}))
        raise TrialError(f"The long-context rows failed preflight ({reasons}). No training was started.")
    if len(prepared.rows) != len(rows):
        raise TrialError("The tokenizer didn't encode every long-context row. No training was started.")

    records = []
    for row, encoded in zip(rows, prepared.rows, strict=True):
        rendered = render_chat(tokenizer, recipe, row.messages, row.tools)
        try:
            direct_ids = tuple(tokenizer(rendered, add_special_tokens=False)["input_ids"])
        except Exception:
            raise TrialError("The pinned tokenizer couldn't re-check a long-context render.") from None
        if tuple(encoded.input_ids) != direct_ids:
            raise TrialError(f"Long-context row {row.row_id} encoded differently from its rendered text.")
        if len(encoded.input_ids) > max_seq_length:
            raise TrialError(f"Long-context row {row.row_id} exceeds the sequence limit and would be cut.")
        if len(encoded.labels) != len(encoded.input_ids):
            raise TrialError(f"Long-context row {row.row_id} has a different label count than token count.")
        if encoded.supervised_tokens < 1:
            raise TrialError(f"Long-context row {row.row_id} has no supervised tokens.")
        records.append({
            "row_id": row.row_id,
            "rendered_chars": len(rendered),
            "rendered_sha256": hashlib.sha256(rendered.encode("utf-8")).hexdigest(),
            "input_tokens": len(encoded.input_ids),
            "supervised_tokens": encoded.supervised_tokens,
            "max_seq_length": max_seq_length,
            "within_limit": True,
            "truncated": False,
            "labels_match_inputs": True,
            "direct_tokenization_matches": True,
        })

    independence = _context_independence(tuple(rows))
    report = {
        "phase": "context-tokenize",
        "passed": True,
        "max_seq_length": max_seq_length,
        "min_tokens": min_tokens,
        "row_count": len(rows),
        "rows": records,
        "min_input_tokens": min(record["input_tokens"] for record in records),
        "max_input_tokens": max(record["input_tokens"] for record in records),
        "min_supervised_tokens": min(record["supervised_tokens"] for record in records),
        "max_supervised_tokens": max(record["supervised_tokens"] for record in records),
        "all_within_limit": True,
        "no_truncation": True,
        "labels_match_inputs": True,
        "independence": independence,
        "generator": {
            "seed": seed,
            "row_count": row_count,
            "vocabulary_sha256": hashlib.sha256(json.dumps(CONTEXT_WORDS).encode("utf-8")).hexdigest(),
        },
        "note": (
            "Rendered and supervised lengths come from the pinned tokenizer and the shared encode_row/prepare_split "
            "path. The rows fit the limit, so training receives them without cutting tokens."
        ),
    }
    return tuple(rows), report


def check_context_probe(report: Mapping, shard: bytes) -> tuple[ConversationRow, ...]:
    """Reject a tokenizer report that is incomplete, truncated, below target, or not the pinned model."""
    if not report.get("passed") or not report.get("no_truncation") or not report.get("all_within_limit"):
        raise TrialError("The tokenizer report didn't prove an untruncated long-context row. No training was started.")
    if report.get("phase") != "context-tokenize":
        raise TrialError("The tokenizer report is for a different phase. No training was started.")
    if (report.get("max_seq_length"), report.get("min_tokens")) != (CONTEXT_MAX_SEQ_LENGTH, CONTEXT_MIN_TOKENS):
        raise TrialError("The tokenizer report used different long-context settings. No training was started.")
    if report.get("dataset_sha256") != ArtifactRef.from_bytes(shard).sha256:
        raise TrialError("The long-context rows changed after they were measured. No training was started.")
    tokenizer = report.get("tokenizer")
    if not isinstance(tokenizer, Mapping) or tokenizer.get("pins_match") is not True:
        raise TrialError("The tokenizer report doesn't prove the pinned tokenizer files. No training was started.")
    try:
        rows = tuple(ConversationRow.model_validate_json(line) for line in shard.decode("utf-8").splitlines())
    except (UnicodeDecodeError, ValueError):
        raise TrialError("The long-context rows are unreadable. No training was started.") from None
    records = report.get("rows")
    if report.get("row_count") != len(rows) or not isinstance(records, list) or len(records) != len(rows):
        raise TrialError("The tokenizer report and long-context rows disagree. No training was started.")
    if (report.get("max_input_tokens"), report.get("min_input_tokens")) != (
        max(record.get("input_tokens", -1) for record in records),
        min(record.get("input_tokens", -1) for record in records),
    ):
        raise TrialError("The tokenizer report's token totals don't match its rows. No training was started.")
    for row, record in zip(rows, records, strict=True):
        if record.get("row_id") != row.row_id:
            raise TrialError("The tokenizer report's row order doesn't match the long-context rows.")
        tokens, supervised = record.get("input_tokens"), record.get("supervised_tokens")
        if not isinstance(tokens, int) or not CONTEXT_MIN_TOKENS <= tokens <= CONTEXT_MAX_SEQ_LENGTH:
            raise TrialError(f"Long-context row {row.row_id} isn't near the sequence limit.")
        if not isinstance(supervised, int) or supervised < 1:
            raise TrialError(f"Long-context row {row.row_id} has no supervised tokens.")
        if record.get("within_limit") is not True or record.get("truncated") is not False:
            raise TrialError(f"Long-context row {row.row_id} would be truncated.")
    return rows


def _context_manifest(
    shard: bytes, rows: tuple[ConversationRow, ...], *, dataset_id: str, version_id: str,
    name: str, source_id: str, filename: str,
) -> tuple[bytes, DatasetManifest]:
    manifest = DatasetManifest.model_validate_json(json.dumps({
        "schema_version": 1, "dataset_id": dataset_id, "version_id": version_id,
        "version_number": 1, "name": name, "created_at": CREATED_AT,
        "sources": [{"source_id": source_id, "filename": filename, "format": "messages_jsonl",
                     "artifact": ArtifactRef.from_bytes(shard).model_dump()}],
        "shards": [{"artifact": ArtifactRef.from_bytes(shard).model_dump(), "row_count": len(rows)}],
        "validation": {"total_rows": len(rows), "accepted_rows": len(rows), "rejected_rows": 0},
    }))
    return (manifest.model_dump_json(indent=2) + "\n").encode("utf-8"), manifest


def context_request_settings() -> dict:
    """The few, short settings this evidence path uses. The ordinary smoke request is untouched."""
    return {
        "max_steps": CONTEXT_STEPS,
        "per_device_batch_size": CONTEXT_BATCH_SIZE,
        "gradient_accumulation_steps": 1,
        "max_seq_length": CONTEXT_MAX_SEQ_LENGTH,
    }


def prepare_context(
    layout: Layout, recipe: ModelRecipe, rows: tuple[ConversationRow, ...], shard: bytes,
    tokenize_report: Mapping,
) -> dict:
    """Create a separate long-context attempt from the measured rows, without a validation split."""
    if os.path.lexists(layout.context_folder) or layout.context_plan.exists():
        raise TrialError("This scratch folder already has a long-context attempt. Choose a new scratch folder.")
    dataset_id, version_id = "ds_gemma3_context_train", "dsv_gemma3_context_train_1"
    raw, manifest = _context_manifest(
        shard, rows, dataset_id=dataset_id, version_id=version_id,
        name="Gemma 3 long-context train (synthetic, text only)", source_id="gemma-context",
        filename="gemma3-context-train.rows.jsonl",
    )
    dataset_folder = layout.context_datasets / "train"
    dataset_folder.mkdir(mode=0o700, parents=True)
    write_new(dataset_folder / "shard.jsonl", shard)
    write_new(dataset_folder / "manifest.json", raw)
    train_ref = DatasetVersionRef(dataset_id=manifest.dataset_id, version_id=manifest.version_id,
                                  manifest=ArtifactRef.from_bytes(raw))
    request = SftRequest.model_validate({
        "schema_version": 1, "method": "sft_lora",
        "recipe": {"recipe_id": recipe.recipe_id, "recipe_version": recipe.recipe_version},
        "train_dataset": train_ref.model_dump(mode="json"),
        "settings": context_request_settings(),
        "output_label": "gemma3 long-context evidence", "acknowledge_unverified_recipe": True,
    })
    config = resolve_sft_request(request, {recipe.recipe_id: recipe})
    spec = AttemptSpec(
        schema_version=1, run_id=CONTEXT_RUN_ID, attempt_id=CONTEXT_ATTEMPT_ID, fence="gemma3-context",
        config=config, train=input_files("train", [ArtifactRef.from_bytes(shard)]),
    )
    layout.context_folder.mkdir(mode=0o700, parents=True)
    with (dataset_folder / "shard.jsonl").open("rb") as stream:
        copy_new(stream, layout.context_folder / spec.train[0].path)
    (layout.context_folder / OUTBOX / CHECKPOINTS).mkdir(mode=0o700, parents=True)
    measure_files(layout.context_folder, INPUTS)
    write_new(layout.context_folder / SPEC, spec.encode())
    sync_directory(layout.context_folder)
    write_json_new(layout.context_request, json.loads(request.model_dump_json()))
    plan = {
        "mode": "long-context-vram",
        "recipe_id": recipe.recipe_id, "recipe_status": recipe.status, "runtime_id": recipe.runtime_id,
        "config_sha256": config.config_sha256, "settings": json.loads(config.settings.model_dump_json()),
        "resolutions": [json.loads(r.model_dump_json()) for r in config.resolutions],
        "train_rows": len(rows), "validation_rows": 0,
        "dataset_sha256": ArtifactRef.from_bytes(shard).sha256,
        "dataset_manifest_sha256": ArtifactRef.from_bytes(raw).sha256,
        "tokenize_report": "reports/context-tokenize.json",
        "max_seq_length": CONTEXT_MAX_SEQ_LENGTH, "min_tokens": CONTEXT_MIN_TOKENS,
        "batch_size": CONTEXT_BATCH_SIZE, "max_steps": CONTEXT_STEPS,
        "min_input_tokens": tokenize_report["min_input_tokens"],
        "max_input_tokens": tokenize_report["max_input_tokens"],
        "attempt_folder": str(layout.context_folder), "hf_hub_cache": str(layout.hub),
        "in_catalog": False, "ordinary_smoke_unchanged": True,
    }
    write_json_new(layout.context_plan, plan)
    return plan


def run_context_probe(layout: Layout, python: Path, recipe: ModelRecipe, timeout: float) -> dict:
    """Run the CPU-only pinned-tokenizer probe in the locked runtime, with no GPU visible."""
    if not CONTEXT_PROBE_FILE.is_file():
        raise TrialError("context_probe.py is missing from the runtime folder.")
    if os.path.lexists(layout.context_shard) or os.path.lexists(layout.report("context-tokenize")):
        raise TrialError("The long-context tokenizer output already exists. Choose a new scratch folder.")
    write_json_new(layout.context_recipe, json.loads(recipe.model_dump_json()))
    environment = stage_environment(layout)
    environment["CUDA_VISIBLE_DEVICES"] = ""
    environment["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(HERE), environment.get("PYTHONPATH", "")) if part)
    command = [
        str(python), "-P", str(CONTEXT_PROBE_FILE),
        "--snapshot", str(layout.snapshot), "--recipe", str(layout.context_recipe),
        "--shard", str(layout.context_shard), "--report", str(layout.report("context-tokenize")),
        "--max-seq-length", str(CONTEXT_MAX_SEQ_LENGTH), "--min-tokens", str(CONTEXT_MIN_TOKENS),
        "--rows", str(CONTEXT_TRAIN_ROWS), "--seed", str(CONTEXT_SEED),
    ]
    try:
        result = subprocess.run(command, env=environment, cwd=layout.scratch,
                                capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        raise TrialError("The pinned-tokenizer probe couldn't run. Check --python and use a new scratch folder.")
    if result.returncode != 0:
        raise TrialError("The pinned-tokenizer probe failed. No training was started; run it alone for its message.")
    return read_json(layout.report("context-tokenize"), "The tokenizer report")


def context_training_failure(trained: Mapping, expected_supervised: int) -> dict | None:
    """A training success alone is insufficient for a long-context evidence pass."""
    if trained.get("passed") is not True:
        return trained.get("failure") or {"code": "training_failed", "retryable": False}
    metrics = trained.get("train") or {}
    memory = (trained.get("vram") or {}).get("torch_peak_reserved_mib")
    if (metrics.get("global_steps") != CONTEXT_STEPS or metrics.get("all_finite") is not True
            or metrics.get("supervised_tokens") != expected_supervised
            or type(memory) is not int or memory <= 0):
        return {"code": "incomplete_context_evidence", "retryable": False}
    return None


def phase_context(layout: Layout, python: Path, timeout: float) -> dict:
    """Prepare, measure, preflight, and train only the separate long-context attempt."""
    if os.path.lexists(layout.folder) or layout.plan.exists():
        raise TrialError(
            "This scratch folder already holds the ordinary Gemma smoke attempt. "
            "Use a separate fresh scratch folder for long-context evidence.")
    for name in ("context", "context-tokenize", "context-preflight", "context-train"):
        if os.path.lexists(layout.report(name)):
            raise TrialError("Long-context reports already exist. Choose a new scratch folder.")
    if os.path.lexists(layout.context_folder) or layout.context_plan.exists():
        raise TrialError("This scratch folder already has a long-context attempt. Choose a new scratch folder.")
    if not layout.assets.exists():
        raise TrialError("Run stage-assets first. The pinned files must be in the scratch cache.")
    recipe = trial_recipe(LOCK_FILE.read_bytes())
    probe = run_context_probe(layout, python, recipe, timeout)
    try:
        shard = layout.context_shard.read_bytes()
    except OSError:
        raise TrialError("The long-context rows are missing after measurement. Choose a new scratch folder.") from None
    rows = check_context_probe(probe, shard)
    plan = prepare_context(layout, recipe, rows, shard, probe)
    preflight = phase_preflight(
        layout, python, timeout, folder=layout.context_folder, report_name="context-preflight")
    if not preflight["passed"]:
        summary = {
            "phase": "context", "passed": False, "failure": preflight["failure"], "plan": plan,
            "tokenize": {key: probe[key] for key in (
                "passed", "no_truncation", "min_input_tokens", "max_input_tokens",
                "min_supervised_tokens", "max_supervised_tokens", "max_seq_length", "min_tokens")},
            "preflight": {key: preflight[key] for key in ("passed", "failure", "precision")},
            "train": "not run",
            "scope": "Long-sequence VRAM evidence only. No catalog or ordinary smoke change.",
        }
        write_json_new(layout.report("context"), summary)
        return summary
    trained = phase_train(
        layout, python, timeout, folder=layout.context_folder,
        report_name="context-train", preflight_report="context-preflight",
    )
    train_summary = trained.get("train", {})
    failure = context_training_failure(trained, sum(row["supervised_tokens"] for row in probe["rows"]))
    summary = {
        "phase": "context", "passed": failure is None, "failure": failure,
        "plan": plan,
        "tokenize": {key: probe[key] for key in (
            "passed", "no_truncation", "min_input_tokens", "max_input_tokens",
            "min_supervised_tokens", "max_supervised_tokens", "max_seq_length", "min_tokens")},
        "preflight": {key: preflight[key] for key in ("passed", "failure", "precision")},
        "train": {
            "passed": trained["passed"], "failure": trained.get("failure"),
            "config_sha256": trained.get("config_sha256"), "precision": trained.get("precision"),
            "elapsed_seconds": trained.get("elapsed_seconds"),
            "global_steps": train_summary.get("global_steps"),
            "supervised_tokens": train_summary.get("supervised_tokens"),
            "final_train_loss": train_summary.get("final_train_loss"),
            "all_finite": train_summary.get("all_finite"),
            "vram": trained.get("vram"),
        },
        "scope": (
            "Long-sequence VRAM evidence only. It exercises three batch-1 training steps on measured "
            "rows near the 1024-token limit. It doesn't verify model quality or promote the recipe."),
    }
    write_json_new(layout.report("context"), summary)
    return summary


# ==================== Running one real stage ====================


def stage_environment(layout: Layout) -> dict[str, str]:
    """The worker environment, pointed at the scratch cache and offline. It has no credentials."""
    environment = worker_environment()
    environment.update({
        "PYTHONPATH": str(HERE.parents[1] / "packages"),
        "HF_HOME": str(layout.scratch / "hf"), "HF_HUB_CACHE": str(layout.hub), "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1", "XDG_CACHE_HOME": str(layout.cache), "TRITON_CACHE_DIR": str(layout.cache / "triton"),
        "TORCHINDUCTOR_CACHE_DIR": str(layout.cache / "inductor"), "TMPDIR": str(layout.cache / "tmp"),
    })
    environment.setdefault("CUDA_VISIBLE_DEVICES", "0")
    (layout.cache / "tmp").mkdir(mode=0o700, parents=True, exist_ok=True)
    return environment


def parse_smi(output: str) -> tuple[int, int] | None:
    """(used, total) MiB for the first GPU from `--query-gpu=memory.used,memory.total`."""
    for line in output.strip().splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 2 and all(part.isdigit() for part in parts):
            return int(parts[0]), int(parts[1])
    return None


def parse_process_memory(output: str, pids: set[int]) -> int | None:
    """MiB used by the given processes from `--query-compute-apps=pid,used_memory`. WSL2 doesn't list processes."""
    total, found = 0, False
    for line in output.strip().splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit() and int(parts[0]) in pids:
            total, found = total + int(parts[1]), True
    return total if found else None


class VramSampler:
    """Poll nvidia-smi from outside the stage, so an unmodified stage gets a VRAM figure of its own.

    GPU-wide use includes the desktop and other processes, so the baseline is recorded before the stage.
    """

    def __init__(self, pid_source=lambda: set(), run=subprocess.run):
        self._pids, self._run = pid_source, run
        self.baseline_used_mib: int | None = None
        self.peak_used_mib: int | None = None
        self.total_mib: int | None = None
        self.peak_process_mib: int | None = None
        self.samples = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _query(self, *arguments: str) -> str:
        try:
            result = self._run(["nvidia-smi", *arguments, "--format=csv,noheader,nounits"], capture_output=True,
                               text=True, timeout=8)
        except (OSError, subprocess.TimeoutExpired):
            return ""
        return result.stdout if result.returncode == 0 else ""

    def sample(self) -> None:
        reading = parse_smi(self._query("--query-gpu=memory.used,memory.total"))
        if reading is not None:
            used, self.total_mib = reading
            self.peak_used_mib = used if self.peak_used_mib is None else max(self.peak_used_mib, used)
            self.samples += 1
        process = parse_process_memory(self._query("--query-compute-apps=pid,used_memory"), self._pids())
        if process is not None:
            self.peak_process_mib = process if self.peak_process_mib is None else max(self.peak_process_mib, process)

    def _loop(self) -> None:
        while not self._stop.wait(SMI_SECONDS):
            self.sample()

    def start(self) -> None:
        reading = parse_smi(self._query("--query-gpu=memory.used,memory.total"))
        if reading is not None:
            self.baseline_used_mib, self.total_mib = reading
        self._thread.start()

    def finish(self) -> dict:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=10)
        self.sample()
        growth = None if None in (self.peak_used_mib, self.baseline_used_mib) else (
            self.peak_used_mib - self.baseline_used_mib)
        return {
            "source": "nvidia-smi polled every second from outside the stage (can miss short peaks)",
            "samples": self.samples, "gpu_total_mib": self.total_mib,
            "gpu_baseline_used_mib": self.baseline_used_mib, "gpu_peak_used_mib": self.peak_used_mib,
            "gpu_peak_growth_mib": growth,
            "process_peak_mib": self.peak_process_mib,
            "process_peak_note": None if self.peak_process_mib is not None else (
                "nvidia-smi didn't list the stage process, as on WSL2. Use the GPU-wide figures."),
        }


def run_stage(
    layout: Layout, python: Path, name: str, timeout: float, *, folder: Path | None = None,
    stage_file: Path = STAGE_FILE,
) -> dict:
    """Run `python -P STAGE NAME FOLDER` under the GPU lock and return what it sent.

    Messages come from the same pipe the supervisor uses. A stage that fails sends StageFailed.
    """
    folder = layout.folder if folder is None else folder
    if (gpu := try_lock(gpu_lock_path())) is None:
        raise TrialError("The GPU lock is held by another job. Nothing was started.")
    receive, send = os.pipe()
    environment = {**stage_environment(layout), STAGE_CHANNEL: str(send)}
    log = os.open(folder / f"{name}.log", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    started = time.monotonic()
    try:
        process = subprocess.Popen(
            [str(python), "-P", str(stage_file), name, str(folder)], stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, env=environment, cwd=folder, pass_fds=(send, gpu),
        )
    finally:
        os.close(send)
        os.close(log)
    lines: queue.Queue[bytes | None] = queue.Queue()

    def read() -> None:
        with os.fdopen(receive, "rb") as pipe:
            for line in pipe:
                lines.put(line)
        lines.put(None)

    threading.Thread(target=read, daemon=True).start()
    sampler = VramSampler(lambda: {process.pid})
    sampler.start()
    messages, timed_out = [], False
    try:
        while True:
            try:
                line = lines.get(timeout=1.0)
            except queue.Empty:
                if time.monotonic() - started > timeout:
                    timed_out = True
                    break
                continue
            if line is None:
                break
            messages.append(STAGE_MESSAGE.validate_json(line))
        if not timed_out:
            process.wait(timeout=60)
    except subprocess.TimeoutExpired:
        timed_out = True
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        os.close(gpu)
    return {"messages": messages, "returncode": process.returncode, "timed_out": timed_out,
            "elapsed_seconds": round(time.monotonic() - started, 1), "vram_nvidia_smi": sampler.finish()}


def failure_of(result: Mapping) -> dict | None:
    """Why a stage didn't finish. The stage's own typed error comes first. Log text is never copied."""
    for message in result["messages"]:
        if isinstance(message, StageFailed):
            return {"code": message.error.code, "message": message.error.message, "retryable": message.error.retryable}
    if result["timed_out"]:
        return {"code": "timed_out", "message": "The stage didn't finish in time and was stopped.", "retryable": True}
    if result["returncode"] != 0:
        return {"code": "stage_crashed", "message": f"The stage exited with {result['returncode']}. See its .log in the "
                "attempt folder, which may contain row text.", "retryable": True}
    return None


def only(result: Mapping, kind: type):
    found = [m for m in result["messages"] if isinstance(m, kind)]
    return found[0] if len(found) == 1 else None


# ==================== Phases ====================


def load_spec(layout: Layout, folder: Path | None = None) -> AttemptSpec:
    folder = layout.folder if folder is None else folder
    try:
        with open_worker_file(folder, SPEC) as stream:
            return AttemptSpec.model_validate_json(stream.read())
    except Exception:
        raise TrialError("The attempt's spec is missing or invalid. Run prepare first.") from None


def phase_preflight(
    layout: Layout, python: Path, timeout: float, *, folder: Path | None = None,
    report_name: str = "preflight",
) -> dict:
    folder = layout.folder if folder is None else folder
    load_spec(layout, folder)
    result = run_stage(layout, python, "preflight", timeout, folder=folder)
    outcome = only(result, PreflightOutcome)
    failure = failure_of(result)
    report = {
        "phase": "preflight", "passed": bool(outcome and outcome.passed and failure is None), "failure": failure,
        "worker_issues": [json.loads(i.model_dump_json()) for i in outcome.worker_issues] if outcome else None,
        "dataset_issues": [json.loads(i.model_dump_json()) for i in outcome.dataset_issues] if outcome else None,
        "runtime": json.loads(outcome.runtime.model_dump_json()) if outcome and outcome.runtime else None,
        "precision": outcome.precision if outcome else None,
        "elapsed_seconds": result["elapsed_seconds"], "vram": result["vram_nvidia_smi"],
        "log_lines": [m.text for m in result["messages"] if isinstance(m, LogLine)],
    }
    write_json_new(layout.report(report_name), report)
    return report


def checkpoint_manifests(
    layout: Layout, config: ResolvedSftConfig, runtime: RuntimeFingerprint, folder: Path | None = None,
    *, attempt_id: str = ATTEMPT_ID, run_id: str = RUN_ID,
) -> list[dict]:
    """Measure each copied checkpoint, as the supervisor does, and check that it could resume."""
    found = []
    folder = layout.folder if folder is None else folder
    root = folder / OUTBOX / CHECKPOINTS
    for entry in sorted((p for p in root.iterdir() if p.is_dir() and p.name.isdigit()), key=lambda p: int(p.name)):
        step = int(entry.name)
        files = measure_files(folder, f"{OUTBOX}/{CHECKPOINTS}/{step}")
        with open_worker_file(folder, f"{OUTBOX}/{CHECKPOINTS}/{step}/trainer_state.json") as stream:
            state = json.loads(stream.read())
        if state["global_step"] != step:
            raise TrialError(f"Checkpoint {step} has a trainer state from step {state['global_step']}.")
        manifest = CheckpointManifest(
            schema_version=1, checkpoint_id=checkpoint_id(attempt_id, step), run_id=run_id, attempt_id=attempt_id,
            global_step=step, epoch=state["epoch"], created_at=datetime.now(UTC), kind="resumable",
            config_sha256=config.config_sha256, train_dataset=config.train_dataset, runtime=runtime, files=files,
        )
        write_new(root / f"{step}.manifest.json", manifest.model_dump_json().encode("utf-8"))
        found.append({"step": step, "files": len(files), "can_resume": can_resume(manifest, config, runtime)})
    return found


def phase_train(
    layout: Layout, python: Path, timeout: float, *, folder: Path | None = None,
    report_name: str = "train", preflight_report: str = "preflight",
) -> dict:
    folder = layout.folder if folder is None else folder
    spec = load_spec(layout, folder)
    preflight = read_json(layout.report(preflight_report), "The preflight report")
    if not preflight["passed"]:
        raise TrialError(
            f"Preflight didn't pass, so training wasn't started. See reports/{preflight_report}.json.")
    if preflight["precision"] != "bf16":
        # Gemma 3 isn't exercised in fp16 by this trial. Don't resolve a precision the trial can't vouch for.
        raise TrialError(f"The worker would use {preflight['precision']}. The trial supports bf16 only, so it refused.")
    runtime = RuntimeFingerprint.model_validate(preflight["runtime"])
    if spec.config.precision is None:
        config = finalize_precision(spec.config, "bf16")
    elif spec.config.precision != preflight["precision"]:
        raise TrialError("The saved config's precision doesn't match this worker's preflight.")
    else:
        config = spec.config
    # The stage reads these two files and nothing else for its pinned values, like under the supervisor.
    write_new(folder / CONFIG, config.model_dump_json().encode("utf-8"))
    write_new(folder / RUNTIME, runtime.model_dump_json().encode("utf-8"))

    result = run_stage(layout, python, "train", timeout, folder=folder)
    failure, done = failure_of(result), only(result, TrainingDone)
    metrics = [m for m in result["messages"] if isinstance(m, MetricPoint)]
    train_points = [{"step": m.step, "loss": m.loss, "peak_vram_mib": m.peak_vram_mib} for m in metrics if m.loss is not None]
    eval_points = [{"step": m.step, "eval_loss": m.eval_loss} for m in metrics if m.eval_loss is not None]
    written = [m.global_step for m in result["messages"] if isinstance(m, CheckpointWritten)]
    report = {
        "phase": "train", "passed": failure is None and done is not None, "failure": failure,
        "config_sha256": config.config_sha256, "precision": config.precision,
        "elapsed_seconds": result["elapsed_seconds"],
        "train": {
            "global_steps": done.metrics.global_steps if done else None,
            "supervised_tokens": done.metrics.supervised_tokens if done else None,
            "final_train_loss": done.metrics.final_train_loss if done else None,
            "losses": train_points,
            "all_finite": all(math.isfinite(p["loss"]) for p in train_points) if train_points else None,
        },
        "eval": {"final_eval_loss": done.metrics.final_eval_loss if done else None, "points": eval_points},
        "vram": {
            "torch_peak_reserved_mib": done.metrics.peak_vram_mib if done else None,
            "torch_peak_reserved_by_step_mib": {str(p["step"]): p["peak_vram_mib"] for p in train_points},
            **result["vram_nvidia_smi"],
        },
        "checkpoints_reported": written,
        "log_lines": [m.text for m in result["messages"] if isinstance(m, LogLine)],
    }
    if spec.start_checkpoint is not None:
        start = spec.start_checkpoint
        report["start_checkpoint"] = {
            "checkpoint_id": start.checkpoint_id, "global_step": start.global_step,
            "run_id": start.run_id, "attempt_id": start.attempt_id,
        }
    if report["passed"]:
        report["checkpoints"] = checkpoint_manifests(
            layout, config, runtime, folder, attempt_id=spec.attempt_id, run_id=spec.run_id)
        files = measure_files(folder, f"{OUTBOX}/{MODEL}")
        try:
            check_model_files(files)
        except ValueError as problem:
            report.update(passed=False, failure={"code": "artifact_invalid", "message": str(problem), "retryable": False})
        else:
            report["model_files"] = {f.path: f.artifact.sha256 for f in files}
    write_json_new(layout.report(report_name), report)
    return report


# ==================== resume: a fresh attempt from a verified checkpoint ====================


def _resume_source(layout: Layout, step: int):
    """Check that the original attempt's report, saved values, and checkpoint all agree."""
    read_json(layout.plan, "The plan")
    trained = read_json(layout.report("train"), "The train report")
    if not trained.get("passed"):
        raise TrialError("Training didn't pass, so there is no verified checkpoint to resume.")
    recorded = {item.get("step"): item for item in trained.get("checkpoints", [])}
    if step not in recorded or recorded[step].get("can_resume") is not True:
        raise TrialError(f"The train report doesn't record a resumable checkpoint at step {step}.")
    source_spec = load_spec(layout)
    try:
        config = ResolvedSftConfig.model_validate_json((layout.folder / CONFIG).read_bytes())
        runtime = RuntimeFingerprint.model_validate_json((layout.folder / RUNTIME).read_bytes())
        manifest_raw = (layout.folder / OUTBOX / CHECKPOINTS / f"{step}.manifest.json").read_bytes()
        manifest = CheckpointManifest.model_validate_json(manifest_raw)
    except (OSError, ValueError):
        raise TrialError(f"The verified checkpoint at step {step} is missing or unreadable.") from None
    if config.precision is None:
        raise TrialError("The saved config has no resolved precision.")
    expected = (source_spec.config if source_spec.config.precision is not None
                else finalize_precision(source_spec.config, config.precision))
    if config != expected:
        raise TrialError("The saved config doesn't match the attempt's request. Nothing was resumed.")
    if (manifest.run_id, manifest.attempt_id) != (source_spec.run_id, source_spec.attempt_id):
        raise TrialError("The checkpoint doesn't belong to this attempt. Nothing was resumed.")
    if (manifest.global_step, manifest.checkpoint_id) != (step, checkpoint_id(manifest.attempt_id, step)):
        raise TrialError("The checkpoint's step or ID doesn't match its manifest. Nothing was resumed.")
    if manifest.config_sha256 != config.config_sha256 or not can_resume(manifest, config, runtime):
        raise TrialError("The checkpoint doesn't match the run's saved config or runtime. Nothing was resumed.")
    if not matches(layout.folder, f"{OUTBOX}/{CHECKPOINTS}/{step}", manifest.files):
        raise TrialError("The checkpoint's files don't match its manifest. Nothing was resumed.")
    if config.settings.max_steps is None or step >= config.settings.max_steps:
        raise TrialError(f"Step {step} isn't before the plan's final step. Nothing was resumed.")
    return config, runtime, manifest, manifest_raw, source_spec


def prepare_resume(layout: Layout, step: int = RESUME_STEP) -> tuple[AttemptSpec, dict]:
    """Copy a verified checkpoint and the same inputs into a new attempt, without touching the source."""
    if os.path.lexists(layout.resume_folder):
        raise TrialError("The resume attempt already exists. Choose a new scratch folder.")
    for name in ("resume-preflight", "resume-train", "resume"):
        if os.path.lexists(layout.report(name)):
            raise TrialError(f"{name}.json already exists. Choose a new scratch folder instead of overwriting it.")
    config, runtime, manifest, manifest_raw, source_spec = _resume_source(layout, step)
    source_digest = attempt_sha256(layout.folder)
    dest = layout.resume_folder
    dest.mkdir(mode=0o700, parents=True)
    for file in (*source_spec.train, *source_spec.validation):
        with open_worker_file(layout.folder, file.path) as stream:
            copy_new(stream, dest / file.path)
    for file in manifest.files:
        with open_worker_file(layout.folder, f"{OUTBOX}/{CHECKPOINTS}/{step}/{file.path}") as stream:
            copy_new(stream, dest / START_CHECKPOINT / file.path)
    measured_inputs = {file.path: file.artifact for file in measure_files(dest, INPUTS)}
    for file in (*source_spec.train, *source_spec.validation):
        if measured_inputs.get(file.path.removeprefix(f"{INPUTS}/")) != file.artifact:
            raise TrialError("An attempt input changed while it was copied. Nothing was resumed.")
    copied = {file.path: file.artifact for file in measure_files(dest, START_CHECKPOINT)}
    if copied != {file.path: file.artifact for file in manifest.files}:
        raise TrialError("The checkpoint changed while it was copied. Nothing was resumed.")
    (dest / OUTBOX / CHECKPOINTS).mkdir(mode=0o700, parents=True)
    spec = AttemptSpec(
        schema_version=1, run_id=source_spec.run_id, attempt_id=RESUME_ATTEMPT_ID, fence=f"{RESUME_ATTEMPT_ID}-fence",
        config=config, train=source_spec.train, validation=source_spec.validation, start_checkpoint=manifest,
    )
    write_new(dest / SPEC, spec.encode())
    sync_directory(dest)
    if attempt_sha256(layout.folder) != source_digest:
        raise TrialError("The source attempt changed while it was read. Nothing was resumed.")
    provenance = {
        "source_attempt_id": manifest.attempt_id,
        "source_run_id": manifest.run_id,
        "source_attempt_folder": str(layout.folder),
        "source_attempt_sha256": source_digest,
        "checkpoint_id": manifest.checkpoint_id,
        "checkpoint_step": manifest.global_step,
        "checkpoint_manifest_sha256": ArtifactRef.from_bytes(manifest_raw).sha256,
        "checkpoint_files": {file.path: file.artifact.sha256 for file in manifest.files},
        "resumed_attempt_id": spec.attempt_id,
        "resumed_attempt_folder": str(dest),
        "recipe_id": config.recipe.recipe_id,
        "config_sha256": config.config_sha256,
        "runtime_id": runtime.runtime_id,
        "target_steps": config.settings.max_steps,
    }
    return spec, provenance


def phase_resume(layout: Layout, python: Path, timeout: float, step: int = RESUME_STEP) -> dict:
    """Build a fresh attempt from a verified checkpoint, then run preflight and training once."""
    if os.path.lexists(layout.resume_folder):
        raise TrialError("The resume attempt already exists. Choose a new scratch folder.")
    for name in ("resume-preflight", "resume-train", "resume"):
        if os.path.lexists(layout.report(name)):
            raise TrialError(f"{name}.json already exists. Choose a new scratch folder instead of overwriting it.")
    spec, provenance = prepare_resume(layout, step)
    source_digest = provenance["source_attempt_sha256"]
    summary = {
        "phase": "resume", "passed": False, "source": provenance,
        "attempt_id": spec.attempt_id, "config_sha256": spec.config.config_sha256,
        "runtime_id": spec.config.recipe.runtime_id,
        "preflight_report": "reports/resume-preflight.json", "train_report": "reports/resume-train.json",
        "scope": "Resume evidence only. It doesn't compare with the uninterrupted run or claim numerical equivalence.",
    }
    preflight = phase_preflight(
        layout, python, timeout, folder=layout.resume_folder, report_name="resume-preflight")
    if not preflight["passed"]:
        summary["failure"] = preflight["failure"]
        write_json_new(layout.report("resume"), summary)
        return summary
    worker_runtime = RuntimeFingerprint.model_validate(preflight["runtime"])
    if not can_resume(spec.start_checkpoint, spec.config, worker_runtime):
        summary["failure"] = {
            "code": "checkpoint_incompatible",
            "message": "This worker's runtime can't resume from the checkpoint. Nothing was trained.",
            "retryable": True,
        }
        write_json_new(layout.report("resume"), summary)
        return summary
    trained = phase_train(
        layout, python, timeout, folder=layout.resume_folder, report_name="resume-train",
        preflight_report="resume-preflight",
    )
    unchanged = attempt_sha256(layout.folder) == source_digest
    summary.update({
        "passed": trained["passed"] and unchanged,
        "resumed": {
            "start_step": step, "target_steps": spec.config.settings.max_steps,
            "steps": [point["step"] for point in trained.get("train", {}).get("losses", ())],
        },
        "source_attempt_unchanged": unchanged,
    })
    if not unchanged:
        summary["failure"] = {
            "code": "source_attempt_changed",
            "message": "The source attempt changed while the resume ran.", "retryable": False,
        }
    write_json_new(layout.report("resume"), summary)
    return summary


def phase_verify(layout: Layout, python: Path, timeout: float) -> dict:
    load_spec(layout)
    trained = read_json(layout.report("train"), "The train report")
    if not trained["passed"]:
        raise TrialError("Training didn't pass, so the adapter wasn't reloaded. See reports/train.json.")
    saved_config = ResolvedSftConfig.model_validate_json((layout.folder / CONFIG).read_bytes())
    runtime = RuntimeFingerprint.model_validate_json((layout.folder / RUNTIME).read_bytes())

    def measured() -> dict[str, str]:
        files = measure_files(layout.folder, f"{OUTBOX}/{MODEL}")
        check_model_files(files)
        return {f.path: f.artifact.sha256 for f in files}

    before = measured()
    if before != trained["model_files"]:
        raise TrialError("The adapter files changed after training. They weren't loaded, and nothing was published.")
    result = run_stage(layout, python, "verify", timeout)
    after = measured()
    failure, done = failure_of(result), only(result, VerificationDone)
    if after != before and failure is None:
        failure = {"code": "artifact_invalid", "message": "The model files changed during verification.", "retryable": True}
    report = {
        "phase": "verify", "passed": failure is None and done is not None, "failure": failure,
        "method": done.verification.method if done else None,
        "prompt_sha256": done.verification.prompt_sha256 if done else None,
        "output_sha256": done.verification.output_sha256 if done else None,
        "adapter_files_unchanged": after == before, "elapsed_seconds": result["elapsed_seconds"],
        "vram": result["vram_nvidia_smi"],
        "log_lines": [m.text for m in result["messages"] if isinstance(m, LogLine)],
    }
    if report["passed"]:
        # The same manifest the supervisor publishes. It validates the files, precision, and runtime match.
        files = measure_files(layout.folder, f"{OUTBOX}/{MODEL}")
        manifest = ModelArtifactManifest(
            schema_version=1, artifact_id=f"model_{ATTEMPT_ID}", kind="lora_adapter", run_id=RUN_ID,
            attempt_id=ATTEMPT_ID, created_at=datetime.now(UTC), resolved_config=saved_config, runtime=runtime,
            metrics={"global_steps": trained["train"]["global_steps"], "supervised_tokens": trained["train"]["supervised_tokens"],
                     "final_train_loss": trained["train"]["final_train_loss"],
                     "final_eval_loss": trained["eval"]["final_eval_loss"],
                     "peak_vram_mib": trained["vram"]["torch_peak_reserved_mib"]},
            verification=done.verification, files=files,
        )
        write_new(layout.folder / OUTBOX / MODEL_MANIFEST, manifest.model_dump_json().encode("utf-8"))
        report["manifest"] = f"{OUTBOX}/{MODEL_MANIFEST}"
    write_json_new(layout.report("verify"), report)
    return report


# ==================== compare: scored held-out base and adapter evaluations ====================


def _verified_adapter(layout: Layout) -> dict:
    """Check that the published, independently verified adapter is still exactly the trained one."""
    trained = read_json(layout.report("train"), "The train report")
    verified = read_json(layout.report("verify"), "The verify report")
    if not trained.get("passed") or not verified.get("passed"):
        raise TrialError("Training or verification didn't pass, so nothing was evaluated. See the earlier reports.")
    if verified.get("manifest") != f"{OUTBOX}/{MODEL_MANIFEST}":
        raise TrialError("The verify report has no published adapter manifest. Run verify again.")
    try:
        manifest_raw = (layout.folder / OUTBOX / MODEL_MANIFEST).read_bytes()
        config = ResolvedSftConfig.model_validate_json((layout.folder / CONFIG).read_bytes())
        runtime = RuntimeFingerprint.model_validate_json((layout.folder / RUNTIME).read_bytes())
        manifest = ModelArtifactManifest.model_validate_json(manifest_raw)
    except (OSError, ValueError):
        raise TrialError("The saved adapter manifest, config, or runtime is missing or unreadable. Run verify again.") from None
    if (manifest.run_id, manifest.attempt_id) != (RUN_ID, ATTEMPT_ID):
        raise TrialError("The saved adapter manifest belongs to another run. Nothing was evaluated.")
    if manifest.resolved_config != config or manifest.runtime != runtime:
        raise TrialError("The saved adapter manifest doesn't match the saved config and runtime. Nothing was evaluated.")
    if config.precision is None:
        raise TrialError("The saved config has no resolved precision. Run verify again.")
    measured = measure_files(layout.folder, f"{OUTBOX}/{MODEL}")
    if measured != manifest.files:
        raise TrialError("The adapter files don't match the verified manifest. Nothing was evaluated.")
    if trained.get("model_files") != {f.path: f.artifact.sha256 for f in manifest.files}:
        raise TrialError("The train report's adapter files don't match the verified manifest. Nothing was evaluated.")
    return {"config": config, "runtime": runtime, "manifest": manifest,
            "manifest_raw": manifest_raw, "adapter_files": measured}


def _comparison_specs(
    *, rows, suite_ref, suite_shard, overlap: int, config: ResolvedSftConfig,
    manifest: ModelArtifactManifest, manifest_raw: bytes, max_new_tokens: int,
    base_run_id: str, adapter_run_id: str, base_label: str, adapter_label: str,
) -> dict:
    """Build one protocol and one evaluation spec per target for an already pinned suite."""
    recipe = config.recipe
    protocol = EvalProtocol(
        suite=suite_ref, recipe=recipe.ref, base_model=recipe.base_model,
        tokenizer_revision=recipe.tokenizer_revision, chat_template_sha256=recipe.chat_template_sha256,
        chat_template_kwargs=recipe.chat_template_kwargs,
        quantization=config.settings.quantization, precision=config.precision,
        max_seq_length=recipe.max_seq_length_limit, max_new_tokens=max_new_tokens,
        scorer_version=SCORER_VERSION, runtime_id=recipe.runtime_id,
    )
    suite_files = input_files("suite", [ArtifactRef.from_bytes(suite_shard)])
    adapter_files = tuple(ArtifactFile(path=f"{EVAL_ADAPTER}/{file.path}", artifact=file.artifact)
                          for file in manifest.files)
    base_model = EvalBaseModel.from_recipe(recipe)
    adapter_model = EvalAdapterModel.from_manifest(manifest_raw)
    base_request = EvalRequest(
        kind="eval", suite=suite_ref, target=EvalBaseTarget(kind="base", recipe=recipe.ref),
        max_new_tokens=max_new_tokens, output_label=base_label,
    )
    adapter_request = EvalRequest(
        kind="eval", suite=suite_ref, target=EvalAdapterTarget(kind="adapter", run_id=manifest.run_id),
        max_new_tokens=max_new_tokens, output_label=adapter_label,
    )
    common = {
        "recipe": recipe, "quantization": config.settings.quantization, "precision": config.precision,
        "case_count": len(rows),
    }
    base_spec = EvalAttemptSpec(
        schema_version=1, run_id=base_run_id, attempt_id=base_run_id, fence=base_run_id,
        config=ResolvedEvalConfig(request=base_request, model=base_model, overlap=None,
                                  scorer_version=SCORER_VERSION, **common),
        suite=suite_files,
    )
    adapter_spec = EvalAttemptSpec(
        schema_version=1, run_id=adapter_run_id, attempt_id=adapter_run_id, fence=adapter_run_id,
        config=ResolvedEvalConfig(request=adapter_request, model=adapter_model, overlap=overlap,
                                  scorer_version=SCORER_VERSION, **common),
        suite=suite_files, adapter_files=adapter_files,
    )
    return {"protocol": protocol, "base_spec": base_spec, "adapter_spec": adapter_spec}


def _comparison_materials(layout: Layout, max_new_tokens: int) -> dict:
    """Check the verified adapter, pin the eight-case suite, and build one spec per target."""
    verified = _verified_adapter(layout)
    config = verified["config"]

    rows = held_out_text_rows()
    suite_ref, suite_shard, suite_manifest = held_out_suite(layout)
    cases = [case_from_row(row) for row in rows]
    prior = [ConversationRow.model_validate_json(line)
             for name in ("train", "validation")
             for line in (FIXTURES / f"spike-{name}.rows.jsonl").read_text(encoding="utf-8").splitlines()]
    overlap = count_overlap(cases, prior)
    if overlap:
        raise TrialError(f"{overlap} held-out case(s) overlap the training or validation data. Nothing was evaluated.")

    specs = _comparison_specs(
        rows=rows, suite_ref=suite_ref, suite_shard=suite_shard, overlap=overlap, config=config,
        manifest=verified["manifest"], manifest_raw=verified["manifest_raw"], max_new_tokens=max_new_tokens,
        base_run_id=EVAL_BASE_RUN_ID, adapter_run_id=EVAL_ADAPTER_RUN_ID,
        base_label="gemma3 held-out base", adapter_label="gemma3 held-out adapter",
    )
    return {
        "rows": rows, "suite": suite_ref, "suite_shard": suite_shard, "suite_manifest": suite_manifest,
        "config": config, "runtime": verified["runtime"], "manifest": verified["manifest"],
        "manifest_raw": verified["manifest_raw"], "adapter_files": verified["adapter_files"],
        "overlap": overlap, **specs,
    }


def _expanded_comparison_materials(layout: Layout, max_new_tokens: int) -> dict:
    """Check the same verified adapter, pin only the frozen 32-case suite, and build both specs."""
    verified = _verified_adapter(layout)
    config = verified["config"]

    rows = expanded_held_out_text_rows()
    suite_ref, suite_shard, suite_manifest = expanded_held_out_suite(layout)
    cases = [case_from_row(row) for row in rows]
    prior = [ConversationRow.model_validate_json(line)
             for name in ("train", "validation", "test")
             for line in (FIXTURES / f"spike-{name}.rows.jsonl").read_text(encoding="utf-8").splitlines()]
    prior.extend(held_out_text_rows())
    overlap = count_overlap(cases, prior)
    if overlap:
        raise TrialError(f"{overlap} expanded held-out case(s) overlap the fixtures. Nothing was evaluated.")

    specs = _comparison_specs(
        rows=rows, suite_ref=suite_ref, suite_shard=suite_shard, overlap=overlap, config=config,
        manifest=verified["manifest"], manifest_raw=verified["manifest_raw"], max_new_tokens=max_new_tokens,
        base_run_id=EXPANDED_EVAL_BASE_RUN_ID, adapter_run_id=EXPANDED_EVAL_ADAPTER_RUN_ID,
        base_label="gemma3 expanded held-out base", adapter_label="gemma3 expanded held-out adapter",
    )
    return {
        "rows": rows, "suite": suite_ref, "suite_shard": suite_shard, "suite_manifest": suite_manifest,
        "config": config, "runtime": verified["runtime"], "manifest": verified["manifest"],
        "manifest_raw": verified["manifest_raw"], "adapter_files": verified["adapter_files"],
        "overlap": overlap, **specs,
    }


def _prepare_eval_attempt(
    layout: Layout, folder: Path, spec: EvalAttemptSpec, suite_shard: bytes,
    protocol: EvalProtocol, runtime: RuntimeFingerprint,
) -> None:
    folder.mkdir(mode=0o700, parents=True)
    (folder / OUTBOX).mkdir(mode=0o700)
    for file in spec.suite:
        copy_new(io.BytesIO(suite_shard), folder / file.path)
    for file in spec.adapter_files:
        relative = file.path.removeprefix(f"{EVAL_ADAPTER}/")
        with open_worker_file(layout.folder, f"{OUTBOX}/{MODEL}/{relative}") as stream:
            copy_new(stream, folder / EVAL_ADAPTER / relative)
    measured = {file.path: file.artifact for file in measure_files(folder, INPUTS)}
    for file in (*spec.suite, *spec.adapter_files):
        if measured.get(file.path.removeprefix(f"{INPUTS}/")) != file.artifact:
            raise TrialError("An evaluation input changed while it was copied. Nothing was evaluated.")
    write_new(folder / CONFIG, protocol.model_dump_json().encode("utf-8"))
    write_new(folder / RUNTIME, runtime.model_dump_json().encode("utf-8"))
    write_new(folder / SPEC, spec.encode())


def _run_evaluation(
    layout: Layout, folder: Path, spec: EvalAttemptSpec, python: Path, timeout: float,
    materials: Mapping,
) -> EvalReport:
    """Run the unchanged evaluation stage, then apply the shared strict scorer to its raw output."""
    result = run_stage(layout, python, "evaluate", timeout, folder=folder, stage_file=EVAL_STAGE_FILE)
    failure, done = failure_of(result), only(result, EvaluationDone)
    if failure is not None or done is None:
        code = failure["code"] if failure else "missing_result"
        raise TrialError(f"The {spec.config.model.kind} evaluation didn't finish ({code}). See evals/{folder.name}/evaluate.log.")
    if done.output.path != EVAL_OUTPUT:
        raise TrialError("The evaluation stage wrote an unexpected output file. Nothing was scored.")
    try:
        with open_worker_file(folder, f"{OUTBOX}/{EVAL_OUTPUT}") as stream:
            raw = stream.read()
        if ArtifactRef.from_bytes(raw) != done.output.artifact:
            raise ValueError
        raw_cases = [EvalRawCase.model_validate_json(line) for line in raw.splitlines()]
    except (OSError, ValueError):
        raise TrialError("The evaluation output is missing or damaged. Nothing was scored.") from None
    rows, protocol = materials["rows"], materials["protocol"]
    if len(raw_cases) != len(rows):
        raise TrialError("The evaluation output doesn't cover every held-out case. Nothing was scored.")
    results = []
    for row, raw_case in zip(rows, raw_cases, strict=True):
        if raw_case.row_id != row.row_id:
            raise TrialError("The evaluation output is out of the pinned suite order. Nothing was scored.")
        if (raw_case.prompt_tokens + protocol.max_new_tokens > protocol.max_seq_length
                or raw_case.output_tokens > protocol.max_new_tokens
                or (raw_case.finish == "length" and raw_case.output_tokens != protocol.max_new_tokens)):
            raise TrialError("The evaluation output's token counts don't match the pinned limits. Nothing was scored.")
        try:
            case = case_from_row(row)
            results.append(score_case(
                case, chat_template_sha256=protocol.chat_template_sha256,
                scorer_version=protocol.scorer_version, **raw_case.model_dump(exclude={"row_id"}),
            ))
        except ValueError:
            raise TrialError("The evaluation output can't be scored with this recipe. Nothing was scored.") from None
    saved = tuple(results)
    report = EvalReport(
        schema_version=protocol.scorer_version, kind="eval_report", run_id=spec.run_id,
        attempt_id=spec.attempt_id, request=spec.config.request, protocol=protocol,
        protocol_sha256=protocol.fingerprint(), model=spec.config.model, runtime=materials["runtime"],
        results=saved, metrics=EvalMetrics.from_results(saved), overlap=spec.config.overlap,
    )
    try:
        validate_report_suite(report, materials["suite_manifest"], rows)
    except ValueError as error:
        raise TrialError(f"The evaluation report doesn't match the pinned suite: {error}") from None
    return report


def phase_compare(layout: Layout, python: Path, timeout: float, max_new_tokens: int) -> dict:
    """Reload the exact base alone and then with the adapter, score both, and compare them."""
    if not 1 <= max_new_tokens <= 2048:
        raise TrialError("--max-new-tokens must be between 1 and 2048.")
    for name in ("eval-base", "eval-adapter", "compare"):
        if os.path.lexists(layout.report(name)):
            raise TrialError(f"{name}.json already exists. Choose a new scratch folder instead of overwriting it.")
    for target in ("base", "adapter"):
        if os.path.lexists(layout.eval_folder(target)):
            raise TrialError(f"The {target} evaluation folder already exists. Choose a new scratch folder.")

    materials = _comparison_materials(layout, max_new_tokens)
    before = materials["adapter_files"]
    base_folder, adapter_folder = layout.eval_folder("base"), layout.eval_folder("adapter")
    _prepare_eval_attempt(layout, base_folder, materials["base_spec"], materials["suite_shard"],
                          materials["protocol"], materials["runtime"])
    base = _run_evaluation(layout, base_folder, materials["base_spec"], python, timeout, materials)
    write_json_new(layout.report("eval-base"), json.loads(base.model_dump_json()))

    _prepare_eval_attempt(layout, adapter_folder, materials["adapter_spec"], materials["suite_shard"],
                          materials["protocol"], materials["runtime"])
    adapter = _run_evaluation(layout, adapter_folder, materials["adapter_spec"], python, timeout, materials)
    after = measure_files(layout.folder, f"{OUTBOX}/{MODEL}")
    if after != before:
        raise TrialError("The adapter files changed during evaluation. Nothing was published.")
    write_json_new(layout.report("eval-adapter"), json.loads(adapter.model_dump_json()))

    comparison = compare_reports(base, adapter)
    if not comparison.comparable:
        raise TrialError("The base and adapter reports can't be compared: " + "; ".join(comparison.reasons))
    protocol = materials["protocol"]
    summary = {
        "phase": "compare", "passed": True,
        "suite": materials["suite"].model_dump(mode="json"),
        "held_out_rows": len(materials["rows"]),
        "protocol_sha256": protocol.fingerprint(),
        "decoding": protocol.decoding, "max_new_tokens": protocol.max_new_tokens,
        "base": {"report": "reports/eval-base.json", "model": base.model.model_dump(mode="json"),
                 "metrics": base.metrics.model_dump(mode="json")},
        "adapter": {"report": "reports/eval-adapter.json", "model": adapter.model.model_dump(mode="json"),
                    "metrics": adapter.metrics.model_dump(mode="json"),
                    "manifest": ArtifactRef.from_bytes(materials["manifest_raw"]).model_dump(mode="json"),
                    "files": {f.path: f.artifact.sha256 for f in before}},
        "adapter_files_unchanged": True,
        "comparison": comparison.model_dump(mode="json"),
    }
    write_json_new(layout.report("compare"), summary)
    return summary


def _expanded_group_summary(rows, base: EvalReport, adapter: EvalReport, comparison) -> tuple[list, list, list]:
    """Summarize the four frozen groups with paired changes, failures and truncation."""
    changes = {row.row_id: row.change for row in comparison.rows}
    base_by = {result.row_id: result for result in base.results}
    adapter_by = {result.row_id: result for result in adapter.results}
    groups, errors, truncation = [], [], []
    for index, name in enumerate(EXPANDED_GROUP_NAMES):
        subset = rows[index * EXPANDED_GROUP_SIZE:(index + 1) * EXPANDED_GROUP_SIZE]
        base_results = tuple(base_by[row.row_id] for row in subset)
        adapter_results = tuple(adapter_by[row.row_id] for row in subset)
        base_counts = EvalCounts.from_results(base_results)
        adapter_counts = EvalCounts.from_results(adapter_results)
        paired = {"fixed": 0, "regressed": 0, "still_correct": 0, "still_wrong": 0}
        group_errors = {"base": [], "adapter": []}
        group_truncation = {"base": [], "adapter": []}
        detail = []
        for row in subset:
            bid, aid = base_by[row.row_id], adapter_by[row.row_id]
            change = changes[row.row_id]
            if change != "not_paired":
                paired[change] += 1
            detail.append({
                "row_id": row.row_id, "change": change,
                "base": {"correct": bid.correct, "finish": bid.finish,
                         "truncated": bid.finish == "length", "error_code": bid.error_code},
                "adapter": {"correct": aid.correct, "finish": aid.finish,
                            "truncated": aid.finish == "length", "error_code": aid.error_code},
            })
            for target, result in (("base", bid), ("adapter", aid)):
                if result.finish == "error":
                    item = {"row_id": row.row_id, "finish": result.finish, "error_code": result.error_code}
                    group_errors[target].append(item)
                    errors.append({"target": target, **item})
                if result.finish == "length":
                    item = {"row_id": row.row_id, "output_tokens": result.output_tokens}
                    group_truncation[target].append(item)
                    truncation.append({"target": target, **item})
        paired_total = sum(paired.values())
        groups.append({
            "group": name, "rows": detail,
            "paired_total": paired_total, "not_paired": len(detail) - paired_total,
            "base": base_counts.model_dump(mode="json"),
            "adapter": adapter_counts.model_dump(mode="json"),
            "delta_correct": adapter_counts.correct - base_counts.correct,
            "paired": paired, "errors": group_errors, "truncation": group_truncation,
        })
    return groups, errors, truncation


def phase_compare_expanded(layout: Layout, python: Path, timeout: float,
                           max_new_tokens: int = EXPANDED_MAX_NEW_TOKENS) -> dict:
    """Score only the frozen 32-case suite into expanded/, leaving the eight-case evidence alone."""
    if not 1 <= max_new_tokens <= 2048:
        raise TrialError("--max-new-tokens must be between 1 and 2048.")
    for name in ("eval-base", "eval-adapter", "compare"):
        if os.path.lexists(layout.expanded_report(name)):
            raise TrialError(f"expanded/{name}.json already exists. Choose a fresh result location instead.")
    for target in ("base", "adapter"):
        if os.path.lexists(layout.expanded_eval_folder(target)):
            raise TrialError(f"The expanded {target} evaluation folder already exists. Choose a fresh result location.")

    materials = _expanded_comparison_materials(layout, max_new_tokens)
    before = materials["adapter_files"]
    base_folder, adapter_folder = layout.expanded_eval_folder("base"), layout.expanded_eval_folder("adapter")
    _prepare_eval_attempt(layout, base_folder, materials["base_spec"], materials["suite_shard"],
                          materials["protocol"], materials["runtime"])
    base = _run_evaluation(layout, base_folder, materials["base_spec"], python, timeout, materials)
    write_json_new(layout.expanded_report("eval-base"), json.loads(base.model_dump_json()))

    _prepare_eval_attempt(layout, adapter_folder, materials["adapter_spec"], materials["suite_shard"],
                          materials["protocol"], materials["runtime"])
    adapter = _run_evaluation(layout, adapter_folder, materials["adapter_spec"], python, timeout, materials)
    after = measure_files(layout.folder, f"{OUTBOX}/{MODEL}")
    if after != before:
        raise TrialError("The adapter files changed during evaluation. Nothing was published.")
    write_json_new(layout.expanded_report("eval-adapter"), json.loads(adapter.model_dump_json()))

    comparison = compare_reports(base, adapter)
    if not comparison.comparable:
        raise TrialError("The base and adapter reports can't be compared: " + "; ".join(comparison.reasons))
    groups, errors, truncation = _expanded_group_summary(materials["rows"], base, adapter, comparison)
    protocol = materials["protocol"]
    summary = {
        "phase": "compare-expanded", "passed": True,
        "suite": materials["suite"].model_dump(mode="json"),
        "held_out_rows": len(materials["rows"]),
        "result_location": "expanded/reports",
        "protocol_sha256": protocol.fingerprint(),
        "decoding": protocol.decoding, "max_new_tokens": protocol.max_new_tokens,
        "base": {"report": "expanded/reports/eval-base.json", "model": base.model.model_dump(mode="json"),
                 "metrics": base.metrics.model_dump(mode="json")},
        "adapter": {"report": "expanded/reports/eval-adapter.json", "model": adapter.model.model_dump(mode="json"),
                    "metrics": adapter.metrics.model_dump(mode="json"),
                    "manifest": ArtifactRef.from_bytes(materials["manifest_raw"]).model_dump(mode="json"),
                    "files": {f.path: f.artifact.sha256 for f in before}},
        "adapter_files_unchanged": True,
        "comparison": comparison.model_dump(mode="json"),
        "groups": groups, "errors": errors, "truncation": truncation,
    }
    write_json_new(layout.expanded_report("compare"), summary)
    return summary


def phase_report(layout: Layout) -> dict:
    """One summary of the phases that have run. Each section comes from that phase's own report."""
    summary = {"plan": read_json(layout.plan, "The plan"), "assets": read_json(layout.assets, "The asset record")}
    for phase in ("preflight", "train", "resume", "verify", "compare"):
        path = layout.report(phase)
        summary[phase] = json.loads(path.read_bytes()) if path.exists() else "not run"
    train, verify = summary["train"], summary["verify"]
    summary["headline"] = {
        "train": train["train"] if isinstance(train, dict) else "not run",
        "eval": train["eval"] if isinstance(train, dict) else "not run",
        "checkpoint_resume": summary["resume"] if isinstance(summary["resume"], dict) else "not run",
        "adapter_reload": (
            {k: verify[k] for k in ("passed", "method", "prompt_sha256", "output_sha256", "adapter_files_unchanged")}
            if isinstance(verify, dict) else "not run"),
        "held_out_comparison": summary["compare"] if isinstance(summary["compare"], dict) else "not run",
        "vram_mib": {
            phase: (summary[phase]["vram"].get("gpu_peak_growth_mib"), summary[phase]["vram"].get("torch_peak_reserved_mib"))
            if isinstance(summary[phase], dict) else "not run" for phase in ("preflight", "train", "verify")
        },
        "vram_note": "Each pair is (GPU-wide growth over baseline from nvidia-smi, torch peak reserved). Verify and compare have no torch figure.",
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=(
        "stage-assets", "prepare", "preflight", "train", "resume", "verify", "compare", "compare-expanded",
        "context", "report"))
    parser.add_argument("--scratch", type=Path, required=True, help="absolute path of a new, private scratch folder")
    parser.add_argument("--assets", type=Path, help="stage-assets: local folder with the pinned model files")
    parser.add_argument("--weights-sha256", help="stage-assets: expected SHA-256 of model.safetensors")
    parser.add_argument("--python", type=Path, default=HERE / ".venv" / "bin" / "python",
                        help="GPU phases: the locked runtime's Python")
    parser.add_argument("--timeout", type=float, default=1800.0, help="GPU phases: seconds before a stage is stopped")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--max-seq-length", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=EVAL_MAX_NEW_TOKENS,
                        help="compare/compare-expanded: deterministic reply limit for each held-out case")
    parser.add_argument("--checkpoint-step", type=int, default=RESUME_STEP,
                        help="resume: checkpoint step from the original 12-step plan")
    args = parser.parse_args(argv)
    layout = Layout(require_absolute_scratch(args.scratch))
    if args.command == "stage-assets":
        if args.assets is None:
            raise TrialError("--assets is required.")
        layout.scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
        result = stage_assets(layout, args.assets.resolve(), args.weights_sha256)
    elif args.command == "prepare":
        result = prepare(layout, args.max_steps, args.batch_size, args.max_seq_length)
    elif args.command == "report":
        result = phase_report(layout)
    else:
        if not args.python.is_file():
            raise TrialError(f"{args.python} isn't a Python. Run `uv sync --locked` in runtimes/unsloth, or pass --python.")
        if args.command == "compare":
            result = phase_compare(layout, args.python, args.timeout, args.max_new_tokens)
        elif args.command == "compare-expanded":
            result = phase_compare_expanded(layout, args.python, args.timeout, args.max_new_tokens)
        elif args.command == "resume":
            result = phase_resume(layout, args.python, args.timeout, args.checkpoint_step)
        elif args.command == "context":
            result = phase_context(layout, args.python, args.timeout)
        else:
            result = {"preflight": phase_preflight, "train": phase_train, "verify": phase_verify}[args.command](
                layout, args.python, args.timeout)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result.get("passed", True) is not False else 1


if __name__ == "__main__":
    sys.exit(main())
