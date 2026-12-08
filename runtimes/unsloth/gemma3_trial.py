"""Opt-in Gemma 3 1B text-only trial harness (ModelForge #28).

This drives the runtime's real `sft_stage.py` stages (preflight, train, verify) one at a time,
so each phase has its own report. It changes no recipe, stage, or shared module. The trial
recipe is the unverified candidate in `recipe_candidates/`, completed with trial settings and
written only into the scratch folder. `recipes/` is never touched, so the catalog is unchanged.

Nothing here reaches the network. Every phase sets HF_HUB_OFFLINE=1 and points the Hugging Face
cache at SCRATCH/hf, which `stage-assets` fills from a local, pinned copy of the model files.

Run from runtimes/unsloth. `stage-assets`, `prepare` and `report` need only the controller
environment. `preflight`, `train` and `verify` need the locked runtime's Python and a GPU:

    python gemma3_trial.py stage-assets --scratch S --assets DIR [--weights-sha256 HEX]
    python gemma3_trial.py prepare      --scratch S
    python gemma3_trial.py preflight    --scratch S --python .venv/bin/python
    python gemma3_trial.py train        --scratch S --python .venv/bin/python
    python gemma3_trial.py verify       --scratch S --python .venv/bin/python   # fresh-process reload
    python gemma3_trial.py report       --scratch S

Every output is written to a new file. A phase never overwrites an earlier report.
"""

import argparse
import hashlib
import json
import math
import os
import queue
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

from modelforge.checkpoint_store import checkpoint_id
from modelforge.dataset_contracts import ArtifactRef, ConversationRow, DatasetManifest
from modelforge.local_attempt_host import input_files, worker_environment
from modelforge.process_lock import gpu_lock_path, try_lock
from modelforge.training_contracts import (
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
    INPUTS,
    MODEL,
    MODEL_MANIFEST,
    OUTBOX,
    RUNTIME,
    SPEC,
    STAGE_CHANNEL,
    STAGE_MESSAGE,
    AttemptSpec,
    CheckpointWritten,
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
        self.cache = self.scratch / "cache"

    def report(self, phase: str) -> Path:
        return self.reports / f"{phase}.json"


def _candidate() -> dict:
    return json.loads(CANDIDATE.read_bytes())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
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


def build_dataset(layout: Layout, name: str) -> tuple[DatasetVersionRef, ArtifactRef]:
    rows = text_only_rows(name)
    if not rows:
        raise TrialError(f"No text-only {name} rows in the fixtures.")
    shard = ("\n".join(row.model_dump_json() for row in rows) + "\n").encode("utf-8")
    manifest = DatasetManifest.model_validate_json(json.dumps({
        "schema_version": 1, "dataset_id": f"ds_gemma3_trial_{name}", "version_id": f"dsv_gemma3_trial_{name}_1",
        "version_number": 1, "name": f"Gemma 3 trial {name} (synthetic, text only)", "created_at": CREATED_AT,
        "sources": [{"source_id": f"{name}-source", "filename": f"gemma3-{name}.rows.jsonl", "format": "messages_jsonl",
                     "artifact": ArtifactRef.from_bytes(shard).model_dump()}],
        "shards": [{"artifact": ArtifactRef.from_bytes(shard).model_dump(), "row_count": len(rows)}],
        "validation": {"total_rows": len(rows), "accepted_rows": len(rows), "rejected_rows": 0},
    }))
    raw = (manifest.model_dump_json(indent=2) + "\n").encode("utf-8")
    folder = layout.datasets / name
    folder.mkdir(mode=0o700, parents=True)
    (folder / "shard.jsonl").write_bytes(shard)
    (folder / "manifest.json").write_bytes(raw)
    ref = DatasetVersionRef(dataset_id=manifest.dataset_id, version_id=manifest.version_id,
                            manifest=ArtifactRef.from_bytes(raw))
    return ref, ArtifactRef.from_bytes(shard)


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


def run_stage(layout: Layout, python: Path, name: str, timeout: float) -> dict:
    """Run `python -P sft_stage.py NAME FOLDER` under the GPU lock and return what it sent.

    Messages come from the same pipe the supervisor uses. A stage that fails sends StageFailed.
    """
    if (gpu := try_lock(gpu_lock_path())) is None:
        raise TrialError("The GPU lock is held by another job. Nothing was started.")
    receive, send = os.pipe()
    environment = {**stage_environment(layout), STAGE_CHANNEL: str(send)}
    log = os.open(layout.folder / f"{name}.log", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    started = time.monotonic()
    try:
        process = subprocess.Popen(
            [str(python), "-P", str(STAGE_FILE), name, str(layout.folder)], stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, env=environment, cwd=layout.folder, pass_fds=(send, gpu),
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


def load_spec(layout: Layout) -> AttemptSpec:
    try:
        with open_worker_file(layout.folder, SPEC) as stream:
            return AttemptSpec.model_validate_json(stream.read())
    except Exception:
        raise TrialError("The attempt's spec is missing or invalid. Run prepare first.") from None


def phase_preflight(layout: Layout, python: Path, timeout: float) -> dict:
    load_spec(layout)
    result = run_stage(layout, python, "preflight", timeout)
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
    write_json_new(layout.report("preflight"), report)
    return report


def checkpoint_manifests(layout: Layout, config: ResolvedSftConfig, runtime: RuntimeFingerprint) -> list[dict]:
    """Measure each copied checkpoint, as the supervisor does, and check that it could resume."""
    found = []
    root = layout.folder / OUTBOX / CHECKPOINTS
    for entry in sorted((p for p in root.iterdir() if p.is_dir() and p.name.isdigit()), key=lambda p: int(p.name)):
        step = int(entry.name)
        files = measure_files(layout.folder, f"{OUTBOX}/{CHECKPOINTS}/{step}")
        with open_worker_file(layout.folder, f"{OUTBOX}/{CHECKPOINTS}/{step}/trainer_state.json") as stream:
            state = json.loads(stream.read())
        if state["global_step"] != step:
            raise TrialError(f"Checkpoint {step} has a trainer state from step {state['global_step']}.")
        manifest = CheckpointManifest(
            schema_version=1, checkpoint_id=checkpoint_id(ATTEMPT_ID, step), run_id=RUN_ID, attempt_id=ATTEMPT_ID,
            global_step=step, epoch=state["epoch"], created_at=datetime.now(UTC), kind="resumable",
            config_sha256=config.config_sha256, train_dataset=config.train_dataset, runtime=runtime, files=files,
        )
        write_new(root / f"{step}.manifest.json", manifest.model_dump_json().encode("utf-8"))
        found.append({"step": step, "files": len(files), "can_resume": can_resume(manifest, config, runtime)})
    return found


def phase_train(layout: Layout, python: Path, timeout: float) -> dict:
    spec = load_spec(layout)
    preflight = read_json(layout.report("preflight"), "The preflight report")
    if not preflight["passed"]:
        raise TrialError("Preflight didn't pass, so training wasn't started. See reports/preflight.json.")
    if preflight["precision"] != "bf16":
        # Gemma 3 isn't exercised in fp16 by this trial. Don't resolve a precision the trial can't vouch for.
        raise TrialError(f"The worker would use {preflight['precision']}. The trial supports bf16 only, so it refused.")
    runtime = RuntimeFingerprint.model_validate(preflight["runtime"])
    config = finalize_precision(spec.config, "bf16")
    # The stage reads these two files and nothing else for its pinned values, like under the supervisor.
    write_new(layout.folder / CONFIG, config.model_dump_json().encode("utf-8"))
    write_new(layout.folder / RUNTIME, runtime.model_dump_json().encode("utf-8"))

    result = run_stage(layout, python, "train", timeout)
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
    if report["passed"]:
        report["checkpoints"] = checkpoint_manifests(layout, config, runtime)
        files = measure_files(layout.folder, f"{OUTBOX}/{MODEL}")
        try:
            check_model_files(files)
        except ValueError as problem:
            report.update(passed=False, failure={"code": "artifact_invalid", "message": str(problem), "retryable": False})
        else:
            report["model_files"] = {f.path: f.artifact.sha256 for f in files}
    write_json_new(layout.report("train"), report)
    return report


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


def phase_report(layout: Layout) -> dict:
    """One summary of the phases that have run. Each section comes from that phase's own report."""
    summary = {"plan": read_json(layout.plan, "The plan"), "assets": read_json(layout.assets, "The asset record")}
    for phase in ("preflight", "train", "verify"):
        path = layout.report(phase)
        summary[phase] = json.loads(path.read_bytes()) if path.exists() else "not run"
    train, verify = summary["train"], summary["verify"]
    summary["headline"] = {
        "train": train["train"] if isinstance(train, dict) else "not run",
        "eval": train["eval"] if isinstance(train, dict) else "not run",
        "adapter_reload": (
            {k: verify[k] for k in ("passed", "method", "prompt_sha256", "output_sha256", "adapter_files_unchanged")}
            if isinstance(verify, dict) else "not run"),
        "vram_mib": {
            phase: (summary[phase]["vram"].get("gpu_peak_growth_mib"), summary[phase]["vram"].get("torch_peak_reserved_mib"))
            if isinstance(summary[phase], dict) else "not run" for phase in ("preflight", "train", "verify")
        },
        "vram_note": "Each pair is (GPU-wide growth over baseline from nvidia-smi, torch peak reserved). Verify has no torch figure.",
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("stage-assets", "prepare", "preflight", "train", "verify", "report"))
    parser.add_argument("--scratch", type=Path, required=True, help="absolute path of a new, private scratch folder")
    parser.add_argument("--assets", type=Path, help="stage-assets: local folder with the pinned model files")
    parser.add_argument("--weights-sha256", help="stage-assets: expected SHA-256 of model.safetensors")
    parser.add_argument("--python", type=Path, default=HERE / ".venv" / "bin" / "python",
                        help="GPU phases: the locked runtime's Python")
    parser.add_argument("--timeout", type=float, default=1800.0, help="GPU phases: seconds before a stage is stopped")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--max-seq-length", type=int)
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
        result = {"preflight": phase_preflight, "train": phase_train, "verify": phase_verify}[args.command](
            layout, args.python, args.timeout)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result.get("passed", True) is not False else 1


if __name__ == "__main__":
    sys.exit(main())
