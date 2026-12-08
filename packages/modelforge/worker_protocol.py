"""Messages and files shared by the controller, an attempt's supervisor, and its stages.

Each attempt has a private folder. Paths in messages are relative to it and come with
checksums, so a remote host could send the same messages without sharing a filesystem.
"""

import errno
import os
import shutil
import stat
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import file_digest, sha256
from pathlib import Path, PurePosixPath
from typing import Annotated, BinaryIO, Literal, Self
from uuid import uuid4

from pydantic import AwareDatetime, Field, NonNegativeInt, PositiveInt, TypeAdapter, model_validator

from .dataset_contracts import ArtifactRef, NonBlank, Sha256Digest, _Contract
from .evaluation_contracts import EvalProtocol, ResolvedEvalConfig
from .training_contracts import (
    ArtifactFile,
    CheckpointManifest,
    ConfigIssue,
    EvalProgress,
    LogLine,
    MetricPoint,
    Precision,
    ReloadVerification,
    ResolvedSftConfig,
    RunError,
    RuntimeFingerprint,
    TrainingMetrics,
    WorkerIssue,
)

StageName = Literal["preflight", "train", "verify", "evaluate"]

SPEC = "spec.json"
STARTED = "started.json"
CONFIG = "resolved-config.json"
RUNTIME = "runtime.json"
JOURNAL = "journal.jsonl"
HEARTBEAT = "heartbeat.json"
STOP = "stop"
# Asks the attempt's guard to kill its own process group.
KILL = "kill"
OUTPUT = "worker.log"
INPUTS = "inputs"
# The attempt's copy of the checkpoint it starts from.
START_CHECKPOINT = f"{INPUTS}/checkpoint"
OUTBOX = "outbox"
# Unsloth writes generated code here, in the folder that a stage starts in. Workers don't get the
# variable that changes this name. Check it again when the runtime changes.
COMPILED_CACHE = "unsloth_compiled_cache"
# Only the supervisor holds this lock.
SUPERVISOR_LOCK = "supervisor.lock"
# Stages inherit this lock, so it's held until the supervisor and every stage have exited.
ATTEMPT_LOCK = "attempt.lock"
# In the outbox.
PREFLIGHT_REPORT = "preflight.json"
MODEL = "model"
MODEL_MANIFEST = "model.manifest.json"
EVAL_OUTPUT = "evaluation.jsonl"
EVAL_ADAPTER = f"{INPUTS}/adapter"
# Each checkpoint is in a folder named after its step, next to its manifest.
CHECKPOINTS = "checkpoints"

STAGE_CHANNEL = "MODELFORGE_STAGE_CHANNEL"
EVAL_DIAGNOSTICS = "MODELFORGE_EVAL_DIAGNOSTICS"

# How long a launched process has to record its start.
START_SECONDS = 60.0


# ==================== Controller to supervisor ====================


class AttemptSpec(_Contract):
    """Everything a supervisor needs. It's written once, before launch."""

    schema_version: Annotated[int, Field(ge=1, le=1)]
    run_id: NonBlank
    attempt_id: NonBlank
    fence: NonBlank
    config: ResolvedSftConfig = Field(
        description="Precision is unset until one of the run's attempts has saved its config.",
    )
    train: Annotated[tuple[ArtifactFile, ...], Field(min_length=1)]
    validation: tuple[ArtifactFile, ...] = ()
    start_checkpoint: CheckpointManifest | None = Field(
        default=None, description="Its files are in inputs/checkpoint. Without it, training starts at step 0.",
    )

    @model_validator(mode="after")
    def check_inputs(self) -> Self:
        if bool(self.validation) != (self.config.validation_dataset is not None):
            raise ValueError("Validation files are required exactly when the config has a validation dataset")
        paths = [file.path for file in (*self.train, *self.validation)]
        if len(set(paths)) != len(paths):
            raise ValueError("Input paths must be unique")
        if self.start_checkpoint is not None and self.start_checkpoint.run_id != self.run_id:
            raise ValueError("The starting checkpoint must belong to this run")
        return self

    def encode(self) -> bytes:
        """The exact contents of spec.json."""
        return self.model_dump_json().encode("utf-8")


class EvalAttemptSpec(_Contract):
    schema_version: Literal[1]
    run_id: NonBlank
    attempt_id: NonBlank
    fence: NonBlank
    config: ResolvedEvalConfig
    suite: Annotated[tuple[ArtifactFile, ...], Field(min_length=1)]
    adapter_files: tuple[ArtifactFile, ...] = ()

    def encode(self) -> bytes:
        return self.model_dump_json().encode("utf-8")


ATTEMPT_SPEC = TypeAdapter(AttemptSpec | EvalAttemptSpec)


class SupervisorStart(_Contract):
    """Written once, so an attempt can start only once.

    The process ID is only for people to read. Never send it a signal, because it could
    belong to another process by then.
    """

    pid: Annotated[int, Field(gt=1)]


class Heartbeat(_Contract):
    at: AwareDatetime


# ==================== Stage to supervisor ====================


class PreflightOutcome(_Contract):
    type: Literal["preflight_outcome"] = "preflight_outcome"
    worker_issues: tuple[WorkerIssue, ...] = ()
    dataset_issues: tuple[ConfigIssue, ...] = ()
    runtime: RuntimeFingerprint | None = None
    precision: Precision | None = None

    @model_validator(mode="after")
    def check_outcome(self) -> Self:
        if self.passed and (self.runtime is None or self.precision is None):
            raise ValueError("A passing preflight must measure the runtime and precision")
        return self

    @property
    def passed(self) -> bool:
        return not self.worker_issues and not self.dataset_issues


class CheckpointWritten(_Contract):
    """A complete checkpoint is in outbox/checkpoints/STEP, and won't change."""

    type: Literal["checkpoint_written"] = "checkpoint_written"
    global_step: PositiveInt


class TrainingDone(_Contract):
    """The adapter is in outbox/model."""

    type: Literal["training_done"] = "training_done"
    metrics: TrainingMetrics


class VerificationDone(_Contract):
    type: Literal["verification_done"] = "verification_done"
    verification: ReloadVerification


class EvalRawCase(_Contract):
    """Private raw worker output. Only its file reference is sent in the journal."""

    row_id: NonBlank
    prompt_sha256: Sha256Digest
    prompt_tokens: PositiveInt
    output_tokens: NonNegativeInt
    output: str
    finish: Literal["stop", "length", "error"]
    error_code: NonBlank | None = None


class EvaluationDone(_Contract):
    type: Literal["evaluation_done"] = "evaluation_done"
    output: ArtifactFile


class StageFailed(_Contract):
    """A typed failure. Its message must be safe to show, so never include exception text."""

    type: Literal["stage_failed"] = "stage_failed"
    error: RunError


StageMessage = Annotated[
    PreflightOutcome | MetricPoint | LogLine | CheckpointWritten | TrainingDone | VerificationDone
    | EvalProgress | EvaluationDone | StageFailed,
    Field(discriminator="type"),
]
STAGE_MESSAGE: TypeAdapter[StageMessage] = TypeAdapter(StageMessage)


class StageChannel:
    """How a stage sends messages to its supervisor.

    If the supervisor is gone, sending fails. Let that error end the stage.
    """

    def __init__(self) -> None:
        self._pipe = os.fdopen(int(os.environ[STAGE_CHANNEL]), "wb")

    def send(self, message: StageMessage) -> None:
        self._pipe.write(message.model_dump_json().encode("utf-8") + b"\n")
        self._pipe.flush()


def evaluation_trace(error: BaseException) -> str:
    """Record the exception type and code locations without exception text or source lines."""
    lines = [f"{type(error).__name__} in evaluation worker:"]
    for frame, line in traceback.walk_tb(error.__traceback__):
        code = frame.f_code
        lines.append(f"  {Path(code.co_filename).name}:{line} in {code.co_name}")
    return "\n".join(lines) + "\n"


# ==================== Supervisor to controller ====================


class PreflightReported(_Contract):
    type: Literal["preflight_reported"] = "preflight_reported"
    report: ArtifactFile


class ValuesPinned(_Contract):
    type: Literal["values_pinned"] = "values_pinned"
    config: ResolvedSftConfig
    runtime: RuntimeFingerprint
    start_checkpoint_id: NonBlank | None = None


class StateEntered(_Contract):
    type: Literal["state_entered"] = "state_entered"
    state: Literal["running", "finalizing"]


class EvalValuesPinned(_Contract):
    type: Literal["eval_values_pinned"] = "eval_values_pinned"
    protocol: EvalProtocol
    runtime: RuntimeFingerprint


class EvaluationSaved(_Contract):
    type: Literal["evaluation_saved"] = "evaluation_saved"
    output: ArtifactFile


class CheckpointReported(_Contract):
    """Paths in the manifest are relative to outbox/checkpoints/STEP."""

    type: Literal["checkpoint_reported"] = "checkpoint_reported"
    manifest: ArtifactFile


class ModelSaved(_Contract):
    """The last message of a successful attempt. Paths in the manifest are relative to outbox/model."""

    type: Literal["model_saved"] = "model_saved"
    manifest: ArtifactFile


class AttemptFailed(_Contract):
    """The last message of a failed attempt. A retryable error interrupts the run instead of failing it."""

    type: Literal["attempt_failed"] = "attempt_failed"
    error: RunError


JournalBody = Annotated[
    PreflightReported | ValuesPinned | StateEntered | MetricPoint | LogLine | CheckpointReported | ModelSaved
    | EvalValuesPinned | EvalProgress | EvaluationSaved | AttemptFailed,
    Field(discriminator="type"),
]


class WorkerMessage(_Contract):
    """One journal line. Numbers start at 1 and increase by 1 for each attempt."""

    schema_version: Annotated[int, Field(ge=1, le=1)]
    attempt_id: NonBlank
    fence: NonBlank
    number: PositiveInt
    at: AwareDatetime
    body: JournalBody

    @property
    def key(self) -> str:
        """Identifies this exact message, so its number can't be reused for another one."""
        return f"worker:{self.number}:{sha256(self.model_dump_json().encode('utf-8')).hexdigest()}"


# ==================== Files ====================


class UnsafeFileError(Exception):
    """A worker file is missing, or is a link or another special file."""


def sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def write_new(path: Path, content: bytes, *, dir_fd: int | None = None) -> None:
    """Save a complete file without replacing one. With dir_fd, use a single name in that directory."""
    if dir_fd is not None and (len(path.parts) != 1 or not path.name or path.name == ".."):
        raise ValueError("A directory descriptor requires a single file name")
    draft = path.with_name(f".{path.name}.{uuid4().hex}")
    descriptor = os.open(draft, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=dir_fd)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            if dir_fd is not None:
                os.fchmod(stream.fileno(), 0o600)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(draft, path, src_dir_fd=dir_fd, dst_dir_fd=dir_fd, follow_symlinks=False)
    finally:
        os.unlink(draft, dir_fd=dir_fd)
    if dir_fd is None:
        sync_directory(path.parent)
    else:
        os.fsync(dir_fd)


def write_latest(path: Path, content: bytes) -> None:
    """Replace a file that only needs its latest value. It isn't synced to disk."""
    draft = path.with_name(f".{path.name}.draft")
    descriptor = os.open(draft, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(content)
    os.replace(draft, path)


def copy_new(source: BinaryIO, target: Path) -> None:
    """Copy to a new private file. Use `measure_files` later to check it and sync it to disk."""
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with target.open("xb") as stream:
        os.fchmod(stream.fileno(), 0o600)
        shutil.copyfileobj(source, stream, length=1024 * 1024)


@contextmanager
def _open_parent(folder: Path, relative: str) -> Iterator[tuple[int, str]]:
    """Open the directory that holds a path, without following any links. Returns the path's name too."""
    *parents, name = relative.split("/")
    if any(part in ("", ".", "..") for part in (*parents, name)):
        raise UnsafeFileError("The path is not inside the folder")
    directory = None
    try:
        directory = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        for part in parents:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
            os.close(directory)
            directory = child
        yield directory, name
    except (FileNotFoundError, NotADirectoryError):
        raise UnsafeFileError("The path is missing or is inside a link") from None
    except OSError as error:
        if error.errno == errno.ELOOP:
            raise UnsafeFileError("The path is a link") from None
        raise
    finally:
        if directory is not None:
            os.close(directory)


def remove_folder(folder: Path, relative: str) -> None:
    """Delete a folder inside another one, without following any links. Missing folders and links are ignored."""
    try:
        with _open_parent(folder, relative) as (directory, name):
            if stat.S_ISDIR(os.stat(name, dir_fd=directory, follow_symlinks=False).st_mode):
                shutil.rmtree(name, dir_fd=directory)
    except UnsafeFileError:
        pass


def open_worker_file(folder: Path, relative: str) -> BinaryIO:
    """Open a regular file inside a folder without following any links."""
    with _open_parent(folder, relative) as (directory, name):
        # Without O_NONBLOCK, opening a named pipe would wait for a writer.
        descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    if not stat.S_ISREG(os.fstat(descriptor).st_mode):
        os.close(descriptor)
        raise UnsafeFileError("The path is not a regular file")
    return os.fdopen(descriptor, "rb")


def _files(folder: Path, prefix: str = "") -> Iterator[str]:
    with os.scandir(folder) as entries:
        for entry in sorted(entries, key=lambda item: item.name):
            if entry.is_dir(follow_symlinks=False):
                yield from _files(Path(entry.path), f"{prefix}{entry.name}/")
            else:
                # Opening it later refuses links and special files.
                yield prefix + entry.name


def measure_files(base: Path, name: str = "", *, sync: bool = True) -> tuple[ArtifactFile, ...]:
    """Record the checksum of every file in a folder and, by default, sync them to disk.

    `name` is the folder's path inside `base`. Links are refused anywhere from `base` to each
    file, so choose a `base` that includes every folder that could have been replaced with one.
    """
    folder, measured = base / name, []
    for relative in _files(folder):
        with open_worker_file(base, f"{name}/{relative}" if name else relative) as stream:
            if sync:
                os.fsync(stream.fileno())
            digest = file_digest(stream, "sha256").hexdigest()
            size = os.fstat(stream.fileno()).st_size
        measured.append(ArtifactFile(path=relative, artifact=ArtifactRef(sha256=digest, size_bytes=size)))
    if sync:
        directories = {folder, folder.parent}
        for file in measured:
            directories.update(folder / parent for parent in PurePosixPath(file.path).parents)
        for directory in directories:
            sync_directory(directory)
    return tuple(measured)


def read_json_file(folder: Path, name: str) -> bytes | None:
    """Read a small control file, or return None if it doesn't exist yet."""
    try:
        with open_worker_file(folder, name) as stream:
            return stream.read()
    except UnsafeFileError:
        return None
