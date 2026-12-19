"""SQLite ledger for local execution attempts and their durable events."""

import re
import sqlite3
from collections.abc import Iterable, Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal
from uuid import uuid4

from pydantic import NonNegativeInt, ValidationError

from .artifact_store import ArtifactIntegrityError, ArtifactStore
from .checkpoint_store import CheckpointError, check_resume, checkpoint_id, damaged_checkpoint
from .dataset_contracts import ArtifactRef
from .evaluation_contracts import EvalProtocol, EvalReport, EvalRequest, ResolvedEvalConfig
from .job_migrations import LEDGER_VERSION, migrate_run_metadata
from .run_contracts import (
    RUN_ARTIFACT,
    RUN_REQUEST,
    AttemptPage,
    CancelRunRequest,
    CheckpointPage,
    CpuJobArtifact,
    CpuJobRequest,
    EventPage,
    JobPage,
    JobRun,
    PreflightReport,
    RetryRunRequest,
    RunArtifact,
    RunAttempt,
    RunCheckpoint,
    RunKind,
    RunRequest,
)
from .training_contracts import (
    ALLOWED_TRANSITIONS,
    PAYLOAD_STATES,
    TERMINAL_STATES,
    MAX_LISTED_ISSUES,
    ArtifactReady,
    AttemptPinned,
    CheckpointManifest,
    CheckpointSaved,
    ConnectionHealth,
    EventPayload,
    EvalProgress,
    LogLine,
    MetricPoint,
    ModelArtifactManifest,
    PreflightCompleted,
    ResolvedSftConfig,
    RunError,
    RunEvent,
    RunState,
    RuntimeFingerprint,
    StateChanged,
    WorkerContact,
    can_resume,
    finalize_precision,
)
from .worker_protocol import (
    AttemptFailed,
    CheckpointReported,
    EvaluationSaved,
    EvalValuesPinned,
    ModelSaved,
    PreflightReported,
    StateEntered,
    ValuesPinned,
    WorkerMessage,
)


class JobError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


# These are fixed, so a refusal never repeats anything from the request.
ATTEMPT_CHANGED = "This run is on another attempt, so the request was not applied."
RUN_CHANGED = "This run has changed, so the request was not applied."
TRAINING_UNAVAILABLE = "Training isn't available on this controller yet."


def _same_cancel(before: str, after: str) -> bool:
    """Whether cancelling does the same thing in both states."""
    return before == after or (before in _ACTIVE and after in _ACTIVE)


def _same_json(saved: Any, sent: Any) -> bool:
    """Whether a client sent back this JSON, even if JavaScript rewrote its numbers.

    JavaScript writes 1.0 as 1, and rounds the digits of larger whole numbers: 1.2345678901234567e17
    becomes 123456789012345660. Reading either one as a float gives the saved value back.
    """
    if isinstance(saved, dict):
        return isinstance(sent, dict) and saved.keys() == sent.keys() and all(
            _same_json(value, sent[key]) for key, value in saved.items())
    if isinstance(saved, list):
        return isinstance(sent, list) and len(saved) == len(sent) and all(map(_same_json, saved, sent))
    if isinstance(saved, float) and type(sent) is int:
        try:
            return saved == float(sent)
        except OverflowError:
            return False
    # In Python, True == 1.
    return type(saved) is type(sent) and saved == sent


@dataclass(frozen=True)
class AttemptOwner:
    """Identifies an attempt. Only a run's current attempt, with its fence, can change the run."""

    run_id: str
    attempt_id: str
    fence: str


@dataclass(frozen=True)
class Attempt(AttemptOwner):
    steps: int


@dataclass(frozen=True)
class TrainingAttempt(AttemptOwner):
    """A GPU attempt that may still have work to do or processes running."""

    # Whether it's the run's current attempt and the run is active.
    active: bool
    launched: bool
    journal_position: int
    kind: RunKind = "sft"
    worker_id: str | None = None


_ACTIVE = frozenset({"validating", "running", "finalizing"})
_INTERRUPTED = RunError(
    code="worker_disconnected", message="The local coordinator stopped during execution.", retryable=True,
)
_UNREADABLE = RunError(
    code="config_invalid", message="This ModelForge version cannot read the run request.", retryable=False,
)
_CANCELLED = RunError(code="cancelled_by_user", message="The run was cancelled.", retryable=False)
_CONNECTED_FOR = timedelta(seconds=15)
_STALE_FOR = timedelta(seconds=60)
_ARTIFACT_KINDS: dict[RunKind, str] = {"cpu_test": "cpu_test", "sft": "lora_adapter", "eval": "eval_report"}

# Every run has a row for its current attempt.
_RUNS = """
    SELECT runs.*, attempt.number AS attempt_number, attempt.worker_id, attempt.last_contact_at,
        attempt.released_at,
        EXISTS (
            SELECT 1 FROM run_attempts AS launched
            WHERE launched.run_id = runs.run_id
                AND launched.launched_at IS NOT NULL AND launched.released_at IS NULL
        ) AS worker_active
    FROM runs JOIN run_attempts AS attempt ON attempt.attempt_id = runs.attempt_id
"""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


def _time(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value is not None else None


def _worker(row: sqlite3.Row) -> WorkerContact | None:
    """Contact health for display only. It never changes the run state."""
    last_contact_at = _time(row["last_contact_at"])
    if row["worker_id"] is None or last_contact_at is None:
        return None
    age = datetime.now(UTC) - last_contact_at
    health: ConnectionHealth = "connected"
    if row["released_at"] is not None or age > _STALE_FOR:
        health = "disconnected"
    elif age > _CONNECTED_FOR:
        health = "stale"
    return WorkerContact(worker_id=row["worker_id"], health=health, last_contact_at=last_contact_at)


class _CommittedEvalReport(EvalReport):
    """Older saved reports can omit overlap; API responses normalize it to null."""

    overlap: NonNegativeInt | None = None


class JobLedger:
    def __init__(self, artifacts: ArtifactStore, *, read_only: bool = False):
        self.artifacts = artifacts
        self.database_path = artifacts.root / "runs.sqlite3"
        self.read_only = read_only

    def migrate(self) -> None:
        """Create or upgrade the database before any other call.

        Call this while holding the coordinator lock, and keep the lock while using the ledger.
        Otherwise, another controller could upgrade the database or use it at the same time.
        """
        with self._connection() as db:
            migrate_run_metadata(db)
            db.execute("PRAGMA journal_mode = WAL")

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        path = self.database_path.as_uri() + "?mode=ro" if self.read_only else self.database_path
        with closing(sqlite3.connect(path, uri=self.read_only)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA synchronous = FULL")
            db.execute("PRAGMA foreign_keys = ON")
            yield db

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        with self._connection() as db, db:
            db.execute("BEGIN IMMEDIATE")
            yield db

    @contextmanager
    def reading(self) -> Iterator[sqlite3.Connection]:
        """A connection for reads that span runs and the records that refer to them."""
        with self._connection() as db:
            yield db

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """One write transaction for changes that span runs and the records that refer to them.

        It refuses to write if another ModelForge version has changed the schema since this
        process opened the database. Pass the connection to the `*_in` methods.
        """
        with self._write() as db:
            (version,) = db.execute("PRAGMA user_version").fetchone()
            if version != LEDGER_VERSION:
                raise JobError("ledger_outdated", "Another ModelForge version upgraded this run database. Restart ModelForge.")
            yield db

    @classmethod
    def run_in(cls, db: sqlite3.Connection, run_id: str) -> JobRun:
        return cls._run(cls._row(db, run_id))

    @classmethod
    def find_in(cls, db: sqlite3.Connection, key: str) -> JobRun | None:
        """The run a submission key created, whatever its request."""
        row = db.execute(f"{_RUNS} WHERE runs.submit_key = ?", (key,)).fetchone()
        return cls._run(row) if row is not None else None

    @staticmethod
    def _row(db: sqlite3.Connection, run_id: str) -> sqlite3.Row:
        row = db.execute(f"{_RUNS} WHERE runs.run_id = ?", (run_id,)).fetchone()
        if row is None:
            raise JobError("run_not_found", "This run could not be found.")
        return row

    @staticmethod
    def _request(row: sqlite3.Row) -> RunRequest | None:
        """The stored request, or None if this version cannot read it."""
        try:
            return RUN_REQUEST.validate_json(row["request_json"])
        except ValidationError:
            return None

    @classmethod
    def _run(cls, row: sqlite3.Row) -> JobRun:
        artifact, error = row["artifact_json"], row["error_json"]
        return JobRun(
            run_id=row["run_id"], attempt_id=row["attempt_id"], attempt_number=row["attempt_number"],
            kind=row["kind"], request=cls._request(row), state=row["state"],
            error=RunError.model_validate_json(error) if error is not None else None,
            requested_worker_id=row["requested_worker_id"], worker=_worker(row), worker_active=bool(row["worker_active"]),
            last_sequence=row["last_sequence"], created_at=_time(row["created_at"]),
            updated_at=_time(row["updated_at"]),
            artifact=ArtifactRef.model_validate_json(artifact) if artifact is not None else None,
        )

    @staticmethod
    def _append(
        db: sqlite3.Connection, row: sqlite3.Row, payload: EventPayload, *,
        key: str | None = None, at: datetime | None = None,
    ) -> RunEvent:
        """Add an event. `at` is when the worker recorded it. The run's update time is always now."""
        event = RunEvent(
            schema_version=1, run_id=row["run_id"], attempt_id=row["attempt_id"],
            sequence=row["last_sequence"] + 1, at=at or datetime.now(UTC), payload=payload,
        )
        state, error = row["state"], row["error_json"]
        if isinstance(payload, StateChanged):
            state = payload.to_state
            error = payload.error.model_dump_json() if payload.error is not None else None
        db.execute("""
            INSERT INTO run_events (run_id, sequence, attempt_id, event_key, event_json, ledger_version)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (event.run_id, event.sequence, event.attempt_id, key, event.model_dump_json(), LEDGER_VERSION))
        db.execute("""
            UPDATE runs SET state = ?, error_json = ?, last_sequence = ?, updated_at = ? WHERE run_id = ?
        """, (state, error, event.sequence, _now(), event.run_id))
        return event

    @staticmethod
    def _transition(row: sqlite3.Row, state: RunState, error: RunError | None = None) -> StateChanged:
        return StateChanged(type="state_changed", from_state=row["state"], to_state=state, error=error)

    def _submitted(
        self, db: sqlite3.Connection, request: RunRequest, key: str, worker_id: str | None = None,
    ) -> JobRun | None:
        prior = db.execute(f"{_RUNS} WHERE runs.submit_key = ?", (key,)).fetchone()
        if prior is None:
            return None
        # Compare parsed requests so a new field with a default still matches older submissions.
        # A request this version cannot read never matches, but it still owns its key.
        if self._request(prior) != request:
            raise JobError("idempotency_conflict", "This key is already associated with a different run request.")
        # The target is part of the submission. A replay naming another target, or none, is a conflict,
        # so it can never be answered with a run bound elsewhere, or with a local one.
        if prior["requested_worker_id"] != worker_id:
            raise JobError("idempotency_conflict", "This key is already associated with a different worker.")
        return self._run(prior)

    def find_submission(
        self, request: RunRequest, key: str, worker_id: str | None = None,
    ) -> JobRun | None:
        """Return the run this key already created, before checking recipes or datasets."""
        with self._connection() as db:
            return self._submitted(db, request, key, worker_id)

    def requested_worker(self, run_id: str) -> str | None:
        """The worker the run's submission asked for, or None if it asked for none.

        It never changes. An attempt's own worker ID is where that attempt was reserved or observed.
        """
        with self._connection() as db:
            return self._row(db, run_id)["requested_worker_id"]

    def submit(self, request: RunRequest, key: str, config: ResolvedSftConfig | ResolvedEvalConfig | None = None,
               *, worker_id: str | None = None) -> JobRun:
        """Queue a run. GPU jobs save their submission-time config with the request.

        With `worker_id`, the target is saved with the run and its first attempt is reserved for it
        in the same transaction. Internal, for trusted controller code.
        """
        with self._write() as db:
            return self.submit_in(db, request, key, config, worker_id=worker_id)

    def submit_in(self, db: sqlite3.Connection, request: RunRequest, key: str,
                  config: ResolvedSftConfig | ResolvedEvalConfig | None = None,
                  *, worker_id: str | None = None) -> JobRun:
        """`submit` inside the caller's write transaction.

        A targeted submission has no moment at which it is queued without its reservation, so the local
        queue can never take it. A key that already saved a run answers only for the same request and
        the same target. Nothing here falls back to another worker.
        """
        if worker_id is not None and re.fullmatch(r"[A-Za-z0-9_-]{1,128}", worker_id) is None:
            raise JobError("invalid_request", "A worker assignment needs a valid worker ID.")
        if (prior := self._submitted(db, request, key, worker_id)) is not None:
            return prior
        if worker_id is not None and request.kind not in ("sft", "eval"):
            raise JobError("invalid_transition", "Only training and evaluation runs can target a worker.")
        if not isinstance(request, CpuJobRequest) and config is None:
            raise JobError("training_unavailable", TRAINING_UNAVAILABLE)
        if isinstance(request, EvalRequest) and (not isinstance(config, ResolvedEvalConfig) or request != config.request):
            raise ValueError("An evaluation must save the config resolved for its request")
        if request.kind == "sft" and not isinstance(config, ResolvedSftConfig):
            raise ValueError("A training run must save its resolved training config")
        run_id, attempt_id, fence, now = uuid4().hex, uuid4().hex, uuid4().hex, _now()
        # A run can't be saved without its current attempt, so the attempt goes first.
        db.execute("""
            INSERT INTO run_attempts (attempt_id, run_id, number, created_at, worker_id) VALUES (?, ?, 1, ?, ?)
        """, (attempt_id, run_id, now, worker_id))
        db.execute("""
            INSERT INTO runs (
                run_id, submit_key, request_json, attempt_id, fence, created_at, updated_at, kind, config_json,
                requested_worker_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (run_id, key, request.model_dump_json(), attempt_id, fence, now, now, request.kind,
              config.model_dump_json() if config is not None else None, worker_id))
        row = self._row(db, run_id)
        self._append(db, row, self._transition(row, "queued"))
        return self._run(self._row(db, run_id))

    def get(self, run_id: str) -> JobRun:
        with self._connection() as db:
            return self._run(self._row(db, run_id))

    def list(self, offset: int, limit: int) -> JobPage:
        with self._connection() as db:
            rows = db.execute(
                f"{_RUNS} ORDER BY runs.rowid DESC LIMIT ? OFFSET ?", (limit + 1, offset)
            ).fetchall()
        return JobPage(runs=tuple(self._run(row) for row in rows[:limit]),
                       next_offset=offset + limit if len(rows) > limit else None)

    def events(self, run_id: str, after: int, limit: int) -> EventPage:
        with self._connection() as db:
            self._row(db, run_id)
            rows = db.execute("""
                SELECT event_json FROM run_events
                WHERE run_id = ? AND sequence > ? ORDER BY sequence LIMIT ?
            """, (run_id, after, limit + 1)).fetchall()
        events = tuple(RunEvent.model_validate_json(row["event_json"]) for row in rows[:limit])
        return EventPage(events=events, next_after=events[-1].sequence if events else after, has_more=len(rows) > limit)

    @staticmethod
    def _view(row: sqlite3.Row, kind: str) -> RunAttempt:
        config, runtime = row["config_json"], row["runtime_json"]
        return RunAttempt(
            run_id=row["run_id"], attempt_id=row["attempt_id"], number=row["number"],
            created_at=_time(row["created_at"]), start_checkpoint_id=row["start_checkpoint_id"],
            resolved_config=ResolvedSftConfig.model_validate_json(config) if config is not None and kind == "sft" else None,
            runtime=RuntimeFingerprint.model_validate_json(runtime) if runtime is not None else None,
            worker=_worker(row), launched_at=_time(row["launched_at"]), released_at=_time(row["released_at"]),
        )

    def attempt(self, run_id: str, attempt_id: str) -> RunAttempt:
        row = self._attempt(run_id, attempt_id)
        return self._view(row, row["run_kind"])

    def attempts(self, run_id: str, offset: int, limit: int) -> AttemptPage:
        with self._connection() as db:
            kind = self._row(db, run_id)["kind"]
            rows = db.execute("""
                SELECT * FROM run_attempts WHERE run_id = ? ORDER BY number DESC LIMIT ? OFFSET ?
            """, (run_id, limit + 1, offset)).fetchall()
        attempts = tuple(self._view(row, kind) for row in rows[:limit])
        return AttemptPage(attempts=attempts, next_offset=offset + limit if len(rows) > limit else None)

    def checkpoints(self, run_id: str, offset: int, limit: int) -> CheckpointPage:
        with self._connection() as db:
            self._row(db, run_id)
            rows = db.execute("""
                SELECT * FROM run_checkpoints WHERE run_id = ? ORDER BY rowid DESC LIMIT ? OFFSET ?
            """, (run_id, limit + 1, offset)).fetchall()
        checkpoints = tuple(RunCheckpoint(
            checkpoint_id=row["checkpoint_id"], run_id=row["run_id"], attempt_id=row["attempt_id"],
            global_step=row["global_step"], created_at=_time(row["created_at"]),
            manifest=ArtifactRef.model_validate_json(row["manifest_json"]), available=row["expired_at"] is None,
        ) for row in rows[:limit])
        return CheckpointPage(checkpoints=checkpoints, next_offset=offset + limit if len(rows) > limit else None)

    def _attempt(self, run_id: str, attempt_id: str) -> sqlite3.Row:
        with self._connection() as db:
            kind = self._row(db, run_id)["kind"]
            row = db.execute("""
                SELECT *, ? AS run_kind FROM run_attempts WHERE run_id = ? AND attempt_id = ?
            """, (kind, run_id, attempt_id)).fetchone()
        if row is None:
            raise JobError("attempt_not_found", "This run does not have that attempt.")
        return row

    def preflight(self, run_id: str, attempt_id: str) -> PreflightReport:
        report = self._attempt(run_id, attempt_id)["preflight_json"]
        if report is None:
            raise JobError("preflight_not_found", "This attempt does not have a preflight report.")
        return self._read_preflight(ArtifactRef.model_validate_json(report), run_id, attempt_id)

    def claim_next(self) -> Attempt | None:
        """Claim the oldest queued CPU test run. The CPU executor can't run anything else."""
        with self._write() as db:
            while row := db.execute("""
                SELECT * FROM runs WHERE state = 'queued' AND kind = 'cpu_test' ORDER BY created_at, rowid LIMIT 1
            """).fetchone():
                try:
                    request = CpuJobRequest.model_validate_json(row["request_json"])
                except ValidationError:
                    # An unreadable request must not block the runs queued behind it.
                    self._append(db, row, self._transition(row, "failed", _UNREADABLE))
                    continue
                self._append(db, row, self._transition(row, "validating"))
                return Attempt(row["run_id"], row["attempt_id"], row["fence"], request.steps)
            return None

    @staticmethod
    def _owns(row: sqlite3.Row, attempt: AttemptOwner) -> bool:
        return row["attempt_id"] == attempt.attempt_id and row["fence"] == attempt.fence

    def _active(self, db: sqlite3.Connection, attempt: AttemptOwner) -> sqlite3.Row:
        row = self._row(db, attempt.run_id)
        if not self._owns(row, attempt) or row["state"] not in _ACTIVE:
            raise JobError("stale_attempt", "This execution attempt no longer owns the run.")
        return row

    def _active_cpu(self, db: sqlite3.Connection, attempt: Attempt) -> sqlite3.Row:
        """Training changes state only through its journal, which checks its saved values first."""
        row = self._active(db, attempt)
        if row["kind"] != "cpu_test":
            raise JobError("invalid_transition", "Only CPU test runs can be changed this way.")
        return row

    def advance(self, attempt: Attempt, state: Literal["running", "finalizing"]) -> None:
        """Enter a worker state. Repeating a committed call has no effect."""
        if state not in ("running", "finalizing"):
            raise JobError("invalid_transition", "Worker transitions may only start work or enter finalization.")
        with self._write() as db:
            row = self._active_cpu(db, attempt)
            if row["state"] == state:
                return
            if state not in ALLOWED_TRANSITIONS[row["state"]]:
                raise JobError("invalid_transition", f"The run cannot move from {row['state']} to {state}.")
            self._append(db, row, self._transition(row, state))

    def log(self, attempt: Attempt, key: str, payload: LogLine) -> RunEvent:
        if not isinstance(payload, LogLine):
            raise JobError("invalid_event", "Only log events may be appended through this method.")
        with self._write() as db:
            row = self._active_cpu(db, attempt)
            saved = db.execute("""
                SELECT event_json FROM run_events WHERE run_id = ? AND attempt_id = ? AND event_key = ?
            """, (attempt.run_id, attempt.attempt_id, key)).fetchone()
            if saved is not None:
                event = RunEvent.model_validate_json(saved["event_json"])
                if event.payload != payload:
                    raise JobError("idempotency_conflict", "This event key is already associated with a different payload.")
                return event
            return self._append(db, row, payload, key=key)

    def finalize(self, attempt: Attempt, ref: ArtifactRef) -> JobRun:
        """Commit the artifact and success together. Repeating a committed call returns the run."""
        with self._write() as db:
            row = self._row(db, attempt.run_id)
            if self._owns(row, attempt) and row["state"] == "succeeded":
                run = self._run(row)
                if run.artifact == ref:
                    return run
            row = self._active_cpu(db, attempt)
            if row["state"] not in PAYLOAD_STATES["artifact_ready"]:
                raise JobError("invalid_transition", "The run must be finalizing to commit an artifact.")
            with self.artifacts.open(ref) as stream:
                try:
                    artifact = CpuJobArtifact.model_validate_json(stream.read())
                except ValidationError:
                    raise JobError("artifact_invalid", "The artifact is not a valid CPU test result.") from None
            steps = CpuJobRequest.model_validate_json(row["request_json"]).steps
            if (artifact.run_id, artifact.attempt_id, artifact.steps) != (attempt.run_id, attempt.attempt_id, steps):
                raise JobError("artifact_invalid", "The artifact does not belong to this run attempt.")
            self._append(db, row, ArtifactReady(type="artifact_ready", artifact_id=ref.sha256, manifest=ref))
            db.execute("UPDATE runs SET artifact_json = ? WHERE run_id = ?", (ref.model_dump_json(), attempt.run_id))
            row = self._row(db, attempt.run_id)
            self._append(db, row, self._transition(row, "succeeded"))
            return self._run(self._row(db, attempt.run_id))

    def fail(self, attempt: AttemptOwner, error: RunError) -> None:
        with self._write() as db:
            row = self._active(db, attempt)
            self._append(db, row, self._transition(row, "failed", error))

    def interrupt(self, attempt: AttemptOwner, error: RunError) -> None:
        """Stop an attempt that an explicit retry can replace."""
        with self._write() as db:
            row = self._active(db, attempt)
            self._append(db, row, self._transition(row, "interrupted", error))

    @staticmethod
    def _require_shown(db: sqlite3.Connection, row: sqlite3.Row, shown: CancelRunRequest | RetryRunRequest) -> int:
        """Check that the user saw this attempt and this history. Returns the sequence of the last event they saw.

        Call this in the transaction that makes the change, before any other check. Events never
        change, so if this one matches, every event before it does too.
        """
        if row["attempt_id"] != shown.expected_attempt_id:
            raise JobError("attempt_changed", ATTEMPT_CHANGED)
        sequence = shown.expected_event.get("sequence")
        # In Python, True is also an int.
        if type(sequence) is int and 1 <= sequence <= row["last_sequence"]:
            saved = db.execute(
                "SELECT event_json FROM run_events WHERE run_id = ? AND sequence = ?", (row["run_id"], sequence),
            ).fetchone()
            if saved is not None:
                event = RunEvent.model_validate_json(saved["event_json"])
                # An earlier attempt's event can't show the current attempt.
                if event.attempt_id == row["attempt_id"] and _same_json(
                    event.model_dump(mode="json"), shown.expected_event,
                ):
                    return sequence
        raise JobError("run_changed", RUN_CHANGED)

    def cancel(self, run_id: str, shown: CancelRunRequest) -> JobRun:
        with self._write() as db:
            row = self._row(db, run_id)
            sequence = self._require_shown(db, row, shown)
            if row["state"] in TERMINAL_STATES:
                return self._run(row)
            # The first newer state change says which state the user saw.
            change = db.execute("""
                SELECT json_extract(event_json, '$.payload.from_state') AS state FROM run_events
                WHERE run_id = ? AND sequence > ? AND json_extract(event_json, '$.payload.type') = 'state_changed'
                ORDER BY sequence LIMIT 1
            """, (run_id, sequence)).fetchone()
            if change is not None and not _same_cancel(change["state"], row["state"]):
                raise JobError("run_changed", RUN_CHANGED)
            self._append(db, row, self._transition(row, "cancelled", _CANCELLED))
            return self._run(self._row(db, run_id))

    def cancel_current_in(self, db: sqlite3.Connection, run_id: str) -> JobRun:
        """Cancel whatever the run's current attempt is doing, inside the caller's transaction.

        For a durable cancellation the caller already recorded, such as an experiment's. The
        user confirmed that intent, not one attempt, so this reads the current attempt and its
        latest event in the same transaction. A run that has ended is unchanged.
        """
        row = self._row(db, run_id)
        if row["state"] not in TERMINAL_STATES:
            self._append(db, row, self._transition(row, "cancelled", _CANCELLED))
        return self._run(self._row(db, run_id))

    def interrupt_active(self) -> None:
        """Interrupt runs whose executor was part of the controller process.

        Training runs in its own processes, so a controller stopping says nothing about it.
        """
        with self._write() as db:
            rows = db.execute("""
                SELECT * FROM runs
                WHERE kind = 'cpu_test' AND state IN ('validating', 'running', 'finalizing')
            """).fetchall()
            for row in rows:
                self._append(db, row, self._transition(row, "interrupted", _INTERRUPTED))

    @staticmethod
    def _start_checkpoint(db: sqlite3.Connection, run: sqlite3.Row, start: RetryRunRequest) -> str | None:
        """The checkpoint for a new attempt, or None for step 0. Its files are checked before use."""
        if run["kind"] in ("cpu_test", "eval"):
            # Evaluation and CPU test attempts always start from the beginning.
            if start.start_from == "checkpoint":
                kind = "CPU test" if run["kind"] == "cpu_test" else "Evaluation"
                raise JobError("checkpoint_not_found", f"{kind} runs can't start from a checkpoint.")
            return None
        if start.start_from == "beginning":
            return None
        available = "SELECT checkpoint_id FROM run_checkpoints WHERE run_id = ? AND expired_at IS NULL"
        wanted, message = start.checkpoint_id, "This run does not have that checkpoint, or its files were removed."
        if start.start_from == "latest":
            # Follow the current attempt, so a retry never returns to a checkpoint the user skipped.
            newest = db.execute(
                f"{available} AND attempt_id = ? ORDER BY rowid DESC LIMIT 1", (run["run_id"], run["attempt_id"]),
            ).fetchone()
            if newest is not None:
                return newest["checkpoint_id"]
            (wanted,) = db.execute(
                "SELECT start_checkpoint_id FROM run_attempts WHERE attempt_id = ?", (run["attempt_id"],),
            ).fetchone()
            if wanted is None:
                return None
            message = (
                "The checkpoint this attempt started from was removed. "
                "Choose another checkpoint or start from the beginning."
            )
        if db.execute(f"{available} AND checkpoint_id = ?", (run["run_id"], wanted)).fetchone() is None:
            raise JobError("checkpoint_not_found", message)
        return wanted

    def retry(self, run_id: str, start: RetryRunRequest, *, training_available: bool = True,
              evaluation_available: bool = True) -> JobRun:
        with self._write() as db:
            return self.retry_in(db, run_id, start, training_available=training_available,
                                 evaluation_available=evaluation_available)

    def retry_in(self, db: sqlite3.Connection, run_id: str, start: RetryRunRequest, *,
                 training_available: bool = True, evaluation_available: bool = True) -> JobRun:
        """`retry` inside the caller's write transaction."""
        row = self._row(db, run_id)
        sequence = self._require_shown(db, row, start)
        # Don't queue a training run that nothing can start.
        if ((row["kind"] == "sft" and not training_available)
                or (row["kind"] == "eval" and not evaluation_available)):
            raise JobError("training_unavailable", TRAINING_UNAVAILABLE)
        if row["state"] != "interrupted":
            raise JobError("run_not_interrupted", "Only an interrupted run can start a new attempt.")
        if sequence != row["last_sequence"]:
            raise JobError("run_changed", RUN_CHANGED)
        checkpoint_id, attempt_id = self._start_checkpoint(db, row, start), uuid4().hex
        db.execute("""
            INSERT INTO run_attempts (attempt_id, run_id, number, created_at, start_checkpoint_id, worker_id)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (attempt_id, run_id, row["attempt_number"] + 1, _now(), checkpoint_id, row["requested_worker_id"]))
        db.execute("UPDATE runs SET attempt_id = ?, fence = ? WHERE run_id = ?", (attempt_id, uuid4().hex, run_id))
        row = self._row(db, run_id)
        self._append(db, row, self._transition(row, "queued"))
        return self._run(self._row(db, run_id))

    # ==================== Training attempts ====================

    def training_attempts(self) -> tuple[TrainingAttempt, ...]:
        """Every attempt to manage: current ones in active runs, and any whose exit isn't confirmed."""
        with self._connection() as db:
            rows = db.execute("""
                SELECT attempt.*, runs.kind,
                    CASE WHEN runs.attempt_id = attempt.attempt_id THEN runs.fence ELSE '' END AS fence,
                    runs.state IN ('validating', 'running', 'finalizing')
                    AND runs.attempt_id = attempt.attempt_id AS active
                FROM run_attempts AS attempt JOIN runs ON runs.run_id = attempt.run_id
                WHERE runs.kind IN ('sft', 'eval') AND (
                    (attempt.launched_at IS NOT NULL AND attempt.released_at IS NULL)
                    OR (runs.state IN ('validating', 'running', 'finalizing')
                        AND runs.attempt_id = attempt.attempt_id)
                )
                ORDER BY attempt.rowid
            """).fetchall()
        return tuple(TrainingAttempt(
            run_id=row["run_id"], attempt_id=row["attempt_id"], fence=row["fence"],
            active=bool(row["active"]), launched=row["launched_at"] is not None,
            journal_position=row["journal_position"], kind=row["kind"], worker_id=row["worker_id"],
        ) for row in rows)

    def next_reserved_training(self, worker_id: str) -> tuple[str, str] | None:
        """Find the oldest SFT reservation for this exact worker; claiming rechecks it."""
        with self._connection() as db:
            row = db.execute("""
                SELECT runs.run_id, runs.attempt_id FROM runs
                JOIN run_attempts AS attempt ON attempt.attempt_id = runs.attempt_id
                WHERE runs.state = 'queued' AND runs.kind = 'sft'
                    AND runs.requested_worker_id = ? AND attempt.worker_id = ?
                ORDER BY runs.created_at, runs.rowid LIMIT 1
            """, (worker_id, worker_id)).fetchone()
        return (row["run_id"], row["attempt_id"]) if row is not None else None

    def fail_remote_reservation(self, run_id: str, attempt_id: str, worker_id: str, error: RunError) -> None:
        """Fail only the exact unclaimed SSH reservation, without taking any worker slot."""
        with self._write() as db:
            run = self._row(db, run_id)
            saved = db.execute("SELECT worker_id, launched_at FROM run_attempts WHERE attempt_id = ?",
                               (attempt_id,)).fetchone()
            if (run["state"] != "queued" or run["attempt_id"] != attempt_id
                    or run["requested_worker_id"] != worker_id or saved is None
                    or saved["worker_id"] != worker_id or saved["launched_at"] is not None):
                raise JobError("stale_attempt", "This execution attempt is no longer reserved.")
            self._append(db, run, self._transition(run, "failed", error))

    def claim_training(self, *, include_eval: bool = True, include_sft: bool = True) -> bool:
        """Claim the oldest runnable GPU job while the worker is idle."""
        with self._write() as db:
            busy = db.execute("""
                SELECT EXISTS (
                    SELECT 1 FROM run_attempts WHERE launched_at IS NOT NULL AND released_at IS NULL
                ) OR EXISTS (
                    SELECT 1 FROM runs WHERE kind IN ('sft', 'eval') AND state IN ('validating', 'running', 'finalizing')
                )
            """).fetchone()[0]
            row = None if busy else db.execute("""
                SELECT runs.* FROM runs JOIN run_attempts AS attempt ON attempt.attempt_id = runs.attempt_id
                WHERE runs.state = 'queued' AND attempt.worker_id IS NULL
                    AND ((runs.kind = 'sft' AND ?) OR (runs.kind = 'eval' AND ?))
                ORDER BY runs.created_at, runs.rowid LIMIT 1
            """, (include_sft, include_eval)).fetchone()
            if row is None:
                return False
            self._append(db, row, self._transition(row, "validating"))
            return True

    def reserve_queued_worker(self, run_id: str, attempt_id: str, worker_id: str) -> None:
        """Bind an exact queued attempt before trying its target; the local queue excludes it."""
        if not worker_id.strip():
            raise JobError("invalid_request", "A worker assignment needs a worker ID.")
        with self._write() as db:
            run = self._row(db, run_id)
            if run["attempt_id"] != attempt_id or run["state"] != "queued":
                raise JobError("stale_attempt", "This execution attempt is no longer queued.")
            if run["kind"] not in ("sft", "eval"):
                raise JobError("invalid_transition", "Only training and evaluation runs can reserve a worker.")
            updated = db.execute("""
                UPDATE run_attempts SET worker_id = ? WHERE attempt_id = ?
                    AND launched_at IS NULL AND released_at IS NULL
                    AND (worker_id IS NULL OR worker_id = ?)
            """, (worker_id, attempt_id, worker_id))
            if updated.rowcount != 1:
                raise JobError("stale_attempt", "This execution attempt cannot reserve that worker.")

    def claim_assigned_training(
        self, run_id: str, attempt_id: str, worker_id: str, *, include_eval: bool = True, include_sft: bool = True,
    ) -> TrainingAttempt:
        """Claim one exact queued attempt and save its worker in the same transaction.

        For trusted controller code that already chose the run, attempt and target. There is no
        moment at which the run is `validating` without its worker, so no unassigned path can start
        it. Nothing is chosen, searched for or substituted. A refusal changes nothing, and it is
        never permission to run the attempt anywhere else:

        - `invalid_request`: the worker ID is blank.
        - `run_not_found`, `stale_attempt`: the run isn't there, or isn't queued on this attempt.
          That covers a cancelled run, a newer attempt, and a replay of a claim that succeeded.
          A cancel and a claim are serialized, so whichever commits first wins.
        - `invalid_transition`: only GPU runs are claimed this way.
        - `training_unavailable`: the caller doesn't support this kind of run.
        - `worker_busy`: another attempt is claimed or unreleased. This waits for the same idle
          worker as `claim_training`, and skips no queue order the caller didn't choose.
        """
        if not worker_id.strip():
            raise JobError("invalid_request", "A worker assignment needs a worker ID.")
        with self._write() as db:
            row = self._row(db, run_id)
            if row["attempt_id"] != attempt_id or row["state"] != "queued":
                raise JobError("stale_attempt", "This execution attempt is no longer queued.")
            if row["kind"] not in ("sft", "eval"):
                raise JobError("invalid_transition", "Only training and evaluation runs can be claimed this way.")
            if not (include_sft if row["kind"] == "sft" else include_eval):
                raise JobError("training_unavailable", TRAINING_UNAVAILABLE)
            saved = db.execute("SELECT * FROM run_attempts WHERE attempt_id = ?", (attempt_id,)).fetchone()
            if saved is None or saved["launched_at"] is not None or saved["released_at"] is not None or (
                saved["worker_id"] is not None and saved["worker_id"] != worker_id
            ):
                raise JobError("stale_attempt", "This execution attempt is assigned to another worker.")
            busy = db.execute("""
                SELECT EXISTS (
                    SELECT 1 FROM run_attempts WHERE launched_at IS NOT NULL AND released_at IS NULL
                ) OR EXISTS (
                    SELECT 1 FROM runs WHERE kind IN ('sft', 'eval') AND state IN ('validating', 'running', 'finalizing')
                )
            """).fetchone()[0]
            if busy:
                raise JobError("worker_busy", "Another training attempt is using the worker.")
            db.execute("UPDATE run_attempts SET worker_id = ? WHERE attempt_id = ?", (worker_id, attempt_id))
            self._append(db, row, self._transition(row, "validating"))
            return TrainingAttempt(
                run_id=run_id, attempt_id=attempt_id, fence=row["fence"], active=True, launched=False,
                journal_position=saved["journal_position"], kind=row["kind"], worker_id=worker_id,
            )

    @staticmethod
    def _pinned_config(db: sqlite3.Connection, run_id: str) -> ResolvedSftConfig | None:
        """The final config saved by the run's first attempt to pass preflight."""
        row = db.execute("""
            SELECT config_json FROM run_attempts
            WHERE run_id = ? AND config_json IS NOT NULL ORDER BY number LIMIT 1
        """, (run_id,)).fetchone()
        return ResolvedSftConfig.model_validate_json(row["config_json"]) if row is not None else None

    def _training_config_in(self, db: sqlite3.Connection, row: sqlite3.Row) -> ResolvedSftConfig:
        try:
            config = self._pinned_config(db, row["run_id"])
            if config is not None:
                return config
            if row["config_json"] is not None:
                return ResolvedSftConfig.model_validate_json(row["config_json"])
        except ValidationError:
            raise JobError("config_invalid", "This ModelForge version can't read the run's config.") from None
        raise JobError("config_invalid", "This run doesn't have a saved config.")

    def training_config(self, attempt: AttemptOwner) -> ResolvedSftConfig:
        """The config an attempt must use. It never comes from the current recipes."""
        with self._connection() as db:
            return self._training_config_in(db, self._active(db, attempt))

    def queued_training_inputs(
        self, run_id: str, attempt_id: str, worker_id: str,
    ) -> tuple[TrainingAttempt, ResolvedSftConfig, CheckpointManifest | None]:
        """Read one queued remote reservation, its config and resume pin in one read transaction.

        Does not claim, upload, alter the active-attempt rules, or expose a fence through HTTP.
        A later claim independently rechecks the same attempt and the worker.
        """
        with self._connection() as db:
            db.execute("BEGIN")
            row = self._row(db, run_id)
            if (
                row["attempt_id"] != attempt_id or row["state"] != "queued" or row["kind"] != "sft"
                or row["requested_worker_id"] != worker_id or row["worker_id"] != worker_id
            ):
                raise JobError("stale_attempt", "Choose the current queued SFT reservation on that worker.")
            attempt = TrainingAttempt(
                run_id=run_id, attempt_id=attempt_id, fence=row["fence"], active=False,
                launched=False, journal_position=0, kind="sft", worker_id=worker_id,
            )
            return (attempt, self._training_config_in(db, row), self._start_manifest(db, run_id, attempt_id))

    def start_checkpoint(self, attempt: AttemptOwner) -> CheckpointManifest | None:
        """The checkpoint an attempt must start from, or None for step 0. Its files still need checking."""
        with self._connection() as db:
            self._active(db, attempt)
            return self._start_manifest(db, attempt.run_id, attempt.attempt_id)

    @staticmethod
    def _eval_config(db: sqlite3.Connection, row: sqlite3.Row) -> ResolvedEvalConfig:
        try:
            config = ResolvedEvalConfig.model_validate_json(row["config_json"] or "")
            first = db.execute("""
                SELECT config_json FROM run_attempts WHERE run_id = ? AND config_json IS NOT NULL
                ORDER BY number LIMIT 1
            """, (row["run_id"],)).fetchone()
            if first is not None:
                protocol = EvalProtocol.model_validate_json(first["config_json"])
                if config.protocol(protocol.precision).fingerprint() != protocol.fingerprint():
                    raise ValueError("The saved protocol does not match the submission")
                config = config.model_copy(update={"precision": protocol.precision})
            return config
        except (ValidationError, ValueError):
            raise JobError("config_invalid", "This ModelForge version can't read the evaluation config.") from None

    def evaluation_config(self, attempt: AttemptOwner) -> ResolvedEvalConfig:
        """Reload the original pins, including precision selected by the first successful preflight."""
        with self._connection() as db:
            return self._eval_config(db, self._active(db, attempt))

    def evaluation_values(self, attempt: AttemptOwner) -> tuple[EvalProtocol, RuntimeFingerprint]:
        row = self._attempt(attempt.run_id, attempt.attempt_id)
        return (EvalProtocol.model_validate_json(row["config_json"] or ""),
                RuntimeFingerprint.model_validate_json(row["runtime_json"] or ""))

    def _start_manifest(self, db: sqlite3.Connection, run_id: str, attempt_id: str) -> CheckpointManifest | None:
        """Check the starting checkpoint against what the attempt that made it saved."""
        (start_id,) = db.execute(
            "SELECT start_checkpoint_id FROM run_attempts WHERE attempt_id = ?", (attempt_id,),
        ).fetchone()
        if start_id is None:
            return None
        row = db.execute("""
            SELECT saved.*, source.config_json, source.runtime_json
            FROM run_checkpoints AS saved JOIN run_attempts AS source ON source.attempt_id = saved.attempt_id
            WHERE saved.run_id = ? AND saved.checkpoint_id = ? AND saved.expired_at IS NULL
        """, (run_id, start_id)).fetchone()
        if row is None:
            raise damaged_checkpoint()
        try:
            with self.artifacts.open(ArtifactRef.model_validate_json(row["manifest_json"])) as stream:
                manifest = CheckpointManifest.model_validate_json(stream.read())
        except (FileNotFoundError, ArtifactIntegrityError, ValidationError):
            raise damaged_checkpoint() from None
        owner = (manifest.checkpoint_id, manifest.run_id, manifest.attempt_id, manifest.global_step)
        if owner != (start_id, run_id, row["attempt_id"], row["global_step"]) or not self._made_by(manifest, row):
            raise CheckpointError(
                "checkpoint_incompatible",
                "This checkpoint doesn't match the attempt that saved it. "
                "Choose another checkpoint or start from the beginning.",
            )
        return manifest

    @staticmethod
    def _made_by(manifest: CheckpointManifest, attempt: sqlite3.Row) -> bool:
        """Whether a checkpoint has exactly the config and runtime that this attempt saved."""
        if attempt["config_json"] is None or attempt["runtime_json"] is None:
            return False
        try:
            config = ResolvedSftConfig.model_validate_json(attempt["config_json"])
            runtime = RuntimeFingerprint.model_validate_json(attempt["runtime_json"])
        except ValidationError:
            return False
        return manifest.runtime == runtime and can_resume(manifest, config, runtime)

    def assign_worker(self, attempt: AttemptOwner, worker_id: str) -> None:
        """Save which worker an attempt must use, before anything is prepared on any worker.

        An assignment isn't a launch: it leaves `launched_at` empty. It's kept in the attempt's
        worker ID, so a restart chooses the same target and a launch can only confirm it.
        """
        if not worker_id.strip():
            raise JobError("invalid_request", "A worker assignment needs a worker ID.")
        with self._write() as db:
            row = self._active(db, attempt)
            if row["worker_id"] is not None and row["worker_id"] != worker_id:
                raise JobError("stale_attempt", "This execution attempt is assigned to another worker.")
            # A launch always saves its worker ID, so a launched attempt can't be assigned elsewhere.
            db.execute("UPDATE run_attempts SET worker_id = ? WHERE attempt_id = ?", (worker_id, attempt.attempt_id))

    def mark_launched(self, attempt: AttemptOwner, worker_id: str) -> None:
        """Record a launch before it happens, so a stopped controller can't forget the process."""
        with self._write() as db:
            row = self._active(db, attempt)
            if row["worker_id"] is not None and row["worker_id"] != worker_id:
                raise JobError("stale_attempt", "This execution attempt is assigned to another worker.")
            db.execute("""
                UPDATE run_attempts SET worker_id = ?, launched_at = COALESCE(launched_at, ?) WHERE attempt_id = ?
            """, (worker_id, _now(), attempt.attempt_id))

    def mark_released(self, attempt_id: str) -> None:
        """Record that every process in the attempt has exited, and that none can start."""
        with self._write() as db:
            db.execute("""
                UPDATE run_attempts SET released_at = ?
                WHERE attempt_id = ? AND launched_at IS NOT NULL AND released_at IS NULL
            """, (_now(), attempt_id))

    def finished_attempts(self, attempt_ids: Iterable[str]) -> set[str]:
        """Which of these training attempts can't have any processes or do any more work.

        Attempts this database doesn't know are never included, so their files are kept.
        """
        with self._connection() as db:
            return {attempt_id for attempt_id in attempt_ids if self._finished(db, attempt_id)}

    @staticmethod
    def _finished(db: sqlite3.Connection, attempt_id: str) -> bool:
        return db.execute("""
            SELECT 1 FROM run_attempts AS attempt JOIN runs ON runs.run_id = attempt.run_id
            WHERE attempt.attempt_id = ? AND runs.kind IN ('sft', 'eval')
                AND (attempt.launched_at IS NULL OR attempt.released_at IS NOT NULL)
                AND NOT (runs.attempt_id = attempt.attempt_id
                    AND runs.state IN ('queued', 'validating', 'running', 'finalizing'))
        """, (attempt_id,)).fetchone() is not None

    def unused_checkpoints(self, saved: Mapping[str, str]) -> set[str]:
        """Which of these checkpoints' files can be deleted. Each checkpoint maps to its attempt.

        These are checkpoints marked unavailable, and ones a finished attempt never saved in
        the database. Files from attempts this database doesn't know are kept.
        """
        unused = set()
        with self._connection() as db:
            for name, attempt_id in saved.items():
                row = db.execute("SELECT expired_at FROM run_checkpoints WHERE checkpoint_id = ?", (name,)).fetchone()
                if row is None:
                    removable = self._finished(db, attempt_id)
                else:
                    removable = row["expired_at"] is not None
                if removable:
                    unused.add(name)
        return unused

    def record_contact(self, attempt_id: str, at: datetime) -> None:
        """Save when the worker was last seen. This is for display only."""
        with self._write() as db:
            db.execute("UPDATE run_attempts SET last_contact_at = ? WHERE attempt_id = ?", (
                at.astimezone(UTC).isoformat(timespec="microseconds"), attempt_id,
            ))

    def apply(self, attempt: AttemptOwner, message: WorkerMessage, *, eval_report: ArtifactRef | None = None) -> None:
        """Save one journal message, with its events and the new journal position, or save nothing.

        Any files the message names must already be in the artifact store. Repeating a saved
        message has no effect.
        """
        with self._write() as db:
            row = self._row(db, attempt.run_id)
            if not self._owns(row, attempt) or (message.attempt_id, message.fence) != (attempt.attempt_id, attempt.fence):
                raise JobError("stale_attempt", "This execution attempt no longer owns the run.")
            (position,) = db.execute(
                "SELECT journal_position FROM run_attempts WHERE attempt_id = ?", (attempt.attempt_id,),
            ).fetchone()
            if message.number <= position:
                if db.execute("""
                    SELECT 1 FROM run_events WHERE run_id = ? AND attempt_id = ? AND event_key = ?
                """, (attempt.run_id, attempt.attempt_id, message.key)).fetchone() is None:
                    raise JobError("journal_invalid", "A saved message's number was used for a different message.")
                return
            if message.number != position + 1:
                raise JobError("journal_invalid", "A journal message is missing.")
            row = self._active(db, attempt)
            self._apply(db, row, message, eval_report=eval_report)
            db.execute(
                "UPDATE run_attempts SET journal_position = ? WHERE attempt_id = ?",
                (message.number, attempt.attempt_id),
            )

    def _apply(self, db: sqlite3.Connection, row: sqlite3.Row, message: WorkerMessage,
               *, eval_report: ArtifactRef | None = None) -> None:
        body, attempt_id = message.body, row["attempt_id"]
        saved = db.execute("SELECT * FROM run_attempts WHERE attempt_id = ?", (attempt_id,)).fetchone()

        def append(payload: EventPayload, *, first: bool = True) -> None:
            # Every message adds at least one event, and its first event records the message's key.
            self._append(db, self._row(db, row["run_id"]), payload, key=message.key if first else None, at=message.at)

        def move(state: RunState, error: RunError | None = None, *, first: bool = True) -> None:
            if state not in ALLOWED_TRANSITIONS[row["state"]]:
                raise JobError("journal_invalid", f"The run cannot move from {row['state']} to {state}.")
            append(self._transition(row, state, error), first=first)

        def require(condition: bool, problem: str) -> None:
            if not condition:
                raise JobError("journal_invalid", problem)

        match body:
            case PreflightReported():
                require(row["state"] == "validating" and saved["preflight_json"] is None, "Preflight was already reported.")
                ref = body.report.artifact
                report = self._read_preflight(ref, row["run_id"], attempt_id)
                db.execute(
                    "UPDATE run_attempts SET preflight_json = ? WHERE attempt_id = ?", (ref.model_dump_json(), attempt_id))
                append(PreflightCompleted(
                    type="preflight_completed", passed=report.passed, worker_issues=report.worker_issues,
                    dataset_issues=report.dataset_issues[:MAX_LISTED_ISSUES],
                    total_dataset_issues=len(report.dataset_issues), report=ref,
                ))
            case ValuesPinned():
                require(row["kind"] == "sft", "Only training attempts can pin training settings.")
                require(row["state"] == "validating" and saved["config_json"] is None, "The values were already saved.")
                require(saved["preflight_json"] is not None and self._read_preflight(
                    ArtifactRef.model_validate_json(saved["preflight_json"]), row["run_id"], attempt_id,
                ).passed, "Preflight must pass before the values are saved.")
                config = body.config
                # Every attempt in a run uses the first saved config exactly.
                expected = self._pinned_config(db, row["run_id"])
                if expected is None and row["config_json"] is not None and config.precision is not None:
                    expected = finalize_precision(
                        ResolvedSftConfig.model_validate_json(row["config_json"]), config.precision)
                require(config == expected, "The saved config isn't the one this run must use.")
                require(body.runtime.runtime_id == config.recipe.runtime_id, "The runtime isn't the one the recipe needs.")
                require(body.start_checkpoint_id == saved["start_checkpoint_id"],
                        "The attempt didn't use its starting checkpoint.")
                start = self._start_manifest(db, row["run_id"], attempt_id)
                if start is not None:
                    check_resume(start, config, body.runtime)
                db.execute("""
                    UPDATE run_attempts SET config_json = ?, runtime_json = ? WHERE attempt_id = ?
                """, (config.model_dump_json(), body.runtime.model_dump_json(), attempt_id))
                append(AttemptPinned(
                    type="attempt_pinned", config_sha256=config.config_sha256, runtime_id=body.runtime.runtime_id,
                    start_checkpoint_id=body.start_checkpoint_id,
                    start_step=start.global_step if start is not None else 0,
                ))
            case EvalValuesPinned():
                require(row["kind"] == "eval" and row["state"] == "validating" and saved["config_json"] is None,
                        "An evaluation can pin its protocol once, after preflight.")
                require(saved["preflight_json"] is not None and self._read_preflight(
                    ArtifactRef.model_validate_json(saved["preflight_json"]), row["run_id"], attempt_id,
                ).passed, "Preflight must pass before the protocol is saved.")
                config = self._eval_config(db, row)
                try:
                    expected = config.protocol(body.protocol.precision)
                except ValueError:
                    raise JobError("journal_invalid", "The evaluation precision differs from the saved precision.") from None
                require(body.protocol.fingerprint() == expected.fingerprint() and body.runtime.runtime_id == expected.runtime_id,
                        "The protocol or runtime differs from the saved evaluation config.")
                db.execute("""
                    UPDATE run_attempts SET config_json = ?, runtime_json = ? WHERE attempt_id = ?
                """, (body.protocol.model_dump_json(), body.runtime.model_dump_json(), attempt_id))
                append(AttemptPinned(type="attempt_pinned", config_sha256=body.protocol.fingerprint(),
                                     runtime_id=body.runtime.runtime_id))
            case StateEntered():
                require(saved["preflight_json"] is not None and saved["config_json"] is not None,
                        "Preflight and the saved values must come before execution.")
                move(body.state)
            case MetricPoint() | LogLine():
                require(row["kind"] != "eval", "Evaluation reports progress with case counts.")
                allowed = PAYLOAD_STATES.get(body.type)
                require(allowed is None or row["state"] in allowed, f"A {body.type} message came at the wrong time.")
                append(body)
            case EvalProgress():
                require(row["kind"] == "eval" and row["state"] in PAYLOAD_STATES["eval_progress"],
                        "Evaluation progress can only be reported while evaluating.")
                previous = db.execute("""
                    SELECT json_extract(event_json, '$.payload.done') AS done FROM run_events
                    WHERE run_id = ? AND sequence = ?
                """, (row["run_id"], row["last_sequence"])).fetchone()
                config = ResolvedEvalConfig.model_validate_json(row["config_json"])
                require(body.total == config.case_count and body.done == ((previous["done"] if previous else None) or 0) + 1,
                        "Evaluation progress does not match the suite or is out of order.")
                append(body)
            case CheckpointReported():
                require(row["kind"] == "sft", "Only training can save a checkpoint.")
                require(row["state"] in PAYLOAD_STATES["checkpoint_saved"], "A checkpoint was saved at the wrong time.")
                ref = body.manifest.artifact
                checkpoint = self.read_checkpoint(ref, row["run_id"], attempt_id)
                if not self._made_by(checkpoint, saved):
                    raise JobError("artifact_invalid", "The checkpoint doesn't match this attempt's saved values.")
                (latest,) = db.execute("""
                    SELECT MAX(global_step) FROM run_checkpoints WHERE attempt_id = ? OR checkpoint_id = ?
                """, (attempt_id, saved["start_checkpoint_id"])).fetchone()
                require(latest is None or checkpoint.global_step > latest, "A checkpoint is out of order.")
                db.execute("""
                    INSERT INTO run_checkpoints (
                        checkpoint_id, run_id, attempt_id, global_step, manifest_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                """, (checkpoint.checkpoint_id, row["run_id"], attempt_id, checkpoint.global_step,
                      ref.model_dump_json(), checkpoint.created_at.astimezone(UTC).isoformat(timespec="microseconds")))
                # Mark old checkpoints unavailable before their files are deleted. Newest means saved last.
                keep = ResolvedSftConfig.model_validate_json(saved["config_json"]).settings.keep_checkpoints
                db.execute("""
                    UPDATE run_checkpoints SET expired_at = ?
                    WHERE run_id = ? AND expired_at IS NULL AND rowid NOT IN (
                        SELECT rowid FROM run_checkpoints WHERE run_id = ? ORDER BY rowid DESC LIMIT ?
                    )
                """, (_now(), row["run_id"], row["run_id"], keep))
                append(CheckpointSaved(
                    type="checkpoint_saved", checkpoint_id=checkpoint.checkpoint_id,
                    global_step=checkpoint.global_step, manifest=ref,
                ))
            case ModelSaved():
                require(row["kind"] == "sft", "Only training can publish a model.")
                require(row["state"] in PAYLOAD_STATES["artifact_ready"], "The run must be finalizing to save a model.")
                ref = body.manifest.artifact
                with self.artifacts.open(ref) as stream:
                    try:
                        manifest = ModelArtifactManifest.model_validate_json(stream.read())
                    except ValidationError:
                        raise JobError("artifact_invalid", "The model manifest is not valid.") from None
                if (manifest.run_id, manifest.attempt_id) != (row["run_id"], attempt_id) or (
                    manifest.resolved_config, manifest.runtime,
                ) != (
                    ResolvedSftConfig.model_validate_json(saved["config_json"]),
                    RuntimeFingerprint.model_validate_json(saved["runtime_json"]),
                ):
                    raise JobError("artifact_invalid", "The model doesn't match this attempt's saved values.")
                append(ArtifactReady(type="artifact_ready", artifact_id=manifest.artifact_id, manifest=ref))
                db.execute("UPDATE runs SET artifact_json = ? WHERE run_id = ?", (ref.model_dump_json(), row["run_id"]))
                move("succeeded", first=False)
            case EvaluationSaved():
                require(row["kind"] == "eval" and row["state"] == "finalizing" and eval_report is not None,
                        "An evaluation must be finalizing to save a verified report.")
                with self.artifacts.open(eval_report) as stream:
                    report = EvalReport.model_validate_json(stream.read())
                config = self._eval_config(db, row)
                if (
                    (report.run_id, report.attempt_id) != (row["run_id"], attempt_id)
                    or report.request != config.request or report.model != config.model
                    or report.overlap != config.overlap or report.metrics.overall.total != config.case_count
                    or report.protocol_sha256 != EvalProtocol.model_validate_json(saved["config_json"]).fingerprint()
                    or report.runtime != RuntimeFingerprint.model_validate_json(saved["runtime_json"])
                ):
                    raise JobError("artifact_invalid", "The evaluation report differs from this attempt's saved values.")
                append(ArtifactReady(type="artifact_ready", artifact_id=attempt_id, manifest=eval_report))
                db.execute("UPDATE runs SET artifact_json = ? WHERE run_id = ?", (eval_report.model_dump_json(), row["run_id"]))
                move("succeeded", first=False)
            case AttemptFailed():
                move("interrupted" if body.error.retryable else "failed", body.error)

    def read_checkpoint(self, ref: ArtifactRef, run_id: str, attempt_id: str) -> CheckpointManifest:
        """Read a new checkpoint's manifest. Its ID becomes a folder name, so only the expected one is allowed."""
        with self.artifacts.open(ref) as stream:
            try:
                manifest = CheckpointManifest.model_validate_json(stream.read())
            except ValidationError:
                raise JobError("artifact_invalid", "The checkpoint manifest is not valid.") from None
        if (manifest.run_id, manifest.attempt_id, manifest.checkpoint_id) != (
            run_id, attempt_id, checkpoint_id(attempt_id, manifest.global_step),
        ):
            raise JobError("artifact_invalid", "The checkpoint does not belong to this run attempt.")
        return manifest

    def _read_preflight(self, ref: ArtifactRef, run_id: str, attempt_id: str) -> PreflightReport:
        with self.artifacts.open(ref) as stream:
            report = PreflightReport.model_validate_json(stream.read())
        if (report.run_id, report.attempt_id) != (run_id, attempt_id):
            raise ArtifactIntegrityError("The stored preflight report belongs to another attempt")
        return report

    def artifact(self, run_id: str) -> RunArtifact:
        run = self.get(run_id)
        if run.artifact is None:
            raise JobError("artifact_not_found", "This run does not have a committed artifact.")
        with self.artifacts.open(run.artifact) as stream:
            if run.kind == "eval":
                artifact = _CommittedEvalReport.model_validate_json(stream.read(), context="committed_artifact")
            else:
                artifact = RUN_ARTIFACT.validate_json(stream.read())
        expected = (run.run_id, run.attempt_id, _ARTIFACT_KINDS[run.kind])
        if (artifact.run_id, artifact.attempt_id, artifact.kind) != expected:
            raise ArtifactIntegrityError("The stored artifact does not match this run, attempt, and kind")
        return artifact
