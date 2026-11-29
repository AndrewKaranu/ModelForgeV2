"""SQLite ledger for local execution attempts and their durable events."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import AwareDatetime, Field, NonNegativeInt, ValidationError

from .artifact_store import ArtifactStore
from .dataset_contracts import ArtifactRef, NonBlank, Sha256Digest, _Contract
from .training_contracts import (
    ALLOWED_TRANSITIONS,
    PAYLOAD_STATES,
    TERMINAL_STATES,
    ArtifactReady,
    EventPayload,
    LogLine,
    RunError,
    RunEvent,
    RunState,
    StateChanged,
)


class CpuJobRequest(_Contract):
    kind: Literal["cpu_test"]
    steps: Annotated[int, Field(ge=1, le=200)] = 20


class CpuJobArtifact(_Contract):
    kind: Literal["cpu_test"]
    run_id: NonBlank
    attempt_id: NonBlank
    steps: Annotated[int, Field(ge=1, le=200)]
    result_sha256: Sha256Digest


class JobRun(_Contract):
    run_id: NonBlank
    attempt_id: NonBlank
    request: CpuJobRequest | None = Field(description="Null when this controller cannot read the stored request.")
    state: RunState
    created_at: AwareDatetime
    updated_at: AwareDatetime
    last_sequence: NonNegativeInt
    artifact: ArtifactRef | None


class JobPage(_Contract):
    runs: tuple[JobRun, ...]
    next_offset: NonNegativeInt | None


class EventPage(_Contract):
    events: tuple[RunEvent, ...]
    next_after: NonNegativeInt
    has_more: bool


class JobError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Attempt:
    run_id: str
    attempt_id: str
    fence: str
    steps: int


_ACTIVE = frozenset({"validating", "running", "finalizing"})
_INTERRUPTED = RunError(
    code="worker_disconnected", message="The local coordinator stopped during execution.", retryable=True,
)
_UNREADABLE = RunError(
    code="config_invalid", message="This ModelForge version cannot read the run request.", retryable=False,
)
_CANCELLED = RunError(code="cancelled_by_user", message="The run was cancelled.", retryable=False)


class JobLedger:
    def __init__(self, artifacts: ArtifactStore):
        self.artifacts = artifacts
        self.database_path = artifacts.root / "runs.sqlite3"
        with self._connection() as db:
            db.execute("PRAGMA journal_mode = WAL")
            with db:
                db.execute("BEGIN IMMEDIATE")
                (version,) = db.execute("PRAGMA user_version").fetchone()
                if version > 1:
                    raise RuntimeError("Run metadata was created by a newer ModelForge version")
                if version == 0:
                    db.execute("""
                        CREATE TABLE runs (
                            run_id TEXT PRIMARY KEY NOT NULL,
                            submit_key TEXT UNIQUE NOT NULL,
                            request_json TEXT NOT NULL,
                            attempt_id TEXT NOT NULL,
                            fence TEXT NOT NULL,
                            state TEXT,
                            created_at TEXT NOT NULL,
                            updated_at TEXT NOT NULL,
                            last_sequence INTEGER NOT NULL DEFAULT 0,
                            artifact_json TEXT
                        )
                    """)
                    db.execute("CREATE INDEX runs_by_state ON runs (state, created_at)")
                    db.execute("""
                        CREATE TABLE run_events (
                            run_id TEXT NOT NULL REFERENCES runs (run_id),
                            sequence INTEGER NOT NULL,
                            attempt_id TEXT NOT NULL,
                            event_key TEXT,
                            event_json TEXT NOT NULL,
                            PRIMARY KEY (run_id, sequence),
                            UNIQUE (run_id, attempt_id, event_key)
                        )
                    """)
                    db.execute("PRAGMA user_version = 1")

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.database_path)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA synchronous = FULL")
            db.execute("PRAGMA foreign_keys = ON")
            yield db

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        with self._connection() as db, db:
            db.execute("BEGIN IMMEDIATE")
            yield db

    @staticmethod
    def _row(db: sqlite3.Connection, run_id: str) -> sqlite3.Row:
        row = db.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            raise JobError("run_not_found", "This run could not be found.")
        return row

    @staticmethod
    def _run(row: sqlite3.Row) -> JobRun:
        artifact = row["artifact_json"]
        try:
            request = CpuJobRequest.model_validate_json(row["request_json"])
        except ValidationError:
            request = None
        return JobRun(
            run_id=row["run_id"], attempt_id=row["attempt_id"], state=row["state"],
            request=request,
            last_sequence=row["last_sequence"], created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            artifact=ArtifactRef.model_validate_json(artifact) if artifact is not None else None,
        )

    @staticmethod
    def _append(db: sqlite3.Connection, row: sqlite3.Row, payload: EventPayload, *, key: str | None = None) -> RunEvent:
        event = RunEvent(
            schema_version=1, run_id=row["run_id"], attempt_id=row["attempt_id"],
            sequence=row["last_sequence"] + 1, at=datetime.now(UTC), payload=payload,
        )
        state = payload.to_state if isinstance(payload, StateChanged) else row["state"]
        db.execute("""
            INSERT INTO run_events (run_id, sequence, attempt_id, event_key, event_json)
            VALUES (?, ?, ?, ?, ?)
        """, (event.run_id, event.sequence, event.attempt_id, key, event.model_dump_json()))
        db.execute("""
            UPDATE runs SET state = ?, last_sequence = ?, updated_at = ? WHERE run_id = ?
        """, (state, event.sequence, event.at.isoformat(timespec="microseconds"), event.run_id))
        return event

    @staticmethod
    def _transition(row: sqlite3.Row, state: RunState, error: RunError | None = None) -> StateChanged:
        return StateChanged(type="state_changed", from_state=row["state"], to_state=state, error=error)

    def submit(self, request: CpuJobRequest, key: str) -> JobRun:
        submitted = request.model_dump_json()
        with self._write() as db:
            prior = db.execute("SELECT * FROM runs WHERE submit_key = ?", (key,)).fetchone()
            if prior is not None:
                # Compare parsed requests so a new field with a default still matches older submissions.
                if CpuJobRequest.model_validate_json(prior["request_json"]) != request:
                    raise JobError("idempotency_conflict", "This key is already associated with a different run request.")
                return self._run(prior)
            run_id, attempt_id, fence = uuid4().hex, uuid4().hex, uuid4().hex
            now = datetime.now(UTC).isoformat(timespec="microseconds")
            db.execute("""
                INSERT INTO runs (run_id, submit_key, request_json, attempt_id, fence, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (run_id, key, submitted, attempt_id, fence, now, now))
            row = self._row(db, run_id)
            self._append(db, row, self._transition(row, "queued"))
            return self._run(self._row(db, run_id))

    def get(self, run_id: str) -> JobRun:
        with self._connection() as db:
            return self._run(self._row(db, run_id))

    def list(self, offset: int, limit: int) -> JobPage:
        with self._connection() as db:
            rows = db.execute("SELECT * FROM runs ORDER BY rowid DESC LIMIT ? OFFSET ?", (limit + 1, offset)).fetchall()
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

    def claim_next(self) -> Attempt | None:
        with self._write() as db:
            while row := db.execute(
                "SELECT * FROM runs WHERE state = 'queued' ORDER BY created_at, rowid LIMIT 1"
            ).fetchone():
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
    def _owns(row: sqlite3.Row, attempt: Attempt) -> bool:
        return row["attempt_id"] == attempt.attempt_id and row["fence"] == attempt.fence

    def _active(self, db: sqlite3.Connection, attempt: Attempt) -> sqlite3.Row:
        row = self._row(db, attempt.run_id)
        if not self._owns(row, attempt) or row["state"] not in _ACTIVE:
            raise JobError("stale_attempt", "This execution attempt no longer owns the run.")
        return row

    def advance(self, attempt: Attempt, state: Literal["running", "finalizing"]) -> None:
        """Enter a worker state. Repeating a committed call has no effect."""
        if state not in ("running", "finalizing"):
            raise JobError("invalid_transition", "Worker transitions may only start work or enter finalization.")
        with self._write() as db:
            row = self._active(db, attempt)
            if row["state"] == state:
                return
            if state not in ALLOWED_TRANSITIONS[row["state"]]:
                raise JobError("invalid_transition", f"The run cannot move from {row['state']} to {state}.")
            self._append(db, row, self._transition(row, state))

    def log(self, attempt: Attempt, key: str, payload: LogLine) -> RunEvent:
        if not isinstance(payload, LogLine):
            raise JobError("invalid_event", "Only log events may be appended through this method.")
        with self._write() as db:
            row = self._active(db, attempt)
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
            row = self._active(db, attempt)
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

    def fail(self, attempt: Attempt, error: RunError) -> None:
        with self._write() as db:
            row = self._active(db, attempt)
            self._append(db, row, self._transition(row, "failed", error))

    def interrupt(self, attempt: Attempt, error: RunError) -> None:
        """Stop an attempt that an explicit retry can replace."""
        with self._write() as db:
            row = self._active(db, attempt)
            self._append(db, row, self._transition(row, "interrupted", error))

    def cancel(self, run_id: str) -> JobRun:
        with self._write() as db:
            row = self._row(db, run_id)
            if row["state"] in TERMINAL_STATES:
                return self._run(row)
            self._append(db, row, self._transition(row, "cancelled", _CANCELLED))
            return self._run(self._row(db, run_id))

    def interrupt_active(self) -> None:
        with self._write() as db:
            rows = db.execute("SELECT * FROM runs WHERE state IN ('validating', 'running', 'finalizing')").fetchall()
            for row in rows:
                self._append(db, row, self._transition(row, "interrupted", _INTERRUPTED))

    def retry(self, run_id: str) -> JobRun:
        with self._write() as db:
            row = self._row(db, run_id)
            if row["state"] != "interrupted":
                raise JobError("run_not_interrupted", "Only an interrupted run can start a new attempt.")
            db.execute("UPDATE runs SET attempt_id = ?, fence = ? WHERE run_id = ?", (uuid4().hex, uuid4().hex, run_id))
            row = self._row(db, run_id)
            self._append(db, row, self._transition(row, "queued"))
            return self._run(self._row(db, run_id))

    def artifact(self, run_id: str) -> CpuJobArtifact:
        run = self.get(run_id)
        if run.artifact is None:
            raise JobError("artifact_not_found", "This run does not have a committed artifact.")
        with self.artifacts.open(run.artifact) as stream:
            return CpuJobArtifact.model_validate_json(stream.read())
