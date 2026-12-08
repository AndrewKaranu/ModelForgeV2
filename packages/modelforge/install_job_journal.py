"""Durable identity records for runtime install jobs (#69). Identity only: nothing here installs or runs anything.

A client-generated confirmation ID (32 lowercase hex) is the job ID and the record's file name. It binds to exactly one
approved plan digest and one bundle digest. Asking again with the same three values returns the same record in any
state, including after a restart or once the job is terminal. The same ID with different digests is refused, and so is
a replay that must not start a new job. Transitions and cancel name the exact job ID and never search for a "current"
job.

Layout under a caller-owned root: `journal.lock` and `jobs/<id>.json` (private, 0600; folders 0700). Every change takes
an exclusive `flock` on `journal.lock`, so threads and processes serialise. New records are written complete and
linked into place (never replacing); updates are written to a draft, synced and renamed over the record.

There is deliberately no apply, start or execute path. A caller that wants to run an install must add one elsewhere.
"""

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from modelforge.process_lock import wait_for_lock
from modelforge.worker_protocol import sync_directory, write_new

SCHEMA = 1
JOBS = "jobs"
LOCK = "journal.lock"
LOCK_WAIT_SECONDS = 10.0

CONFIRMATION_ID = re.compile(r"^[0-9a-f]{32}$")
SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")

PENDING, RUNNING, SUCCEEDED, FAILED, CANCELLED = "pending", "running", "succeeded", "failed", "cancelled"
TERMINAL = frozenset({SUCCEEDED, FAILED, CANCELLED})
TRANSITIONS = {
    PENDING: frozenset({RUNNING, CANCELLED}),
    RUNNING: frozenset({SUCCEEDED, FAILED, CANCELLED}),
}
_KEYS = {"schema", "job_id", "plan_hash", "bundle_digest", "state", "revision"}


class JournalError(Exception):
    """Base class for every refusal."""


class InvalidInput(JournalError):
    """An ID, digest or state is malformed."""


class ConfirmationMismatch(JournalError):
    """The confirmation ID already names a job approved for different inputs."""


class UnknownJob(JournalError):
    """No record has this exact job ID."""


class IllegalTransition(JournalError):
    """The job's current state doesn't allow this change."""


class CorruptRecord(JournalError):
    """A record on disk isn't a valid record for its file name."""


@dataclass(frozen=True)
class InstallJob:
    job_id: str
    plan_hash: str
    bundle_digest: str
    state: str
    revision: int


def _check_id(job_id: str) -> str:
    if not isinstance(job_id, str) or not CONFIRMATION_ID.fullmatch(job_id):
        raise InvalidInput("job ID must be 32 lowercase hex characters")
    return job_id


def _check_digest(name: str, value: str) -> str:
    if not isinstance(value, str) or not SHA256_HEX.fullmatch(value):
        raise InvalidInput(f"{name} must be 64 lowercase hex characters")
    return value


def _encode(job: InstallJob) -> bytes:
    body = {"schema": SCHEMA, "job_id": job.job_id, "plan_hash": job.plan_hash,
            "bundle_digest": job.bundle_digest, "state": job.state, "revision": job.revision}
    return (json.dumps(body, sort_keys=True) + "\n").encode()


def _decode(job_id: str, raw: bytes) -> InstallJob:
    try:
        body = json.loads(raw)
        if not isinstance(body, dict) or set(body) != _KEYS or body["schema"] != SCHEMA or body["job_id"] != job_id:
            raise ValueError("unexpected fields")
        revision = body["revision"]
        if type(revision) is not int or revision < 1:
            raise ValueError("revision")
        if body["state"] not in TERMINAL | set(TRANSITIONS):
            raise ValueError("state")
        return InstallJob(job_id, _check_digest("plan_hash", body["plan_hash"]),
                          _check_digest("bundle_digest", body["bundle_digest"]), body["state"], revision)
    except (ValueError, KeyError, TypeError, JournalError) as error:
        raise CorruptRecord(f"job record {job_id} is not valid") from error


class InstallJobJournal:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self._jobs = self.root / JOBS
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._jobs.mkdir(mode=0o700, exist_ok=True)

    # -- locking -----------------------------------------------------------------------------------------------
    def _locked(self):
        journal = self

        class _Hold:
            def __enter__(self) -> None:
                self.descriptor = wait_for_lock(journal.root / LOCK, LOCK_WAIT_SECONDS)
                if self.descriptor is None:
                    raise JournalError("the install journal is busy")

            def __exit__(self, *exc) -> None:
                os.close(self.descriptor)

        return _Hold()

    # -- storage -----------------------------------------------------------------------------------------------
    def _path(self, job_id: str) -> Path:
        return self._jobs / f"{job_id}.json"

    def _read(self, job_id: str) -> InstallJob | None:
        try:
            descriptor = os.open(self._path(job_id), os.O_RDONLY | os.O_NOFOLLOW)
        except FileNotFoundError:
            return None
        with os.fdopen(descriptor, "rb") as stream:
            return _decode(job_id, stream.read(65536))

    def _replace(self, job: InstallJob) -> None:
        path = self._path(job.job_id)
        draft = path.with_name(f".{path.name}.{uuid4().hex}")
        descriptor = os.open(draft, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(_encode(job))
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(draft, path)
        except BaseException:
            try:
                os.unlink(draft)
            except FileNotFoundError:
                pass
            raise
        sync_directory(self._jobs)

    # -- operations --------------------------------------------------------------------------------------------
    def confirm(self, confirmation_id: str, plan_hash: str, bundle_digest: str) -> InstallJob:
        """Record the approval, or return the existing record for this exact confirmation in whatever state it is."""
        job_id = _check_id(confirmation_id)
        _check_digest("plan_hash", plan_hash)
        _check_digest("bundle_digest", bundle_digest)
        with self._locked():
            existing = self._read(job_id)
            if existing is not None:
                if (existing.plan_hash, existing.bundle_digest) != (plan_hash, bundle_digest):
                    raise ConfirmationMismatch("this confirmation was approved for a different plan or bundle")
                return existing
            job = InstallJob(job_id, plan_hash, bundle_digest, PENDING, 1)
            write_new(self._path(job_id), _encode(job))
            return job

    def get(self, job_id: str) -> InstallJob:
        """Read one job by exact ID. Takes no lock and writes nothing."""
        job = self._read(_check_id(job_id))
        if job is None:
            raise UnknownJob(f"no install job {job_id}")
        return job

    def transition(self, job_id: str, new_state: str) -> InstallJob:
        """Move exactly this job to `new_state` if the state machine allows it."""
        _check_id(job_id)
        if new_state not in TERMINAL | set(TRANSITIONS):
            raise InvalidInput("unknown state")
        with self._locked():
            job = self._read(job_id)
            if job is None:
                raise UnknownJob(f"no install job {job_id}")
            if new_state not in TRANSITIONS.get(job.state, frozenset()):
                raise IllegalTransition(f"job {job_id} cannot go from {job.state} to {new_state}")
            changed = InstallJob(job.job_id, job.plan_hash, job.bundle_digest, new_state, job.revision + 1)
            self._replace(changed)
            return changed

    def cancel(self, job_id: str) -> InstallJob:
        """Cancel a pending job only; a runner must confirm exit before marking a running job cancelled."""
        _check_id(job_id)
        with self._locked():
            job = self._read(job_id)
            if job is None:
                raise UnknownJob(f"no install job {job_id}")
            if job.state != PENDING:
                raise IllegalTransition(f"job {job_id} cannot be cancelled directly from {job.state}")
            changed = InstallJob(job.job_id, job.plan_hash, job.bundle_digest, CANCELLED, job.revision + 1)
            self._replace(changed)
            return changed
