"""Controller-owned CPU test execution and exclusive recovery."""

import asyncio
import errno
import io
import logging
import os
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

from starlette.concurrency import run_in_threadpool

from .artifact_store import ArtifactIntegrityError
from .job_ledger import Attempt, CpuJobArtifact, JobError, JobLedger
from .training_contracts import LogLine, RunError


_LOGGER = logging.getLogger(__name__)
_STEP_SECONDS = 0.05
_RETRY_SECONDS = 0.25
# flock reports a held lock as EAGAIN, and msvcrt.locking reports it as EACCES.
_LOCK_HELD = frozenset({errno.EAGAIN, errno.EACCES})


@contextmanager
def coordinator_lock(root: Path) -> Iterator[None]:
    """Hold the local coordinator lock for the lifetime of the process's runner."""
    with (root / "run-coordinator.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                if lock.seek(0, os.SEEK_END) == 0:
                    lock.write(b"\0")
                    lock.flush()
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno in _LOCK_HELD:
                raise RuntimeError(
                    "Another controller is using this data directory. Use a separate data directory for each controller."
                ) from None
            raise RuntimeError(
                "Could not lock the data directory. Use a local filesystem that supports file locks."
            ) from error
        yield


def _is_busy(error: sqlite3.Error) -> bool:
    # The low byte is the primary code. Extended codes such as SQLITE_BUSY_SNAPSHOT share it.
    return getattr(error, "sqlite_errorcode", 0) & 0xFF in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)


def _run_error(error: Exception) -> RunError:
    if isinstance(error, ArtifactIntegrityError) or (isinstance(error, JobError) and error.code == "artifact_invalid"):
        return RunError(code="artifact_invalid", message="The CPU test artifact could not be verified.", retryable=False)
    if isinstance(error, (sqlite3.OperationalError, OSError)):
        return RunError(
            code="runtime_error", message="Run storage was unavailable. Check local storage, then retry the run.",
            retryable=True,
        )
    return RunError(code="runtime_error", message="The CPU test could not finish.", retryable=False)


class CpuJobCoordinator:
    def __init__(self, ledger: JobLedger):
        self.ledger = ledger
        self._wake = asyncio.Event()
        self._stopping = False

    def start(self) -> asyncio.Task[None]:
        """Start the runner on the current event loop with fresh stop and wake signals."""
        self._wake = asyncio.Event()
        self._stopping = False
        return asyncio.create_task(self.run())

    def wake(self) -> None:
        self._wake.set()

    def stop(self) -> None:
        self._stopping = True
        self.wake()

    async def run(self) -> None:
        while not self._stopping:
            self._wake.clear()
            try:
                attempt = await run_in_threadpool(self.ledger.claim_next)
            except Exception as error:
                # Nothing restarts the runner, so it must outlive any single failure.
                _LOGGER.warning("Could not claim a CPU test run (%s)", type(error).__name__)
                await asyncio.sleep(_RETRY_SECONDS)
                continue
            if self._stopping:
                break
            if attempt is None:
                # A submitter can disappear after commit and before it signals the queue.
                try:
                    await asyncio.wait_for(self._wake.wait(), timeout=1.0)
                except TimeoutError:
                    pass
            else:
                await self._execute(attempt)

    async def _write[**P, T](self, operation: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
        """Run a repeatable ledger write, waiting while another connection holds the database."""
        while True:
            try:
                return await run_in_threadpool(operation, *args, **kwargs)
            except sqlite3.OperationalError as error:
                if self._stopping or not _is_busy(error):
                    raise
            await asyncio.sleep(_RETRY_SECONDS)

    async def _execute(self, attempt: Attempt) -> None:
        try:
            await self._write(self.ledger.advance, attempt, "running")
            digest = sha256(b"ModelForge CPU test v1").digest()
            for step in range(1, attempt.steps + 1):
                await asyncio.sleep(_STEP_SECONDS)
                if self._stopping:
                    return
                digest = sha256(digest).digest()
                await self._write(
                    self.ledger.log, attempt, f"step-{step}",
                    LogLine(type="log", stream="system", text=f"CPU test step {step} of {attempt.steps}"),
                )
            if self._stopping:
                return
            await self._write(self.ledger.advance, attempt, "finalizing")
            artifact = CpuJobArtifact(
                kind="cpu_test", run_id=attempt.run_id, attempt_id=attempt.attempt_id,
                steps=attempt.steps, result_sha256=digest.hex(),
            )
            payload = io.BytesIO(artifact.model_dump_json().encode("utf-8"))
            ref = await run_in_threadpool(self.ledger.artifacts.put, payload)
            if not self._stopping:
                await self._write(self.ledger.finalize, attempt, ref)
        except Exception as error:
            if not (isinstance(error, JobError) and error.code == "stale_attempt"):
                await self._record_failure(attempt, error)

    async def _record_failure(self, attempt: Attempt, error: Exception) -> None:
        _LOGGER.warning("CPU test run could not finish (%s)", type(error).__name__)
        failure = _run_error(error)
        record = self.ledger.interrupt if failure.retryable else self.ledger.fail
        while not self._stopping:
            try:
                await run_in_threadpool(record, attempt, failure)
            except JobError as rejected:
                if rejected.code != "stale_attempt":
                    _LOGGER.warning("Could not record a CPU test failure (%s)", rejected.code)
                return
            except Exception:
                # Keep trying, or the run would stay active without a worker.
                await asyncio.sleep(_RETRY_SECONDS)
            else:
                return
