"""Controller-owned CPU test execution and exclusive recovery."""

import asyncio
import io
import logging
import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from .artifact_store import ArtifactIntegrityError
from .job_ledger import Attempt, CpuJobArtifact, JobError, JobLedger
from .training_contracts import LogLine, RunError


_LOGGER = logging.getLogger(__name__)
_STEP_SECONDS = 0.05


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
        except OSError:
            raise RuntimeError("Could not acquire the run coordinator lock. Use a separate data directory for another controller.") from None
        yield


class CpuJobCoordinator:
    def __init__(self, ledger: JobLedger):
        self.ledger = ledger
        self._wake = asyncio.Event()
        self._stopping = False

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
            except sqlite3.Error as error:
                _LOGGER.warning("Could not claim a CPU test run (%s)", type(error).__name__)
                await asyncio.sleep(0.25)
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

    async def _execute(self, attempt: Attempt) -> None:
        try:
            await run_in_threadpool(self.ledger.advance, attempt, "running")
            digest = sha256(b"ModelForge CPU test v1").digest()
            for step in range(1, attempt.steps + 1):
                await asyncio.sleep(_STEP_SECONDS)
                if self._stopping:
                    return
                digest = sha256(digest).digest()
                await run_in_threadpool(
                    self.ledger.log, attempt, f"step-{step}",
                    LogLine(type="log", stream="system", text=f"CPU test step {step} of {attempt.steps}"),
                )
            if self._stopping:
                return
            await run_in_threadpool(self.ledger.advance, attempt, "finalizing")
            artifact = CpuJobArtifact(
                kind="cpu_test", run_id=attempt.run_id, attempt_id=attempt.attempt_id,
                steps=attempt.steps, result_sha256=digest.hex(),
            )
            payload = io.BytesIO(artifact.model_dump_json().encode("utf-8"))
            ref = await run_in_threadpool(self.ledger.artifacts.put, payload)
            if not self._stopping:
                await run_in_threadpool(self.ledger.finalize, attempt, ref)
        except JobError as error:
            if error.code != "stale_attempt":
                await self._record_failure(attempt, error)
        except (sqlite3.Error, OSError, ArtifactIntegrityError, ValidationError) as error:
            await self._record_failure(attempt, error)

    async def _record_failure(self, attempt: Attempt, error: Exception) -> None:
        _LOGGER.warning("CPU test run could not finish (%s)", type(error).__name__)
        failure = RunError(code="runtime_error", message="The CPU test could not finish. Check local storage.", retryable=False)
        while not self._stopping:
            try:
                await run_in_threadpool(self.ledger.fail, attempt, failure)
            except sqlite3.Error:
                await asyncio.sleep(0.25)
            except JobError as rejected:
                if rejected.code != "stale_attempt":
                    raise
                return
            else:
                return
