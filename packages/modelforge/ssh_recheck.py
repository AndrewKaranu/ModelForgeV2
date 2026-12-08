"""Recheck one saved SSH worker with its enrolled pin and the read-only handshake."""

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Callable, Literal

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from pydantic import Field

from .compute_inventory import ComputeApiError, ComputeInventoryService, _Flight, _service
from .compute_workers import PROFILE_DIR, SshWorkerSummary, _WORKER_ID, _parse_profile, _read_profile
from .dataset_contracts import NonBlank, _Contract
from .ssh_enrollment import EnrollmentError, _absolute_path, _check_identity, _directory, _pin_snapshot, _store_directory
from .ssh_worker import SshTimedOut, SshWorkerConfig, SshWorkerError, SshWorkerTransport


RecheckState = Literal["verified", "profile_unavailable", "verification_failed", "verification_changed", "timed_out"]


@dataclass(frozen=True)
class SshWorkerRecheck:
    state: RecheckState
    worker: SshWorkerSummary | None = None


def recheck_ssh_worker(data_dir: Path, worker_id: str) -> SshWorkerRecheck:
    """Use only the exact enrolled ID. Return fresh evidence only if it agrees with enrollment."""
    unavailable = SshWorkerRecheck("profile_unavailable")
    if os.name != "posix" or not isinstance(worker_id, str) or not _WORKER_ID.fullmatch(worker_id):
        return unavailable
    if worker_id.lower() == "local":
        return unavailable
    name = f"{worker_id.lower()}.json"
    try:
        _absolute_path(data_dir)
        if not data_dir.name:
            return unavailable
        with _directory(data_dir.parent) as parent:
            with _store_directory(parent, data_dir.name, private=False, create=False) as data:
                with _store_directory(data, PROFILE_DIR, private=True, create=False) as store:
                    raw = _read_profile(store, name)
        record = _parse_profile(name, raw) if raw is not None else None
        if record is None or record.host_id != worker_id:
            return unavailable
        identity = Path(record.identity_file)
        _check_identity(identity)
        with _pin_snapshot(record.host_key_pin) as pin:
            config = SshWorkerConfig(
                host=record.host, port=record.port, user=record.user, host_id=record.host_id,
                identity_file=identity, known_hosts=pin, timeout=record.timeout,
            )
            verified = SshWorkerTransport(config).verify_profile()
    except SshTimedOut:
        return SshWorkerRecheck("timed_out")
    except SshWorkerError:
        return SshWorkerRecheck("verification_failed")
    except (EnrollmentError, OSError, ValueError):
        return unavailable

    if (verified.host_id != record.host_id or verified.protocol_version != record.protocol_version
            or verified.agent_version != record.agent_version or verified.capabilities != tuple(record.capabilities)):
        return SshWorkerRecheck("verification_changed")
    return SshWorkerRecheck("verified", record.summary())


# ==================== Route ====================
# The browser action. It takes only the ID in the path, never a host, user, key, pin or body, and reads the saved profile
# itself. Nothing here starts training or writes to the profile.


class SshWorkerRecheckResult(_Contract):
    state: RecheckState = Field(
        description=(
            "`verified`: the worker answered with the saved pin and the same identity as at enrollment. "
            "`verification_changed`: it answered, but its agent version or capabilities differ from enrollment. "
            "`profile_unavailable`: no usable saved profile has this ID. `verification_failed`: the worker didn't "
            "answer as the saved profile requires. `timed_out`: it didn't answer in time."
        ),
    )
    worker_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,128}$", description="The ID that was asked about.")
    message: NonBlank = Field(description="Fixed text for the state. It never contains text from the worker or the profile.")
    worker: SshWorkerSummary | None = Field(
        default=None, description="The saved evidence, only when `verified`. A changed worker's new answer is not shown or saved.",
    )
    notice: NonBlank = Field(description="Fixed text: this starts no training and doesn't change the saved profile.")


class SshRecheckRefusal(_Contract):
    code: Literal["invalid_request", "ssh_recheck_running", "ssh_recheck_too_soon"]
    message: NonBlank
    retry_after_seconds: int | None = Field(
        default=None, ge=1, description="Only for `ssh_recheck_too_soon`. Also sent as `Retry-After`.",
    )


RECHECK_NOTICE = (
    "This opened one read-only connection with the saved host key. It started no training and changed nothing saved."
)
_MESSAGES: dict[str, str] = {
    "verified": "The worker answered, and it matches what was saved when it was enrolled.",
    "verification_changed": (
        "The worker answered, but its agent version or capabilities differ from what was saved. Nothing was updated. "
        "Enroll it again from the command line if the change is expected."
    ),
    "profile_unavailable": "No usable saved profile has this ID, so nothing was contacted.",
    "verification_failed": "The worker couldn't be verified with the saved host key. Nothing was changed.",
    "timed_out": "The worker didn't answer in time. Nothing was changed.",
}
_REFUSALS = {
    "invalid_request": SshRecheckRefusal(code="invalid_request", message="This action takes only a saved worker ID, with no body or query."),
    "ssh_recheck_running": SshRecheckRefusal(code="ssh_recheck_running", message="A worker check is already running. Wait for it to finish."),
}
_RECHECK_ERRORS: dict[int | str, dict[str, Any]] = {
    409: {"model": SshRecheckRefusal}, 422: {"model": SshRecheckRefusal}, 429: {"model": SshRecheckRefusal},
    503: {"model": ComputeApiError},
}
_FAILED = ComputeApiError(code="inventory_unavailable", message="The worker check couldn't run. Try again.")
_Service = Annotated[ComputeInventoryService, Depends(_service)]
ssh_recheck_router = APIRouter(prefix="/api/compute", tags=["compute"])


class _Gate:
    """One recheck at a time for the whole controller, and a minimum gap after each one finishes.

    A busy or early request is refused at once, not queued, and nothing is ever retried automatically. The check runs in
    its own short-lived thread, so a hung connection can't take a shared one. A page that gives up doesn't stop it, so
    the gate stays busy until it ends.
    """

    def __init__(self, interval: float, clock: Callable[[], float]):
        self._interval, self._clock = interval, clock
        self._last_finished: float | None = None
        self._worker_id = ""
        self._call: Callable[[Path, str], SshWorkerRecheck] = recheck_ssh_worker
        self._data_dir = Path()
        self._flight = _Flight(self._work, self._finish)

    def _work(self) -> SshWorkerRecheck:
        return self._call(self._data_dir, self._worker_id)

    def _finish(self, _ok: bool, _outcome: Any) -> None:
        self._last_finished = self._clock()

    @property
    def busy(self) -> bool:
        return not self._flight.idle

    def wait(self) -> int:
        if self._last_finished is None:
            return 0
        return max(0, math.ceil(self._last_finished + self._interval - self._clock()))

    async def run(self, call: Callable[[Path, str], SshWorkerRecheck], data_dir: Path, worker_id: str) -> tuple[bool, Any]:
        # Set before the first await, so another request can't change them between the busy check and the start.
        self._call, self._data_dir, self._worker_id = call, data_dir, worker_id
        return await self._flight.run()


def _refusal(key: str, status: int) -> JSONResponse:
    return JSONResponse(_REFUSALS[key].model_dump(mode="json", exclude_none=True), status_code=status)


@ssh_recheck_router.post("/ssh-workers/{worker_id}/recheck", responses=_RECHECK_ERRORS, operation_id="recheckSshWorker")
async def recheck_saved_ssh_worker(worker_id: str, request: Request, service: _Service) -> SshWorkerRecheckResult:
    """Connect once to one saved worker with its saved host key, and compare its handshake with enrollment.

    The only input is the worker ID in the path: no body, no query, and no host, user, key or pin. It starts no
    training and writes nothing, even when the worker has changed. Only one check runs at a time on this controller,
    and checks are limited to one every few seconds. A busy or early request is refused and nothing retries by itself.
    """
    headers = request.headers
    if (request.url.query or headers.get("transfer-encoding") is not None or headers.get("content-length", "0") != "0"
            or not _WORKER_ID.fullmatch(worker_id)):
        return _refusal("invalid_request", 422)  # type: ignore[return-value]
    state = request.app.state
    if getattr(state, "ssh_recheck_gate", None) is None:
        state.ssh_recheck_gate = _Gate(service._recheck_interval, service._clock)
    gate: _Gate = state.ssh_recheck_gate
    if gate.busy:
        return _refusal("ssh_recheck_running", 409)  # type: ignore[return-value]
    if wait := gate.wait():
        limit = SshRecheckRefusal(
            code="ssh_recheck_too_soon", retry_after_seconds=wait,
            message=f"A worker was just checked. Try again in {wait} second{'s' if wait != 1 else ''}.",
        )
        return JSONResponse(  # type: ignore[return-value]
            limit.model_dump(mode="json"), status_code=429, headers={"Retry-After": str(wait)},
        )
    call = getattr(state, "ssh_recheck", None) or recheck_ssh_worker
    ok, found = await gate.run(call, service.data_dir, worker_id)
    if not ok or not isinstance(found, SshWorkerRecheck):
        return JSONResponse(_FAILED.model_dump(mode="json"), status_code=503)  # type: ignore[return-value]
    return SshWorkerRecheckResult(
        state=found.state, worker_id=worker_id, message=_MESSAGES[found.state],
        worker=found.worker if found.state == "verified" else None, notice=RECHECK_NOTICE,
    )
