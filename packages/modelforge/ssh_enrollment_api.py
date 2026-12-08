"""Enroll only operator-configured SSH workers after explicit browser confirmation."""

import asyncio
import json
import math
import os
import re
from pathlib import Path
from secrets import token_hex
from time import monotonic
from typing import Annotated, Literal

from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse
from pydantic import Field
from starlette.requests import ClientDisconnect

from .compute_inventory import _Flight
from .dataset_contracts import _Contract
from .ssh_enrollment import EnrollmentError, ExistingProfile, FingerprintMismatch, enroll_ssh_worker
from .ssh_worker import SshTimedOut, SshWorkerConfig, SshWorkerError, _unique_fields


_MAX_TARGETS = 16
_MAX_BODY_BYTES = 1024
_BODY_SECONDS = 3
_RETRY_SECONDS = 5
WorkerId = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,128}$")]
ConfirmationToken = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]


class SshEnrollmentOptions(_Contract):
    state: Literal["disabled", "unavailable", "available"]
    worker_ids: list[WorkerId] = Field(max_length=_MAX_TARGETS)
    confirmation_token: ConfirmationToken | None


class SshEnrollmentConfirmation(_Contract):
    worker_id: WorkerId
    fingerprint: str = Field(pattern=r"^SHA256:[A-Za-z0-9+/]{43}$")
    confirmed: Literal[True]
    confirmation_token: ConfirmationToken


class SshEnrollmentResult(_Contract):
    code: Literal["enrolled"] = "enrolled"


RefusalCode = Literal[
    "invalid_request", "enrollment_unavailable", "enrollment_busy", "enrollment_too_soon", "confirmation_expired",
    "fingerprint_mismatch", "profile_exists", "verification_failed", "timed_out",
]


class SshEnrollmentRefusal(_Contract):
    code: RefusalCode
    message: str


_REFUSALS: dict[RefusalCode, tuple[int, str]] = {
    "invalid_request": (422, "Choose a configured worker and confirm its independently obtained SSH fingerprint."),
    "enrollment_unavailable": (503, "SSH enrollment is unavailable. Check the controller configuration."),
    "enrollment_busy": (409, "An enrollment is in progress. Wait for it to finish."),
    "enrollment_too_soon": (429, "Wait a few seconds before attempting another enrollment."),
    "confirmation_expired": (409, "This confirmation has expired. Confirm the fingerprint again."),
    "fingerprint_mismatch": (422, "The fingerprint does not match the configured SSH host key. No connection was made."),
    "profile_exists": (409, "A profile already exists for this worker ID."),
    "verification_failed": (422, "The SSH worker could not be verified. Check its configuration and host key."),
    "timed_out": (504, "The SSH worker did not answer in time."),
}


def _refusal(code: RefusalCode, *, wait: int | None = None) -> JSONResponse:
    status, message = _REFUSALS[code]
    headers = {"Retry-After": str(wait)} if wait is not None else None
    return JSONResponse(SshEnrollmentRefusal(code=code, message=message).model_dump(), status_code=status, headers=headers)


class _Target(_Contract):
    host: str
    user: str
    port: int = 22
    known_hosts: str
    identity_file: str


def _targets(raw: str) -> dict[str, SshWorkerConfig]:
    if len(raw) > 32_768:
        raise ValueError("Enrollment configuration is too large")
    entries = json.loads(raw, object_pairs_hook=_unique_fields)
    if not isinstance(entries, dict) or len(entries) > _MAX_TARGETS:
        raise ValueError("Invalid enrollment allowlist")
    targets = {}
    used_ids = {"local"}
    for worker_id, value in entries.items():
        if worker_id.lower() in used_ids:
            raise ValueError("Duplicate or reserved enrollment worker ID")
        target = _Target.model_validate(value)
        targets[worker_id] = SshWorkerConfig(
            host_id=worker_id, host=target.host, user=target.user, port=target.port,
            known_hosts=Path(target.known_hosts), identity_file=Path(target.identity_file),
        )
        used_ids.add(worker_id.lower())
    return targets


class BrowserSshEnrollment:
    """One event loop admits requests. The flight keeps its slot until the work actually ends."""

    def __init__(self, data_dir: Path, raw: str | None):
        self._data_dir = data_dir
        self._targets: dict[str, SshWorkerConfig] = {}
        self._state: Literal["disabled", "unavailable", "available"] = "disabled"
        if raw and os.name == "posix":
            try:
                self._targets = _targets(raw)
            except (ValueError, RecursionError):
                self._state = "unavailable"
            else:
                if self._targets:
                    self._state = "available"
        self._token = token_hex(16)
        self._reading = False
        self._flight: _Flight | None = None
        self._next_attempt = 0.0

    def options(self) -> SshEnrollmentOptions:
        return SshEnrollmentOptions(
            state=self._state, worker_ids=sorted(self._targets), confirmation_token=self._token if self._targets else None,
        )

    async def confirm(self, request: Request) -> SshEnrollmentResult | JSONResponse:
        if not self._targets:
            return _refusal("enrollment_unavailable")
        if self._reading or (self._flight is not None and not self._flight.idle):
            return _refusal("enrollment_busy")
        self._reading = True
        try:
            confirmation = await _read_confirmation(request)
        finally:
            self._reading = False
        if confirmation is None or (target := self._targets.get(confirmation.worker_id)) is None:
            return _refusal("invalid_request")
        if confirmation.confirmation_token != self._token:
            return _refusal("confirmation_expired")
        if (wait := math.ceil(self._next_attempt - monotonic())) > 0:
            return _refusal("enrollment_too_soon", wait=wait)

        # There is no await between checking the token, consuming it, and starting the flight.
        self._token = token_hex(16)
        self._flight = _Flight(lambda: self._enroll(target, confirmation.fingerprint), self._finished)
        ok, refusal = await self._flight.run()
        if not ok:
            return _refusal("enrollment_unavailable")
        return _refusal(refusal) if refusal else SshEnrollmentResult()

    def _finished(self, _ok: bool, _outcome: object) -> None:
        self._flight = None
        self._next_attempt = monotonic() + _RETRY_SECONDS

    def _enroll(self, target: SshWorkerConfig, fingerprint: str) -> RefusalCode | None:
        try:
            enroll_ssh_worker(target, self._data_dir, confirmed_fingerprint=fingerprint)
        except FingerprintMismatch:
            return "fingerprint_mismatch"
        except ExistingProfile:
            return "profile_exists"
        except SshTimedOut:
            return "timed_out"
        except SshWorkerError:
            return "verification_failed"
        except EnrollmentError:
            return "enrollment_unavailable"
        return None


async def _read_confirmation(request: Request) -> SshEnrollmentConfirmation | None:
    headers = request.headers
    lengths = headers.getlist("content-length")
    if (request.scope["query_string"] or headers.getlist("transfer-encoding")
            or headers.getlist("content-type") != ["application/json"]
            or len(lengths) != 1 or not re.fullmatch(r"[1-9][0-9]{0,3}", lengths[0])):
        return None
    size = int(lengths[0])
    if size > _MAX_BODY_BYTES:
        return None
    raw = bytearray()
    try:
        async with asyncio.timeout(_BODY_SECONDS):
            async for chunk in request.stream():
                if len(raw) + len(chunk) > size:
                    return None
                raw.extend(chunk)
        if len(raw) == size:
            body = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_fields)
            if isinstance(body, dict) and body.get("confirmed") is True:
                return SshEnrollmentConfirmation.model_validate(body)
    except (ValueError, RecursionError, ClientDisconnect, TimeoutError):
        pass
    return None


ssh_enrollment_router = APIRouter(prefix="/api/compute/ssh-workers", tags=["compute"])


@ssh_enrollment_router.get("/enrollment", operation_id="getSshEnrollmentOptions")
async def get_ssh_enrollment_options(request: Request, response: Response) -> SshEnrollmentOptions:
    """Read available worker IDs and the current one-time confirmation token without contacting a worker."""
    response.headers["Cache-Control"] = "no-store"
    return request.app.state.ssh_enrollment.options()


# Declare the schema here so FastAPI leaves body limits and redacted validation to the route.
@ssh_enrollment_router.post(
    "/enrollment", status_code=201, response_model=SshEnrollmentResult, operation_id="enrollSshWorker",
    responses={status: {"model": SshEnrollmentRefusal} for status, _ in _REFUSALS.values()},
    openapi_extra={"requestBody": {"required": True, "content": {"application/json": {
        "schema": SshEnrollmentConfirmation.model_json_schema(),
    }}}},
)
async def confirm_ssh_enrollment(request: Request) -> SshEnrollmentResult | JSONResponse:
    """Confirm an independent host fingerprint and save the worker after one pinned, read-only handshake."""
    return await request.app.state.ssh_enrollment.confirm(request)
