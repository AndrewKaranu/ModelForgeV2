"""Server boundary for the Linux Browser Apply opt-in preview (#69). Off unless an operator builds and passes a service.

What the browser can and cannot do:
- It cannot name a path, a digest to trust, a command, an environment or a release. The release (bundle source, release
  name, descriptor, descriptor pin, both manifests) is `TrustedRelease`, built by the operator in code and handed to
  `create_app(runtime_apply=...)`. Without that argument no route exists, so the default is closed.
- It can only agree to exactly what the server shows it. A consent is four values the server recomputes and compares:
  the confirmation ID (the job ID), the digest of the plan this machine would run for that ID, the trusted bundle
  manifest digest, and the pinned descriptor digest. Any difference is refused before anything is written.
- Install is the existing durable lifecycle (`InstallOrchestrator`). Activation is a second consent and the existing
  `RuntimeActivator`. The activation ID is derived from the job and the descriptor, so a replay is the same activation.

Three facts, never merged: `installed` (the install job exited 0), `activated` (the activation record is `active` and the
pointer still names it) and `gpu_verification` (always `not_verified`: nothing in this module runs the GPU, so it cannot
claim it). An activation takes effect for a controller only when it restarts; the running controller's setup is unchanged.

This module starts no process itself. The runner lives in the orchestrator the operator passes in.
"""

import asyncio
import hashlib
import hmac
import sys
from dataclasses import dataclass
from pathlib import Path
from secrets import token_hex
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import Field
from starlette.concurrency import run_in_threadpool

from .dataset_contracts import _Contract
from .install_job_journal import (
    JOBS, RUNNING, SUCCEEDED, ConfirmationMismatch, InvalidInput, JournalError, UnknownJob,
)
from .install_runner import Consent, InstallOrchestrator, LaunchRefused, NotActivatable, PlanMismatch
from .release_binding import DescriptorError, bind_release
from .release_bundle import BundleError
from .runtime_activation import ActivationBusy, ActivationRefused, ReleaseInputs, RuntimeActivator
from .runtime_payload_reconcile import RELEASE_NAME

Hex32 = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
Hex64 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
_MAX_BODY_BYTES = 1024

_SUMMARY = (
    "Installs the operator's locked training runtime from its configured release bundle into a private folder. "
    "The runtime your controller uses now is not changed by the install.",
    "Activating is a second confirmation. It points the controller's active runtime at the verified release; "
    "a running controller keeps its current runtime until it restarts.",
    "Neither step runs the GPU. GPU verification stays not verified until a separate GPU check says otherwise.",
)


@dataclass(frozen=True)
class TrustedRelease:
    """Operator-configured, local and trusted. `inputs.descriptor_pin` must come from outside every other value."""

    source: Path  # directory holding the release bundle that `release-bundle.json` describes
    release_name: str
    inputs: ReleaseInputs


class ApplyConsent(_Contract):
    confirmation_id: Hex32
    plan_digest: Hex64
    bundle_digest: Hex64
    descriptor_sha256: Hex64
    confirmed: Literal[True]


class ApplyProposal(_Contract):
    confirmation_id: Hex32
    plan_digest: Hex64
    bundle_digest: Hex64
    descriptor_sha256: Hex64
    release_name: str
    summary: tuple[str, ...]


class ApplyStatus(_Contract):
    confirmation_id: Hex32
    install: Literal["pending", "running", "succeeded", "failed", "cancelled"]
    installed: bool
    activation: Literal["not_started", "verifying", "switching", "active", "failed", "unknown"]
    activation_reason: str | None
    activated: bool
    gpu_verification: Literal["not_verified"]
    takes_effect: Literal["after_controller_restart"]


RefusalCode = Literal[
    "apply_unavailable", "invalid_request", "consent_mismatch", "busy", "unknown_job", "install_refused", "launch_failed",
    "not_installed", "activation_refused",
]


class ApplyRefusal(_Contract):
    code: RefusalCode
    message: str


_REFUSALS: dict[RefusalCode, tuple[int, str]] = {
    "apply_unavailable": (503, "Browser Apply is not enabled or its release configuration is not usable."),
    "invalid_request": (422, "The request was not a confirmation of the shown plan."),
    "consent_mismatch": (409, "The confirmation does not match the plan and release this server would use. Reload and review it again."),
    "busy": (409, "Another install or activation is in progress. Wait for it to finish."),
    "unknown_job": (404, "No such apply."),
    "install_refused": (409, "The install was refused before it started. Nothing was changed."),
    "launch_failed": (502, "The install could not be started and will not be retried. Check the apply's status."),
    "not_installed": (409, "Only a successfully installed runtime can be activated."),
    "activation_refused": (409, "The activation was refused. The active runtime was not changed."),
}


class _Refused(Exception):
    def __init__(self, code: RefusalCode) -> None:
        self.code = code


def _refusal(code: RefusalCode) -> JSONResponse:
    status, message = _REFUSALS[code]
    return JSONResponse(ApplyRefusal(code=code, message=message).model_dump(), status_code=status)


def _is_linux() -> bool:
    return sys.platform.startswith("linux")  # the only platform the locked runtime supports


class RuntimeApplyService:
    """Fails closed: any problem with the configuration makes every route refuse with `apply_unavailable`."""

    def __init__(self, orchestrator: InstallOrchestrator, release: TrustedRelease) -> None:
        self._available = False
        self._gate = asyncio.Lock()
        self.orchestrator, self.release = orchestrator, release
        try:
            if not _is_linux():
                return
            if not isinstance(release.release_name, str) or not RELEASE_NAME.fullmatch(release.release_name):
                return
            inputs = release.inputs
            bound = bind_release(inputs.descriptor, inputs.descriptor_pin, inputs.bundle_manifest, inputs.payload_manifest)
            if bound.bundle_manifest_sha256 != orchestrator._trusted_bundle_digest:
                return  # the release the operator gave is not the bundle the orchestrator is configured to trust
            source = Path(release.source)
            if source.is_symlink() or (source / "release-bundle.json").read_bytes() != inputs.bundle_manifest:
                return
            self.bound = bound
            self.activator = RuntimeActivator(orchestrator)
        except (DescriptorError, OSError, ValueError):
            return
        self._available = True

    # -- reads -------------------------------------------------------------------------------------------------------
    def _require(self) -> None:
        if not self._available:
            raise _Refused("apply_unavailable")

    def _activation_id(self, job_id: str) -> str:
        return hashlib.sha256(f"activation:{job_id}:{self.bound.descriptor_sha256}".encode()).hexdigest()[:32]

    def _expected(self, job_id: str) -> tuple[str, str, str]:
        return self.orchestrator.plan_for(job_id)[1], self.bound.bundle_manifest_sha256, self.bound.descriptor_sha256

    def propose(self) -> ApplyProposal:
        self._require()
        job_id = token_hex(16)
        plan, bundle, descriptor = self._expected(job_id)
        return ApplyProposal(
            confirmation_id=job_id, plan_digest=plan, bundle_digest=bundle, descriptor_sha256=descriptor,
            release_name=self.release.release_name, summary=_SUMMARY,
        )

    def _check(self, consent: ApplyConsent) -> str:
        self._require()
        job_id = consent.confirmation_id
        got = (consent.plan_digest, consent.bundle_digest, consent.descriptor_sha256)
        if not all(hmac.compare_digest(a.encode(), b.encode()) for a, b in zip(got, self._expected(job_id))):
            raise _Refused("consent_mismatch")
        return job_id

    def status(self, job_id: str) -> ApplyStatus:
        self._require()
        try:
            job = self.orchestrator.refresh(job_id)  # settles from the runner exactly as restart recovery does; never launches
        except (UnknownJob, InvalidInput):
            raise _Refused("unknown_job") from None
        activation_id = self._activation_id(job_id)
        record = self.activator.record(activation_id)
        if record is not None and record["state"] not in ("active", "failed", "unknown"):
            try:  # an interrupted activation is settled from durable state; a live one holds the lock and is left alone
                self.activator.recover(activation_id, self.release.inputs)
            except (ActivationBusy, ActivationRefused):
                pass
            record = self.activator.record(activation_id)
        state, reason = (record["state"], record.get("reason")) if record else ("not_started", None)
        if state == "active" and self.activator.pointer()[0] != record["to_target"]:
            state, reason = "unknown", "pointer_changed"  # the record is true of the past, not of the pointer now
        return ApplyStatus(
            confirmation_id=job_id, install=job.state, installed=job.state == SUCCEEDED, activation=state,
            activation_reason=reason, activated=state == "active", gpu_verification="not_verified",
            takes_effect="after_controller_restart",
        )

    # -- writes ------------------------------------------------------------------------------------------------------
    def _other_install_running(self, job_id: str) -> bool:
        for path in sorted((self.orchestrator.journal.root / JOBS).glob("*.json")):
            if path.stem != job_id and self.orchestrator.journal.get(path.stem).state == RUNNING:
                return True
        return False

    def _apply(self, job_id: str, consent: ApplyConsent) -> ApplyStatus:
        if self._other_install_running(job_id):
            raise _Refused("busy")
        try:
            self.orchestrator.start(Consent(job_id, consent.plan_digest, consent.bundle_digest), self.release.source)
        except LaunchRefused:
            raise _Refused("launch_failed") from None
        except (ConfirmationMismatch, PlanMismatch):
            raise _Refused("consent_mismatch") from None
        except (BundleError, InvalidInput, JournalError, OSError):
            raise _Refused("install_refused") from None
        return self.status(job_id)

    def _activate(self, job_id: str) -> ApplyStatus:
        try:
            self.activator.activate(self._activation_id(job_id), job_id, self.release.release_name, self.release.inputs)
        except NotActivatable:
            raise _Refused("not_installed") from None
        except ActivationBusy:
            raise _Refused("busy") from None
        except UnknownJob:
            raise _Refused("unknown_job") from None
        except (ActivationRefused, JournalError, OSError):
            raise _Refused("activation_refused") from None
        return self.status(job_id)

    async def _locked(self, work, *args) -> ApplyStatus:
        if self._gate.locked():
            raise _Refused("busy")
        async with self._gate:
            return await run_in_threadpool(work, *args)

    async def apply(self, consent: ApplyConsent) -> ApplyStatus:
        job_id = self._check(consent)
        return await self._locked(self._apply, job_id, consent)

    async def activate(self, consent: ApplyConsent) -> ApplyStatus:
        job_id = self._check(consent)
        return await self._locked(self._activate, job_id)


# ==================== Routes ====================


def _service(request: Request) -> RuntimeApplyService:
    return request.app.state.runtime_apply


class _SmallBodyRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def bounded(request: Request):
            if request.method != "POST":
                return await handler(request)
            lengths = request.headers.getlist("content-length")
            if (len(lengths) != 1 or len(lengths[0]) > 4 or not lengths[0].isascii()
                    or not lengths[0].isdigit() or not 0 < int(lengths[0]) <= _MAX_BODY_BYTES):
                raise HTTPException(status_code=413, detail="request body is missing or too large")
            body = bytearray()
            async for chunk in request.stream():
                if len(body) + len(chunk) > _MAX_BODY_BYTES:
                    raise HTTPException(status_code=413, detail="request body is too large")
                body.extend(chunk)
            if len(body) != int(lengths[0]):
                raise HTTPException(status_code=422, detail="request body length does not match")

            async def receive():
                return {"type": "http.request", "body": bytes(body), "more_body": False}

            return await handler(Request(request.scope, receive))

        return bounded


Service = Annotated[RuntimeApplyService, Depends(_service)]
runtime_apply_router = APIRouter(prefix="/api/compute/runtime-apply", tags=["compute"], route_class=_SmallBodyRoute)
_ERRORS = {status: {"model": ApplyRefusal} for status in {s for s, _ in _REFUSALS.values()}}


@runtime_apply_router.get("", responses=_ERRORS, operation_id="getRuntimeApplyProposal")
async def get_proposal(service: Service) -> ApplyProposal:
    """What the server would install and activate, with the values a confirmation must repeat. Writes nothing."""
    try:
        return service.propose()
    except _Refused as refused:
        return _refusal(refused.code)  # type: ignore[return-value]


@runtime_apply_router.get("/{confirmation_id}", responses=_ERRORS, operation_id="getRuntimeApplyStatus")
async def get_status(confirmation_id: Hex32, service: Service) -> ApplyStatus:
    try:
        return await run_in_threadpool(service.status, confirmation_id)
    except _Refused as refused:
        return _refusal(refused.code)  # type: ignore[return-value]


@runtime_apply_router.post("/install", responses=_ERRORS, operation_id="confirmRuntimeInstall")
async def confirm_install(consent: ApplyConsent, service: Service) -> ApplyStatus:
    try:
        return await service.apply(consent)
    except _Refused as refused:
        return _refusal(refused.code)  # type: ignore[return-value]


@runtime_apply_router.post("/activate", responses=_ERRORS, operation_id="confirmRuntimeActivation")
async def confirm_activation(consent: ApplyConsent, service: Service) -> ApplyStatus:
    try:
        return await service.activate(consent)
    except _Refused as refused:
        return _refusal(refused.code)  # type: ignore[return-value]
