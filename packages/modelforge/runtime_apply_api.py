"""Server boundary for operator-configured Linux Browser Apply (#69). No routes are mounted by default.

What the browser can and cannot do:
- It cannot name a path, a digest to trust, a command, an environment or a release. The release (bundle source, release
  name, descriptor, descriptor pin, both manifests) is `TrustedRelease`, built by the operator in code and handed to
  `create_app(runtime_apply=...)`. Without that argument no route exists, so the default is closed.
- It can only agree to exactly what the server shows it and must name the requested operation. The server matches the
  confirmation ID, plan digest, trusted bundle manifest digest and pinned descriptor digest. The install records the
  descriptor separately so the same bundle cannot confer consent for another descriptor's payload.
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
import json
import os
import re
import stat
import platform
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from secrets import token_hex
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import Field
from starlette.concurrency import run_in_threadpool

from .dataset_contracts import _Contract
from .install_job_journal import (
    CONFIRMATION_ID, PENDING, RUNNING, SUCCEEDED, ConfirmationMismatch, InstallJob, InvalidInput, JournalError, UnknownJob,
)
from .install_runner import Consent, InstallOrchestrator, LaunchRefused, NotActivatable, PlanMismatch
from .release_binding import DescriptorError, bind_release
from .release_bundle import BundleError
from .runtime_activation import ActivationBusy, ActivationRefused, ActivationUncertain, ReleaseInputs, RuntimeActivator
from .runtime_payload_reconcile import RELEASE_NAME
from .worker_protocol import UnsafeFileError, open_worker_file, sync_directory, write_new

Hex32 = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
Hex64 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
_MAX_BODY_BYTES = 1024
_MAX_RECOVERY_ENTRIES = 4096
_CONSENT_NAME = re.compile(r"([0-9a-f]{32})\.json")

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
    operation: Literal["install", "activate"]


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


class ApplyRecovery(_Contract):
    proposal: ApplyProposal
    status: ApplyStatus


class _StoredInstallConsent(_Contract):
    plan_digest: Hex64
    bundle_digest: Hex64
    descriptor_sha256: Hex64
    release_name: str


RefusalCode = Literal[
    "apply_unavailable", "invalid_request", "consent_mismatch", "busy", "unknown_job", "install_refused", "launch_failed",
    "not_installed", "activation_refused", "recovery_unavailable",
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
    "recovery_unavailable": (503, "The saved install could not be verified. Recheck before starting another install."),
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
    return sys.platform == "linux" and platform.machine() == "x86_64"


def activation_id_for(job_id: str, descriptor_sha256: str) -> str:
    return hashlib.sha256(f"activation:{job_id}:{descriptor_sha256}".encode()).hexdigest()[:32]


class RuntimeApplyService:
    """Fails closed: any problem with the configuration makes every route refuse with `apply_unavailable`."""

    def __init__(self, orchestrator: InstallOrchestrator, release: TrustedRelease, *,
                 prepare_payload: Callable[[], None] | None = None,
                 startup_activation: str | None = None, startup_check: Callable[[], None] | None = None) -> None:
        self._available = False
        self._gate = asyncio.Lock()
        self.orchestrator, self.release = orchestrator, release
        self._prepare_payload = prepare_payload
        self._startup_activation = startup_activation
        self._startup_check = startup_check
        self._started: set[str] = set()
        self._consents = orchestrator.root / "apply-consents"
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
            with open_worker_file(source, "release-bundle.json") as manifest:
                if manifest.read(len(inputs.bundle_manifest) + 1) != inputs.bundle_manifest:
                    return
            self.bound = bound
            self.activator = RuntimeActivator(orchestrator)
        except (DescriptorError, UnsafeFileError, OSError, ValueError):
            return
        self._available = True

    # -- reads -------------------------------------------------------------------------------------------------------
    def _require(self) -> None:
        if not self._available:
            raise _Refused("apply_unavailable")

    def _activation_id(self, job_id: str) -> str:
        return activation_id_for(job_id, self.bound.descriptor_sha256)

    def _expected(self, job_id: str) -> tuple[str, str, str]:
        return self.orchestrator.plan_for(job_id)[1], self.bound.bundle_manifest_sha256, self.bound.descriptor_sha256

    def propose(self) -> ApplyProposal:
        self._require()
        return self._proposal(token_hex(16))

    def _proposal(self, job_id: str) -> ApplyProposal:
        plan, bundle, descriptor = self._expected(job_id)
        return ApplyProposal(
            confirmation_id=job_id, plan_digest=plan, bundle_digest=bundle, descriptor_sha256=descriptor,
            release_name=self.release.release_name, summary=_SUMMARY,
        )


    def _consent_directory(self) -> int | None:
        try:
            return os.open(self._consents, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        except FileNotFoundError:
            return None
        except OSError:
            raise _Refused("recovery_unavailable") from None

    def _saved_consent(self, job_id: str, directory: int) -> tuple[ApplyProposal, int] | None:
        try:
            descriptor = os.open(f"{job_id}.json", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
            with os.fdopen(descriptor, "rb") as stream:
                details = os.fstat(stream.fileno())
                if not stat.S_ISREG(details.st_mode):
                    raise _Refused("recovery_unavailable")
                timestamp = details.st_mtime_ns
                raw = stream.read(_MAX_BODY_BYTES + 1)
        except FileNotFoundError:
            return None
        except OSError:
            raise _Refused("recovery_unavailable") from None
        try:
            if len(raw) > _MAX_BODY_BYTES:
                raise ValueError
            saved = _StoredInstallConsent.model_validate_json(raw)
        except ValueError:
            raise _Refused("recovery_unavailable") from None
        if (saved.release_name, saved.bundle_digest, saved.descriptor_sha256) != (
            self.release.release_name, self.bound.bundle_manifest_sha256, self.bound.descriptor_sha256,
        ):
            return None  # A previous operator release never confers consent for this one.
        proposal = self._proposal(job_id)
        consent = ApplyConsent(
            **proposal.model_dump(exclude={"release_name", "summary"}), confirmed=True, operation="install",
        )
        if not hmac.compare_digest(raw, self._consent_bytes(consent)):
            raise _Refused("recovery_unavailable")
        return proposal, timestamp

    def _bound_install(self, proposal: ApplyProposal) -> InstallJob | None:
        try:
            job = self.orchestrator.journal.get(proposal.confirmation_id)
        except UnknownJob:
            return None
        if (job.plan_hash, job.bundle_digest) != (proposal.plan_digest, proposal.bundle_digest):
            raise _Refused("recovery_unavailable")
        return job

    def recovery(self) -> ApplyRecovery | None:
        """Find one durable exact-release install, preferring a running job, without starting anything."""
        self._require()
        directory = self._consent_directory()
        if directory is None:
            return None
        selected = None
        try:
            with os.scandir(directory) as entries:
                for index, entry in enumerate(entries):
                    if index >= _MAX_RECOVERY_ENTRIES:
                        raise _Refused("recovery_unavailable")
                    if (match := _CONSENT_NAME.fullmatch(entry.name)) is None:
                        continue
                    job_id = match[1]
                    if (saved := self._saved_consent(job_id, directory)) is None:
                        continue
                    proposal, timestamp = saved
                    job = self._bound_install(proposal)
                    # The durable approval may precede the journal entry.
                    key = job is not None and job.state == RUNNING, timestamp, job_id
                    if selected is None or key > selected[0]:
                        selected = key, proposal
        except (JournalError, OSError):
            raise _Refused("recovery_unavailable") from None
        finally:
            os.close(directory)
        if selected is None:
            return None
        proposal = selected[1]
        return ApplyRecovery(proposal=proposal, status=self.status(proposal.confirmation_id))

    def _check(self, consent: ApplyConsent, operation: Literal["install", "activate"]) -> str:
        self._require()
        job_id = consent.confirmation_id
        got = (consent.plan_digest, consent.bundle_digest, consent.descriptor_sha256)
        if (consent.operation != operation
                or not all(hmac.compare_digest(a.encode(), b.encode()) for a, b in zip(got, self._expected(job_id)))):
            raise _Refused("consent_mismatch")
        return job_id

    def status(self, job_id: str) -> ApplyStatus:
        self._require()
        if not CONFIRMATION_ID.fullmatch(job_id):
            raise _Refused("unknown_job")
        directory = self._consent_directory()
        if directory is None:
            raise _Refused("unknown_job")
        try:
            saved = self._saved_consent(job_id, directory)
        finally:
            os.close(directory)
        if saved is None:
            raise _Refused("unknown_job")
        proposal, _ = saved
        try:
            if self._bound_install(proposal) is None:
                # Consent can precede a job, but an orphaned launch intent means
                # the missing journal is not evidence that nothing was started.
                if os.path.lexists(self.orchestrator._intent(job_id)):
                    raise _Refused("recovery_unavailable")
                return ApplyStatus(
                    confirmation_id=job_id, install=PENDING, installed=False, activation="not_started",
                    activation_reason=None, activated=False, gpu_verification="not_verified",
                    takes_effect="after_controller_restart",
                )
            job = self.orchestrator.refresh(job_id)  # settles from the runner exactly as restart recovery does; never launches
        except (JournalError, OSError):
            raise _Refused("recovery_unavailable") from None
        if (job.plan_hash, job.bundle_digest) != (proposal.plan_digest, proposal.bundle_digest):
            raise _Refused("recovery_unavailable")
        activation_id = self._activation_id(job_id)
        try:
            record = self.activator.record(activation_id)
            if record is not None and (record.get("activation_id") != activation_id or record.get("job_id") != job_id):
                return self._status_result(job_id, job.state, "unknown", "journal_uncertain")
            if record is not None and record["state"] != "unknown":
                try:  # settle both interrupted switches and records whose directory sync was uncertain
                    record = self.activator.recover(activation_id, self.release.inputs)
                except (ActivationBusy, ActivationRefused):
                    if record["state"] in ("active", "failed"):
                        return self._status_result(job_id, job.state, "unknown", "journal_uncertain")
            state, reason = (record["state"], record.get("reason")) if record else ("not_started", None)
            if state == "active" and not self.activator.matches_active(record):
                state, reason = "unknown", "pointer_changed"
        except (ActivationUncertain, OSError, UnsafeFileError, ValueError, KeyError):
            state, reason = "unknown", "journal_uncertain"
        return self._status_result(job_id, job.state, state, reason)

    @staticmethod
    def _status_result(job_id: str, install: str, state: str, reason: str | None) -> ApplyStatus:
        return ApplyStatus(
            confirmation_id=job_id, install=install, installed=install == SUCCEEDED, activation=state,
            activation_reason=reason, activated=state == "active", gpu_verification="not_verified",
            takes_effect="after_controller_restart",
        )

    @property
    def available(self) -> bool:
        return self._available

    def startup(self) -> None:
        if not self._available:
            return
        if self._startup_check is not None:
            self._startup_check()
        self.orchestrator.recover()
        if self._startup_activation is not None:
            try:
                record = self.activator.recover(self._startup_activation, self.release.inputs)
            except ActivationUncertain:
                raise RuntimeError("The managed runtime activation could not be verified.") from None
            if record.get("state") != "active":
                raise RuntimeError("The interrupted managed runtime activation could not be verified.")

    def shutdown(self) -> None:
        # A normal shutdown can stop only children this instance attempted to start.
        # The runner never signals any process inferred from saved evidence.
        for job in sorted(self._started):
            try:
                if self.orchestrator.refresh(job).state == RUNNING:
                    self.orchestrator.cancel(job)
            except (JournalError, OSError):
                pass  # A missing/unconfirmed process remains refused on the next startup.

    # -- writes ------------------------------------------------------------------------------------------------------
    def _record_consent(self, consent: ApplyConsent) -> None:
        body = self._consent_bytes(consent)
        self._consents.mkdir(mode=0o700, exist_ok=True)
        path = self._consents / f"{consent.confirmation_id}.json"
        try:
            with open_worker_file(self._consents, path.name) as stream:
                if stream.read(len(body) + 1) != body:
                    raise _Refused("consent_mismatch")
        except UnsafeFileError:
            # Missing is the only acceptable case; a link/unreadable existing record is never replaced.
            if path.exists() or path.is_symlink():
                raise _Refused("consent_mismatch") from None
            write_new(path, body)
            sync_directory(self._consents)

    def _consent_bytes(self, consent: ApplyConsent) -> bytes:
        # The install journal already binds the plan/bundle. Record the release pin too, so a new
        # descriptor that happens to share a bundle cannot activate an old browser confirmation.
        return (json.dumps({"descriptor_sha256": consent.descriptor_sha256, "bundle_digest": consent.bundle_digest,
                            "plan_digest": consent.plan_digest, "release_name": self.release.release_name},
                           sort_keys=True) + "\n").encode()

    def _other_install_running(self, job_id: str) -> bool:
        # Settle any prior completion even if the original browser closed and stopped polling.
        return any(job.job_id != job_id and job.state == RUNNING for job in self.orchestrator.recover())

    def _apply(self, job_id: str, consent: ApplyConsent) -> ApplyStatus:
        if self._other_install_running(job_id):
            raise _Refused("busy")
        try:
            self._record_consent(consent)
            self._started.add(job_id)
            self.orchestrator.start(Consent(job_id, consent.plan_digest, consent.bundle_digest), self.release.source)
        except LaunchRefused:
            raise _Refused("launch_failed") from None
        except (ConfirmationMismatch, PlanMismatch):
            raise _Refused("consent_mismatch") from None
        except (BundleError, InvalidInput, JournalError, OSError):
            raise _Refused("install_refused") from None
        return self.status(job_id)

    def _activate(self, job_id: str, consent: ApplyConsent) -> ApplyStatus:
        try:
            if self.orchestrator.journal.get(job_id).state != SUCCEEDED:
                raise _Refused("not_installed")
            body = self._consent_bytes(consent)
            try:
                with open_worker_file(self._consents, f"{job_id}.json") as stream:
                    if stream.read(len(body) + 1) != body:
                        raise _Refused("consent_mismatch")
            except UnsafeFileError:
                raise _Refused("consent_mismatch") from None
            self.activator.activate(self._activation_id(job_id), job_id, self.release.release_name, self.release.inputs,
                                    prepare_payload=self._prepare_payload)
        except NotActivatable:
            raise _Refused("not_installed") from None
        except ActivationBusy:
            raise _Refused("busy") from None
        except UnknownJob:
            raise _Refused("unknown_job") from None
        except ActivationUncertain:
            # Do not re-read an apparently successful but possibly unsynced final record here.
            # A later GET or startup rechecks the saved evidence under the activation lock.
            return self._status_result(job_id, SUCCEEDED, "unknown", "journal_uncertain")
        except (ActivationRefused, JournalError, OSError, UnsafeFileError, ValueError):
            raise _Refused("activation_refused") from None
        return self.status(job_id)

    async def _locked(self, work, *args) -> ApplyStatus:
        if self._gate.locked():
            raise _Refused("busy")
        async with self._gate:
            return await run_in_threadpool(work, *args)

    async def apply(self, consent: ApplyConsent) -> ApplyStatus:
        job_id = self._check(consent, "install")
        return await self._locked(self._apply, job_id, consent)

    async def activate(self, consent: ApplyConsent) -> ApplyStatus:
        job_id = self._check(consent, "activate")
        return await self._locked(self._activate, job_id, consent)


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


@runtime_apply_router.get("/recovery", responses=_ERRORS, operation_id="recoverRuntimeInstall")
async def get_recovery(service: Service, response: Response) -> ApplyRecovery | None:
    response.headers["Cache-Control"] = "no-store"
    try:
        return await run_in_threadpool(service.recovery)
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
