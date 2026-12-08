"""Consent-to-verified-bundle install orchestration for #69. Internal; driven only by a caller-supplied runner.

This composes `release_bundle` preparation with `InstallJobJournal`. It starts no process itself: the caller passes an
`InstallRunner` (tests pass a fake), and nothing here imports a process, socket or network API. It has no route, no UI
and no activation. Nothing outside the per-job root is written.

Rules it enforces:
- Consent binds three values: the confirmation ID, the digest of the exact plan the user saw, and the trusted digest of
  `release-bundle.json`. The plan is recomputed from the per-job root and compared before anything is written.
- Each job has a private root `runs/<job_id>` that holds the staged bundle, venv, uv cache and uv Python. The runner is
  refused any plan whose paths leave that root, so the active runtime is never a target.
- A launch is at most once per job. An `intent` marker is written before the job is marked running and before the
  runner is called. Replay and restart never launch; recovery only reads the runner and settles the journal.
- Cancel of a running job ends only after the runner confirms the process is gone.
- Only a succeeded job (a confirmed exit 0) yields an environment path. Failed and cancelled jobs never do.

Layout under a caller-owned root: `journal/` (the identity journal), `runs/<id>/` (per-job root), `records/<id>.intent`
and `records/<id>.events` (private, 0600). Evidence holds states, phases and exit codes, never argv, env or paths.
"""

import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from modelforge.install_job_journal import (
    CANCELLED, CONFIRMATION_ID, FAILED, JOBS, PENDING, RUNNING, SHA256_HEX, SUCCEEDED, TERMINAL, IllegalTransition, InstallJob,
    ConfirmationMismatch, InstallJobJournal, InvalidInput, JournalError, UnknownJob,
)
from modelforge.process_lock import wait_for_lock
from modelforge.release_bundle import BundleError, InstallerPlan, _prepare_verified_bundle, installer_plan
from modelforge.worker_protocol import sync_directory, write_new

LOCK = "orchestrator.lock"
LOCK_WAIT_SECONDS = 10.0
RUN_STATES = ("running", "exited", "absent", "unknown")


class RunnerError(JournalError):
    """Base class for orchestration refusals that aren't journal refusals."""


class PlanMismatch(RunnerError):
    """The consent's plan digest isn't the plan this machine would run."""


class CancelUnconfirmed(RunnerError):
    """The runner could not confirm the process stopped, so the job stays running."""


class NotActivatable(RunnerError):
    """Only a succeeded job has an environment to hand on."""


class LaunchRefused(RunnerError):
    """The runner failed or the plan left the job root; the job was settled, never relaunched."""


@dataclass(frozen=True)
class RunnerStatus:
    """What a runner can truthfully say about one job's process.

    `absent` means confirmed no process (never started, or gone with no exit status). `unknown` means it can't tell,
    and the orchestrator then changes nothing.
    """

    kind: str
    exit_code: int | None = None
    phase: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in RUN_STATES or (self.kind == "exited") != (self.exit_code is not None):
            raise ValueError("an exit code goes with, and only with, kind 'exited'")


class InstallRunner(Protocol):
    def start(self, job_id: str, plan: InstallerPlan) -> None: ...
    def poll(self, job_id: str) -> RunnerStatus: ...
    def stop(self, job_id: str) -> RunnerStatus:
        """Ask the process to end, then report its status after the attempt."""


@dataclass(frozen=True)
class Consent:
    confirmation_id: str  # also the job ID
    plan_digest: str  # digest of the plan the user was shown, from `plan_digest`
    bundle_digest: str  # trusted sha256 of release-bundle.json, from a channel separate from the bundle


def plan_digest(plan: InstallerPlan) -> str:
    body = {
        "argv": list(plan.argv), "env": dict(sorted(plan.env.items())), "venv": plan.venv, "uv_cache": plan.uv_cache,
        "python_dir": plan.python_dir, "staged_bundle": plan.staged_bundle,
    }
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def _inside(root: Path, value: str) -> bool:
    path = Path(value)
    return path.is_absolute() and path != root and root in path.parents


def _plan_confined(plan: InstallerPlan, root: Path) -> bool:
    paths = [plan.venv, plan.uv_cache, plan.python_dir, plan.staged_bundle, *(v for k, v in plan.env.items() if k != "PATH" and v.startswith("/"))]
    return all(_inside(root, p) for p in paths) and plan.argv[plan.argv.index("--project") + 1] == plan.staged_bundle


class InstallOrchestrator:
    def __init__(self, root: Path, runner: InstallRunner, uv: Path, *, trusted_bundle_digest: str) -> None:
        if not isinstance(trusted_bundle_digest, str) or not SHA256_HEX.fullmatch(trusted_bundle_digest):
            raise InvalidInput("invalid configured bundle digest")
        self._trusted_bundle_digest = trusted_bundle_digest
        self.root = Path(root)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.root = self.root.resolve(strict=True)  # the per-job roots must sit at their resolved paths
        self.runner, self.uv = runner, Path(uv)
        self.journal = InstallJobJournal(self.root / "journal")
        self._runs, self._records = self.root / "runs", self.root / "records"
        for folder in (self._runs, self._records):
            folder.mkdir(mode=0o700, exist_ok=True)

    # -- storage -----------------------------------------------------------------------------------------------
    def _job_root(self, job_id: str) -> Path:
        return self._runs / job_id

    def _intent(self, job_id: str) -> Path:
        return self._records / f"{job_id}.intent"

    def _events(self, job_id: str) -> Path:
        return self._records / f"{job_id}.events"

    def _locked(self):
        orchestrator = self

        class _Hold:
            def __enter__(self) -> None:
                self.descriptor = wait_for_lock(orchestrator.root / LOCK, LOCK_WAIT_SECONDS)
                if self.descriptor is None:
                    raise RunnerError("the install orchestrator is busy")

            def __exit__(self, *exc) -> None:
                os.close(self.descriptor)

        return _Hold()

    def _record(self, job_id: str, kind: str, **fields) -> None:
        line = (json.dumps({"event": kind, **fields}, sort_keys=True) + "\n").encode()
        descriptor = os.open(self._events(job_id), os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
        with os.fdopen(descriptor, "ab") as stream:
            stream.write(line)
            stream.flush()
            os.fsync(stream.fileno())

    def evidence(self, job_id: str) -> list[dict]:
        """Progress and decisions for one job, oldest first. Reads only."""
        self.journal.get(job_id)  # validates the ID and that the job exists
        try:
            return [json.loads(line) for line in self._events(job_id).read_text().splitlines()]
        except FileNotFoundError:
            return []

    def _clear(self, job_id: str) -> Path:
        """Recreate the job root empty. Only called while no launch intent exists, so nothing can be running in it."""
        root = self._job_root(job_id)
        if root.is_symlink():
            raise RunnerError("the job root is a link")
        if root.exists():
            shutil.rmtree(root)
        root.mkdir(mode=0o700)
        return root

    # -- operations --------------------------------------------------------------------------------------------
    def plan_for(self, job_id: str) -> tuple[InstallerPlan, str]:
        """The plan a consent for this ID would bind, and its digest. Pure: this is what the user is shown."""
        plan = installer_plan(self.uv, self._job_root(job_id))
        return plan, plan_digest(plan)

    def start(self, consent: Consent, source: Path) -> InstallJob:
        """Consent, verify and launch at most once. Replay of any known ID returns its record and launches nothing."""
        job_id = consent.confirmation_id
        plan, digest = self.plan_for(job_id) if _valid_id(job_id) else (None, None)
        if plan is None:
            raise InvalidInput("job ID must be 32 lowercase hex characters")
        if consent.plan_digest != digest:
            raise PlanMismatch("the consent was given for a different plan")
        with self._locked():
            try:
                existing = self.journal.get(job_id)
            except UnknownJob:
                existing = None
            if existing is not None and (existing.plan_hash, existing.bundle_digest) != (digest, consent.bundle_digest):
                raise ConfirmationMismatch("confirmation is already bound to a different plan or bundle")
            if consent.bundle_digest != self._trusted_bundle_digest:
                raise BundleError("the consent does not name the configured trusted bundle")
            job = self.journal.confirm(job_id, consent.plan_digest, consent.bundle_digest)
            if job.state != PENDING or self._intent(job_id).exists():
                return self._settle(job)  # replay or interrupted: read-only reconciliation, never a launch
            root = self._clear(job_id)
            try:
                prepared = _prepare_verified_bundle(
                    Path(source), trusted_manifest_sha256=consent.bundle_digest, scratch_root=root, uv=self.uv,
                )
            except (BundleError, OSError) as error:
                shutil.rmtree(root, ignore_errors=True)
                self._record(job_id, "bundle_refused", error=type(error).__name__)
                raise
            if prepared.plan != plan or not _plan_confined(prepared.plan, root):
                shutil.rmtree(root, ignore_errors=True)
                self._record(job_id, "plan_refused")
                raise PlanMismatch("the prepared plan is not the consented plan inside the job root")
            write_new(self._intent(job_id), b"launch intent\n")  # before running and before the runner: at most one launch
            sync_directory(self._records)
            self._record(job_id, "prepared", plan_digest=digest, bundle_digest=consent.bundle_digest)
            job = self.journal.transition(job_id, RUNNING)
            try:
                self.runner.start(job_id, prepared.plan)
            except Exception as error:
                self._record(job_id, "launch_error", error=type(error).__name__)
                self._settle(job)  # never retried: poll decides, `unknown` keeps it running for a human
                raise LaunchRefused("the runner failed to start; the job was settled and will not be relaunched") from error
            self._record(job_id, "launched")
            return job

    def refresh(self, job_id: str) -> InstallJob:
        """Poll the runner once and settle the journal. Same path restart recovery uses."""
        with self._locked():
            return self._settle(self.journal.get(job_id))

    def recover(self) -> list[InstallJob]:
        """After a restart: settle every known job from the runner's answer. Launches nothing, whatever the state."""
        ids = sorted(p.stem for p in (self.journal.root / JOBS).glob("*.json"))
        with self._locked():
            return [self._settle(self.journal.get(job_id)) for job_id in ids]

    def _settle(self, job: InstallJob) -> InstallJob:
        job_id = job.job_id
        if job.state in TERMINAL:
            return job
        if job.state == PENDING:
            if not self._intent(job_id).exists():
                return job  # consented, never prepared or launched; only a new start() with the source can go on
            # Intent without running: the process is only started after the running mark, so none exists.
            self._record(job_id, "interrupted_before_launch")
            self.journal.transition(job_id, RUNNING)
            return self.journal.transition(job_id, FAILED)
        status = self.runner.poll(job_id)
        if status.kind == "running":
            if status.phase:
                self._phase(job_id, status.phase)
            return job
        if status.kind == "unknown":
            self._record(job_id, "unconfirmed")  # can't tell: change nothing, never relaunch
            return job
        if status.kind == "absent":
            self._record(job_id, "lost", reason="no process and no exit status")
            return self.journal.transition(job_id, FAILED)
        self._record(job_id, "exited", exit_code=status.exit_code)
        return self.journal.transition(job_id, SUCCEEDED if status.exit_code == 0 else FAILED)

    def _phase(self, job_id: str, phase: str) -> None:
        events = [e for e in self.evidence(job_id) if e["event"] == "progress"]
        if not events or events[-1]["phase"] != phase:
            self._record(job_id, "progress", phase=phase)

    def cancel(self, job_id: str) -> InstallJob:
        """Pending cancels at once. Running cancels only once the runner confirms no process is left."""
        with self._locked():
            job = self.journal.get(job_id)
            if job.state == CANCELLED:
                return job
            if job.state == PENDING and not self._intent(job_id).exists():
                self._record(job_id, "cancelled", before_launch=True)
                return self.journal.cancel(job_id)
            job = self._settle(job)  # interrupted-before-launch pends become failed here
            if job.state in TERMINAL:
                if job.state != CANCELLED:
                    raise IllegalTransition(f"job {job_id} already finished as {job.state}")
                return job
            status = self.runner.stop(job_id)
            if status.kind in ("running", "unknown"):
                self._record(job_id, "cancel_unconfirmed")
                raise CancelUnconfirmed("the runner did not confirm the install stopped; the job is still running")
            if status.kind == "exited" and status.exit_code == 0:
                self._record(job_id, "exited", exit_code=0, during_cancel=True)
                return self.journal.transition(job_id, SUCCEEDED)  # it finished before the stop landed
            self._record(job_id, "cancelled", confirmed=status.kind, exit_code=status.exit_code)
            return self.journal.transition(job_id, CANCELLED)

    def installed_environment(self, job_id: str) -> Path:
        """The venv of a succeeded job. Raises for every other state. This is data only; nothing is activated."""
        job = self.journal.get(job_id)
        if job.state != SUCCEEDED:
            raise NotActivatable(f"job {job_id} is {job.state}, not succeeded")
        return Path(self.plan_for(job_id)[0].venv)


def _valid_id(job_id: object) -> bool:
    return isinstance(job_id, str) and bool(CONFIRMATION_ID.fullmatch(job_id))
