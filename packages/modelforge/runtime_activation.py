"""Safe activation of a verified runtime release for #69. Internal: no route, no Browser Apply, no process, no network.

It joins the existing pieces and adds only the pointer switch:
- consent and journal: the install job must be `succeeded` in the orchestrator's journal, with the plan the user saw;
- descriptor: `bind_release` accepts the bundle and payload manifests only as the pair an independently pinned descriptor
  names, and the bundle manifest must be the digest the install consent bound;
- payload: `reconcile_payload_publication` re-verifies `releases/<name>` from disk, once before the work and again
  immediately before the switch, both under the activation lock;
- runtime interface: `load_training_setup` must accept the candidate before the switch and `active` after it.

Layout under the orchestrator's root: `releases/<name>` (the verified payload, which holds exactly its members),
`runtimes/<name>` (symlinks to those members plus `.venv` -> the job's venv: the folder `load_training_setup` reads),
`active` (a relative symlink to `runtimes/<name>`), `activation/` (lock, records, intents) and `payload-intents/`.

The switch is one `os.replace` of a fresh symlink. Before switching, retain a hard link to the previous symlink.
If the synchronous post-check fails, rename that link back so the restored pointer keeps the original inode and
still matches its earlier activation. Do so only while the lock is held and both pointer identities still match.
Nothing mutates the previous runtime, release or venv. Recovery never switches, rolls back or repairs.
"""

import json
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Callable

from modelforge.artifact_store import ArtifactIntegrityError
from modelforge.install_job_journal import SUCCEEDED
from modelforge.install_runner import InstallOrchestrator, NotActivatable
from modelforge.process_lock import try_lock
from modelforge.release_binding import DescriptorError, bind_release
from modelforge.runtime_payload import PayloadError
from modelforge.runtime_payload_reconcile import (
    RELEASE_NAME, PayloadIntent, PayloadIntentLog, reconcile_payload_publication,
)
from modelforge.sft_jobs import load_training_setup
from modelforge.worker_protocol import UnsafeFileError, sync_directory, write_new

ACTIVATION_ID = re.compile(r"^[0-9a-f]{32}$")
TERMINAL = ("active", "failed", "unknown")


class ActivationRefused(Exception):
    """The request was refused before anything was written."""


class ActivationBusy(ActivationRefused):
    """Another activation or recovery holds the lock."""


@dataclass(frozen=True)
class ReleaseInputs:
    """What the release authority supplies. `descriptor_pin` must come from outside every other value here."""

    descriptor: bytes
    descriptor_pin: str
    bundle_manifest: bytes
    payload_manifest: bytes


def _switch(temporary: Path, active: Path) -> None:
    os.replace(temporary, active)  # the one mutation of the live pointer


class RuntimeActivator:
    def __init__(self, orchestrator: InstallOrchestrator) -> None:
        self.orchestrator = orchestrator
        self.root = orchestrator.root  # already resolved by the orchestrator
        self.active = self.root / "active"
        self.releases, self.runtimes = self.root / "releases", self.root / "runtimes"
        self.state = self.root / "activation"
        for folder in (self.releases, self.runtimes, self.state):
            folder.mkdir(mode=0o700, exist_ok=True)
        self.log = PayloadIntentLog(self.root / "payload-intents")

    # -- storage -------------------------------------------------------------------------------------------------
    def _record_path(self, activation_id: str) -> Path:
        return self.state / f"{activation_id}.json"

    def _intent_path(self, activation_id: str) -> Path:
        return self.state / f"{activation_id}.intent"

    def _save(self, record: dict) -> dict:
        path = self._record_path(record["activation_id"])
        draft = path.with_name(path.name + ".tmp")
        descriptor = os.open(draft, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write((json.dumps(record, sort_keys=True) + "\n").encode())
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(draft, path)
        sync_directory(self.state)
        return record

    def record(self, activation_id: str) -> dict | None:
        try:
            return json.loads(self._record_path(activation_id).read_text())
        except FileNotFoundError:
            return None

    def pointer(self) -> tuple[str | None, int | None]:
        return self._pointer_at(self.active)

    @staticmethod
    def _pointer_at(path: Path) -> tuple[str | None, int | None]:
        try:
            return os.readlink(path), path.lstat().st_ino
        except FileNotFoundError:
            return None, None

    def _lock(self) -> int:
        descriptor = try_lock(self.state / "activation.lock")
        if descriptor is None:
            raise ActivationBusy("another activation holds the lock")
        return descriptor

    # -- activation ----------------------------------------------------------------------------------------------
    def activate(self, activation_id: str, job_id: str, release_name: str, inputs: ReleaseInputs, *,
                 prepare_payload: Callable[[], None] | None = None) -> dict:
        """Returns the settled record: `active` or `failed(reason)`. Raises ActivationRefused/NotActivatable first."""
        if not isinstance(activation_id, str) or not ACTIVATION_ID.fullmatch(activation_id):
            raise ActivationRefused("activation ID must be 32 lowercase hex characters")
        if not isinstance(release_name, str) or not RELEASE_NAME.fullmatch(release_name):
            raise ActivationRefused("release name is not acceptable")
        lock = self._lock()
        rollback: Path | None = None
        saved_identity: tuple[str | None, int | None] | None = None
        try:
            if (existing := self.record(activation_id)) is not None:
                return existing  # replay: at most once, nothing re-run
            job = self.orchestrator.journal.get(job_id)  # UnknownJob / InvalidInput before any write
            if job.state != SUCCEEDED:
                raise NotActivatable(f"job {job_id} is {job.state}, not succeeded")
            plan, digest = self.orchestrator.plan_for(job_id)
            if job.plan_hash != digest:
                raise NotActivatable("the job's consented plan is not the plan this machine would run")
            venv = Path(plan.venv)
            before_target, before_inode = self.pointer()
            base = {
                "activation_id": activation_id, "job_id": job_id, "release_name": release_name,
                "from_target": before_target, "from_inode": before_inode, "to_target": f"runtimes/{release_name}",
            }
            self._save({**base, "state": "verifying"})

            def failed(reason: str) -> dict:
                return self._save({**base, "state": "failed", "reason": reason})

            try:
                bound = bind_release(inputs.descriptor, inputs.descriptor_pin, inputs.bundle_manifest, inputs.payload_manifest)
            except DescriptorError:
                return failed("descriptor")
            base["descriptor_sha256"] = bound.descriptor_sha256
            if bound.bundle_manifest_sha256 != job.bundle_digest:
                return failed("bundle_not_consented")

            def reconcile():
                self.log.record(PayloadIntent(activation_id, release_name, bound.payload_manifest_sha256, bound.bundle_manifest_sha256))
                return reconcile_payload_publication(
                    self.log, activation_id, inputs.payload_manifest, bound.payload_manifest_sha256,
                    bound.bundle_manifest_sha256, self.releases,
                )

            if prepare_payload is not None:
                try:
                    prepare_payload()
                except (ArtifactIntegrityError, PayloadError, UnsafeFileError, OSError):
                    return failed("payload_unavailable")
            first = reconcile()
            if not first.verified:
                return failed(f"payload_{first.state}")
            candidate = self.runtimes / release_name
            try:
                self._assemble(candidate, self.releases / release_name, venv)
                load_training_setup(candidate)
            except (RuntimeError, OSError, FileExistsError):
                return failed("runtime_unusable")
            if not reconcile().verified:  # inside the lock, right before the rename
                return failed("candidate_changed")
            if self.pointer() != (before_target, before_inode):
                return self._save({**base, "state": "unknown", "reason": "pointer_changed"})
            if before_target is not None:
                rollback = self.root / f".active.rollback.{activation_id}"
                try:
                    # Hard-link the symlink itself, never its target. A recreated symlink would invalidate
                    # the previous release's persisted activation intent even if its pathname is identical.
                    os.link(self.active, rollback, follow_symlinks=False)
                    saved_identity = self._pointer_at(rollback)
                    if saved_identity != (before_target, before_inode):
                        return self._save({**base, "state": "unknown", "reason": "pointer_changed"})
                    sync_directory(self.root)
                except (OSError, NotImplementedError):
                    return failed("rollback_pointer_unavailable")
            temporary = self.root / f".active.tmp.{activation_id}"
            os.symlink(base["to_target"], temporary)
            installed_pointer = (base["to_target"], os.lstat(temporary).st_ino)
            write_new(self._intent_path(activation_id), json.dumps({**base, "to_inode": installed_pointer[1]}, sort_keys=True).encode())
            self._save({**base, "state": "switching"})
            if self.pointer() != (before_target, before_inode):
                return self._save({**base, "state": "unknown", "reason": "pointer_changed"})
            try:
                _switch(temporary, self.active)
            except OSError:
                if self.pointer() == (before_target, before_inode):
                    return failed("switch_failed")
                return self._save({**base, "state": "unknown", "reason": "switch_uncertain"})
            try:
                sync_directory(self.root)
                load_training_setup(self.active)
            except (RuntimeError, OSError):
                if self.pointer() != installed_pointer:
                    return self._save({**base, "state": "unknown", "reason": "pointer_changed"})
                try:
                    if before_target is None:
                        self.active.unlink()
                    else:
                        if rollback is None or self._pointer_at(rollback) != (before_target, before_inode):
                            return self._save({**base, "state": "unknown", "reason": "rollback_failed"})
                        if self.pointer() != installed_pointer:
                            return self._save({**base, "state": "unknown", "reason": "pointer_changed"})
                        _switch(rollback, self.active)
                    sync_directory(self.root)
                except OSError:
                    return self._save({**base, "state": "unknown", "reason": "rollback_failed"})
                if self.pointer() != (before_target, before_inode):
                    return self._save({**base, "state": "unknown", "reason": "pointer_changed"})
                return failed("post_switch_rolled_back")
            if self.pointer() != installed_pointer:
                return self._save({**base, "state": "unknown", "reason": "pointer_changed"})
            return self._save({**base, "state": "active"})
        finally:
            try:
                # Discard only the link we created, not a replacement put there by another writer.
                if rollback is not None and saved_identity is not None and self._pointer_at(rollback) == saved_identity:
                    rollback.unlink()
                    sync_directory(self.root)
            except OSError:
                pass  # A leftover private backup must not change the outcome of the pointer operation.
            finally:
                os.close(lock)

    def _assemble(self, candidate: Path, release: Path, venv: Path) -> None:
        """Symlinks only, into a draft that is renamed into place. Never touches `releases/` or the venv."""
        if os.path.lexists(candidate):
            raise FileExistsError("a runtime folder with this name already exists")
        draft = candidate.with_name(f".{candidate.name}.draft")
        shutil.rmtree(draft, ignore_errors=True)  # our own abandoned draft only
        draft.mkdir(mode=0o700)
        for name in sorted(os.listdir(release)):
            os.symlink(release / name, draft / name)
        os.symlink(venv, draft / ".venv")
        sync_directory(draft)
        os.rename(draft, candidate)
        sync_directory(self.runtimes)

    # -- recovery ------------------------------------------------------------------------------------------------
    def recover(self, activation_id: str, inputs: ReleaseInputs | None = None) -> dict:
        """Settle an interrupted activation from durable state. `inputs` are needed only to confirm a completed switch."""
        if not isinstance(activation_id, str) or not ACTIVATION_ID.fullmatch(activation_id):
            raise ActivationRefused("activation ID must be 32 lowercase hex characters")
        lock = self._lock()
        try:
            record = self.record(activation_id)
            if record is None:
                raise ActivationRefused("no such activation")
            if record["state"] in TERMINAL:
                return record
            try:
                intent = json.loads(self._intent_path(activation_id).read_text())
            except FileNotFoundError:
                return self._save({**record, "state": "failed", "reason": "interrupted"})  # never reached the switch
            target, inode = self.pointer()
            if (target, inode) == (intent["from_target"], intent["from_inode"]):
                return self._save({**record, "state": "failed", "reason": "not_switched"})
            if (target, inode) != (intent["to_target"], intent["to_inode"]):
                return self._save({**record, "state": "unknown", "reason": "pointer_changed"})
            if inputs is None:
                return record  # switched, but nothing trusted to confirm it with; leave it for a call that has them
            try:
                bound = bind_release(inputs.descriptor, inputs.descriptor_pin, inputs.bundle_manifest, inputs.payload_manifest)
            except DescriptorError:
                return self._save({**record, "state": "unknown", "reason": "descriptor"})
            if bound.descriptor_sha256 != record.get("descriptor_sha256"):
                return self._save({**record, "state": "unknown", "reason": "descriptor"})
            state = reconcile_payload_publication(
                self.log, activation_id, inputs.payload_manifest, bound.payload_manifest_sha256,
                bound.bundle_manifest_sha256, self.releases,
            ).state
            if state != "verified":
                return self._save({**record, "state": "unknown", "reason": f"payload_{state}"})
            try:
                load_training_setup(self.active)
            except (RuntimeError, OSError):
                return self._save({**record, "state": "unknown", "reason": "post_switch_check"})
            return self._save({**record, "state": "active"})
        finally:
            os.close(lock)
