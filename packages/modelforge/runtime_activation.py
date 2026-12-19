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
import stat
from dataclasses import dataclass
from pathlib import Path
from tempfile import mkstemp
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
_MAX_RECORD = 16 * 1024


class ActivationRefused(Exception):
    """The request was refused before anything was written."""


class ActivationUncertain(Exception):
    """The pointer or a terminal record may have changed, but durability is not established."""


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


def read_activation_document(path: Path) -> dict:
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        with os.fdopen(os.open(path.name, flags, dir_fd=directory), "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise UnsafeFileError("activation document is not a regular file")
            raw = stream.read(_MAX_RECORD + 1)
    finally:
        os.close(directory)
    if len(raw) > _MAX_RECORD:
        raise ValueError("activation document is too large")

    def unique(items):
        values = dict(items)
        if len(values) != len(items):
            raise ValueError("activation document repeats a field")
        return values

    value = json.loads(raw, object_pairs_hook=unique)
    if not isinstance(value, dict):
        raise ValueError("activation document is invalid")
    return value


def matches_activation_pointer(record: dict, intent: dict, pointer: tuple[str | None, int | None]) -> bool:
    """The launcher, recovery and status all require the same immutable switch identity."""
    name = record.get("release_name")
    if not isinstance(name, str) or not RELEASE_NAME.fullmatch(name):
        return False
    keys = ("activation_id", "job_id", "release_name", "descriptor_sha256", "to_target", "from_target", "from_inode")
    inode = intent.get("to_inode")
    return (
        all(key in record and record[key] == intent.get(key) for key in keys)
        and type(inode) is int and inode > 0
        and pointer == (record["to_target"], inode) and pointer[0] == f"runtimes/{name}"
    )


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
        descriptor, name = mkstemp(prefix=f".{path.name}.", dir=self.state)
        draft = Path(name)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write((json.dumps(record, sort_keys=True) + "\n").encode())
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(draft, path)
            sync_directory(self.state)
        finally:
            draft.unlink(missing_ok=True)
        return record

    def record(self, activation_id: str) -> dict | None:
        try:
            return read_activation_document(self._record_path(activation_id))
        except FileNotFoundError:
            return None

    def matches_active(self, record: dict) -> bool:
        try:
            activation_id = record["activation_id"]
            if not isinstance(activation_id, str) or not ACTIVATION_ID.fullmatch(activation_id):
                return False
            return matches_activation_pointer(record, read_activation_document(self._intent_path(activation_id)),
                                              self.pointer())
        except (KeyError, OSError, UnsafeFileError, ValueError):
            return False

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
        rollback = self.root / f".active.rollback.{activation_id}"
        temporary = self.root / f".active.tmp.{activation_id}"
        installed_pointer = None
        candidate = self.runtimes / release_name
        candidate_identity: tuple[int, int, int] | None = None
        settled: dict | None = None
        switch_attempted = False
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

            def settle(state: str, reason: str | None = None) -> dict:
                nonlocal settled
                settled = self._save({**base, "state": state, **({"reason": reason} if reason else {})})
                return settled

            def failed(reason: str) -> dict:
                return settle("failed", reason)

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
            try:
                candidate.mkdir(mode=0o700)
                info = candidate.lstat()
                try:
                    self._populate(candidate, self.releases / release_name, venv)
                finally:
                    made = candidate.lstat()
                    if (made.st_dev, made.st_ino) == (info.st_dev, info.st_ino):
                        candidate_identity = made.st_dev, made.st_ino, made.st_ctime_ns
                load_training_setup(candidate)
            except (RuntimeError, OSError, FileExistsError):
                return failed("runtime_unusable")
            if not reconcile().verified:  # inside the lock, right before the rename
                return failed("candidate_changed")
            if self.pointer() != (before_target, before_inode):
                return settle("unknown", "pointer_changed")
            if before_target is not None:
                try:
                    # Hard-link the symlink itself, never its target. A recreated symlink would invalidate
                    # the previous release's persisted activation intent even if its pathname is identical.
                    os.link(self.active, rollback, follow_symlinks=False)
                    base["rollback_saved"] = True
                    if self._pointer_at(rollback) != (before_target, before_inode):
                        return settle("unknown", "pointer_changed")
                    sync_directory(self.root)
                except (OSError, NotImplementedError):
                    return failed("rollback_pointer_unavailable")
            os.symlink(base["to_target"], temporary)
            installed_pointer = (base["to_target"], os.lstat(temporary).st_ino)
            write_new(self._intent_path(activation_id), json.dumps({**base, "to_inode": installed_pointer[1]}, sort_keys=True).encode())
            self._save({**base, "state": "switching"})
            if self.pointer() != (before_target, before_inode):
                return settle("unknown", "pointer_changed")
            switch_attempted = True
            try:
                _switch(temporary, self.active)
            except OSError:
                if self.pointer() == (before_target, before_inode):
                    return failed("switch_failed")
                return settle("unknown", "switch_uncertain")
            try:
                sync_directory(self.root)
                load_training_setup(self.active)
            except (RuntimeError, OSError):
                if self.pointer() != installed_pointer:
                    return settle("unknown", "pointer_changed")
                # Persist the decision not to adopt this candidate before attempting a rollback.
                self._save({**base, "state": "switching", "reason": "rollback_pending"})
                try:
                    if before_target is None:
                        self.active.unlink()
                    else:
                        if self._pointer_at(rollback) != (before_target, before_inode):
                            return settle("unknown", "rollback_failed")
                        restore = rollback.with_name(rollback.name + ".restore")
                        os.link(rollback, restore, follow_symlinks=False)
                        try:
                            if self.pointer() != installed_pointer or self._pointer_at(restore) != (before_target, before_inode):
                                return settle("unknown", "pointer_changed")
                            _switch(restore, self.active)
                        finally:
                            self._discard_link(restore, (before_target, before_inode))
                    sync_directory(self.root)
                except OSError:
                    return settle("unknown", "rollback_failed")
                if self.pointer() != (before_target, before_inode):
                    return settle("unknown", "pointer_changed")
                return failed("post_switch_rolled_back")
            if self.pointer() != installed_pointer:
                return settle("unknown", "pointer_changed")
            return settle("active")
        except OSError as error:
            if switch_attempted:
                raise ActivationUncertain("activation durability could not be established") from error
            raise
        finally:
            try:
                if settled is not None:
                    self._cleanup_settled(settled, installed_pointer, candidate_identity=candidate_identity)
            finally:
                os.close(lock)

    def _discard_link(self, path: Path, expected: tuple[str | None, int | None] | None) -> None:
        try:
            if expected is not None and expected[0] is not None and self._pointer_at(path) == expected:
                path.unlink()
                sync_directory(self.root)
        except OSError:
            pass  # Keep unexpected or unremovable private evidence.

    def _cleanup_settled(
        self, record: dict, installed_pointer: tuple[str | None, int | None] | None,
        *, candidate_identity: tuple[int, int, int] | None = None,
    ) -> None:
        try:
            before = record["from_target"], record["from_inode"]
            current = self.pointer()
            state = record["state"]
            if not (state == "active" and installed_pointer is not None and current == installed_pointer
                    or state == "failed" and current == before):
                return
            identity, release = record["activation_id"], record["release_name"]
            if not ACTIVATION_ID.fullmatch(identity) or not RELEASE_NAME.fullmatch(release):
                return
            if record.get("rollback_saved") is True:
                self._discard_link(self.root / f".active.rollback.{identity}", before)
            self._discard_link(self.root / f".active.tmp.{identity}", installed_pointer)
            # Only the current invocation owns the reservation. A later read/restart may
            # observe a reused name or inode and must not remove any candidate tree.
            if state == "failed" and candidate_identity is not None and current[0] != record["to_target"]:
                candidate = self.runtimes / release
                info = candidate.lstat()
                if (self.pointer() == before and stat.S_ISDIR(info.st_mode)
                        and (info.st_dev, info.st_ino, info.st_ctime_ns) == candidate_identity):
                    shutil.rmtree(candidate)
                    sync_directory(self.runtimes)
        except OSError:
            pass  # Cleanup is not part of the already-durable activation outcome.

    def _populate(self, candidate: Path, release: Path, venv: Path) -> None:
        # The caller reserves this private name with mkdir (no replacement). It is never
        # visible via the active pointer until all links and verification are complete.
        for name in sorted(os.listdir(release)):
            os.symlink(release / name, candidate / name)
        os.symlink(venv, candidate / ".venv")
        sync_directory(candidate)
        sync_directory(self.runtimes)

    def _assemble(self, candidate: Path, release: Path, venv: Path) -> None:
        candidate.mkdir(mode=0o700)
        self._populate(candidate, release, venv)

    # -- recovery ------------------------------------------------------------------------------------------------
    def recover(self, activation_id: str, inputs: ReleaseInputs | None = None) -> dict:
        """Reconcile existing evidence under the lock. Never switch or roll back the pointer."""
        if not isinstance(activation_id, str) or not ACTIVATION_ID.fullmatch(activation_id):
            raise ActivationRefused("activation ID must be 32 lowercase hex characters")
        lock = self._lock()
        try:
            record = self.record(activation_id)
            if record is None:
                raise ActivationRefused("no such activation")
            if record.get("activation_id") != activation_id:
                raise ActivationUncertain("activation record does not name the expected attempt")
            if record["state"] == "unknown":
                return record  # A rollback or verification already failed: preserve owner's evidence.
            pointer = self.pointer()
            try:
                intent = read_activation_document(self._intent_path(activation_id))
            except FileNotFoundError:
                intent = None
            installed = None
            if intent is not None:
                expected = intent.get("to_target"), intent.get("to_inode")
                if matches_activation_pointer(record, intent, expected):
                    installed = expected
            before = record["from_target"], record["from_inode"]
            if record["state"] in ("active", "failed"):
                # A prior save may have replaced the record but failed to sync its directory.
                if record["state"] == "active":
                    if intent is None or not matches_activation_pointer(record, intent, pointer):
                        return {**record, "state": "unknown", "reason": "pointer_changed"}
                elif pointer != before:
                    return record  # Historical failure, no cleanup from a changed pointer.
                sync_directory(self.root)
                sync_directory(self.state)
                self._cleanup_settled(record, installed)
                return record

            def settle(state: str, reason: str | None = None) -> dict:
                value = {key: item for key, item in record.items() if key != "reason"}
                settled = self._save({**value, "state": state, **({"reason": reason} if reason else {})})
                self._cleanup_settled(settled, installed)
                return settled

            if pointer == before:
                sync_directory(self.root)
                return settle("failed", "not_switched" if intent is not None else "interrupted")
            if record.get("reason") == "rollback_pending":
                return settle("unknown", "rollback_failed")
            if intent is None or not matches_activation_pointer(record, intent, pointer):
                return settle("unknown", "pointer_changed")
            if inputs is None:
                return record
            try:
                bound = bind_release(inputs.descriptor, inputs.descriptor_pin, inputs.bundle_manifest, inputs.payload_manifest)
            except DescriptorError:
                return settle("unknown", "descriptor")
            if bound.descriptor_sha256 != record.get("descriptor_sha256"):
                return settle("unknown", "descriptor")
            state = reconcile_payload_publication(
                self.log, activation_id, inputs.payload_manifest, bound.payload_manifest_sha256,
                bound.bundle_manifest_sha256, self.releases,
            ).state
            if state != "verified":
                return settle("unknown", f"payload_{state}")
            try:
                load_training_setup(self.active)
            except (RuntimeError, OSError):
                return settle("unknown", "post_switch_check")
            sync_directory(self.root)
            if self.pointer() != pointer:
                return settle("unknown", "pointer_changed")
            return settle("active")
        except (OSError, UnsafeFileError, ValueError, KeyError) as error:
            raise ActivationUncertain("activation journal or pointer could not be verified") from error
        finally:
            os.close(lock)
