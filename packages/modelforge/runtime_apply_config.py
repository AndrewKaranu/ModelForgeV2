"""Supply Browser Apply from explicit, independently pinned operator configuration.

No paths or trust values come from HTTP. Reading the configuration and selecting
an active runtime are read-only; payload publication happens only on activation.
"""

import hashlib
import json
import os
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import islice
from pathlib import Path, PurePosixPath

from .dataset_contracts import ArtifactRef
from .install_job_journal import CONFIRMATION_ID, SUCCEEDED, JournalError, _decode
from .install_runner import InstallOrchestrator, plan_digest
from .release_binding import (
    MAX_BUNDLE_MANIFEST_BYTES, MAX_DESCRIPTOR_BYTES, MAX_PAYLOAD_MANIFEST_BYTES,
    BoundRelease, DescriptorError, _load, bind_release,
)
from .release_bundle import BUNDLE_MANIFEST, installer_plan, verify_bundle
from .runtime_activation import ACTIVATION_ID, ReleaseInputs, matches_activation_pointer, read_activation_document
from .runtime_apply_api import RuntimeApplyService, TrustedRelease, activation_id_for
from .runtime_payload import (
    DestinationExistsError, PayloadError, _parse_manifest, materialize_runtime_payload, recover_runtime_payload,
)
from .runtime_payload_reconcile import RELEASE_NAME
from .runtime_launch import RuntimeConfigError
from .uv_install_process import UvInstallProcessRunner
from .worker_protocol import UnsafeFileError, open_worker_file

STATE_DIR = "runtime-apply"
_MAX_CONFIG = 16 * 1024
_MAX_ACTIVATIONS = 512
_FIELDS = {"schema", "name", "bundle", "descriptor", "payload_manifest", "payload_members", "uv"}


def _regular(path: Path, limit: int) -> bytes:
    with open_worker_file(path.parent, path.name) as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise RuntimeConfigError("A runtime configuration document is too large.")
    return raw


def _source(value: object, *, directory: bool) -> Path:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise RuntimeConfigError("Use absolute local paths in the runtime installer configuration.")
    path = Path(value)
    if not path.is_absolute() or path.resolve(strict=True) != path:
        raise RuntimeConfigError("Use resolved absolute paths, not symbolic links, in the runtime installer configuration.")
    if not (path.is_dir() if directory else path.is_file()):
        raise RuntimeConfigError("A configured runtime installer input is not the required file or directory.")
    return path


def _check_state_root(root: Path) -> None:
    info = root.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o077:
        raise RuntimeConfigError("The managed runtime folder must be private to the controller's user.")


class _MemberSource:
    """Read-only adapter for the existing digest-verifying payload publisher."""

    def __init__(self, folder: Path, members: Mapping[str, ArtifactRef]):
        self.folder = folder
        self.by_ref = {(ref.sha256, ref.size_bytes): name for name, ref in members.items()}

    def open(self, reference: ArtifactRef):
        return open_worker_file(self.folder, self.by_ref[(reference.sha256, reference.size_bytes)])


@dataclass(frozen=True)
class ActiveRuntime:
    path: Path
    recover_activation: str | None = None


@dataclass(frozen=True)
class RuntimeLaunchConfig:
    root: Path
    uv: Path
    release: TrustedRelease
    bound: BoundRelease
    payload_folder: Path
    members: Mapping[str, ArtifactRef]

    @property
    def payload_destination(self) -> Path:
        return self.root / "releases" / self.release.release_name

    def prepare_payload(self) -> None:
        """Publish verified payload without replacing any existing release directory."""
        destination = self.payload_destination
        inputs, bound = self.release.inputs, self.bound
        if not os.path.lexists(destination):
            try:
                materialize_runtime_payload(
                    _MemberSource(self.payload_folder, self.members), inputs.payload_manifest,
                    bound.payload_manifest_sha256, bound.bundle_manifest_sha256, destination,
                )
            except DestinationExistsError:
                pass  # Another cooperating publisher finished; its exact bytes must still verify.
        recover_runtime_payload(inputs.payload_manifest, bound.payload_manifest_sha256,
                                bound.bundle_manifest_sha256, destination)

    def active_runtime(self) -> ActiveRuntime | None:
        """Pin one directory, never pass the mutable active symlink to a running worker."""
        try:
            return self._active_runtime()
        except RuntimeConfigError:
            raise
        except (DescriptorError, UnsafeFileError, PayloadError, JournalError, OSError, ValueError):
            raise RuntimeConfigError("The active managed runtime could not be verified. No managed runtime was loaded.") from None

    def _active_runtime(self) -> ActiveRuntime | None:
        if not os.path.lexists(self.root):
            return None
        _check_state_root(self.root)
        pointer = self.root / "active"
        if not os.path.lexists(pointer):
            return None
        before = (os.readlink(pointer), pointer.lstat().st_ino)
        name = self.release.release_name
        wanted = f"runtimes/{name}"
        if before[0] != wanted:
            raise RuntimeConfigError("The active runtime is not the operator-pinned release. Configure its pin or explicitly select a previously verified --runtime.")
        candidate = self.root / wanted
        if candidate.resolve(strict=True) != candidate or not candidate.is_dir():
            raise RuntimeConfigError("The active managed runtime directory is invalid.")
        activations = self.root / "activation"
        # At most a fixed number of private activation records; do not scan arbitrary trees.
        _check_state_root(activations)
        with os.scandir(activations) as entries:
            records = list(islice((entry for entry in entries
                                   if entry.name.endswith(".json")
                                   and ACTIVATION_ID.fullmatch(entry.name[:-5])
                                   and entry.is_file(follow_symlinks=False)), _MAX_ACTIVATIONS + 1))
        if len(records) > _MAX_ACTIVATIONS:
            raise RuntimeConfigError("The managed activation journal is too large to verify at startup.")
        found = []
        for entry in records:
            key = entry.name.removesuffix(".json")
            record = read_activation_document(activations / entry.name)
            if (record.get("to_target") != wanted or record.get("state") not in ("active", "switching")
                    or record.get("reason") == "rollback_pending"):
                continue
            if (record.get("activation_id") != key or record.get("release_name") != name
                    or record.get("descriptor_sha256") != self.bound.descriptor_sha256):
                continue
            job_id = record.get("job_id")
            if not isinstance(job_id, str) or not CONFIRMATION_ID.fullmatch(job_id) or activation_id_for(job_id, self.bound.descriptor_sha256) != key:
                continue
            intent = read_activation_document(activations / f"{key}.intent")
            if not matches_activation_pointer(record, intent, before):
                continue
            job = _decode(job_id, _regular(self.root / "journal" / "jobs" / f"{job_id}.json", _MAX_CONFIG))
            plan = installer_plan(self.uv, self.root / "runs" / job_id)
            if job.state == SUCCEEDED and job.plan_hash == plan_digest(plan) and job.bundle_digest == self.bound.bundle_manifest_sha256:
                found.append((key, record["state"], Path(plan.venv)))
        if len(found) != 1:
            raise RuntimeConfigError("The active pointer does not have one matching trusted activation and successful install.")
        activation, state, venv = found[0]
        if venv.resolve(strict=True) != venv or not venv.is_dir() or not os.access(venv / "bin" / "python", os.X_OK):
            raise RuntimeConfigError("The active runtime's installed environment is missing or invalid.")
        recover_runtime_payload(self.release.inputs.payload_manifest, self.bound.payload_manifest_sha256,
                                self.bound.bundle_manifest_sha256, self.payload_destination)
        expected = {PurePosixPath(member).parts[0] for member in self.members}
        # The candidate consists only of fixed links into the verified release and exact installed venv.
        with os.scandir(candidate) as entries:
            names = {entry.name for entry in islice(entries, len(expected) + 2)}
        if names != expected | {".venv"} or os.readlink(candidate / ".venv") != str(venv):
            raise RuntimeConfigError("The active runtime does not name its verified payload and exact installed environment.")
        if any(os.readlink(candidate / member) != str(self.payload_destination / member) for member in expected):
            raise RuntimeConfigError("The active runtime links do not name the verified payload.")
        if before != (os.readlink(pointer), pointer.lstat().st_ino):
            raise RuntimeConfigError("The active runtime changed during startup. Try again.")
        # An apparent active record might have been replaced but not synced before a crash.
        # Startup reconciles either matching state before exposing a managed worker.
        return ActiveRuntime(candidate, recover_activation=activation)

    def service(self, active: ActiveRuntime | None = None, *, use_managed: bool = True) -> RuntimeApplyService:
        # First create only the private root for this controller's resolved data directory.
        self.root.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.root.mkdir(mode=0o700, exist_ok=True)
        _check_state_root(self.root)
        runner = UvInstallProcessRunner(self.root, self.uv)
        orchestrator = InstallOrchestrator(self.root, runner, self.uv, trusted_bundle_digest=self.bound.bundle_manifest_sha256)
        def check_pinned_runtime() -> None:
            # Recheck under the normal controller's data lock before workers become reachable.
            if self.active_runtime() != active:
                raise RuntimeConfigError("The active runtime changed while the controller was starting. Try again.")

        service = RuntimeApplyService(orchestrator, self.release, prepare_payload=self.prepare_payload,
                                      startup_activation=active.recover_activation if active else None,
                                      startup_check=check_pinned_runtime if use_managed else None)
        if not service.available:
            raise RuntimeConfigError("The configured runtime release changed before Browser Apply was enabled.")
        return service


def read_runtime_config(configured: str, pin: str, data_dir: Path) -> RuntimeLaunchConfig:
    """Pin operator configuration, without creating data directories or installing."""
    try:
        config = _source(configured, directory=False)
        document = _load(_regular(config, _MAX_CONFIG), "runtime installer configuration")
        if (not isinstance(document, dict) or set(document) != _FIELDS
                or type(document["schema"]) is not int or document["schema"] != 1
                or not isinstance(document["name"], str) or not RELEASE_NAME.fullmatch(document["name"])):
            raise RuntimeConfigError("The runtime installer configuration has an unsupported shape.")
        bundle = _source(document["bundle"], directory=True)
        members_dir = _source(document["payload_members"], directory=True)
        descriptor = _source(document["descriptor"], directory=False)
        payload = _source(document["payload_manifest"], directory=False)
        uv = _source(document["uv"], directory=False)
        if not os.access(uv, os.X_OK):
            raise RuntimeConfigError("The configured uv must be an executable regular file.")
        root = data_dir.resolve() / STATE_DIR
        if uv.is_relative_to(root) or uv.is_relative_to(bundle) or uv.is_relative_to(members_dir):
            raise RuntimeConfigError("Use a locally installed uv outside the release inputs and managed runtime directory.")
        if any(path.is_relative_to(root) or root.is_relative_to(path) for path in (bundle, members_dir)):
            raise RuntimeConfigError("Release inputs and managed runtime storage must be separate directories.")
        inputs = ReleaseInputs(_regular(descriptor, MAX_DESCRIPTOR_BYTES), pin,
                               _regular(bundle / BUNDLE_MANIFEST, MAX_BUNDLE_MANIFEST_BYTES),
                               _regular(payload, MAX_PAYLOAD_MANIFEST_BYTES))
        bound = bind_release(inputs.descriptor, pin, inputs.bundle_manifest, inputs.payload_manifest)
        # This is validation only; install rechecks the exact bundle before consuming it.
        if verify_bundle(bundle, bound.bundle_manifest_sha256):
            raise RuntimeConfigError("The release bundle files do not match the independently pinned manifest.")
        refs = _parse_manifest(inputs.payload_manifest, bound.payload_manifest_sha256, bound.bundle_manifest_sha256)
        for name, reference in refs.items():
            with open_worker_file(members_dir, name) as handle:
                size = os.fstat(handle.fileno()).st_size
                if size != reference.size_bytes:
                    raise RuntimeConfigError("A runtime payload member differs from its verified manifest.")
                digest = hashlib.sha256()
                remaining = size
                while remaining:
                    chunk = handle.read(min(remaining, 1024 * 1024))
                    if not chunk:
                        break
                    remaining -= len(chunk)
                    digest.update(chunk)
                if remaining or handle.read(1) or digest.hexdigest() != reference.sha256:
                    raise RuntimeConfigError("A runtime payload member differs from its verified manifest.")
        return RuntimeLaunchConfig(root, uv, TrustedRelease(bundle, document["name"], inputs), bound, members_dir, refs)
    except RuntimeConfigError:
        raise
    except (DescriptorError, PayloadError, UnsafeFileError, OSError, ValueError, RecursionError):
        raise RuntimeConfigError("The operator runtime release configuration is unreadable or does not match the independently supplied pin.") from None
