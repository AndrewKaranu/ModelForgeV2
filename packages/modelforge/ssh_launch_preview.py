"""Opt-in, isolated preview of launching one reserved SFT attempt on a saved SSH worker (#71).

Disabled unless the operator sets `MODELFORGE_SSH_LAUNCH_PREVIEW` to a JSON list of worker IDs. That
list is separate from the pairing allowlist (`MODELFORGE_SSH_ENROLLMENT`): pairing saves a profile, and
this names which already-saved profiles may be launch targets. A bad list disables the whole preview.

Nothing here takes a host, user, key, pin, command or path from the browser or the request. For each
listed ID the controller reads the profile that `modelforge worker enroll` saved, checks its identity
file, and keeps a private copy of its verified pin under `<data dir>/ssh-launch`. A listed ID with no
usable profile is left out, so it is not offered and a run for it is refused.

A target is only configured, not known to be reachable. Starting requires a private
controller receipt for the exact spec and a separate acknowledgment from the pinned worker.
See docs/ssh-workers.md for the offline operator provisioning workflow.
"""

import json
import logging
import os
import re
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from . import ssh_worker
from .compute_workers import PROFILE_DIR, _parse_profile, _read_profile
from .job_ledger import TrainingAttempt
from .ssh_attempt_host import SshAttemptHost
from .ssh_enrollment import EnrollmentError, _absolute_path, _directory, _store_directory, identity_sha256
from .ssh_grants import exact_grant, lookup_grant
from .ssh_preparation_client import PreparationTransport
from .ssh_read_client import ReadTransport, exchange_spooled
from .ssh_worker import SshWorkerConfig
from .worker_protocol import AttemptSpec, UnsafeFileError, open_worker_file, write_new

_LOGGER = logging.getLogger(__name__)

ENV = "MODELFORGE_SSH_LAUNCH_PREVIEW"
LAUNCH_DIR = "ssh-launch"
MAX_TARGETS = 4
# Nested SSH through WSL can exceed the pairing timeout under load.
MIN_LAUNCH_PREVIEW_TIMEOUT = 60.0
_TOKEN = re.compile(r"[A-Za-z0-9_-]{1,128}")


def _exchange(argv: list[str], request: bytes, timeout: float) -> bytes | bytearray:
    # Looked up on each call, so the real transport stays the one in `ssh_worker`.
    return ssh_worker._exchange(argv, request, timeout)


@dataclass(frozen=True)
class SshLaunchPreview:
    hosts: Mapping[str, SshAttemptHost]
    grants: Path

    def grant(self, host: SshAttemptHost, spec: AttemptSpec) -> bool:
        return lookup_grant(self.grants, spec.attempt_id, "start") == exact_grant(spec, host.worker_id, host.target_sha256)

    def verify(self, host: SshAttemptHost, spec: AttemptSpec) -> bool:
        return host.verify_authorized(spec)

    def ready(self, host: object) -> bool:
        """Configured and loaded. This doesn't connect, so it says nothing about reachability."""
        return any(host is known for known in self.hosts.values())


def parse_targets(raw: str | None) -> tuple[str, ...]:
    """The listed worker IDs, or none. Anything malformed disables the whole preview."""
    if raw is None or not raw.strip():
        return ()
    try:
        listed = json.loads(raw)
    except (ValueError, RecursionError):
        return ()
    if (
        not isinstance(listed, list) or not 0 < len(listed) <= MAX_TARGETS
        or not all(isinstance(item, str) and _TOKEN.fullmatch(item) for item in listed)
        or len({item.lower() for item in listed}) != len(listed)
        or any(item.lower() == "local" for item in listed)
    ):
        return ()
    return tuple(listed)


def _pin_copy(directory: Path, worker_id: str, pin: str, *, create: bool = True) -> Path:
    """A controller-private copy of the verified pin that lives as long as the controller does."""
    content = pin.encode("ascii")
    digest = sha256(content).hexdigest()
    path = directory / f"{worker_id.lower()}.{digest}.known_hosts"
    if create:
        try:
            write_new(path, content)
        except FileExistsError:
            pass
    with _directory(directory) as descriptor, open_worker_file(directory, path.name) as stream:
        parent, info = os.fstat(descriptor), os.fstat(stream.fileno())
        if (parent.st_uid != os.geteuid() or parent.st_mode & 0o077 or info.st_uid != os.geteuid()
                or info.st_mode & 0o077 or info.st_nlink != 1 or stream.read(len(content) + 1) != content):
            raise UnsafeFileError("The saved SSH pin does not match the verified profile")
    return path


def _private_directory(path: Path) -> None:
    path.mkdir(mode=0o700, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise UnsafeFileError("The SSH launch folder must be private")


def _profile(data_dir: Path, worker_id: str):
    if not _TOKEN.fullmatch(worker_id) or worker_id.lower() == "local":
        raise ValueError("Invalid saved worker ID")
    name = f"{worker_id.lower()}.json"
    _absolute_path(data_dir)
    with _directory(data_dir.parent) as parent:
        with _store_directory(parent, data_dir.name, private=False, create=False) as data:
            with _store_directory(data, PROFILE_DIR, private=True, create=False) as store:
                raw = _read_profile(store, name)
    record = _parse_profile(name, raw) if raw is not None else None
    if record is None or record.host_id != worker_id:
        raise ValueError("No matching saved worker profile")
    return record


def _target(record, credential: str) -> str:
    return sha256(json.dumps([
        record.host_id, record.host, record.port, record.user, record.host_key_pin, credential,
    ], separators=(",", ":")).encode()).hexdigest()


def describe_target(data_dir: Path, worker_id: str) -> str:
    """Fingerprint the owned saved endpoint without connecting or installing anything."""
    record = _profile(data_dir, worker_id)
    return _target(record, identity_sha256(Path(record.identity_file)))


def _host(
    data_dir: Path, worker_id: str, launch: Path, preparation: PreparationTransport, reads: ReadTransport,
    *, retained: TrainingAttempt | None = None,
) -> SshAttemptHost | None:
    try:
        record = _profile(data_dir, worker_id)
        identity = Path(record.identity_file)
        credential = identity_sha256(identity)
        pins = launch / "pins"
        if retained is None:
            _private_directory(pins)
            _private_directory(launch / "attempts")
        config = SshWorkerConfig(
            host=record.host, port=record.port, user=record.user, host_id=record.host_id,
            identity_file=identity, identity_sha256=credential, known_hosts=_pin_copy(pins, worker_id, record.host_key_pin, create=retained is None),
            timeout=max(float(record.timeout), MIN_LAUNCH_PREVIEW_TIMEOUT),
        )
        host = SshAttemptHost(config, state_dir=launch / "attempts", preparation=preparation, reads=reads,
                              target_sha256=_target(record, credential), recover_only=retained is not None)
        if retained is not None and not host.matches_saved_attempt(retained.run_id, retained.attempt_id, retained.fence):
            return None
        return host
    except (EnrollmentError, OSError, ValueError, UnsafeFileError):
        return None


def retained_ssh_host(
    data_dir: Path, attempt: TrainingAttempt, *, reads: ReadTransport | None = None,
) -> SshAttemptHost | None:
    """Observe, read or stop only a previously launched, still-owned attempt.

    Restarts can preserve those operations after new launches are disabled. Refuse an unknown,
    changed, missing or unsafe profile, saved attempt record or pin; never write a replacement.
    """
    if os.name != "posix" or not attempt.launched or attempt.worker_id in (None, "local") or attempt.kind != "sft":
        return None
    return _host(data_dir, attempt.worker_id, data_dir / LAUNCH_DIR,
                 _exchange, reads or exchange_spooled, retained=attempt)


def load_ssh_launch_preview(
    data_dir: Path, raw: str | None, *, preparation: PreparationTransport | None = None,
    reads: ReadTransport | None = None,
) -> SshLaunchPreview | None:
    """Build the preview, or None when it is off, malformed, unsupported here, or has no usable target."""
    targets = parse_targets(raw)
    if not targets or os.name != "posix":
        return None
    launch = data_dir / LAUNCH_DIR
    try:
        _private_directory(launch)
        _private_directory(launch / "grants")
    except (OSError, UnsafeFileError):
        _LOGGER.warning("The SSH launch preview is off: its folder is unavailable")
        return None
    hosts: dict[str, SshAttemptHost] = {}
    for worker_id in targets:
        host = _host(data_dir, worker_id, launch, preparation or _exchange, reads or exchange_spooled)
        if host is None:
            _LOGGER.warning("An SSH launch target has no usable saved profile and is left out")
            continue
        hosts[worker_id] = host
    if not hosts:
        return None
    return SshLaunchPreview(hosts, launch / "grants")
