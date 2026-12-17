"""Opt-in, isolated preview of launching one reserved SFT attempt on a saved SSH worker (#71).

Disabled unless the operator sets `MODELFORGE_SSH_LAUNCH_PREVIEW` to a JSON list of worker IDs. That
list is separate from the pairing allowlist (`MODELFORGE_SSH_ENROLLMENT`): pairing saves a profile, and
this names which already-saved profiles may be launch targets. A bad list disables the whole preview.

Nothing here takes a host, user, key, pin, command or path from the browser or the request. For each
listed ID the controller reads the profile that `modelforge worker enroll` saved, checks its identity
file, and keeps a private copy of its verified pin under `<data dir>/ssh-launch`. A listed ID with no
usable profile is left out, so it is not offered and a run for it is refused.

A target is only a candidate. A reserved run starts on it only while the operator has granted that exact
attempt: a private file `<data dir>/ssh-launch/grants/<lowercase worker ID>.json` holding
`{"worker_id": ..., "attempt_id": ...}`. The grant names one attempt, so a retry (a new attempt) needs a
new grant. It is read at each decision, so deleting it withholds a start that has not happened yet. It
does not stop an attempt already launched. This module never writes a grant, and it does not change
what the worker's agent accepts: the agent needs its own operator-provisioned authorization (see
`ssh_agent.main`), and this module cannot create one.
"""

import json
import logging
import os
import re
import stat
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from . import ssh_worker
from .compute_workers import PROFILE_DIR, _WORKER_ID, _parse_profile, _read_profile
from .ssh_attempt_host import SshAttemptHost
from .ssh_enrollment import EnrollmentError, _absolute_path, _check_identity, _directory, _store_directory
from .ssh_preparation_client import PreparationTransport
from .ssh_read_client import ReadTransport, exchange_spooled
from .ssh_worker import SshWorkerConfig
from .worker_protocol import UnsafeFileError, write_new

_LOGGER = logging.getLogger(__name__)

ENV = "MODELFORGE_SSH_LAUNCH_PREVIEW"
LAUNCH_DIR = "ssh-launch"
MAX_TARGETS = 4
# Nested SSH through WSL can exceed the pairing timeout under load.
MIN_LAUNCH_PREVIEW_TIMEOUT = 60.0
_MAX_GRANT_BYTES = 1024
_TOKEN = re.compile(r"[A-Za-z0-9_-]{1,128}")


def _exchange(argv: list[str], request: bytes, timeout: float) -> bytes | bytearray:
    # Looked up on each call, so the real transport stays the one in `ssh_worker`.
    return ssh_worker._exchange(argv, request, timeout)


@dataclass(frozen=True)
class SshLaunchPreview:
    hosts: Mapping[str, SshAttemptHost]
    grant: Callable[[str, str], bool]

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


def _pin_copy(directory: Path, worker_id: str, pin: str) -> Path:
    """A controller-private copy of the verified pin that lives as long as the controller does."""
    path = directory / f"{worker_id.lower()}.known_hosts"
    path.unlink(missing_ok=True)
    write_new(path, pin.encode("ascii"))
    return path


def _private_directory(path: Path) -> None:
    path.mkdir(mode=0o700, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise UnsafeFileError("The SSH launch folder must be private")


def _host(
    data_dir: Path, worker_id: str, launch: Path, preparation: PreparationTransport, reads: ReadTransport,
) -> SshAttemptHost | None:
    name = f"{worker_id.lower()}.json"
    try:
        _absolute_path(data_dir)
        with _directory(data_dir.parent) as parent:
            with _store_directory(parent, data_dir.name, private=False, create=False) as data:
                with _store_directory(data, PROFILE_DIR, private=True, create=False) as store:
                    raw = _read_profile(store, name)
        record = _parse_profile(name, raw) if raw is not None else None
        if record is None or record.host_id != worker_id:
            return None
        identity = Path(record.identity_file)
        _check_identity(identity)
        pins = launch / "pins"
        _private_directory(pins)
        _private_directory(launch / "attempts")
        config = SshWorkerConfig(
            host=record.host, port=record.port, user=record.user, host_id=record.host_id,
            identity_file=identity, known_hosts=_pin_copy(pins, worker_id, record.host_key_pin),
            timeout=max(float(record.timeout), MIN_LAUNCH_PREVIEW_TIMEOUT),
        )
        return SshAttemptHost(config, state_dir=launch / "attempts", preparation=preparation, reads=reads)
    except (EnrollmentError, OSError, ValueError, UnsafeFileError):
        return None


def _grant(grants: Path) -> Callable[[str, str], bool]:
    def granted(worker_id: str, attempt_id: str) -> bool:
        """Whether the operator's file for this worker names exactly this attempt. Any doubt is no."""
        if not _TOKEN.fullmatch(worker_id) or not _TOKEN.fullmatch(attempt_id):
            return False
        try:
            folder = grants.lstat()
            if not stat.S_ISDIR(folder.st_mode) or folder.st_uid != os.geteuid() or folder.st_mode & 0o077:
                return False
            descriptor = os.open(
                grants / f"{worker_id.lower()}.json", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
            )
            with os.fdopen(descriptor, "rb") as stream:
                info = os.fstat(stream.fileno())
                if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.geteuid()
                        or info.st_mode & 0o077 or not 0 < info.st_size <= _MAX_GRANT_BYTES):
                    return False
                content = json.loads(stream.read(_MAX_GRANT_BYTES + 1))
        except (OSError, ValueError, RecursionError):
            return False
        return (
            isinstance(content, dict) and content.keys() == {"worker_id", "attempt_id"}
            and content["worker_id"] == worker_id and content["attempt_id"] == attempt_id
        )

    return granted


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
    return SshLaunchPreview(hosts, _grant(launch / "grants"))
