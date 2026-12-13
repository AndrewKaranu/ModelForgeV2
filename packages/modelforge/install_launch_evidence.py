"""Private launch and exit evidence records for runtime install jobs (#69). Internal; nothing in production imports it.

Records only: no process is started, signalled or looked up, and no PID is saved or read. It is the validated file layer for the
supervisor design in docs/tasks/compute-install-restart-design.md, extracted from the #109 synthetic proof.

Layout in a caller-owned private records folder: `<job_id>.alive` (the lock file), `<job_id>.started` (launch record) and
`<job_id>.exit` (exit record). Both records are one JSON object with exactly the fields below, at most 4096 bytes, written complete
and linked into place by `worker_protocol.write_new`, so a second write fails with `FileExistsError` and never replaces anything.

Every record carries the same pins: job ID, launch ID, boot ID, plan SHA-256 and the lock file's device and inode. The caller holds
its own copy of the pins (`LaunchPins`); a record that differs in any field is not evidence. `confirm` answers `exited` only when
all of these hold at once: the folder and files are private and ours, the launch record equals the pins, the lock file on disk is
the pinned inode and is free, the boot ID is the current one, and the exit record equals the pins and says `drained`. A held lock
reads as `running` even with an exit record. Anything doubtful is `unknown`, and `absent` means no file of the job exists.

Limits: this proves records agree with each other and with the lock file, not that the writer is the launched supervisor. A free
lock is not proof that every descendant ended; the drain claim is the supervisor's to make before it calls `write_exit`. Boot ID
comes from Linux `/proc`; elsewhere `current_boot_id()` is None and `confirm` cannot answer `exited`.
"""

import fcntl
import json
import os
import secrets
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from modelforge.install_job_journal import CONFIRMATION_ID, SHA256_HEX
from modelforge.worker_protocol import write_new

SCHEMA = 1
MAX_RECORD = 4096
BOOT_ID_PATH = Path("/proc/sys/kernel/random/boot_id")
_STARTED_KEYS = {"schema", "job_id", "launch_id", "boot_id", "plan_sha", "lock_dev", "lock_ino"}
_EXIT_KEYS = _STARTED_KEYS | {"exit_code", "drained"}
_BOOT_ID_CHARS = frozenset("0123456789abcdef-")


class EvidenceError(Exception):
    """A pin or value is malformed, or the write was refused. Nothing was written."""


class Confirmation(NamedTuple):
    kind: str  # absent, running, exited or unknown
    exit_code: int | None


def new_launch_id() -> str:
    return secrets.token_hex(16)


def _boot_id(value: object) -> str:
    if not isinstance(value, str) or not 8 <= len(value) <= 64 or not set(value) <= _BOOT_ID_CHARS:
        raise EvidenceError("boot ID must be 8 to 64 lowercase hex or dash characters")
    return value


def current_boot_id(path: Path = BOOT_ID_PATH) -> str | None:
    """This boot's ID from Linux /proc, or None when it can't be read or isn't well formed."""
    try:
        text = Path(path).read_text().strip().lower()
        return _boot_id(text)
    except (OSError, ValueError, EvidenceError):
        return None


@dataclass(frozen=True)
class LaunchPins:
    job_id: str
    launch_id: str
    boot_id: str
    plan_sha: str
    lock_dev: int
    lock_ino: int

    def __post_init__(self) -> None:
        for name, pattern in (("job_id", CONFIRMATION_ID), ("launch_id", CONFIRMATION_ID), ("plan_sha", SHA256_HEX)):
            value = getattr(self, name)
            if not isinstance(value, str) or not pattern.fullmatch(value):
                raise EvidenceError(f"{name} is not well formed")
        _boot_id(self.boot_id)
        for name in ("lock_dev", "lock_ino"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise EvidenceError(f"{name} must be a non-negative integer")

    def _body(self) -> dict:
        return {"schema": SCHEMA, "job_id": self.job_id, "launch_id": self.launch_id, "boot_id": self.boot_id,
                "plan_sha": self.plan_sha, "lock_dev": self.lock_dev, "lock_ino": self.lock_ino}


def lock_identity(descriptor: int) -> tuple[int, int]:
    """(device, inode) of an open lock file, for pinning. Reads metadata only."""
    info = os.fstat(descriptor)
    return info.st_dev, info.st_ino


def lock_path(records: Path, job_id: str) -> Path:
    return Path(records) / f"{_job(job_id)}.alive"


def _job(job_id: str) -> str:
    if not isinstance(job_id, str) or not CONFIRMATION_ID.fullmatch(job_id):
        raise EvidenceError("job ID must be 32 lowercase hex characters")
    return job_id


def _encode(body: dict) -> bytes:
    return (json.dumps(body, sort_keys=True) + "\n").encode()


# -- writing: complete, synced, never replacing ------------------------------------------------------------------------
def write_launch(records: Path, pins: LaunchPins) -> None:
    """Record the launch. Raises FileExistsError if this job already has one; the existing file is untouched."""
    write_new(Path(records) / f"{pins.job_id}.started", _encode(pins._body()))


def write_exit(records: Path, pins: LaunchPins, exit_code: int) -> None:
    """Record a drained exit. The caller must have confirmed the owned tree drained first. Raises FileExistsError on a second write."""
    if type(exit_code) is not int or not 0 <= exit_code <= 255:
        raise EvidenceError("exit code must be an integer from 0 to 255")
    write_new(Path(records) / f"{pins.job_id}.exit", _encode({**pins._body(), "exit_code": exit_code, "drained": True}))


# -- reading ---------------------------------------------------------------------------------------------------------
def _acceptable(info: os.stat_result) -> bool:
    return (stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_uid == os.getuid()
            and not stat.S_IMODE(info.st_mode) & 0o077)


def _read_private(path: Path) -> bytes | None:
    """The bytes of a private, singly linked regular file of ours, or None. A symlink is refused."""
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK)
    except OSError:
        return None
    with os.fdopen(descriptor, "rb") as stream:
        if not _acceptable(os.fstat(stream.fileno())):
            return None
        raw = stream.read(MAX_RECORD + 1)
    return raw if len(raw) <= MAX_RECORD else None


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields: dict[str, object] = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError("Duplicate evidence field")
        fields[key] = value
    return fields


def _load(path: Path, keys: set) -> dict | None:
    raw = _read_private(path)
    try:
        body = json.loads(raw, object_pairs_hook=_unique_fields) if raw is not None else None
    except (ValueError, RecursionError):
        return None
    if (not isinstance(body, dict) or set(body) != keys
            or type(body["schema"]) is not int or body["schema"] != SCHEMA):
        return None
    try:
        LaunchPins(*(body[k] for k in ("job_id", "launch_id", "boot_id", "plan_sha", "lock_dev", "lock_ino")))
    except EvidenceError:
        return None
    return body


def load_launch(records: Path, job_id: str) -> LaunchPins | None:
    """The launch record's pins if the file is valid, private and for this job, else None. A supervisor compares them to its own lock."""
    body = _load(Path(records) / f"{_job(job_id)}.started", _STARTED_KEYS)
    if body is None or body["job_id"] != job_id:
        return None
    return LaunchPins(*(body[k] for k in ("job_id", "launch_id", "boot_id", "plan_sha", "lock_dev", "lock_ino")))


def _matches(body: dict, pins: LaunchPins) -> bool:
    return all(body[key] == value for key, value in pins._body().items()) and all(
        type(body[key]) is type(value) for key, value in pins._body().items())


def _private_folder(records: Path) -> bool:
    try:
        info = os.lstat(records)
    except OSError:
        return False
    return stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid() and not stat.S_IMODE(info.st_mode) & 0o077


def confirm(records: Path, pins: LaunchPins, *, boot_id: str | None = None) -> Confirmation:
    """Classify one job from files alone. `boot_id` defaults to this machine's current boot ID (a test may pass one)."""
    records = Path(records)
    started_path, exit_path, alive = (records / f"{pins.job_id}.{kind}" for kind in ("started", "exit", "alive"))
    if not any(os.path.lexists(p) for p in (started_path, exit_path, alive)):
        return Confirmation("absent", None)
    unknown = Confirmation("unknown", None)
    if not _private_folder(records):
        return unknown
    started = _load(started_path, _STARTED_KEYS)
    if started is None or not _matches(started, pins):
        return unknown
    try:
        lock = os.open(alive, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK)
    except OSError:
        return unknown
    try:
        info = os.fstat(lock)
        if not _acceptable(info) or (info.st_dev, info.st_ino) != (pins.lock_dev, pins.lock_ino):
            return unknown  # replaced or tampered lock file
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return Confirmation("running", None)  # even with an exit record: the writer hasn't finished
        except OSError:
            return unknown
        fcntl.flock(lock, fcntl.LOCK_UN)
    finally:
        os.close(lock)
    now = boot_id if boot_id is not None else current_boot_id()
    if now != pins.boot_id:
        return unknown  # another boot, or boot ID unavailable: a free lock proves nothing about this launch
    done = _load(exit_path, _EXIT_KEYS)  # read after the lock was seen free: the record is final
    if (done is None or not _matches(done, pins) or type(done["exit_code"]) is not int
            or not 0 <= done["exit_code"] <= 255 or done["drained"] is not True):
        return unknown
    return Confirmation("exited", done["exit_code"])
