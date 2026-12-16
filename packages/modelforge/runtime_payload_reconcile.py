"""Restart reconciliation of an intended runtime payload publication (#69). Internal, read-only, not an activation.

Before a payload is published, a caller records a `PayloadIntent`: a client-generated ID, a release folder *name* and the
two digests the payload must satisfy. After a restart, `reconcile_payload_publication` re-checks what is on disk against
those digests and answers with one of four states. It never writes, repairs, publishes, switches a pointer or activates.

What is and is not trusted:
- The saved record is a hint about what was intended, never evidence. It holds no path. The release folder is the
  caller's releases folder plus the validated name, so a record cannot point the check somewhere else.
- The caller must supply the payload manifest bytes and both digests again from its own trust channel. They have to equal
  the saved ones, and the bytes have to hash to the payload digest. A forged record cannot choose its own trust.
- `verified` means "these exact bytes are present, private and complete right now". It is recomputed on every call and
  is not stored. It is not an install, a trust decision about the runtime, or permission to switch to it. The state of
  anything that is currently in use is never read, let alone changed, here.
- `absent` and `corrupt` are not recoverable here and are never `verified`; the caller must start a fresh publication.
"""

import errno
import json
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path

from .runtime_payload import (
    PayloadDurabilityUnconfirmed, PayloadError, PayloadMissingError, _parse_manifest, recover_runtime_payload,
)
from .worker_protocol import write_new

SCHEMA = 1
INTENT_ID = re.compile(r"^[0-9a-f]{32}$")
RELEASE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
DIGEST = re.compile(r"^[0-9a-f]{64}$")
STATES = ("verified", "durability_unconfirmed", "absent", "corrupt")
MAX_RECORD_BYTES = 4096
_KEYS = {"schema", "intent_id", "release_name", "payload_sha256", "bundle_sha256"}


class IntentError(Exception):
    """Base class for every refusal about the saved intent."""


class IntentMismatch(IntentError):
    """The saved values differ from the values this ID was bound to, or from the caller's trusted values."""


class UnknownIntent(IntentError):
    """No record has this exact intent ID."""


class CorruptIntent(IntentError):
    """A record on disk is not a valid, private record for its file name."""


@dataclass(frozen=True)
class PayloadIntent:
    intent_id: str
    release_name: str
    payload_sha256: str
    bundle_sha256: str


@dataclass(frozen=True)
class PayloadReconciliation:
    intent_id: str
    release_name: str
    payload_sha256: str
    bundle_sha256: str
    state: str

    @property
    def verified(self) -> bool:
        return self.state == "verified"


def _check(intent: PayloadIntent) -> PayloadIntent:
    for name, pattern in (
        ("intent_id", INTENT_ID), ("release_name", RELEASE_NAME), ("payload_sha256", DIGEST), ("bundle_sha256", DIGEST),
    ):
        value = getattr(intent, name)
        if not isinstance(value, str) or not pattern.fullmatch(value):
            raise IntentError(f"{name} is not acceptable")
    return intent


def _unique(pairs: list[tuple[str, object]]) -> dict:
    found: dict = {}
    for key, value in pairs:
        if key in found:
            raise ValueError("repeated key")
        found[key] = value
    return found


def _refuse_constant(name: str) -> None:
    raise ValueError("non-finite number")


def _encode(intent: PayloadIntent) -> bytes:
    body = {
        "schema": SCHEMA, "intent_id": intent.intent_id, "release_name": intent.release_name,
        "payload_sha256": intent.payload_sha256, "bundle_sha256": intent.bundle_sha256,
    }
    return (json.dumps(body, sort_keys=True) + "\n").encode()


def _decode(intent_id: str, raw: bytes) -> PayloadIntent:
    try:
        body = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique, parse_constant=_refuse_constant)
        if not isinstance(body, dict) or set(body) != _KEYS or type(body["schema"]) is not int or body["schema"] != SCHEMA:
            raise ValueError("unexpected fields")
        if body["intent_id"] != intent_id:
            raise ValueError("record names another intent")
        return _check(PayloadIntent(intent_id, body["release_name"], body["payload_sha256"], body["bundle_sha256"]))
    except (ValueError, RecursionError, IntentError) as error:
        raise CorruptIntent(f"intent record {intent_id} is not valid") from error


class PayloadIntentLog:
    """Private records `<root>/<intent_id>.json`, written complete and never replaced."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = self.root.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise IntentError("intent log must be a private directory owned by this user")

    def _path(self, intent_id: str) -> Path:
        return self.root / f"{intent_id}.json"

    def _read(self, intent_id: str) -> PayloadIntent | None:
        try:
            descriptor = os.open(self._path(intent_id), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except FileNotFoundError:
            return None
        except OSError as error:
            if error.errno in (errno.ELOOP, errno.ENOTDIR, errno.EISDIR, errno.ENXIO, errno.EMLINK):
                raise CorruptIntent(f"intent record {intent_id} is not a plain file") from error
            raise
        with os.fdopen(descriptor, "rb") as stream:
            info = os.fstat(stream.fileno())
            if (
                not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077
                or info.st_nlink != 1 or info.st_size > MAX_RECORD_BYTES
            ):
                raise CorruptIntent(f"intent record {intent_id} is not a private single-link file")
            return _decode(intent_id, stream.read(MAX_RECORD_BYTES + 1))

    def record(self, intent: PayloadIntent) -> PayloadIntent:
        """Save the intent, or return the identical saved one. The same ID with other values is refused."""
        _check(intent)
        for attempt in range(2):
            existing = self._read(intent.intent_id)
            if existing is not None:
                if existing != intent:
                    raise IntentMismatch("this intent ID is already bound to different values")
                return existing
            try:
                write_new(self._path(intent.intent_id), _encode(intent))
            except FileExistsError:
                continue  # lost a race with an identical or different writer: compare on the next pass
            return intent
        raise IntentError("the intent record could not be saved")

    def get(self, intent_id: str) -> PayloadIntent:
        if not isinstance(intent_id, str) or not INTENT_ID.fullmatch(intent_id):
            raise IntentError("intent ID must be 32 lowercase hex characters")
        intent = self._read(intent_id)
        if intent is None:
            raise UnknownIntent(f"no payload intent {intent_id}")
        return intent


def _outcome(raw: bytes, intent: PayloadIntent, releases_root: Path) -> str:
    destination = releases_root / intent.release_name
    try:
        recover_runtime_payload(raw, intent.payload_sha256, intent.bundle_sha256, destination)
    except (PayloadMissingError, FileNotFoundError):
        try:
            destination.lstat()
        except FileNotFoundError:
            return "absent"
        return "corrupt"  # The release exists; a missing member does not make it safe to republish.
    except PayloadDurabilityUnconfirmed:
        return "durability_unconfirmed"
    except PayloadError:
        return "corrupt"

    return "verified"


def reconcile_payload_publication(
    log: PayloadIntentLog, intent_id: str, raw: bytes, trusted_payload_sha256: str, trusted_bundle_sha256: str,
    releases_root: Path,
) -> PayloadReconciliation:
    """Re-verify the payload a saved intent names. Raises for a bad intent, a trust mismatch or bad caller input.

    It reads the saved intent, refuses unless its digests equal the caller's trusted digests and the manifest bytes hash to
    the payload digest, and only then looks at the disk, through the read-only verifier. Calling it twice changes nothing.
    """
    intent = log.get(intent_id)
    if (intent.payload_sha256, intent.bundle_sha256) != (trusted_payload_sha256, trusted_bundle_sha256):
        raise IntentMismatch("the saved intent does not carry the digests the caller trusts")
    _parse_manifest(raw, trusted_payload_sha256, trusted_bundle_sha256)
    if not isinstance(releases_root, Path) or not releases_root.is_absolute():
        raise PayloadError("the releases folder must be an absolute path")
    return PayloadReconciliation(
        intent.intent_id, intent.release_name, intent.payload_sha256, intent.bundle_sha256, _outcome(raw, intent, releases_root),
    )
