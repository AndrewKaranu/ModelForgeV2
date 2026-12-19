"""Wire contract for the fixed, read-only journal and artifact operations (#71).

Two operations, both internal and not advertised in the handshake:

* `read_journal` returns complete journal messages after a message number.
* `read_artifact` returns one whole file that a validated journal message names.

A request is one bounded frame, exactly as for the other operations. A response is one header
frame followed by a body of exactly the declared length, then EOF. The header repeats every request
field, so a response can't be matched to a different request. Neither operation carries a command,
a filesystem path to open, a byte range or an offset: the agent finds the file itself from the
journal and sends it from the first byte. A broken transfer is repeated from the start.

Everything here is transport-independent. Bounds live in this module and both sides read them
at call time.
"""

import re
from hashlib import sha256

from .ssh_worker import _MAX_PAYLOAD, _TOKEN, _VERSION, SshProtocolError, _decode, _encode, _FRAME_LENGTH

JOURNAL_FIELDS = frozenset({"version", "operation", "host_id", "attempt_id", "fence", "spec_sha256", "after"})
ARTIFACT_FIELDS = frozenset({
    "version", "operation", "host_id", "attempt_id", "fence", "spec_sha256", "folder", "path", "size_bytes", "sha256",
})
READ_FIELDS = {"read_journal": JOURNAL_FIELDS, "read_artifact": ARTIFACT_FIELDS}

# One journal response is at most this many complete messages and this many body bytes. A message
# that doesn't fit by itself can't be served and is refused, never split.
MAX_JOURNAL_MESSAGES = 256
MAX_JOURNAL_BYTES = 256 * 1024
# Matches the largest input the same worker accepts. The artifact is verified before it is returned.
MAX_ARTIFACT_BYTES = 8 * 1024**3
MAX_PATH_BYTES = 512
MAX_CURSOR = 2**31 - 1
MAX_SCANNED_MESSAGES = 200_000

SHA256 = re.compile(r"[0-9a-f]{64}")
# The only places an outbox file can come from: the outbox itself, the model folder, or one
# checkpoint step folder. Which files in them are allowed is decided from the journal.
FOLDER = re.compile(r"|model|checkpoints/[1-9][0-9]{0,9}")
CHUNK_BYTES = 1024 * 1024
HEADER_LIMIT = _FRAME_LENGTH.size + _MAX_PAYLOAD


def valid_path(path: object) -> bool:
    if not isinstance(path, str) or not path or len(path.encode("utf-8", "surrogatepass")) > MAX_PATH_BYTES:
        return False
    return "\\" not in path and not path.startswith("/") and all(part not in ("", ".", "..") for part in path.split("/"))


def check_cursor(after: object) -> int:
    if type(after) is not int or not 0 <= after <= MAX_CURSOR:
        raise ValueError("Invalid journal cursor")
    return after


def journal_request(host_id: str, attempt_id: str, fence: str, spec_sha256: str, after: int) -> dict[str, object]:
    for name, value in (("host ID", host_id), ("attempt ID", attempt_id), ("fence", fence)):
        if type(value) is not str or not _TOKEN.fullmatch(value):
            raise ValueError(f"Invalid {name}")
    if type(spec_sha256) is not str or not SHA256.fullmatch(spec_sha256):
        raise ValueError("Invalid attempt spec digest")
    return {
        "version": _VERSION, "operation": "read_journal", "host_id": host_id, "attempt_id": attempt_id,
        "fence": fence, "spec_sha256": spec_sha256, "after": check_cursor(after),
    }


def artifact_request(
    host_id: str, attempt_id: str, fence: str, spec_sha256: str, *, folder: str, path: str, size_bytes: int,
    sha256: str,
) -> dict[str, object]:
    base = journal_request(host_id, attempt_id, fence, spec_sha256, 0)
    if type(folder) is not str or not FOLDER.fullmatch(folder):
        raise ValueError("Invalid artifact folder")
    if not valid_path(path):
        raise ValueError("Invalid artifact path")
    if type(size_bytes) is not int or not 0 <= size_bytes <= MAX_ARTIFACT_BYTES:
        raise ValueError("Invalid artifact size")
    if type(sha256) is not str or not SHA256.fullmatch(sha256):
        raise ValueError("Invalid artifact digest")
    del base["after"]
    return base | {
        "operation": "read_artifact", "folder": folder, "path": path, "size_bytes": size_bytes, "sha256": sha256,
    }


def split_header(response: bytes | bytearray) -> tuple[dict[str, object], int]:
    """Decode the header frame at the start of a response. Returns it and where the body starts."""
    if len(response) < _FRAME_LENGTH.size:
        raise SshProtocolError("SSH worker response frame is missing or truncated")
    (length,) = _FRAME_LENGTH.unpack_from(response)
    end = _FRAME_LENGTH.size + length
    if not 0 < length <= _MAX_PAYLOAD or len(response) < end:
        raise SshProtocolError("SSH worker response header is invalid or truncated")
    return _decode(bytes(response[:end])), end


def encode_header(fields: dict[str, object]) -> bytes:
    frame = _encode(fields)
    if len(frame) > HEADER_LIMIT:
        raise ValueError("Response header exceeds the frame limit")
    return frame


def body_digest(body: bytes) -> str:
    return sha256(body).hexdigest()
