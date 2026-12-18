"""Serve one handshake, probe, or stop frame from an OpenSSH forced command."""

import argparse
import io
import json
import os
import re
import selectors
import stat
import sys
import time
from collections.abc import Callable, Sequence
from hashlib import file_digest
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from typing import BinaryIO, cast

from .attempt_host import SpecChangedError
from .attempt_launch import LaunchRefused, LaunchSpawnFailed, launch_attempt
from .attempt_input_receiver import _MAX_FILE_BYTES as _MAX_INPUT_BYTES, AttemptInputReceiver
from .attempt_reader import serve_read
from .local_attempt_host import LocalAttemptHost
from .ssh_enrollment import EnrollmentError, _directory
from .ssh_grants import worker_authorizer
from .ssh_read_contract import READ_FIELDS
from .ssh_worker import (
    _AGENT, _CAPABILITIES, _FRAME_LENGTH, _MAX_PAYLOAD, _TOKEN, _VERSION, SshProtocolError,
    _decode, _encode, _installed_version, _unique_fields,
)
from .worker_protocol import (
    ATTEMPT_LOCK, ATTEMPT_SPEC, SPEC, STARTED, STOP, SUPERVISOR_LOCK,
    UnsafeFileError, open_worker_file, sync_directory,
)

_REQUEST_FIELDS = {"version", "operation", "host_id"}
_ATTEMPT_FIELDS = {"attempt_id", "fence"}
_STDIN_TIMEOUT = 5.0
_MAX_SPEC_BYTES = 1024 * 1024
_SHA256 = re.compile(r"[0-9a-f]{64}")
_PAYLOAD_IDLE_TIMEOUT = 30.0
_PAYLOAD_TOTAL_TIMEOUT = 6 * 60 * 60
# Internal preparation operations. They are deliberately not advertised in the handshake:
# authentication alone does not authorize an attempt, so a production agent denies them.
_PREPARE_FIELDS = {
    "put_spec": _REQUEST_FIELDS | _ATTEMPT_FIELDS | {"size_bytes", "sha256"},
    "put_input": _REQUEST_FIELDS | _ATTEMPT_FIELDS | {"path", "size_bytes", "sha256"},
    "publish": _REQUEST_FIELDS | _ATTEMPT_FIELDS,
}

# Fixed launch operation. The request names no command or path: the agent's operator configures
# the command, and the digest must equal the independently authorized one. Not advertised.
_LAUNCH_FIELDS = _REQUEST_FIELDS | _ATTEMPT_FIELDS | {"spec_sha256"}

Authorization = Callable[[str, str], str | None]


def _authorized_launch(request: dict[str, object], authorize: Authorization | None,
                       launch_command: Sequence[str] | None) -> str | None:
    """Return the digest to launch, or None. Both seams must be wired and must agree exactly."""
    if authorize is None or not launch_command:
        return None
    digest = request["spec_sha256"]
    try:
        trusted = authorize(cast(str, request["attempt_id"]), cast(str, request["fence"]))
    except Exception:
        return None
    if not isinstance(digest, str) or not _SHA256.fullmatch(digest) or trusted != digest:
        return None
    return digest


def _read_at_most(source: int, selector: selectors.PollSelector, size: int, deadline: float) -> bytes:
    data = bytearray()
    while len(data) < size:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not selector.select(remaining):
            raise TimeoutError("Request stdin did not finish before its deadline")
        # The agent is the sole reader of SSH stdin. Each ready read consumes only what we need.
        chunk = os.read(source, size - len(data))
        if not chunk:
            break
        data.extend(chunk)
    return bytes(data)


def _read_frame(source: int, selector: selectors.PollSelector, deadline: float) -> bytes:
    header = _read_at_most(source, selector, _FRAME_LENGTH.size, deadline)
    if len(header) != _FRAME_LENGTH.size:
        raise ValueError("Missing request length")
    (length,) = _FRAME_LENGTH.unpack(header)
    if not 0 < length <= _MAX_PAYLOAD:
        raise ValueError("Invalid request length")
    payload = _read_at_most(source, selector, length, deadline)
    if len(payload) != length:
        raise ValueError("Expected exactly one request")
    return header + payload


def _read_request(frame: bytes, host_id: str) -> dict[str, object]:
    request = _decode(frame)
    operation = request.get("operation")
    if operation == "handshake":
        fields = _REQUEST_FIELDS
    elif operation in _CAPABILITIES:
        fields = _REQUEST_FIELDS | _ATTEMPT_FIELDS
    elif isinstance(operation, str) and operation in _PREPARE_FIELDS:
        fields = _PREPARE_FIELDS[operation]
    elif operation in ("launch", "authorize_attempt"):
        fields = _LAUNCH_FIELDS
    elif isinstance(operation, str) and operation in READ_FIELDS:
        fields = READ_FIELDS[operation]
    else:
        raise ValueError("Unsupported operation")
    if request.keys() != fields or type(request["version"]) is not int or request["version"] != _VERSION:
        raise ValueError("Invalid request envelope")
    if request["host_id"] != host_id:
        raise ValueError("Wrong agent ID")
    for name in fields & _ATTEMPT_FIELDS:
        token = request[name]
        if not isinstance(token, str) or not _TOKEN.fullmatch(token):
            raise ValueError("Invalid request token")
    return request


class _PayloadReader(io.RawIOBase):
    """Read one bounded payload from stdin without ever waiting past its deadlines."""

    def __init__(self, source: int, selector: selectors.PollSelector, deadline: float):
        super().__init__()
        self._source = source
        self._selector = selector
        self._deadline = deadline

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: bytearray | memoryview) -> int:
        remaining = min(self._deadline - time.monotonic(), _PAYLOAD_IDLE_TIMEOUT)
        if remaining <= 0 or not self._selector.select(remaining):
            raise TimeoutError("Request payload exceeded its deadline")
        chunk = os.read(self._source, len(buffer))
        buffer[:len(chunk)] = chunk
        return len(chunk)


def _payload_fields(request: dict[str, object]) -> tuple[int, str]:
    size_bytes, digest = request.get("size_bytes"), request.get("sha256")
    if type(size_bytes) is not int:
        raise ValueError("Invalid payload size")
    if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
        raise ValueError("Invalid payload digest")
    if request["operation"] == "put_spec":
        if not 0 < size_bytes <= _MAX_SPEC_BYTES:
            raise ValueError("Attempt spec exceeds the receive size limit")
    elif not 0 <= size_bytes <= _MAX_INPUT_BYTES:
        raise ValueError("Attempt input exceeds the receive size limit")
    return size_bytes, digest


def _receive_preparation(
    source: int, selector: selectors.PollSelector, *, request: dict[str, object],
    scratch_root: Path, started: float, authorize: Authorization | None,
) -> dict[str, object] | None:
    if authorize is None:
        return None
    attempt_id = cast(str, request["attempt_id"])
    fence = cast(str, request["fence"])
    try:
        spec_sha256 = authorize(attempt_id, fence)
    except Exception:
        return None
    if spec_sha256 is None:
        return None

    operation = request["operation"]
    try:
        receiver = AttemptInputReceiver(
            scratch_root, attempt_id=attempt_id, fence=fence, spec_sha256=spec_sha256,
        )
        if operation == "publish":
            if _read_at_most(source, selector, 1, started + _STDIN_TIMEOUT):
                raise ValueError("Expected no payload after publish")
            receiver.publish()
            return {"published": True}

        size_bytes, digest = _payload_fields(request)
        # The frame and authorization lookup count toward the upload's total stdin budget.
        payload = _PayloadReader(source, selector, started + _PAYLOAD_TOTAL_TIMEOUT)
        if operation == "put_spec":
            receiver.put_spec(payload, size_bytes=size_bytes, sha256=digest)
        else:
            path = request["path"]
            if not isinstance(path, str):
                raise ValueError("Expected a declared input path")
            receiver.put_input(path, payload, size_bytes=size_bytes, sha256=digest)
        return {"stored": True, "size_bytes": size_bytes, "sha256": digest}
    except (OSError, RecursionError, SpecChangedError, UnsafeFileError, ValueError):
        return None


def _check_file(info: os.stat_result) -> None:
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o022:
        raise UnsafeFileError("Control file must be a regular file owned by the agent account")


def _check_control_file(path: Path) -> None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    _check_file(info)


def _checked_attempt(root: Path, attempt_id: str, fence: str) -> Path:
    # The operator provides trusted parents and immutable published directory/spec pairs.
    # Only a fresh attempt ID and directory can be used for a new attempt.
    if not root.is_absolute() or ".." in root.parts:
        raise UnsafeFileError("Scratch path must be absolute and free of links")
    for parent in reversed(root.parents):
        if not stat.S_ISDIR(parent.lstat().st_mode):
            raise UnsafeFileError("Scratch path must be absolute and free of links")
    attempts = root / "attempts"
    folder = attempts / attempt_id
    for directory in (root, attempts, folder):
        info = directory.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise UnsafeFileError("Attempt directories must be private to the agent account")
    with open_worker_file(folder, SPEC) as stream:
        info = os.fstat(stream.fileno())
        _check_file(info)
        if info.st_nlink != 1:
            raise UnsafeFileError("Attempt spec must belong to this folder")
        if info.st_size > _MAX_SPEC_BYTES:
            raise ValueError("Attempt spec exceeds the size limit")
        content = stream.read(_MAX_SPEC_BYTES + 1)
        if len(content) > _MAX_SPEC_BYTES:
            raise ValueError("Attempt spec exceeds the size limit")
    # Reject duplicate keys before parsing with the supervisor's spec contract.
    json.loads(content.decode("utf-8"), object_pairs_hook=_unique_fields)
    spec = ATTEMPT_SPEC.validate_json(content)
    if spec.attempt_id != attempt_id or spec.fence != fence:
        raise ValueError("Attempt identity or fence does not match its spec")
    return folder


def _record_stop(folder: Path) -> None:
    # An empty receipt can be created directly. Every caller syncs it before acknowledging,
    # including a retry that reaches the marker before the original caller syncs it.
    flags = os.O_RDONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK
    descriptor = os.open(folder / STOP, flags, 0o600)
    try:
        info = os.fstat(descriptor)
        _check_file(info)
        if info.st_mode & 0o077 or info.st_nlink != 1 or info.st_size != 0:
            raise UnsafeFileError("Stop marker must be private, unlinked elsewhere, and empty")
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    sync_directory(folder)


def serve_request(
    source: int, destination: BinaryIO, *, host_id: str, scratch_root: Path,
    authorize: Authorization | None = None, launch_command: Sequence[str] | None = None,
    authorize_read: Authorization | None = None, permit_readiness: bool = True,
) -> int:
    """Return a nonzero status and no response on refusal.

    `launch` needs both an authorizer and an operator-configured `launch_command`. Either one
    missing refuses it before scratch access. The default CLI enables neither.

    `read_journal` and `read_artifact` are read-only and need only the authorizer (see
    `attempt_reader`). Their responses are a header frame plus a bounded body, not one frame.

    The authorizer returns the trusted spec SHA-256 for the exact attempt ID and fence,
    or None to refuse. The digest comes from independent authorization state. Without an
    authorizer, preparation is refused before payload reads or scratch access.
    """
    reader = authorize_read if authorize_read is not None else authorize

    def may_write(attempt_id: str, fence: str) -> str | None:
        # Collectability is part of readiness. Recheck both exact receipts before every write,
        # not just when the controller first claims. Stop/probe still need only their fence.
        if authorize is None or reader is None:
            return None
        try:
            digest = authorize(attempt_id, fence)
            return digest if digest is not None and (reader is authorize or reader(attempt_id, fence) == digest) else None
        except Exception:
            return None

    try:
        if not _TOKEN.fullmatch(host_id):
            raise ValueError("Invalid configured agent ID")
        started = time.monotonic()
        deadline = started + _STDIN_TIMEOUT
        preparation = None
        with selectors.PollSelector() as selector:
            selector.register(source, selectors.EVENT_READ)
            request = _read_request(_read_frame(source, selector, deadline), host_id)
            operation = request["operation"]
            if operation in _PREPARE_FIELDS:
                preparation = _receive_preparation(
                    source, selector, request=request, scratch_root=scratch_root, started=started,
                    authorize=may_write,
                )
                if preparation is None:
                    return 2
            elif _read_at_most(source, selector, 1, deadline):
                raise ValueError("Expected exactly one request")
        if operation in READ_FIELDS:
            return serve_read(request, destination, scratch_root=scratch_root, authorize=reader)
        if operation == "authorize_attempt":
            digest = _authorized_launch(request, may_write, launch_command) if permit_readiness else None
            result = request | {"authorized": digest is not None}
            destination.write(_encode(result))
            destination.flush()
            return 0
        if operation == "launch":
            digest = _authorized_launch(request, may_write, launch_command)
            if digest is None or launch_command is None:
                return 2
            try:
                launch_attempt(
                    scratch_root, launch_command, attempt_id=cast(str, request["attempt_id"]),
                    fence=cast(str, request["fence"]), spec_sha256=digest,
                )
            except LaunchSpawnFailed:
                preparation = {"spec_sha256": digest, "launched": False}
            except (LaunchRefused, OSError, RecursionError, SpecChangedError, UnsafeFileError, ValueError):
                return 2
            else:
                preparation = {"spec_sha256": digest, "launched": True}
        if preparation is not None:
            result = preparation
        elif operation == "handshake":
            result = {"agent_version": _installed_version(), "capabilities": list(_CAPABILITIES)}
        else:
            attempt_id, fence = request["attempt_id"], request["fence"]
            assert isinstance(attempt_id, str) and isinstance(fence, str)
            folder = _checked_attempt(scratch_root, attempt_id, fence)
            if operation == "probe":
                for name in (STARTED, ATTEMPT_LOCK, SUPERVISOR_LOCK):
                    _check_control_file(folder / name)
                result = {"state": LocalAttemptHost(scratch_root).probe(attempt_id)}
            elif operation == "request_stop":
                _record_stop(folder)
                result = {"acknowledged": True}
            else:
                raise ValueError("Unsupported attempt operation")
        if preparation is not None:
            # Preparation acknowledgments carry only the fixed envelope and a compact result
            # that binds the payload by size and digest. Echoing the declared path could push
            # a legal request at the frame boundary past the 4,096-byte response limit.
            result = {name: request[name] for name in _REQUEST_FIELDS | _ATTEMPT_FIELDS} | preparation
            response = _encode(result)
        else:
            response = _encode(request | {"host_id": host_id} | result)
    except (OSError, PackageNotFoundError, RecursionError, SshProtocolError, UnsafeFileError, ValueError):
        return 1
    try:
        destination.write(response)
        destination.flush()
    except OSError:
        return 1
    return 0


def _load_launch_grant(path: Path) -> Authorization:
    """Read one operator-provisioned grant, separate from all attempt uploads."""
    if not path.is_absolute() or path.parent.resolve(strict=True) != path.parent:
        raise ValueError("Grant path must be absolute and free of links")
    parent = path.parent.stat()
    if parent.st_uid != os.geteuid() or parent.st_mode & 0o077:
        raise ValueError("Grant directory must be private")
    with open_worker_file(path.parent, path.name) as stream:
        info = os.fstat(stream.fileno())
        if info.st_uid != os.geteuid() or info.st_mode & 0o077 or info.st_nlink != 1 or info.st_size > 4096:
            raise ValueError("Grant file must be private and bounded")
        raw = stream.read(4097)
    if len(raw) > 4096:
        raise ValueError("Grant is too large")
    grant = json.loads(raw, object_pairs_hook=_unique_fields)
    if not isinstance(grant, dict) or grant.keys() != {"attempt_id", "fence", "spec_sha256"}:
        raise ValueError("Invalid launch grant")
    attempt, fence, digest = (grant[key] for key in ("attempt_id", "fence", "spec_sha256"))
    if not all(isinstance(value, str) and pattern.fullmatch(value) for value, pattern in
               ((attempt, _TOKEN), (fence, _TOKEN), (digest, _SHA256))):
        raise ValueError("Invalid launch grant")
    return lambda requested, supplied_fence: digest if (requested, supplied_fence) == (attempt, fence) else None


def _trusted_stage(stage: Path, scratch: Path, expected: str | None) -> bool:
    if not stage.is_absolute() or stage.is_relative_to(scratch):
        return False
    try:
        with _directory(stage.parent) as parent:
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
            with os.fdopen(os.open(stage.name, flags, dir_fd=parent), "rb") as stream:
                info = os.fstat(stream.fileno())
                if (not stat.S_ISREG(info.st_mode) or info.st_uid not in (0, os.geteuid())
                        or info.st_nlink != 1 or info.st_mode & 0o022 or not 0 < info.st_size <= 1024 * 1024):
                    return False
                return expected is None or (_SHA256.fullmatch(expected) is not None
                                            and file_digest(stream, "sha256").hexdigest() == expected)
    except (EnrollmentError, OSError, ValueError):
        return False


def main() -> int:
    parser = argparse.ArgumentParser(prog=_AGENT, allow_abbrev=False)
    parser.add_argument("--host-id", required=True)
    parser.add_argument("--scratch-root", type=Path, required=True)
    grants = parser.add_mutually_exclusive_group()
    grants.add_argument("--launch-grant", type=Path, help="Legacy single-attempt rehearsal only.")
    grants.add_argument("--grant-dir", type=Path, help="Private, operator-owned exact-attempt receipts.")
    parser.add_argument("--sft-stage", type=Path)
    parser.add_argument("--sft-stage-sha256")
    config = parser.parse_args()
    if os.environ.get("SSH_ORIGINAL_COMMAND") != _AGENT:
        return 1

    start = read = None
    command = None
    try:
        scratch = config.scratch_root.resolve(strict=True)
        if scratch != config.scratch_root:
            raise ValueError("Scratch path must be canonical")
        if config.grant_dir is not None:
            path = config.grant_dir
            if not path.is_absolute() or ".." in path.parts or path.is_relative_to(scratch):
                raise ValueError("Grants must be separate from worker scratch")
            # Read and fenced control remain usable if start has been revoked or the runner is no
            # longer available. An unauthenticated/missing start receipt never authorizes a write.
            read = worker_authorizer(path, config.host_id, "read")
            if config.sft_stage and config.sft_stage_sha256 and _trusted_stage(
                config.sft_stage, scratch, config.sft_stage_sha256,
            ):
                start = worker_authorizer(path, config.host_id, "start")
                command = (sys.executable, sys.executable, "-I", str(config.sft_stage))
        elif config.launch_grant is not None and config.sft_stage is not None:
            if config.launch_grant.is_relative_to(scratch):
                raise ValueError("Grants must be separate from worker scratch")
            read = _load_launch_grant(config.launch_grant)
            # Retain the explicit rehearsal switch, but never attest production readiness with it.
            if _trusted_stage(config.sft_stage, scratch, None):
                start = read
                command = (sys.executable, sys.executable, "-P", str(config.sft_stage))
    except (EnrollmentError, OSError, ValueError, RecursionError, UnsafeFileError):
        pass
    return serve_request(
        sys.stdin.fileno(), sys.stdout.buffer, host_id=config.host_id, scratch_root=config.scratch_root,
        authorize=start, authorize_read=read, launch_command=command, permit_readiness=config.grant_dir is not None,
    )


if __name__ == "__main__":
    sys.exit(main())
