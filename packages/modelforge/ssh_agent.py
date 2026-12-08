"""Serve one handshake, probe, or stop frame from an OpenSSH forced command."""

import argparse
import json
import os
import selectors
import stat
import sys
import time
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from typing import BinaryIO

from .local_attempt_host import LocalAttemptHost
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


def _read_frame(source: int) -> bytes:
    deadline = time.monotonic() + _STDIN_TIMEOUT
    with selectors.PollSelector() as selector:
        selector.register(source, selectors.EVENT_READ)

        def read_at_most(size: int) -> bytes:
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

        header = read_at_most(_FRAME_LENGTH.size)
        if len(header) != _FRAME_LENGTH.size:
            raise ValueError("Missing request length")
        (length,) = _FRAME_LENGTH.unpack(header)
        if not 0 < length <= _MAX_PAYLOAD:
            raise ValueError("Invalid request length")
        payload = read_at_most(length)
        if len(payload) != length or read_at_most(1):
            raise ValueError("Expected exactly one request")
        return header + payload


def _read_request(source: int, host_id: str) -> dict[str, object]:
    request = _decode(_read_frame(source))
    operation = request.get("operation")
    if operation == "handshake":
        fields = _REQUEST_FIELDS
    elif operation in _CAPABILITIES:
        fields = _REQUEST_FIELDS | _ATTEMPT_FIELDS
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


def serve_request(source: int, destination: BinaryIO, *, host_id: str, scratch_root: Path) -> int:
    """Return a nonzero status and no response on refusal."""
    try:
        if not _TOKEN.fullmatch(host_id):
            raise ValueError("Invalid configured agent ID")
        request = _read_request(source, host_id)
        operation = request["operation"]
        if operation == "handshake":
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
        response = _encode(request | {"host_id": host_id} | result)
    except (OSError, PackageNotFoundError, RecursionError, SshProtocolError, UnsafeFileError, ValueError):
        return 1
    try:
        destination.write(response)
        destination.flush()
    except OSError:
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog=_AGENT, allow_abbrev=False)
    parser.add_argument("--host-id", required=True)
    parser.add_argument("--scratch-root", type=Path, required=True)
    config = parser.parse_args()
    if os.environ.get("SSH_ORIGINAL_COMMAND") != _AGENT:
        return 1
    return serve_request(
        sys.stdin.fileno(), sys.stdout.buffer, host_id=config.host_id, scratch_root=config.scratch_root,
    )


if __name__ == "__main__":
    sys.exit(main())
