"""Controller-side journal and artifact reads from one pinned SSH worker (#71).

`SshAttemptJournal` implements `AttemptJournal` for exactly one attempt, fence and independently
authorized spec digest. It sends only the two fixed read operations in `ssh_read_contract`, through
the pinned SSH argv of `SshWorkerTransport`. It never sends a command, a range or an offset.

Nothing unverified is returned. A response must echo the request, carry exactly the declared body
and end at EOF with a clean SSH exit. Journal lines must be canonical, contiguous and for this
attempt and fence. An artifact is received into a private spool, checked against the size and
digest the journal declared, and only then opened for the caller. A damaged or interrupted
transfer raises `SshWorkerError` (a `ConnectionError`) and the caller repeats it from the start.
"""

import io
import os
import selectors
import signal
import subprocess
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import suppress
from contextvars import ContextVar
from threading import Event
from hashlib import sha256
from typing import BinaryIO

from pydantic import ValidationError

from . import ssh_read_contract as contract
from .dataset_contracts import ArtifactRef
from .ssh_worker import (
    SshIdentityError, SshProtocolError, SshTimedOut, SshUnavailable, SshWorkerConfig, SshWorkerError,
    SshWorkerTransport, _encode, _remaining,
)
from .training_contracts import ArtifactFile
from .worker_protocol import WorkerMessage

# (argv, request frame, timeout seconds, maximum response bytes) -> the complete response.
# The transport must enforce the deadline and the byte limit, and raise unless the session
# exits cleanly after EOF. `exchange_spooled` is the real one.
ReadTransport = Callable[[list[str], bytes, float, int], BinaryIO]

# Budget for the slow nested SSH route into WSL as well as direct LAN sessions.
# This is an absolute deadline, not a per-chunk timeout; the byte cap still applies.
_MIN_BYTES_PER_SECOND = 64 * 1024
_MAX_TRANSFER_SECONDS = 6 * 60 * 60
_read_cancel: ContextVar[Event | None] = ContextVar("_read_cancel", default=None)


def _check_read_cancel() -> None:
    if (cancel := _read_cancel.get()) is not None and cancel.is_set():
        raise SshUnavailable("SSH artifact collection was cancelled")


def _read_wait(deadline: float) -> float:
    _check_read_cancel()
    remaining = _remaining(deadline)
    return remaining if _read_cancel.get() is None else min(remaining, 0.25)


def exchange_spooled(argv: list[str], request: bytes, timeout: float, max_bytes: int) -> BinaryIO:
    """Run one SSH session and spool its stdout to a private unlinked file, rewound to the start."""
    _check_read_cancel()
    spool = tempfile.TemporaryFile()
    try:
        deadline = time.monotonic() + timeout
        with subprocess.Popen(
            argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            env={"LC_ALL": "C"}, start_new_session=True,
        ) as process:
            try:
                _pump(process, request, deadline, spool, max_bytes)
            finally:
                if process.returncode is None:
                    # macOS reports a group with no running processes as a permission error.
                    with suppress(ProcessLookupError, PermissionError):
                        os.killpg(process.pid, signal.SIGKILL)
        spool.seek(0)
        return spool
    except BaseException as error:
        spool.close()
        # Check ours first: `SshWorkerError` is a `ConnectionError`, which is an `OSError`.
        if isinstance(error, SshWorkerError):
            raise
        if isinstance(error, subprocess.TimeoutExpired):
            raise SshTimedOut("SSH worker call timed out") from None
        if isinstance(error, OSError):
            raise SshUnavailable("SSH worker connection could not be used") from None
        raise


def _pump(process: subprocess.Popen[bytes], request: bytes, deadline: float, spool: BinaryIO, max_bytes: int) -> None:
    assert process.stdin is not None and process.stdout is not None
    stdin, stdout = process.stdin.fileno(), process.stdout.fileno()
    written = received = 0
    with selectors.DefaultSelector() as selector:
        os.set_blocking(stdin, False)
        os.set_blocking(stdout, False)
        selector.register(stdin, selectors.EVENT_WRITE)
        selector.register(stdout, selectors.EVENT_READ)
        while selector.get_map():
            for key, _ in selector.select(_read_wait(deadline)):
                if key.fd == stdin:
                    try:
                        written += os.write(stdin, request[written:])
                        if written < len(request):
                            continue
                    except BrokenPipeError:
                        pass
                    selector.unregister(stdin)
                    process.stdin.close()
                else:
                    chunk = os.read(stdout, min(contract.CHUNK_BYTES, max_bytes + 1 - received))
                    if not chunk:
                        selector.unregister(stdout)
                        continue
                    received += len(chunk)
                    if received > max_bytes:
                        raise SshProtocolError("SSH worker response exceeded its limit")
                    spool.write(chunk)
    while True:
        try:
            status = process.wait(timeout=_read_wait(deadline))
            break
        except subprocess.TimeoutExpired:
            if _read_cancel.get() is None:
                raise
    if status != 0:
        raise SshUnavailable("SSH worker session failed")
    if written != len(request):
        raise SshProtocolError("SSH worker request could not be sent in full")


class _Body(io.RawIOBase):
    """The verified body of a spooled response. Closing it closes the spool."""

    def __init__(self, spool: BinaryIO, start: int, size: int) -> None:
        super().__init__()
        self._spool = spool
        self._remaining = size
        spool.seek(start)

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: bytearray | memoryview) -> int:
        _check_read_cancel()
        count = min(len(buffer), self._remaining)
        if count == 0:
            return 0
        got = self._spool.readinto(memoryview(buffer)[:count])  # type: ignore[attr-defined]
        if not got:
            raise SshProtocolError("The spooled artifact ended early")
        self._remaining -= got
        return got

    def close(self) -> None:
        try:
            self._spool.close()
        finally:
            super().close()


class SshAttemptJournal:
    """Read one attempt's journal and the files its messages name. Implements `AttemptJournal`."""

    def __init__(
        self, config: SshWorkerConfig, *, attempt_id: str, fence: str, spec_sha256: str,
        transport: ReadTransport = exchange_spooled,
    ) -> None:
        # Validate the binding once, so every later request is built from checked values.
        contract.journal_request(config.host_id, attempt_id, fence, spec_sha256, 0)
        self._config = config
        self._attempt_id, self._fence, self._spec_sha256 = attempt_id, fence, spec_sha256
        self._transport = transport
        self._worker = SshWorkerTransport(config)

    def _bound(self, attempt_id: str) -> None:
        if attempt_id != self._attempt_id:
            raise ValueError("This journal client is bound to a different attempt")

    # ==================== Journal ====================

    def read_messages(self, attempt_id: str, after: int) -> Iterator[WorkerMessage]:
        """Yield complete messages after the saved cursor. Each response is verified before any of it is yielded."""
        self._bound(attempt_id)
        cursor = contract.check_cursor(after)
        while True:
            messages, more = self._read_batch(cursor)
            yield from messages
            if not more:
                return
            cursor = messages[-1].number

    def _read_batch(self, after: int) -> tuple[list[WorkerMessage], bool]:
        config = self._config
        request = contract.journal_request(
            config.host_id, self._attempt_id, self._fence, self._spec_sha256, after,
        )
        limit = contract.HEADER_LIMIT + contract.MAX_JOURNAL_BYTES
        with self._transport(self._worker._argv(), _encode(request), config.timeout, limit) as spool:
            data = spool.read(limit + 1)
        if len(data) > limit:
            raise SshProtocolError("SSH worker response exceeded its limit")
        header, start = contract.split_header(data)
        self._check_echo(header, request, {"count", "body_bytes", "body_sha256", "more"})
        count, size, digest, more = header["count"], header["body_bytes"], header["body_sha256"], header["more"]
        if (type(count) is not int or type(size) is not int or type(more) is not bool or type(digest) is not str
                or not 0 <= count <= contract.MAX_JOURNAL_MESSAGES or not 0 <= size <= contract.MAX_JOURNAL_BYTES
                or (count == 0) != (size == 0) or (more and count == 0)):
            raise SshProtocolError("SSH worker journal response has invalid bounds")
        body = data[start:]
        if len(body) != size or contract.body_digest(body) != digest:
            raise SshProtocolError("SSH worker journal response is incomplete or damaged")
        return self._parse(body, count, after), more

    def _parse(self, body: bytes, count: int, after: int) -> list[WorkerMessage]:
        lines = body.split(b"\n")
        if lines.pop() != b"" or len(lines) != count:
            raise SshProtocolError("SSH worker journal response has an incomplete message")
        messages = []
        for expected, line in enumerate(lines, after + 1):
            try:
                message = WorkerMessage.model_validate_json(line)
            except ValidationError:
                raise SshProtocolError("SSH worker sent an invalid journal message") from None
            # Canonical form is what the message key hashes, so identity can't be altered in transit.
            if (message.model_dump_json().encode("utf-8") != line or message.number != expected
                    or (message.attempt_id, message.fence) != (self._attempt_id, self._fence)):
                raise SshProtocolError("SSH worker sent a journal message that is out of order or for another attempt")
            messages.append(message)
        return messages

    # ==================== Artifacts ====================

    def open_output_file(self, attempt_id: str, file: ArtifactFile, folder: str = "") -> BinaryIO:
        """Return a verified, whole copy of a file the journal names. Nothing is returned if it can't be verified."""
        self._bound(attempt_id)
        config, ref = self._config, file.artifact
        request = contract.artifact_request(
            config.host_id, self._attempt_id, self._fence, self._spec_sha256, folder=folder, path=file.path,
            size_bytes=ref.size_bytes, sha256=ref.sha256,
        )
        timeout = config.timeout + min(ref.size_bytes / _MIN_BYTES_PER_SECOND, _MAX_TRANSFER_SECONDS)
        spool = self._transport(self._worker._argv(), _encode(request), timeout, contract.HEADER_LIMIT + ref.size_bytes)
        try:
            return self._verified_body(spool, request, ref)
        except BaseException:
            spool.close()
            raise

    def _verified_body(self, spool: BinaryIO, request: dict[str, object], ref: ArtifactRef) -> BinaryIO:
        spool.seek(0)
        prefix = spool.read(4)
        if len(prefix) != 4:
            raise SshProtocolError("SSH worker response frame is missing or truncated")
        length = int.from_bytes(prefix, "big")
        if not 0 < length <= contract.HEADER_LIMIT - 4:
            raise SshProtocolError("SSH worker response header is invalid")
        header, start = contract.split_header(prefix + spool.read(length))
        self._check_echo(header, request, {"body_bytes"})
        if type(header["body_bytes"]) is not int or header["body_bytes"] != ref.size_bytes:
            raise SshProtocolError("SSH worker artifact size did not match the journal")
        if spool.seek(0, os.SEEK_END) != start + ref.size_bytes:
            raise SshProtocolError("SSH worker artifact is incomplete or has trailing bytes")
        spool.seek(start)
        digest = sha256()
        while chunk := spool.read(contract.CHUNK_BYTES):
            _check_read_cancel()
            digest.update(chunk)
        if digest.hexdigest() != ref.sha256:
            raise SshProtocolError("SSH worker artifact did not match the journal digest")
        return io.BufferedReader(_Body(spool, start, ref.size_bytes))  # type: ignore[return-value]

    # ==================== Shared ====================

    def _check_echo(self, header: dict[str, object], request: dict[str, object], results: set[str]) -> None:
        if header.keys() != request.keys() | results:
            raise SshProtocolError("SSH worker returned an invalid response envelope")
        if header["host_id"] != request["host_id"]:
            raise SshIdentityError("SSH worker agent identity did not match the pin")
        for name, value in request.items():
            # Compare types too, so `true` can't stand in for `1`.
            if type(header[name]) is not type(value) or header[name] != value:
                raise SshProtocolError("SSH worker response did not match the request")


__all__ = ["ReadTransport", "SshAttemptJournal", "SshWorkerError", "exchange_spooled"]
