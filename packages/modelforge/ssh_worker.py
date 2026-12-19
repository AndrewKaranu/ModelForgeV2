"""Verify and call a pinned worker's forced-command agent over one-shot SSH."""

import ipaddress
import json
import os
import re
import selectors
import signal
import struct
import subprocess
import time
from contextlib import suppress
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Literal, cast


_SSH = "/usr/bin/ssh"
_AGENT = "modelforge-agent"
_VERSION = 1
_FRAME_LENGTH = struct.Struct("!I")
_MAX_PAYLOAD = 4096
_MAX_FRAME = _FRAME_LENGTH.size + _MAX_PAYLOAD
_TOKEN = re.compile(r"[A-Za-z0-9_-]{1,128}")
_HOST_LABEL = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?")

ObservedState = Literal["not_started", "running", "orphaned", "exited"]
WorkerCapability = Literal["probe", "request_stop"]
_CAPABILITIES: tuple[WorkerCapability, ...] = ("probe", "request_stop")


class SshWorkerError(ConnectionError):
    """The call produced no verified result, including no stop acknowledgment."""


class SshLaunchRefused(Exception):
    """The authenticated agent confirmed the supervisor could not spawn."""


class SshUnavailable(SshWorkerError):
    """SSH could not be started or the session failed."""


class SshTimedOut(SshWorkerError):
    """The one-shot session exceeded its deadline."""


class SshProtocolError(SshWorkerError):
    """The agent's response is malformed or incompatible."""


class SshIdentityError(SshWorkerError):
    """The responding agent did not have the configured routing ID."""


def _installed_version() -> str:
    installed = version("modelforge")
    if not isinstance(installed, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.!+_-]{0,127}", installed):
        raise ValueError("Invalid installed ModelForge version")
    return installed


def _valid_host(host: str) -> bool:
    if ":" in host and "%" not in host:
        with suppress(ValueError):
            ipaddress.IPv6Address(host)
            return True
    return len(host) <= 253 and all(_HOST_LABEL.fullmatch(label) for label in host.removesuffix(".").split("."))


@dataclass(frozen=True)
class SshWorkerConfig:
    """Local configuration with an explicit key and a controller-owned host-key pin file."""

    host: str
    user: str
    known_hosts: Path
    identity_file: Path
    host_id: str
    port: int = 22
    timeout: float = 5.0
    identity_sha256: str | None = None

    def __post_init__(self) -> None:
        if not _valid_host(self.host):
            raise ValueError("Invalid SSH host")
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}", self.user):
            raise ValueError("Invalid SSH user")
        if type(self.port) is not int or not 1 <= self.port <= 65535:
            raise ValueError("Invalid SSH port")
        if isinstance(self.timeout, bool) or not 0 < self.timeout <= 60:
            raise ValueError("SSH timeout must be greater than zero and at most 60 seconds")
        if not _TOKEN.fullmatch(self.host_id):
            raise ValueError("Invalid pinned agent host ID")
        if self.identity_sha256 is not None and not re.fullmatch(r"[0-9a-f]{64}", self.identity_sha256):
            raise ValueError("Invalid pinned SSH credential digest")
        for path in (self.known_hosts, self.identity_file):
            # OpenSSH parses -o values as configuration and expands tokens in these paths.
            if not re.fullmatch(r"/[A-Za-z0-9_./ -]+", str(path)):
                raise ValueError("SSH key paths must be absolute and contain no SSH configuration syntax")


@dataclass(frozen=True)
class VerifiedSshWorkerProfile:
    """In-memory evidence from a successful handshake for this SSH configuration."""

    config: SshWorkerConfig
    protocol_version: int
    agent_version: str
    capabilities: tuple[WorkerCapability, ...]

    @property
    def host_id(self) -> str:
        return self.config.host_id


class SshWorkerTransport:
    def __init__(self, config: SshWorkerConfig) -> None:
        self._config = config

    @property
    def host_id(self) -> str:
        """The agent ID configured for this host-key pin."""
        return self._config.host_id

    def verify_profile(self) -> VerifiedSshWorkerProfile:
        """Verify the configured host and agent in one read-only SSH call."""
        try:
            expected_version = _installed_version()
        except (OSError, PackageNotFoundError, ValueError):
            raise SshUnavailable("Could not determine the local ModelForge version") from None
        request = {"version": _VERSION, "operation": "handshake", "host_id": self.host_id}
        response = self._call(request, {"agent_version", "capabilities"})
        if response["agent_version"] != expected_version:
            raise SshProtocolError("SSH worker agent version did not match the local ModelForge version")
        if response["capabilities"] != list(_CAPABILITIES):
            raise SshProtocolError("SSH worker returned an invalid capability list")
        return VerifiedSshWorkerProfile(self._config, _VERSION, expected_version, _CAPABILITIES)

    def probe(self, attempt_id: str, *, fence: str) -> ObservedState:
        state = self._attempt_call("probe", attempt_id, fence, "state")
        if state not in ("not_started", "running", "orphaned", "exited"):
            raise SshProtocolError("SSH worker returned an invalid process state")
        return cast(ObservedState, state)

    def request_stop(self, attempt_id: str, *, fence: str) -> None:
        """Return after the agent acknowledges durable receipt of the stop request."""
        if self._attempt_call("request_stop", attempt_id, fence, "acknowledged") is not True:
            raise SshProtocolError("SSH worker did not acknowledge the stop request")

    def verify_authorized(self, attempt_id: str, *, fence: str, spec_sha256: str) -> bool:
        """Verify one exact start/read authorization without staging or running anything."""
        if not _TOKEN.fullmatch(attempt_id) or not _TOKEN.fullmatch(fence):
            raise ValueError("Invalid SSH worker attempt ID or fence")
        if re.fullmatch(r"[0-9a-f]{64}", spec_sha256) is None:
            raise ValueError("Invalid attempt spec digest")
        response = self._call({
            "version": _VERSION, "operation": "authorize_attempt", "host_id": self.host_id,
            "attempt_id": attempt_id, "fence": fence, "spec_sha256": spec_sha256,
        }, {"authorized"})
        return response["authorized"] is True

    def launch(self, attempt_id: str, *, fence: str, spec_sha256: str) -> None:
        """Request the fixed launch operation; a missing reply is not evidence of no launch."""
        if not _TOKEN.fullmatch(attempt_id) or not _TOKEN.fullmatch(fence):
            raise ValueError("Invalid SSH worker attempt ID or fence")
        if re.fullmatch(r"[0-9a-f]{64}", spec_sha256) is None:
            raise ValueError("Invalid attempt spec digest")
        response = self._call({
            "version": _VERSION, "operation": "launch", "host_id": self.host_id,
            "attempt_id": attempt_id, "fence": fence, "spec_sha256": spec_sha256,
        }, {"launched"})
        if response["launched"] is False:
            raise SshLaunchRefused("The worker could not start its supervisor")
        if response["launched"] is not True:
            raise SshProtocolError("SSH worker did not acknowledge the launch request")

    def _attempt_call(self, operation: WorkerCapability, attempt_id: str, fence: str, result: str) -> object:
        if not _TOKEN.fullmatch(attempt_id) or not _TOKEN.fullmatch(fence):
            raise ValueError("Invalid SSH worker attempt ID or fence")
        request: dict[str, object] = {
            "version": _VERSION, "operation": operation, "host_id": self.host_id,
            "attempt_id": attempt_id, "fence": fence,
        }
        return self._call(request, {result})[result]

    def _call(self, request: dict[str, object], results: set[str]) -> dict[str, object]:
        frame = _exchange(self._argv(), _encode(request), self._config.timeout)
        response = _decode(frame)
        if response.keys() != request.keys() | results or type(response["version"]) is not int:
            raise SshProtocolError("SSH worker returned an invalid response envelope")
        if response["host_id"] != request["host_id"]:
            raise SshIdentityError("SSH worker agent identity did not match the pin")
        if any(response[name] != value for name, value in request.items()):
            raise SshProtocolError("SSH worker response did not match the request")
        return response

    def _argv(self) -> list[str]:
        config = self._config
        if config.identity_sha256 is not None:
            from .ssh_enrollment import EnrollmentError, identity_sha256
            try:
                matches = identity_sha256(config.identity_file) == config.identity_sha256
            except EnrollmentError:
                matches = False
            if not matches:
                raise SshUnavailable("The original pinned SSH credential is missing or changed")
        return [
            _SSH, "-F", os.devnull, "-T",
            "-oBatchMode=yes", "-oStrictHostKeyChecking=yes", "-oGlobalKnownHostsFile=none",
            f'-oUserKnownHostsFile="{config.known_hosts}"', "-oCheckHostIP=no", "-oVerifyHostKeyDNS=no",
            "-oUpdateHostKeys=no",
            "-oPreferredAuthentications=publickey", "-oIdentitiesOnly=yes", "-oIdentityAgent=none",
            f'-oIdentityFile="{config.identity_file}"', "-oCertificateFile=none",
            "-oForwardAgent=no", "-oForwardX11=no", "-oClearAllForwardings=yes", "-oControlPath=none",
            "-l", config.user, "-p", str(config.port), "--", config.host, _AGENT,
        ]


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return fields


def _encode(fields: dict[str, object]) -> bytes:
    payload = json.dumps(fields, separators=(",", ":")).encode("utf-8")
    return _FRAME_LENGTH.pack(len(payload)) + payload


def _decode(frame: bytes | bytearray) -> dict[str, object]:
    if len(frame) < _FRAME_LENGTH.size:
        raise SshProtocolError("SSH worker response frame is missing or truncated")
    (length,) = _FRAME_LENGTH.unpack_from(frame)
    if not 0 < length <= _MAX_PAYLOAD or len(frame) != _FRAME_LENGTH.size + length:
        raise SshProtocolError("SSH worker response frame has an invalid length")
    try:
        response = json.loads(frame[_FRAME_LENGTH.size:].decode("utf-8"), object_pairs_hook=_unique_fields)
    except (ValueError, RecursionError):
        raise SshProtocolError("SSH worker response is not valid JSON") from None
    if not isinstance(response, dict):
        raise SshProtocolError("SSH worker response is not a JSON object")
    return response


def _remaining(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise SshTimedOut("SSH worker call timed out")
    return remaining


def _exchange(argv: list[str], request: bytes, timeout: float) -> bytearray:
    deadline = time.monotonic() + timeout
    try:
        with subprocess.Popen(
            argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            env={"LC_ALL": "C"}, start_new_session=True,
        ) as process:
            try:
                return _exchange_pipes(process, request, deadline)
            finally:
                if process.returncode is None:
                    # Only the local SSH session belongs to this call. Reap it on context exit.
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
    except SshWorkerError:
        raise
    except subprocess.TimeoutExpired:
        raise SshTimedOut("SSH worker call timed out") from None
    except OSError:
        raise SshUnavailable("SSH worker connection could not be opened") from None


def _exchange_pipes(process: subprocess.Popen[bytes], request: bytes, deadline: float) -> bytearray:
    assert process.stdin is not None and process.stdout is not None
    stdin, stdout = process.stdin.fileno(), process.stdout.fileno()
    frame = bytearray()
    written = 0
    with selectors.DefaultSelector() as selector:
        os.set_blocking(stdin, False)
        os.set_blocking(stdout, False)
        selector.register(stdin, selectors.EVENT_WRITE)
        selector.register(stdout, selectors.EVENT_READ)
        while selector.get_map():
            for key, _ in selector.select(_remaining(deadline)):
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
                    chunk = os.read(stdout, _MAX_FRAME + 1 - len(frame))
                    if not chunk:
                        selector.unregister(stdout)
                        continue
                    frame.extend(chunk)
                    if len(frame) > _MAX_FRAME:
                        raise SshProtocolError("SSH worker response exceeded the frame limit")
    if process.wait(timeout=_remaining(deadline)) != 0:
        raise SshUnavailable("SSH worker session failed")
    if written != len(request):
        raise SshProtocolError("SSH worker request could not be sent in full")
    return frame
