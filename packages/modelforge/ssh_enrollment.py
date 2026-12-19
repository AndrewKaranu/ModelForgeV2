"""Verify a pre-pinned SSH worker and publish its local profile once."""

import base64
import json
import os
import re
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from hmac import compare_digest
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir

from .ssh_worker import SshWorkerConfig, SshWorkerError, SshWorkerTransport
from .worker_protocol import write_new


_PROFILE_DIR = "ssh-workers"
_MAX_PIN_BYTES = 8192
_KEY_TYPE = re.compile(rb"ssh-ed25519|ssh-rsa|ecdsa-sha2-nistp(?:256|384|521)")
_PIN_LINE = re.compile(rb"[ \t]*([^ \t\r\n]+)[ \t]+([^ \t\r\n]+)[ \t]+([A-Za-z0-9+/=]+)(?:[ \t]+[ -~]*)?")


class EnrollmentError(Exception):
    """An enrollment refusal with a message safe to show to the operator."""


class ExistingProfile(EnrollmentError):
    """The worker ID already has an entry in the profile store."""


class FingerprintMismatch(EnrollmentError):
    """The independently confirmed fingerprint differs from the configured pin."""


def _absolute_path(path: Path) -> None:
    if path.anchor != "/" or ".." in path.parts:
        raise EnrollmentError("Enrollment paths must be absolute and contain no parent traversal")


@contextmanager
def _directory(path: Path) -> Iterator[int]:
    """Open a trusted directory from the root, without following symlinks."""
    _absolute_path(path)
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    descriptor = None
    try:
        for part in path.parts:
            child = os.open(part, flags, dir_fd=descriptor)
            if descriptor is not None:
                os.close(descriptor)
            descriptor = child
            info = os.fstat(descriptor)
            if info.st_uid not in (0, os.geteuid()) or (info.st_mode & 0o022 and not info.st_mode & stat.S_ISVTX):
                raise EnrollmentError("Enrollment paths must have trusted parent directories")
        assert descriptor is not None
        yield descriptor
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _input_file(info: os.stat_result, *, private: bool) -> bool:
    forbidden = 0o077 if private else 0o022
    return (stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_uid == os.geteuid()
            and info.st_size > 0 and not info.st_mode & forbidden)


def _check_identity(path: Path) -> None:
    _absolute_path(path)
    try:
        with _directory(path.parent) as parent:
            info = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
            if not _input_file(info, private=True) or not info.st_mode & stat.S_IRUSR:
                raise EnrollmentError("Use an owned, private SSH identity file")
    except (OSError, ValueError):
        raise EnrollmentError("Could not access the SSH identity file") from None


def identity_sha256(path: Path) -> str:
    """Fingerprint a checked identity without copying it or exposing its contents."""
    _absolute_path(path)
    limit = 128 * 1024
    try:
        with _directory(path.parent) as parent:
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
            with os.fdopen(os.open(path.name, flags, dir_fd=parent), "rb") as stream:
                info = os.fstat(stream.fileno())
                if not _input_file(info, private=True) or info.st_size > limit:
                    raise EnrollmentError("Use an owned, private SSH identity file")
                encoded = stream.read(limit + 1)
                if len(encoded) != info.st_size:
                    raise EnrollmentError("Could not read the complete SSH identity file")
                return sha256(encoded).hexdigest()
    except (OSError, ValueError):
        raise EnrollmentError("Could not access a bounded SSH identity file") from None


def _key_fields(payload: bytes, count: int) -> list[bytes]:
    fields = []
    for _ in range(count):
        size = int.from_bytes(payload[:4], "big")
        if not 0 < size <= len(payload) - 4:
            return []
        fields.append(payload[4:4 + size])
        payload = payload[4 + size:]
    return fields if not payload else []


def _read_pin(config: SshWorkerConfig) -> str:
    path = config.known_hosts
    _absolute_path(path)
    try:
        with _directory(path.parent) as parent:
            descriptor = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        with os.fdopen(descriptor, "rb") as stream:
            if not _input_file(os.fstat(stream.fileno()), private=False):
                raise EnrollmentError("Use an owned known_hosts file with one preverified public key")
            raw = stream.read(_MAX_PIN_BYTES + 1)
    except (OSError, ValueError):
        raise EnrollmentError("Could not read the preverified known_hosts file") from None

    host = config.host.lower()
    destination = (host if config.port == 22 else f"[{host}]:{config.port}").encode("ascii")
    line = _PIN_LINE.fullmatch(raw.removesuffix(b"\n").removesuffix(b"\r")) if len(raw) <= _MAX_PIN_BYTES else None
    if line is None or line[1] != destination or not _KEY_TYPE.fullmatch(line[2]):
        raise EnrollmentError("The pin must contain one plain public key for the exact SSH destination")
    key_type, encoded = line[2], line[3]
    try:
        payload = base64.b64decode(encoded, validate=True)
    except ValueError:
        payload = b""
    fields = _key_fields(payload, 2 if key_type == b"ssh-ed25519" else 3)
    if (fields[:1] != [key_type] or base64.b64encode(payload) != encoded
            or (key_type == b"ssh-ed25519" and len(fields[1]) != 32)
            or (key_type.startswith(b"ecdsa-") and fields[1] != key_type.removeprefix(b"ecdsa-sha2-"))):
        raise EnrollmentError("The preverified SSH public key is malformed")
    return (b" ".join((destination, key_type, encoded)) + b"\n").decode("ascii")


@contextmanager
def _pin_snapshot(pin: str) -> Iterator[Path]:
    """Give OpenSSH a private copy of the validated pin for one call."""
    temp = Path(gettempdir()).resolve(strict=True)
    with _directory(temp), TemporaryDirectory(dir=temp, prefix="modelforge-ssh-") as scratch:
        snapshot = Path(scratch) / "known_hosts"
        write_new(snapshot, pin.encode("ascii"))
        yield snapshot


@contextmanager
def _store_directory(parent: int, name: str, *, private: bool, create: bool) -> Iterator[int]:
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        descriptor = os.open(name, flags, dir_fd=parent)
    except FileNotFoundError:
        if not create:
            raise
        try:
            os.mkdir(name, mode=0o700, dir_fd=parent)
        except FileExistsError:
            pass
        descriptor = os.open(name, flags, dir_fd=parent)
    try:
        info = os.fstat(descriptor)
        forbidden = 0o077 if private else 0o022
        if info.st_uid != os.geteuid() or info.st_mode & forbidden or info.st_mode & 0o700 != 0o700:
            raise EnrollmentError("The SSH worker store requires owned, writable directories and a private profile folder")
        if create:
            os.fsync(parent)
        yield descriptor
    finally:
        os.close(descriptor)


def _profile(parent: int, data_dir: str, name: Path, *, content: bytes | None = None) -> None:
    create = content is not None
    try:
        with _store_directory(parent, data_dir, private=False, create=create) as data:
            with _store_directory(data, _PROFILE_DIR, private=True, create=create) as store:
                if content is not None:
                    write_new(name, content, dir_fd=store)
                else:
                    os.stat(name, dir_fd=store, follow_symlinks=False)
                    raise FileExistsError
    except FileExistsError:
        raise ExistingProfile("An SSH worker profile already exists for this worker ID") from None
    except FileNotFoundError:
        if create:
            raise


def enroll_ssh_worker(config: SshWorkerConfig, data_dir: Path, *, confirmed_fingerprint: str | None = None) -> None:
    """Check one worker over SSH and store the pin and a local credential reference."""
    if os.name != "posix":
        raise EnrollmentError("SSH worker enrollment requires a POSIX controller")
    _absolute_path(data_dir)
    if not data_dir.name or config.host_id.lower() == "local":
        raise EnrollmentError("Choose a data directory and a worker ID other than local")
    name = Path(config.host_id.lower() + ".json")
    try:
        with _directory(data_dir.parent) as parent:
            _profile(parent, data_dir.name, name)
            _check_identity(config.identity_file)
            pin = _read_pin(config)
            if confirmed_fingerprint is not None:
                digest = sha256(base64.b64decode(pin.split()[2], validate=True)).digest()
                fingerprint = "SHA256:" + base64.b64encode(digest).decode("ascii").rstrip("=")
                if not compare_digest(fingerprint, confirmed_fingerprint):
                    raise FingerprintMismatch("The confirmed fingerprint does not match the configured host key")
            with _pin_snapshot(pin) as snapshot:
                verified = SshWorkerTransport(replace(config, known_hosts=snapshot)).verify_profile()
            record = {
                "schema_version": 1,
                "host_id": config.host_id,
                "host": config.host,
                "port": config.port,
                "user": config.user,
                "host_key_pin": pin,
                "identity_file": str(config.identity_file),
                "timeout": config.timeout,
                "protocol_version": verified.protocol_version,
                "agent_version": verified.agent_version,
                "capabilities": verified.capabilities,
            }
            _profile(parent, data_dir.name, name, content=(json.dumps(record, indent=2) + "\n").encode("utf-8"))
    except SshWorkerError:
        raise
    except (OSError, ValueError):
        raise EnrollmentError("Could not access or save the SSH worker profile in the data directory") from None
