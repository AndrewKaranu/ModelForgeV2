"""Private operator receipts for one exact SSH training attempt. No browser or SSH writes."""

import json
import os
import stat
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from .ssh_enrollment import EnrollmentError, _directory
from .ssh_worker import _TOKEN, _unique_fields
from .worker_protocol import AttemptSpec, write_new

_TOKEN_TEXT = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,128}$")]
_SHA = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
_MAX = 4096
Scope = Literal["start", "read"]


class AttemptGrant(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    schema_version: Literal[1] = 1
    worker_id: _TOKEN_TEXT
    target_sha256: _SHA
    run_id: _TOKEN_TEXT
    attempt_id: _TOKEN_TEXT
    fence: _TOKEN_TEXT
    spec_sha256: _SHA


def exact_grant(spec: AttemptSpec, worker_id: str, target_sha256: str) -> AttemptGrant:
    return AttemptGrant(
        worker_id=worker_id, target_sha256=target_sha256, run_id=spec.run_id, attempt_id=spec.attempt_id,
        fence=spec.fence, spec_sha256=sha256(spec.encode()).hexdigest(),
    )


def _private(directory: int) -> None:
    info = os.fstat(directory)
    if info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise ValueError("Use an operator-owned, private receipt directory")


def _read(directory: int, name: str) -> AttemptGrant:
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    with os.fdopen(os.open(name, flags, dir_fd=directory), "rb") as stream:
        info = os.fstat(stream.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_nlink != 1
                or info.st_mode & 0o077 or not 0 < info.st_size <= _MAX):
            raise ValueError("Use an operator-owned, private receipt file")
        content = stream.read(_MAX + 1)
    if len(content) > _MAX:
        raise ValueError("Receipt exceeds its size limit")
    return AttemptGrant.model_validate(json.loads(content, object_pairs_hook=_unique_fields))


def read_request(path: Path) -> AttemptGrant:
    with _directory(path.parent) as directory:
        _private(directory)
        return _read(directory, path.name)


def write_request(path: Path, grant: AttemptGrant) -> None:
    with _directory(path.parent) as directory:
        _private(directory)
        _publish(directory, path.name, grant)


def _publish(directory: int, name: str, grant: AttemptGrant) -> None:
    try:
        write_new(Path(name), grant.model_dump_json().encode(), dir_fd=directory)
    except FileExistsError:
        if _read(directory, name) != grant:
            raise ValueError("An existing receipt does not match this attempt") from None
        os.fsync(directory)


def _name(attempt_id: str, scope: Scope) -> str:
    if not _TOKEN.fullmatch(attempt_id) or scope not in ("start", "read"):
        raise ValueError("Invalid attempt receipt")
    return f"{attempt_id}.{scope}.json"


def install_grant(root: Path, grant: AttemptGrant, *, scopes: tuple[Scope, ...]) -> None:
    """Each receipt is durable and no-replace. Install read first if enabling both."""
    with _directory(root) as directory:
        _private(directory)
        for scope in scopes:
            _publish(directory, _name(grant.attempt_id, scope), grant)


def lookup_grant(root: Path, attempt_id: str, scope: Scope) -> AttemptGrant | None:
    try:
        with _directory(root) as directory:
            _private(directory)
            grant = _read(directory, _name(attempt_id, scope))
        return grant if grant.attempt_id == attempt_id else None
    except (EnrollmentError, OSError, ValueError, RecursionError):
        return None


def worker_authorizer(root: Path, worker_id: str, scope: Scope) -> Callable[[str, str], str | None]:
    """Resolve each request afresh. Removing start does not revoke collection."""
    def authorize(attempt_id: str, fence: str) -> str | None:
        grant = lookup_grant(root, attempt_id, scope)
        return grant.spec_sha256 if grant and (grant.worker_id, grant.fence) == (worker_id, fence) else None

    return authorize
