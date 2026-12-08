"""A read-only, redacted list of the SSH workers saved by `modelforge worker enroll`.

The list reads the profile files under `<data dir>/ssh-workers` and nothing else. It never connects to a worker, runs
`ssh`, resolves a name, or creates, repairs or deletes anything. A profile holds the worker's host, user, port, pin and the
path of the local client key. None of that is in the response. The response holds the worker ID the operator chose, the
saved handshake evidence (protocol version, agent version, capabilities) and counts.

The evidence was seen once, at enrollment. It isn't a current connection and it says nothing about the runtime or the GPU.

The read is bounded: a fixed number of entries, a fixed file size, no links, only owned private files, and a non-blocking
open so a FIFO can't hang the request. An unsafe or unreadable folder is reported as unavailable, and an entry that isn't a
valid version 1 profile is counted, never shown or parsed further.
"""

import base64
import json
import os
import re
import stat
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from pydantic import ConfigDict, Field, StrictFloat, StrictInt, StrictStr, ValidationError

from .compute_inventory import ComputeApiError, ComputeInventoryService, _Flight, _service
from .dataset_contracts import _Contract
from .ssh_enrollment import EnrollmentError, _key_fields, _store_directory
from .ssh_worker import _valid_host

PROFILE_DIR = "ssh-workers"
# Enrollment writes a record of about 1 KiB. A larger file is not a profile this version wrote.
MAX_PROFILE_BYTES = 16 * 1024
# More entries than this are not read. The response says so instead of pretending the list is complete.
MAX_ENTRIES = 64
_WORKER_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
_PROFILE_NAME = re.compile(r"[a-z0-9_-]{1,128}\.json")
# The writer accepts the installed package version in this form, so the reader accepts exactly that.
_VERSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9.!+_-]{0,127}")
_USER = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}")
_IDENTITY = re.compile(r"/[A-Za-z0-9_./ -]+")
_PIN = re.compile(r"(\S+) (ssh-ed25519|ssh-rsa|ecdsa-sha2-nistp(?:256|384|521)) ([A-Za-z0-9+/=]+)\n")

ListState = Literal["empty", "listed", "unavailable"]
Capability = Literal["probe", "request_stop"]


class SshWorkerSummary(_Contract):
    worker_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,128}$", description="The ID the operator chose at enrollment.")
    protocol_version: Literal[1]
    agent_version: str = Field(min_length=1, max_length=128)
    capabilities: tuple[Capability, ...] = Field(description="What the agent said it can do for an attempt, when it enrolled.")


class SshWorkerList(_Contract):
    read_only: Literal[True] = Field(description="Reading connects to nothing and changes nothing.")
    state: ListState = Field(
        description=(
            "`empty`: no saved workers. `listed`: at least one saved entry was found, though every one can be invalid. "
            "`unavailable`: the profile folder couldn't be read safely."
        ),
    )
    workers: tuple[SshWorkerSummary, ...]
    invalid_count: int = Field(ge=0, description="Entries that were not valid version 1 profiles. They are ignored and not shown.")
    truncated: bool = Field(description="True when there were more entries than the limit, so some weren't read.")
    notice: str = Field(
        description="Fixed text: these are saved results from enrollment, not a current connection or a runtime check.",
    )


NOTICE = (
    "Saved when each worker was enrolled. Nothing here connects to a worker, so it doesn't show that a worker is "
    "reachable now, or that its runtime or GPU works."
)


class _Record(_Contract):
    """The version 1 record `enroll_ssh_worker` writes. It is checked in full, but only some of it is ever shown."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    schema_version: StrictInt
    host_id: StrictStr
    host: StrictStr
    port: StrictInt = Field(ge=1, le=65535)
    user: StrictStr
    host_key_pin: StrictStr
    identity_file: StrictStr
    timeout: StrictInt | StrictFloat = Field(gt=0, le=60)
    protocol_version: StrictInt
    agent_version: StrictStr
    capabilities: list[Capability]

    def summary(self) -> SshWorkerSummary:
        return SshWorkerSummary(
            worker_id=self.host_id, protocol_version=self.protocol_version, agent_version=self.agent_version,
            capabilities=tuple(self.capabilities),
        )


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    found = dict(pairs)
    if len(found) != len(pairs):
        raise ValueError("Duplicate field")
    return found


def _valid_pin(record: _Record) -> bool:
    """The pin has the exact shape the writer stores: one canonical key line for this record's destination."""
    line = _PIN.fullmatch(record.host_key_pin)
    host = record.host.lower()
    if line is None or line[1] != (host if record.port == 22 else f"[{host}]:{record.port}"):
        return False
    try:
        payload = base64.b64decode(line[3], validate=True)
    except ValueError:
        return False
    key_type = line[2].encode("ascii")
    fields = _key_fields(payload, 2 if key_type == b"ssh-ed25519" else 3)
    return not (fields[:1] != [key_type] or base64.b64encode(payload).decode("ascii") != line[3]
                or (key_type == b"ssh-ed25519" and len(fields[1]) != 32)
                or (key_type.startswith(b"ecdsa-") and fields[1] != key_type.removeprefix(b"ecdsa-sha2-")))


def _parse_profile(name: str, raw: bytes) -> _Record | None:
    try:
        record = _Record.model_validate(json.loads(raw, object_pairs_hook=_no_duplicates))
    except (ValueError, ValidationError, RecursionError):
        return None
    # The name is the lowercase worker ID, so a file can't present itself as a different worker.
    if (record.schema_version != 1 or record.protocol_version != 1 or not _WORKER_ID.fullmatch(record.host_id)
            or name != f"{record.host_id.lower()}.json"
            or not _VERSION.fullmatch(record.agent_version) or record.capabilities != ["probe", "request_stop"]
            or not _valid_host(record.host) or not _USER.fullmatch(record.user) or not _IDENTITY.fullmatch(record.identity_file)
            or not _valid_pin(record)):
        return None
    return record


def _summary(name: str, raw: bytes) -> SshWorkerSummary | None:
    record = _parse_profile(name, raw)
    return record.summary() if record is not None else None


def _read_profile(store: int, name: str) -> bytes | None:
    """The bytes of one owned, private, regular, single-link file of bounded size, or None."""
    try:
        descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=store)
    except OSError:
        return None
    try:
        info = os.fstat(descriptor)
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.geteuid()
                or info.st_mode & 0o077 or not 0 < info.st_size <= MAX_PROFILE_BYTES):
            return None
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            raw = stream.read(MAX_PROFILE_BYTES + 1)
    except OSError:
        return None
    finally:
        os.close(descriptor)
    return raw if len(raw) <= MAX_PROFILE_BYTES else None


def _entries(store: int) -> tuple[list[str], bool]:
    """Names in the folder, at most MAX_ENTRIES, sorted. Reading stops early, so a huge folder can't be enumerated."""
    names: list[str] = []
    with os.scandir(store) as scanning:
        for entry in scanning:
            if len(names) == MAX_ENTRIES:
                return sorted(names), True
            names.append(entry.name)
    return sorted(names), False


def _unavailable() -> SshWorkerList:
    return SshWorkerList(read_only=True, state="unavailable", workers=(), invalid_count=0, truncated=False, notice=NOTICE)


def read_ssh_workers(data_dir: Path) -> SshWorkerList:
    """List the saved SSH workers. It opens files read-only and creates nothing, even when the folders are missing."""
    if os.name != "posix":
        return _unavailable()
    path = data_dir.absolute()
    if path.anchor != "/" or not path.name:
        return _unavailable()
    try:
        # The data folder is the operator's own setting, so its own path may use links. Everything inside it may not.
        path = path.resolve(strict=True)
        parent = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    except FileNotFoundError:
        return SshWorkerList(read_only=True, state="empty", workers=(), invalid_count=0, truncated=False, notice=NOTICE)
    except (OSError, RuntimeError):
        return _unavailable()
    try:
        with _store_directory(parent, path.name, private=False, create=False) as data:
            with _store_directory(data, PROFILE_DIR, private=True, create=False) as store:
                names, truncated = _entries(store)
                workers: list[SshWorkerSummary] = []
                invalid = 0
                for name in names:
                    raw = _read_profile(store, name) if _PROFILE_NAME.fullmatch(name) else None
                    found = _summary(name, raw) if raw is not None else None
                    if found is None:
                        invalid += 1
                    else:
                        workers.append(found)
    except FileNotFoundError:
        return SshWorkerList(read_only=True, state="empty", workers=(), invalid_count=0, truncated=False, notice=NOTICE)
    except (EnrollmentError, OSError):
        return _unavailable()
    finally:
        os.close(parent)
    state: ListState = "listed" if names else "empty"
    return SshWorkerList(
        read_only=True, state=state, workers=tuple(workers), invalid_count=invalid, truncated=truncated, notice=NOTICE,
    )


# ==================== Route ====================

Service = Annotated[ComputeInventoryService, Depends(_service)]
ssh_worker_router = APIRouter(prefix="/api/compute", tags=["compute"])
_ERRORS: dict[int | str, dict[str, Any]] = {503: {"model": ComputeApiError}}
_UNAVAILABLE = ComputeApiError(code="inventory_unavailable", message="The saved workers couldn't be read. Try again.")


@ssh_worker_router.get("/ssh-workers", responses=_ERRORS, operation_id="listSshWorkers")
async def list_ssh_workers(request: Request, service: Service) -> SshWorkerList:
    """Saved SSH workers, redacted. It takes no parameters, connects to nothing and changes nothing."""
    # One reader at a time, in its own short-lived thread rather than the shared pool, so a hung mount can't pile up work.
    state = request.app.state
    if getattr(state, "ssh_workers_flight", None) is None:
        data_dir = service.data_dir
        state.ssh_workers_flight = _Flight(lambda: read_ssh_workers(data_dir))
    ok, found = await state.ssh_workers_flight.run()
    if not ok:
        return JSONResponse(_UNAVAILABLE.model_dump(mode="json"), status_code=503)  # type: ignore[return-value]
    return found
