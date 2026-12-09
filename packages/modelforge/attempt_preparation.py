"""Stage a versioned SFT attempt on a private local POSIX filesystem."""

import fcntl
import json
import os
import re
import stat
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from typing import BinaryIO

from .artifact_store import ArtifactIntegrityError
from .attempt_host import SpecChangedError
from .dataset_contracts import ArtifactRef
from .worker_protocol import (
    INPUTS, SPEC, START_CHECKPOINT, AttemptSpec, UnsafeFileError,
    open_worker_file, remove_folder, sync_directory, write_new,
)

_TOKEN = re.compile(r"[A-Za-z0-9_-]{1,128}")
_MAX_SPEC_BYTES = 1024 * 1024
_MAX_INPUTS = 1024
_MAX_FILE_BYTES = 8 * 1024**3
_MAX_TOTAL_BYTES = 32 * 1024**3
_CHUNK_BYTES = 1024 * 1024
_CREATE_INPUT = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate field in attempt spec")
    return fields


def _parse_spec(content: bytes) -> AttemptSpec:
    if type(content) is not bytes or not 0 < len(content) <= _MAX_SPEC_BYTES:
        raise ValueError("Expected attempt spec JSON bytes within the size limit")
    try:
        # Validate as JSON so the existing contract retains its tuple and timestamp handling.
        json.loads(content.decode("utf-8"), object_pairs_hook=_unique_fields)
    except RecursionError as error:
        raise ValueError("Attempt spec is nested too deeply") from error
    spec = AttemptSpec.model_validate_json(content, strict=True)
    if not _TOKEN.fullmatch(spec.attempt_id) or not _TOKEN.fullmatch(spec.fence):
        raise ValueError("Invalid attempt ID or fence")
    return spec


def _input_layout(spec: AttemptSpec) -> tuple[dict[str, ArtifactRef], dict[str, set[str]]]:
    datasets = (*spec.train, *spec.validation)
    for file in datasets:
        parts = file.path.split("/")
        if len(parts) < 2 or parts[0] != INPUTS or parts[1].casefold() == Path(START_CHECKPOINT).name:
            raise ValueError("Dataset files must be under inputs and outside the checkpoint directory")
    files = {file.path: file.artifact for file in datasets}
    if spec.start_checkpoint is not None:
        files.update((f"{START_CHECKPOINT}/{file.path}", file.artifact) for file in spec.start_checkpoint.files)
    if (len(files) > _MAX_INPUTS or sum(ref.size_bytes for ref in files.values()) > _MAX_TOTAL_BYTES
            or any(ref.size_bytes > _MAX_FILE_BYTES for ref in files.values())):
        raise ValueError("Attempt input declarations exceed the staging limits")

    children: dict[str, set[str]] = {}
    for name in files:
        parts = name.split("/")
        if len(parts) > 16 or any(not part.isprintable() or len(part.encode("utf-8")) > 255 for part in parts):
            raise ValueError("Attempt input path exceeds the staging limits")
        for index in range(1, len(parts)):
            children.setdefault("/".join(parts[:index]), set()).add(parts[index])
    if files.keys() & children.keys():
        raise ValueError("An attempt input cannot also be a directory")
    return files, children


def _private_directory(path: Path) -> None:
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise UnsafeFileError("Attempt staging directories must be private and owned by the worker")


def _private_file(stream: BinaryIO) -> os.stat_result:
    info = os.fstat(stream.fileno())
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077 or info.st_nlink != 1:
        raise UnsafeFileError("Attempt staging files must be private, regular, and have a single link")
    return info


@contextmanager
def _attempt_lock(path: Path) -> Iterator[None]:
    # Keep the lock inode in place so waiting callers and new callers use the same lock.
    flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(path, flags, 0o600), "r+b") as stream:
        _private_file(stream)
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        yield


@contextmanager
def _locked_attempts(scratch_root: Path, attempt_id: str) -> Iterator[Path]:
    if not scratch_root.is_absolute() or scratch_root.resolve(strict=True) != scratch_root:
        raise UnsafeFileError("Scratch path must be absolute and free of links")
    _private_directory(scratch_root)
    attempts = scratch_root / "attempts"
    attempts.mkdir(mode=0o700, exist_ok=True)
    _private_directory(attempts)
    with _attempt_lock(attempts / f".{attempt_id}.prepare.lock"):
        yield attempts


def _verify_input(source: BinaryIO, ref: ArtifactRef, target: BinaryIO | None = None) -> None:
    digest = sha256()
    remaining = ref.size_bytes
    while remaining:
        requested = min(remaining, _CHUNK_BYTES)
        chunk = source.read(requested)
        if not isinstance(chunk, bytes) or not 0 < len(chunk) <= requested:
            raise ArtifactIntegrityError("Attempt input does not match its declared size")
        remaining -= len(chunk)
        digest.update(chunk)
        if target is not None and target.write(chunk) != len(chunk):
            raise OSError("Short write while staging an attempt input")
    if source.read(1) != b"" or digest.hexdigest() != ref.sha256:
        raise ArtifactIntegrityError("Attempt input does not match its declared size or digest")


def _verify_stored_input(folder: Path, name: str, ref: ArtifactRef) -> None:
    with open_worker_file(folder, name) as stream:
        _private_file(stream)
        _verify_input(stream, ref)


def _check_tree(folder: Path, children: dict[str, set[str]]) -> None:
    for relative, expected in children.items():
        directory = folder / relative
        _private_directory(directory)
        unseen = expected.copy()
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.name not in unseen:
                    raise ArtifactIntegrityError("Prepared attempt has an unexpected input path")
                unseen.remove(entry.name)
        if unseen:
            raise ArtifactIntegrityError("Prepared attempt is missing input paths")


def _publish_draft(draft: Path, folder: Path, children: dict[str, set[str]]) -> None:
    """Publish a verified tree whose files have been synced under the lock."""
    for relative in reversed(children):
        sync_directory(draft / relative)
    # spec.json and the inputs directory are both entries of the draft root.
    sync_directory(draft)
    draft.rename(folder)


def _sync_attempts(attempts: Path) -> None:
    # A prior caller may have failed after the rename and before syncing it.
    sync_directory(attempts)
    sync_directory(attempts.parent)


def _refuse_conflicting_receive_spec(attempts: Path, attempt_id: str, spec_json: bytes) -> None:
    """Refuse to publish a different spec after the receiver accepted one under this lock."""
    receive = attempts / f".{attempt_id}.receive"
    if not os.path.lexists(receive):
        return
    _private_directory(receive)
    if not os.path.lexists(receive / SPEC):
        return
    with open_worker_file(receive, SPEC) as stream:
        _private_file(stream)
        stored = stream.read(_MAX_SPEC_BYTES + 1)
    if len(stored) != len(spec_json) or stored != spec_json:
        raise SpecChangedError("Receive draft has different spec bytes")


def prepare_attempt(
    scratch_root: Path, spec_json: bytes, *, input_version: int, inputs: Mapping[str, BinaryIO],
) -> Path:
    """Publish a complete attempt and return its directory. Version 1 takes streams by final relative path.

    The caller owns the streams and supplies each at the start of its payload, including on replay.
    Replay compares the original spec bytes and verifies both the supplied and stored inputs.
    Version 1 allows a 1 MiB spec, up to 1,024 inputs, 8 GiB per input, and 32 GiB in total.
    Use an existing, absolute private scratch root on a local POSIX filesystem. Its parents must be
    stable, trusted directories. Route all publication for these attempt IDs through this library.
    Published specs and inputs are immutable, and the caller must keep attempt IDs retired after cleanup.
    Reads and lock acquisition depend on the caller's streams and local filesystem returning.
    """
    if type(input_version) is not int or input_version != 1:
        raise ValueError("Unsupported attempt input version")
    spec = _parse_spec(spec_json)
    files, children = _input_layout(spec)
    if len(inputs) != len(files) or inputs.keys() != files.keys():
        raise ValueError("Attempt inputs must match the names declared in the spec")
    sources = dict(inputs)

    with _locked_attempts(scratch_root, spec.attempt_id) as attempts:
        folder = attempts / spec.attempt_id
        draft = attempts / f".{spec.attempt_id}.prepare"
        if os.path.lexists(folder):
            _private_directory(folder)
            with open_worker_file(folder, SPEC) as stream:
                if _private_file(stream).st_size != len(spec_json) or stream.read(len(spec_json) + 1) != spec_json:
                    raise SpecChangedError("Prepared attempt has different spec bytes")
            _check_tree(folder, children)
            for name, ref in files.items():
                _verify_stored_input(folder, name, ref)
                _verify_input(sources[name], ref)
        else:
            _refuse_conflicting_receive_spec(attempts, spec.attempt_id, spec_json)
            if os.path.lexists(draft):
                _private_directory(draft)
                remove_folder(attempts, draft.name)
            draft.mkdir(mode=0o700)
            try:
                for relative in children:
                    (draft / relative).mkdir(mode=0o700)
                for name, ref in files.items():
                    with os.fdopen(os.open(draft / name, _CREATE_INPUT, 0o600), "wb") as target:
                        _verify_input(sources[name], ref, target)
                        target.flush()
                        os.fsync(target.fileno())
                _check_tree(draft, children)
                write_new(draft / SPEC, spec_json)
                _publish_draft(draft, folder, children)
            finally:
                if os.path.lexists(draft):
                    remove_folder(attempts, draft.name)
        _sync_attempts(attempts)
    return folder
