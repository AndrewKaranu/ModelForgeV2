"""Receive the declared SFT inputs for one authorized attempt on private local scratch."""

import os
import re
import stat
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import BinaryIO

from .artifact_store import ArtifactIntegrityError
from .attempt_host import SpecChangedError
from .attempt_preparation import (
    _CREATE_INPUT, _MAX_SPEC_BYTES, _TOKEN, _check_tree, _input_layout, _locked_attempts,
    _parse_spec, _private_directory, _private_file, _publish_draft, _sync_attempts,
    _verify_input, _verify_stored_input,
)
from .dataset_contracts import ArtifactRef
from .worker_protocol import INPUTS, SPEC, AttemptSpec, UnsafeFileError, open_worker_file, sync_directory

_MAX_FILES = 16
_MAX_FILE_BYTES = 16 * 1024**2
_MAX_TOTAL_BYTES = 64 * 1024**2
_INCOMING = ".incoming"
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _read_spec(folder: Path) -> bytes:
    try:
        _private_directory(folder)
    except FileNotFoundError:
        raise UnsafeFileError("Attempt has no stored spec") from None
    with open_worker_file(folder, SPEC) as source:
        if _private_file(source).st_size > _MAX_SPEC_BYTES:
            raise ValueError("Stored attempt spec exceeds the size limit")
        return source.read(_MAX_SPEC_BYTES + 1)


def _stored_state(final: Path, draft: Path) -> tuple[Path, bytes]:
    if not os.path.lexists(final):
        return draft, _read_spec(draft)
    spec_json = _read_spec(final)
    # Local preparation can publish between receive operations under the same lock.
    if os.path.lexists(draft):
        _private_directory(draft)
        if os.path.lexists(draft / SPEC) and _read_spec(draft) != spec_json:
            raise SpecChangedError("Published attempt differs from the receive draft")
    return final, spec_json


def _clear_incoming(draft: Path) -> None:
    incoming = draft / _INCOMING
    try:
        info = incoming.lstat()
    except FileNotFoundError:
        return
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077 or info.st_nlink != 1:
        raise UnsafeFileError("Incoming attempt payload must be a private regular file")
    incoming.unlink()


def _install_payload(draft: Path, target: Path, source: BinaryIO, ref: ArtifactRef) -> None:
    _clear_incoming(draft)
    incoming = draft / _INCOMING
    descriptor = os.open(incoming, _CREATE_INPUT, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as output:
            _verify_input(source, ref, output)
            output.flush()
            os.fsync(output.fileno())
        # All writers hold the same lock. Rename only to an absent destination.
        if os.path.lexists(target):
            raise ArtifactIntegrityError("Attempt payload destination already exists")
        incoming.rename(target)
    finally:
        incoming.unlink(missing_ok=True)


def _verify_tree(folder: Path, files: dict[str, ArtifactRef], children: dict[str, set[str]]) -> None:
    _check_tree(folder, children)
    for name, ref in files.items():
        _verify_stored_input(folder, name, ref)


def validate_input_layout(spec: AttemptSpec) -> tuple[dict[str, ArtifactRef], dict[str, set[str]]]:
    """Enforce the same layout bounds on the receiver and before controller reservation."""
    if len(spec.encode()) > _MAX_SPEC_BYTES:
        raise ValueError("Attempt specification exceeds the receive limit")
    files, children = _input_layout(spec)
    if (len(files) > _MAX_FILES or sum(ref.size_bytes for ref in files.values()) > _MAX_TOTAL_BYTES
            or any(ref.size_bytes > _MAX_FILE_BYTES for ref in files.values())):
        raise ValueError("Attempt inputs exceed the receive limits")
    return files, children


class AttemptInputReceiver:
    """Store and publish one attempt for an already-authorized caller.

    The caller supplies the authorized attempt ID and fence, a canonical private scratch
    root on a trusted local POSIX filesystem, and one bounded stream per put operation.
    Streams belong to the caller and must start at byte zero and end at the payload's EOF.
    Operations serialize with local preparation and can be replayed from a new receiver.

    ``spec_sha256`` is the digest of the exact spec bytes as authorized by the controller.
    It must be obtained independently of this worker's stored ``spec.json``, for example
    from the attempt record that produced the ``put_spec`` request. A stacked wire agent
    must pass that digest here, require the ``put_spec`` header's ``sha256`` to equal it,
    and reuse the same value for every later operation. It must not recompute the digest
    from the stored spec: a valid but changed stored spec would then vouch for itself.
    Every operation verifies the stored bytes against this digest before reading or
    writing an input, and before publishing.
    """

    def __init__(self, scratch_root: Path, *, attempt_id: str, fence: str, spec_sha256: str):
        if not isinstance(attempt_id, str) or not _TOKEN.fullmatch(attempt_id):
            raise ValueError("Invalid attempt ID")
        if not isinstance(fence, str) or not _TOKEN.fullmatch(fence):
            raise ValueError("Invalid attempt fence")
        if not isinstance(spec_sha256, str) or not _SHA256.fullmatch(spec_sha256):
            raise ValueError("Invalid attempt spec digest")
        self._scratch_root = scratch_root
        self._attempt_id = attempt_id
        self._fence = fence
        self._spec_sha256 = spec_sha256

    def _layout(self, spec_json: bytes) -> tuple[dict[str, ArtifactRef], dict[str, set[str]]]:
        if sha256(spec_json).hexdigest() != self._spec_sha256:
            raise SpecChangedError("Attempt spec bytes do not match the authorized digest")
        spec = _parse_spec(spec_json)
        if (spec.attempt_id, spec.fence) != (self._attempt_id, self._fence):
            raise SpecChangedError("Spec does not match the authorized attempt and fence")
        return validate_input_layout(spec)

    def _paths(self, attempts: Path) -> tuple[Path, Path]:
        return attempts / self._attempt_id, attempts / f".{self._attempt_id}.receive"

    def put_spec(self, source: BinaryIO, *, size_bytes: int, sha256: str) -> None:
        """Validate and store the exact SFT spec before admitting any input."""
        ref = ArtifactRef(size_bytes=size_bytes, sha256=sha256)
        if not 0 < ref.size_bytes <= _MAX_SPEC_BYTES:
            raise ValueError("Attempt spec exceeds the receive size limit")
        if ref.sha256 != self._spec_sha256:
            raise SpecChangedError("Spec digest does not match the authorized attempt spec")
        payload = BytesIO()
        _verify_input(source, ref, payload)
        spec_json = payload.getvalue()
        files, children = self._layout(spec_json)

        with _locked_attempts(self._scratch_root, self._attempt_id) as attempts:
            final, draft = self._paths(attempts)
            if os.path.lexists(final):
                _, stored = _stored_state(final, draft)
                if stored != spec_json:
                    raise SpecChangedError("Published attempt has different spec bytes")
                _verify_tree(final, files, children)
                _sync_attempts(attempts)
                return

            draft.mkdir(mode=0o700, exist_ok=True)
            _private_directory(draft)
            target = draft / SPEC
            if os.path.lexists(target):
                if _read_spec(draft) != spec_json:
                    raise SpecChangedError("Receive draft has different spec bytes")
            else:
                if any(entry.name != _INCOMING for entry in draft.iterdir()):
                    raise ArtifactIntegrityError("Receive draft has files without a spec")
                payload.seek(0)
                _install_payload(draft, target, payload, ref)

            for relative in children:
                directory = draft / relative
                directory.mkdir(mode=0o700, exist_ok=True)
                _private_directory(directory)
            for relative in reversed(children):
                sync_directory(draft / relative)
            sync_directory(draft)
            _sync_attempts(attempts)

    def put_input(self, path: str, source: BinaryIO, *, size_bytes: int, sha256: str) -> None:
        """Accept one exact declared payload, or verify both copies on replay."""
        if type(path) is not str:
            raise ValueError("Expected a declared input path")
        ref = ArtifactRef(size_bytes=size_bytes, sha256=sha256)
        with _locked_attempts(self._scratch_root, self._attempt_id) as attempts:
            final, draft = self._paths(attempts)
            folder, spec_json = _stored_state(final, draft)
            files, _ = self._layout(spec_json)
            if files.get(path) != ref:
                raise ValueError("Input path, size, or digest does not match the spec")

            parts = path.split("/")
            for depth in range(1, len(parts)):
                _private_directory(folder.joinpath(*parts[:depth]))
            target = folder / path
            if folder == final or os.path.lexists(target):
                _verify_stored_input(folder, path, ref)
                _verify_input(source, ref)
            else:
                _install_payload(draft, target, source, ref)
            sync_directory(target.parent)
            sync_directory(folder)
            if folder == final:
                # Acknowledging a replay also makes an earlier publish rename durable.
                _sync_attempts(attempts)

    def publish(self) -> None:
        """Verify the complete receive tree and atomically publish it."""
        with _locked_attempts(self._scratch_root, self._attempt_id) as attempts:
            final, draft = self._paths(attempts)
            folder, spec_json = _stored_state(final, draft)
            files, children = self._layout(spec_json)
            if folder == draft:
                _clear_incoming(draft)
                _verify_tree(draft, files, {".": {SPEC, INPUTS}, **children})
                _publish_draft(draft, final, children)
            else:
                _verify_tree(final, files, children)
            _sync_attempts(attempts)
