"""Serve the fixed `read_journal` and `read_artifact` operations from private worker scratch.

The caller supplies an authorizer that returns the independently trusted spec digest for an exact
attempt ID and fence. Nothing is read unless the request's digest equals it, the stored `spec.json`
hashes to it, and the spec names that attempt and fence. This module never accepts a command, a
range or an arbitrary path:

* Journal messages come from `LocalAttemptHost.read_messages`, so the existing numbering, ordering
  and completeness rules apply. An unfinished last line is never sent.
* A file is sent only if a validated journal message names it. A message names its own report or
  manifest directly. The files in a model or checkpoint manifest are named by that manifest, which
  is read from the outbox and checked against the digest in the message before it is trusted.
* A file is sent whole, from its first byte, and only with the exact size and digest the journal
  declared. A request can select among those files but can never add one.
"""

import os
import stat
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from typing import BinaryIO, cast

from pydantic import ValidationError

from . import ssh_read_contract as contract
from .attempt_host import JournalError, SpecChangedError
from .attempt_input_receiver import _read_spec
from .attempt_preparation import _parse_spec, _private_directory
from .dataset_contracts import ArtifactRef
from .local_attempt_host import LocalAttemptHost
from .training_contracts import ArtifactFile, CheckpointManifest, ModelArtifactManifest
from .worker_protocol import (
    JOURNAL, AttemptSpec, CheckpointReported, ModelSaved, PreflightReported, UnsafeFileError, open_worker_file,
)

Authorization = Callable[[str, str], str | None]
_MAX_MANIFEST_BYTES = 1024 * 1024
_REFUSED = 2
_FAILED = 1


def _authorized_digest(request: dict[str, object], authorize: Authorization | None) -> str | None:
    if authorize is None:
        return None
    try:
        trusted = authorize(cast(str, request["attempt_id"]), cast(str, request["fence"]))
    except Exception:
        return None
    digest = request["spec_sha256"]
    if not isinstance(digest, str) or not contract.SHA256.fullmatch(digest) or trusted != digest:
        return None
    return digest


def _authorized_spec(scratch_root: Path, attempt_id: str, fence: str, digest: str) -> AttemptSpec:
    """Read the published spec without creating or locking anything, and bind it to the digest."""
    if not scratch_root.is_absolute() or scratch_root.resolve(strict=True) != scratch_root:
        raise UnsafeFileError("Scratch path must be absolute and free of links")
    attempts = scratch_root / "attempts"
    for directory in (scratch_root, attempts):
        _private_directory(directory)
    content = _read_spec(attempts / attempt_id)
    if sha256(content).hexdigest() != digest:
        raise SpecChangedError("Attempt spec bytes do not match the authorized digest")
    spec = _parse_spec(content)
    if (spec.attempt_id, spec.fence) != (attempt_id, fence) or spec.encode() != content:
        raise SpecChangedError("Spec does not match the authorized attempt and fence")
    return spec


def _journal_is_safe(folder: Path) -> bool:
    """Whether a journal exists. A link, special file or foreign file is refused, not skipped."""
    try:
        info = (folder / JOURNAL).lstat()
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o022:
        raise UnsafeFileError("The journal must be a regular file owned by the agent account")
    return True


def read_journal_batch(scratch_root: Path, attempt_id: str, fence: str, after: int) -> tuple[list[bytes], bool]:
    """Complete messages after `after` as canonical lines, within the fixed bounds, and whether more remain."""
    if not _journal_is_safe(scratch_root / "attempts" / attempt_id):
        return [], False
    lines: list[bytes] = []
    size = 0
    more = False
    messages = LocalAttemptHost(scratch_root).read_messages(attempt_id, after)
    try:
        for message in messages:
            if (message.attempt_id, message.fence) != (attempt_id, fence):
                raise JournalError("A journal message belongs to a different attempt")
            # Canonical form is what `WorkerMessage.key` hashes, so the controller can pin identity.
            line = message.model_dump_json().encode("utf-8") + b"\n"
            if len(lines) >= contract.MAX_JOURNAL_MESSAGES or size + len(line) > contract.MAX_JOURNAL_BYTES:
                if not lines:
                    raise ValueError("A journal message is larger than one response can carry")
                more = True
                break
            lines.append(line)
            size += len(line)
    finally:
        messages.close()
    return lines, more


def _manifest[T: (CheckpointManifest, ModelArtifactManifest)](
    host: LocalAttemptHost, attempt_id: str, saved: ArtifactFile, model: type[T],
) -> T | None:
    """Parse a manifest only if its bytes are exactly what the journal message declared."""
    if saved.artifact.size_bytes > _MAX_MANIFEST_BYTES:
        return None
    try:
        with host.open_output_file(attempt_id, saved) as stream:
            content = stream.read(_MAX_MANIFEST_BYTES + 1)
        if ArtifactRef.from_bytes(content) != saved.artifact:
            return None
        return model.model_validate_json(content)
    except (OSError, UnsafeFileError, ValueError, RecursionError):
        # A manifest that can't be trusted names nothing. Other messages can still authorize.
        return None


def is_named_by_journal(
    scratch_root: Path, spec: AttemptSpec, fence: str, folder: str, file: ArtifactFile,
) -> bool:
    """Whether a validated journal message, or a manifest it pins, names exactly this file."""
    attempt_id = spec.attempt_id
    host = LocalAttemptHost(scratch_root)
    messages = host.read_messages(attempt_id, 0)
    try:
        for scanned, message in enumerate(messages, 1):
            if scanned > contract.MAX_SCANNED_MESSAGES:
                raise ValueError("The journal is too long to search")
            if (message.attempt_id, message.fence) != (attempt_id, fence):
                raise JournalError("A journal message belongs to a different attempt")
            body = message.body
            if folder == "":
                if isinstance(body, PreflightReported) and body.report == file:
                    return True
                if isinstance(body, (CheckpointReported, ModelSaved)) and body.manifest == file:
                    return True
            elif folder == "model" and isinstance(body, ModelSaved):
                model = _manifest(host, attempt_id, body.manifest, ModelArtifactManifest)
                if (model is not None and (model.run_id, model.attempt_id) == (spec.run_id, attempt_id)
                        and file in model.files):
                    return True
            elif folder.startswith("checkpoints/") and isinstance(body, CheckpointReported):
                checkpoint = _manifest(host, attempt_id, body.manifest, CheckpointManifest)
                if (checkpoint is not None and (checkpoint.run_id, checkpoint.attempt_id) == (spec.run_id, attempt_id)
                        and folder == f"checkpoints/{checkpoint.global_step}" and file in checkpoint.files):
                    return True
    finally:
        messages.close()
    return False


def _send_file(source: BinaryIO, destination: BinaryIO, ref: ArtifactRef) -> bool:
    """Send exactly the declared bytes. False means they were not the declared bytes."""
    digest = sha256()
    remaining = ref.size_bytes
    while remaining:
        chunk = source.read(min(remaining, contract.CHUNK_BYTES))
        if not chunk:
            return False
        remaining -= len(chunk)
        digest.update(chunk)
        destination.write(chunk)
    # A file that grew or changed is not the one the journal described.
    return source.read(1) == b"" and digest.hexdigest() == ref.sha256


def serve_read(
    request: dict[str, object], destination: BinaryIO, *, scratch_root: Path, authorize: Authorization | None,
) -> int:
    """Answer one already-parsed read request. Refusal writes nothing and returns 2."""
    digest = _authorized_digest(request, authorize)
    if digest is None:
        return _REFUSED
    attempt_id, fence = cast(str, request["attempt_id"]), cast(str, request["fence"])
    host_id, operation = cast(str, request["host_id"]), request["operation"]
    try:
        spec = _authorized_spec(scratch_root, attempt_id, fence, digest)
        if operation == "read_journal":
            expected = contract.journal_request(host_id, attempt_id, fence, digest, cast(int, request["after"]))
            if request != expected:
                raise ValueError("Invalid journal request")
            lines, more = read_journal_batch(scratch_root, attempt_id, fence, cast(int, request["after"]))
            body = b"".join(lines)
            header = contract.encode_header(request | {
                "count": len(lines), "body_bytes": len(body), "body_sha256": contract.body_digest(body),
                "more": more,
            })
            try:
                destination.write(header + body)
                destination.flush()
            except OSError:
                return _FAILED
            return 0
        if operation == "read_artifact":
            expected = contract.artifact_request(
                host_id, attempt_id, fence, digest, folder=cast(str, request["folder"]),
                path=cast(str, request["path"]), size_bytes=cast(int, request["size_bytes"]),
                sha256=cast(str, request["sha256"]),
            )
            if request != expected:
                raise ValueError("Invalid artifact request")
            ref = ArtifactRef(sha256=expected["sha256"], size_bytes=expected["size_bytes"])  # type: ignore[arg-type]
            file = ArtifactFile(path=cast(str, expected["path"]), artifact=ref)
            folder = cast(str, expected["folder"])
            if not is_named_by_journal(scratch_root, spec, fence, folder, file):
                return _REFUSED
            header = contract.encode_header(request | {"body_bytes": ref.size_bytes})
            return _stream_artifact(scratch_root, attempt_id, destination, header, ref, file, folder)
        return _REFUSED
    except (JournalError, OSError, RecursionError, SpecChangedError, UnsafeFileError, ValidationError, ValueError):
        return _REFUSED


def _stream_artifact(
    scratch_root: Path, attempt_id: str, destination: BinaryIO, header: bytes, ref: ArtifactRef,
    file: ArtifactFile, folder: str,
) -> int:
    try:
        with LocalAttemptHost(scratch_root).open_output_file(attempt_id, file, folder) as source:
            info = os.fstat(source.fileno())
            if (info.st_uid != os.geteuid() or info.st_nlink != 1 or info.st_mode & 0o022
                    or info.st_size != ref.size_bytes):
                return _REFUSED
            destination.write(header)
            ok = _send_file(source, destination, ref)
            destination.flush()
    except (OSError, UnsafeFileError):
        return _FAILED
    # The bytes may already be on the wire. A nonzero exit tells the controller to discard them.
    return 0 if ok else _FAILED
