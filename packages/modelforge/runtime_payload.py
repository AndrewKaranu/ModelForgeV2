"""Assemble a digest-bound runtime payload folder from an `ArtifactStore` (#69). Not wired into anything, not an activation.

Inputs are the store, the payload manifest bytes, the separately supplied sha256 of those bytes, the trusted release
bundle digest and a new destination. There is no checkout path. Every member is streamed from the store in bounded
chunks and re-checked against its pinned digest and size while it is written into a private draft, and the draft is then
published with one rename that cannot replace anything (`renameatx_np(RENAME_EXCL)` on macOS, `renameat2(RENAME_NOREPLACE)`
on Linux). Where neither exists the call refuses and leaves nothing behind, because a plain `rename` replaces an empty
directory. The destination's parent must be a real directory (no links in its path) that this user owns with mode 0700.
POSIX only.
"""

import ctypes
import errno
import hashlib
import json
import os
import re
import stat
import sys
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Protocol

from pydantic import ValidationError

from .artifact_store import ArtifactIntegrityError
from .dataset_contracts import ArtifactRef
from .process_lock import try_lock
from .worker_protocol import sync_directory

REQUIRED = ("uv.lock", "sft_stage.py", "eval_stage.py")
RECIPE_PATH = re.compile(r"^recipes/[A-Za-z0-9][A-Za-z0-9._-]*\.json$")
PAYLOAD_SCHEMA = 1
DIGEST = re.compile(r"[0-9a-f]{64}")
CHUNK = 1024 * 1024
MAX_MANIFEST_BYTES = 1024 * 1024
MAX_MEMBER_BYTES = 64 * 1024 * 1024
MAX_TOTAL_BYTES = 256 * 1024 * 1024
MAX_MEMBERS = 256

_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


class PayloadError(Exception):
    """The manifest, a digest, a limit or the destination is not acceptable. Nothing was published."""


class PayloadBusyError(PayloadError):
    """Another writer holds the publish lock for this destination. It was not waited for."""


class DestinationExistsError(PayloadError, FileExistsError):
    """The destination name is already taken. It was left exactly as it was."""


def publish_lock_path(destination: Path) -> Path:
    return destination.parent / f".{destination.name}.publish.lock"


def _draft_name(destination: Path) -> str:
    return f".{destination.name}.draft"


def _check_digest(value: object, what: str) -> str:
    if not isinstance(value, str) or not DIGEST.fullmatch(value):
        raise PayloadError(f"{what} is not a lowercase sha256 hex digest")
    return value


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    record: dict = {}
    for key, value in pairs:
        if key in record:
            raise PayloadError("payload manifest repeats a key")
        record[key] = value
    return record


def _refuse_constant(name: str) -> None:
    raise PayloadError("payload manifest has a non-finite number")


def _parse_manifest(raw: bytes, trusted_sha256: str, trusted_bundle_sha256: str) -> dict[str, ArtifactRef]:
    if not isinstance(raw, bytes) or len(raw) > MAX_MANIFEST_BYTES:
        raise PayloadError("payload manifest is not bytes or is too large")
    _check_digest(trusted_sha256, "trusted manifest digest")
    _check_digest(trusted_bundle_sha256, "trusted bundle digest")
    if hashlib.sha256(raw).hexdigest() != trusted_sha256:
        raise PayloadError("payload manifest does not match the trusted sha256")
    try:
        record = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_keys, parse_constant=_refuse_constant)
    except (ValueError, RecursionError) as error:
        raise PayloadError("payload manifest is not valid JSON") from error
    if not isinstance(record, dict) or set(record) != {"schema", "bundle_manifest_sha256", "files"}:
        raise PayloadError("payload manifest has an unknown shape")
    if type(record["schema"]) is not int or record["schema"] != PAYLOAD_SCHEMA:
        raise PayloadError("payload manifest has an unknown schema")
    if record["bundle_manifest_sha256"] != trusted_bundle_sha256:
        raise PayloadError("payload manifest names a different bundle")
    files = record["files"]
    if not isinstance(files, dict):
        raise PayloadError("payload manifest files are not an object")
    refs: dict[str, ArtifactRef] = {}
    for rel, entry in files.items():
        if rel not in REQUIRED and not RECIPE_PATH.fullmatch(rel) or ".." in PurePosixPath(rel).parts:
            raise PayloadError(f"payload member {rel!r} is not allowed")
        if not isinstance(entry, dict) or set(entry) != {"sha256", "size_bytes"} or type(entry["size_bytes"]) is not int:
            raise PayloadError(f"payload member {rel!r} has an invalid reference")
        try:
            refs[rel] = ArtifactRef.model_validate(entry)
        except ValidationError as error:
            raise PayloadError(f"payload member {rel!r} has an invalid reference") from error
    if not set(REQUIRED) <= set(refs) or not any(RECIPE_PATH.fullmatch(rel) for rel in refs):
        raise PayloadError("payload manifest lacks the lock, a stage file or a recipe")
    if len(refs) > MAX_MEMBERS:
        raise PayloadError("payload has too many members")
    if any(ref.size_bytes > MAX_MEMBER_BYTES for ref in refs.values()):
        raise PayloadError("a payload member is too large")
    if sum(ref.size_bytes for ref in refs.values()) > MAX_TOTAL_BYTES:
        raise PayloadError("the payload is too large")
    return refs


def _check_destination(destination: Path) -> Path:
    if not isinstance(destination, Path) or not destination.is_absolute():
        raise PayloadError("destination must be an absolute path")
    if not destination.name or destination.name.startswith(".") or "\0" in str(destination):
        raise PayloadError("destination needs a visible name")
    if os.path.realpath(destination.parent) != str(destination.parent):
        raise PayloadError("destination parent is not a real folder (a link or a relative part is in its path)")
    return destination


def _check_parent(descriptor: int) -> None:
    info = os.fstat(descriptor)
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700:
        raise PayloadError("destination parent must be a folder owned by this user with mode 0700")


def _exists(parent_fd: int, name: str) -> bool:
    try:
        os.lstat(name, dir_fd=parent_fd)
    except FileNotFoundError:
        return False
    return True


def _remove_tree(parent_fd: int, name: str) -> None:
    """Delete one entry without following links. A missing entry is fine."""
    try:
        mode = os.lstat(name, dir_fd=parent_fd).st_mode
    except FileNotFoundError:
        return
    if not stat.S_ISDIR(mode):
        os.unlink(name, dir_fd=parent_fd)
        return
    child = os.open(name, _DIR_FLAGS, dir_fd=parent_fd)
    try:
        for entry in os.listdir(child):
            _remove_tree(child, entry)
    finally:
        os.close(child)
    os.rmdir(name, dir_fd=parent_fd)


def _fsync_dir(parent_fd: int, name: str) -> None:
    child = os.open(name, _DIR_FLAGS, dir_fd=parent_fd)
    try:
        os.fsync(child)
    finally:
        os.close(child)


def _no_replace_rename():
    """Return `rename(parent_fd, old, new)` that fails with EEXIST instead of replacing, or None if this system lacks one."""
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        if sys.platform == "darwin":
            call, flag = libc.renameatx_np, 0x4  # RENAME_EXCL
        elif sys.platform.startswith("linux"):
            call, flag = libc.renameat2, 0x1  # RENAME_NOREPLACE
        else:
            return None
    except (OSError, AttributeError):
        return None
    call.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    call.restype = ctypes.c_int

    def rename(parent_fd: int, old: str, new: str) -> None:
        if call(parent_fd, os.fsencode(old), parent_fd, os.fsencode(new), flag) != 0:
            code = ctypes.get_errno()
            if code == errno.EEXIST:
                raise DestinationExistsError(f"{new} already exists")
            if code in (errno.ENOSYS, errno.EINVAL, errno.ENOTSUP):
                raise PayloadError("this filesystem or system cannot rename without replacing")
            raise OSError(code, os.strerror(code))

    return rename


class PayloadObjectReader(Protocol):
    def open(self, ref: ArtifactRef) -> BinaryIO: ...


def _write_member(store: PayloadObjectReader, ref: ArtifactRef, draft_fd: int, rel: str) -> None:
    descriptor = os.open(rel, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=draft_fd)
    with os.fdopen(descriptor, "wb") as target:
        os.fchmod(target.fileno(), 0o600)
        digest, written = hashlib.sha256(), 0
        with store.open(ref) as stream:  # re-pinned below: the stream is not trusted just because the store checked it
            while chunk := stream.read(CHUNK):
                written += len(chunk)
                if written > ref.size_bytes:
                    raise ArtifactIntegrityError(f"Stored bytes for {rel} are longer than pinned")
                digest.update(chunk)
                target.write(chunk)
        if written != ref.size_bytes or digest.hexdigest() != ref.sha256:
            raise ArtifactIntegrityError(f"Stored bytes for {rel} do not match the pinned artifact")
        target.flush()
        os.fsync(target.fileno())


class PayloadDurabilityUnconfirmed(OSError):
    """The new directory was published, but the parent sync did not confirm durability."""


def materialize_runtime_payload(
    store: PayloadObjectReader, raw: bytes, trusted_sha256: str, trusted_bundle_sha256: str, destination: Path,
) -> Path:
    """Publish the pinned members without replacement. A post-rename sync failure leaves the directory intact."""
    refs = _parse_manifest(raw, trusted_sha256, trusted_bundle_sha256)
    destination = _check_destination(destination)
    name, draft = destination.name, _draft_name(destination)
    rename = _no_replace_rename()
    if rename is None:
        raise PayloadError("no rename that refuses to replace is available here; publication is not supported")

    parent_fd = os.open(destination.parent, _DIR_FLAGS)
    try:
        _check_parent(parent_fd)
        if _exists(parent_fd, name):
            raise DestinationExistsError(f"{destination} already exists")
        lock = try_lock(publish_lock_path(destination))
        if lock is None:
            raise PayloadBusyError(f"another writer is publishing {destination}")
        try:
            if _exists(parent_fd, name):
                raise DestinationExistsError(f"{destination} already exists")
            _remove_tree(parent_fd, draft)  # an abandoned draft is never reused
            os.mkdir(draft, 0o700, dir_fd=parent_fd)
            try:
                draft_fd = os.open(draft, _DIR_FLAGS, dir_fd=parent_fd)
                try:
                    os.fchmod(draft_fd, 0o700)
                    folders = set()
                    for rel, ref in refs.items():
                        folder = PurePosixPath(rel).parent.as_posix()
                        if folder != "." and folder not in folders:
                            os.mkdir(folder, 0o700, dir_fd=draft_fd)
                            folders.add(folder)
                        _write_member(store, ref, draft_fd, rel)
                    for folder in folders:
                        _fsync_dir(draft_fd, folder)
                    os.fsync(draft_fd)
                finally:
                    os.close(draft_fd)
                rename(parent_fd, draft, name)
            except BaseException:
                _remove_tree(parent_fd, draft)
                raise
        finally:
            os.close(lock)
    finally:
        os.close(parent_fd)
    try:
        sync_directory(destination.parent)
    except OSError as exc:
        raise PayloadDurabilityUnconfirmed("Runtime payload published; durability unconfirmed") from exc
    return destination


# Recovery: a separate, read-only verifier for "renamed, but the parent sync was interrupted". It takes no store and has
# no write, repair, replace or activate path. Absence, damage and anything unexpected are refusals, never success.

_FILE_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK  # NONBLOCK: a planted FIFO must not hang the verifier
_REFUSED_OPEN = (errno.ELOOP, errno.ENOTDIR, errno.EISDIR, errno.ENXIO, errno.EMLINK)


class PayloadMissingError(PayloadError):
    """The destination or a pinned member is absent. That is not a verified payload."""


def _open_entry(parent_fd: int, name: str, flags: int) -> int:
    try:
        return os.open(name, flags, dir_fd=parent_fd)
    except FileNotFoundError as exc:
        raise PayloadMissingError(f"{name} is missing") from exc
    except OSError as exc:
        if exc.errno in _REFUSED_OPEN:
            raise PayloadError(f"{name} is not the plain entry the payload requires") from exc
        raise


def _open_private_dir(parent_fd: int, name: str) -> int:
    descriptor = _open_entry(parent_fd, name, _DIR_FLAGS)
    info = os.fstat(descriptor)
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700:
        os.close(descriptor)
        raise PayloadError(f"{name} must be a folder owned by this user with mode 0700")
    return descriptor


def _same_names(dir_fd: int, expected: set[str]) -> None:
    found = set(os.listdir(dir_fd))
    if found != expected:
        raise PayloadError(f"payload folder has {sorted(found - expected)} unexpected and {sorted(expected - found)} missing entries")


def _verify_file(dir_fd: int, name: str, ref: ArtifactRef, rel: str) -> None:
    descriptor = _open_entry(dir_fd, name, _FILE_FLAGS)
    try:
        before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or before.st_uid != os.geteuid()
            or stat.S_IMODE(before.st_mode) != 0o600 or before.st_size != ref.size_bytes
        ):
            raise PayloadError(f"payload member {rel!r} is not a private single-link file of the pinned size")
        digest, total = hashlib.sha256(), 0
        while True:
            chunk = os.read(descriptor, min(CHUNK, ref.size_bytes - total + 1))  # never more than one byte past the pin
            if not chunk:
                break
            total += len(chunk)
            if total > ref.size_bytes:
                break
            digest.update(chunk)
        after = os.fstat(descriptor)
        if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
            raise PayloadError(f"payload member {rel!r} changed while it was read")
        if total != ref.size_bytes or digest.hexdigest() != ref.sha256:
            raise PayloadError(f"payload member {rel!r} does not match its pinned digest")
    finally:
        os.close(descriptor)


def recover_runtime_payload(raw: bytes, trusted_sha256: str, trusted_bundle_sha256: str, destination: Path) -> Path:
    """Verify an already published destination against the trusted manifest, then sync it and its parent.

    Only for finishing a materialization whose process stopped after the rename and before the parent sync. It never
    writes, repairs, replaces or activates. Raises `PayloadError` (`PayloadMissingError` when absent) when the
    destination is not exactly the pinned payload, and `PayloadDurabilityUnconfirmed` when it verified but a sync failed.
    """
    refs = _parse_manifest(raw, trusted_sha256, trusted_bundle_sha256)
    destination = _check_destination(destination)
    name = destination.name
    top = {rel: ref for rel, ref in refs.items() if "/" not in rel}
    recipes = {PurePosixPath(rel).name: (rel, ref) for rel, ref in refs.items() if "/" in rel}
    parent_fd = os.open(destination.parent, _DIR_FLAGS)
    folders: list[int] = []
    try:
        _check_parent(parent_fd)
        dest_fd = _open_private_dir(parent_fd, name)
        folders.append(dest_fd)
        _same_names(dest_fd, set(top) | ({"recipes"} if recipes else set()))
        for rel, ref in top.items():
            _verify_file(dest_fd, rel, ref, rel)
        if recipes:
            recipes_fd = _open_private_dir(dest_fd, "recipes")
            folders.append(recipes_fd)
            _same_names(recipes_fd, set(recipes))
            for member, (rel, ref) in recipes.items():
                _verify_file(recipes_fd, member, ref, rel)
            _same_names(recipes_fd, set(recipes))
            linked_recipes, pinned_recipes = os.lstat("recipes", dir_fd=dest_fd), os.fstat(recipes_fd)
            if (linked_recipes.st_dev, linked_recipes.st_ino) != (pinned_recipes.st_dev, pinned_recipes.st_ino):
                raise PayloadError("recipe folder was replaced during verification")
        _same_names(dest_fd, set(top) | ({"recipes"} if recipes else set()))  # nothing was added while reading
        linked, pinned = os.lstat(name, dir_fd=parent_fd), os.fstat(dest_fd)
        if (linked.st_dev, linked.st_ino) != (pinned.st_dev, pinned.st_ino):
            raise PayloadError("destination was replaced during verification")
        current, held = os.stat(destination.parent), os.fstat(parent_fd)
        if (current.st_dev, current.st_ino) != (held.st_dev, held.st_ino):
            raise PayloadError("destination parent was replaced during verification")
        try:
            for descriptor in reversed(folders):  # recipes, then the destination
                os.fsync(descriptor)
            os.fsync(parent_fd)
        except OSError as exc:
            raise PayloadDurabilityUnconfirmed("Runtime payload verified; durability unconfirmed") from exc
    finally:
        for descriptor in folders:
            os.close(descriptor)
        os.close(parent_fd)
    return destination
