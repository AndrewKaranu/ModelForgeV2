"""Local, content-addressed storage for immutable artifact bytes."""

import os
import shutil
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO

from .dataset_contracts import ArtifactRef


class ArtifactIntegrityError(ValueError):
    """The bytes do not match the expected checksum and size."""


def _measure(stream: BinaryIO) -> ArtifactRef:
    # file_digest may bypass the buffered stream's file position.
    size = stream.seek(0, os.SEEK_END)
    stream.seek(0)
    return ArtifactRef(sha256=file_digest(stream, "sha256").hexdigest(), size_bytes=size)


def _sync_directory(path: Path) -> None:
    if os.name == "posix":
        descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


class ArtifactStore:
    """Store exact bytes in a private directory on one local filesystem."""

    def __init__(self, root: Path):
        self.root = root.resolve()
        self.staging = self.root / "staging"
        self.objects = self.root / "objects"
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.staging.mkdir(mode=0o700, exist_ok=True)
        self.objects.mkdir(mode=0o700, exist_ok=True)
        _sync_directory(self.root)
        _sync_directory(self.root.parent)

    def put(self, source: BinaryIO, *, expected: ArtifactRef | None = None) -> ArtifactRef:
        """Stage from the stream's current position, verify, and install without replacement."""
        with TemporaryDirectory(prefix="artifact-", dir=self.staging) as directory:
            staged = Path(directory) / "payload"
            with staged.open("w+b") as stream:
                shutil.copyfileobj(source, stream, length=1024 * 1024)
                stream.flush()
                os.fsync(stream.fileno())
                ref = _measure(stream)
            if expected is not None and ref != expected:
                raise ArtifactIntegrityError("Staged bytes do not match the expected artifact")

            try:
                os.link(staged, self.objects / ref.sha256)
            except FileExistsError:
                # A concurrent writer may already have installed these bytes.
                with self.open(ref):
                    pass
            _sync_directory(self.objects)
            return ref

    def open(self, ref: ArtifactRef) -> BinaryIO:
        """Open verified bytes at offset zero. The caller closes the stream."""
        ref = ArtifactRef.model_validate(ref.model_dump())
        stream = (self.objects / ref.sha256).open("rb")
        try:
            if _measure(stream) != ref:
                raise ArtifactIntegrityError(f"Stored bytes do not match artifact {ref.sha256}")
            stream.seek(0)
        except BaseException:
            stream.close()
            raise
        return stream

    def discard_abandoned_staging(self) -> None:
        """Remove partial files during coordinator startup, before any writers begin."""
        for directory in self.staging.glob("artifact-*"):
            if directory.is_dir() and not directory.is_symlink():
                shutil.rmtree(directory)
