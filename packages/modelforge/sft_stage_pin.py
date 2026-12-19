"""Keep the exact verified stage source for the lifetime of an SSH attempt."""

import os
import re
import stat
import sys
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from .ssh_enrollment import EnrollmentError, _directory
from .worker_preflight import verified_stage_source
from .worker_protocol import UnsafeFileError, write_new

_MAX_BYTES = 1024 * 1024
_VERSION_DIR = ".sft-stage-versions"
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _regular_source(path: Path, *, private: bool) -> bytes:
    with _directory(path.parent) as parent:
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
        with os.fdopen(os.open(path.name, flags, dir_fd=parent), "rb") as stream:
            info = os.fstat(stream.fileno())
            owners = (os.geteuid(),) if private else (0, os.geteuid())
            forbidden = 0o077 if private else 0o022
            if (not stat.S_ISREG(info.st_mode) or info.st_uid not in owners
                    or info.st_nlink != 1 or info.st_mode & forbidden or not 0 < info.st_size <= _MAX_BYTES):
                raise UnsafeFileError("Unusable stage source")
            content = stream.read(_MAX_BYTES + 1)
    if len(content) != info.st_size:
        raise UnsafeFileError("Incomplete stage source")
    return content


def _private(fd: int) -> None:
    info = os.fstat(fd)
    if info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise UnsafeFileError("Stage storage must be private")


@dataclass(frozen=True)
class VerifiedSftStage:
    source: Path
    digest: str
    content: bytes

    @classmethod
    def read(cls, path: Path, scratch: Path, expected: str | None) -> "VerifiedSftStage":
        if not path.is_absolute() or ".." in path.parts or path.is_relative_to(scratch):
            raise UnsafeFileError("Stage source must be outside scratch")
        content = _regular_source(path, private=False)
        digest = sha256(content).hexdigest()
        if expected is not None and digest != expected:
            raise UnsafeFileError("Stage source did not match its configured digest")
        return cls(path, digest, content)

    def command(self, scratch: Path) -> tuple[str, ...]:
        """Publish a no-replace verified version, only in an authorized launch."""
        directory = scratch / _VERSION_DIR
        destination = directory / f"{self.digest}.py"
        with _directory(scratch) as parent:
            _private(parent)
            try:
                os.mkdir(_VERSION_DIR, mode=0o700, dir_fd=parent)
            except FileExistsError:
                pass
            os.fsync(parent)
            with _directory(directory) as descriptor:
                _private(descriptor)
                try:
                    write_new(Path(destination.name), self.content, dir_fd=descriptor)
                except FileExistsError:
                    pass
                if _regular_source(destination, private=True) != self.content:
                    raise UnsafeFileError("The retained stage version does not match its approved bytes")
                os.fsync(descriptor)
        return (sys.executable, sys.executable, "-I", "-m", "modelforge.sft_stage_pin",
                str(destination), self.digest, str(self.source))


def main(argv: list[str]) -> int:
    if len(argv) != 5:
        return 2
    retained, expected, original, stage, folder = argv
    try:
        if not _SHA256.fullmatch(expected) or Path(retained).name != f"{expected}.py":
            return 2
        source = _regular_source(Path(retained), private=True)
        if sha256(source).hexdigest() != expected:
            return 2
    except (EnrollmentError, OSError, ValueError, UnsafeFileError):
        return 2
    # Execute the same buffer we hashed, not a path Python must reopen. The operator's
    # runtime is still used for the lock and packages; its old stage pathname is not read.
    with verified_stage_source(Path(original).parent, source):
        sys.argv = [original, stage, folder]
        exec(compile(source, original, "exec"), {"__name__": "__main__", "__file__": original, "__package__": None})
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
