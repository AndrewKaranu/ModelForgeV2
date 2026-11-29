"""File locks that show whether a training process is still running.

The operating system releases a lock when every process holding it has exited, even after a
crash. That makes locks better evidence than process IDs or heartbeats. A child process that
inherits a lock keeps it held, so never unlock one explicitly. POSIX only.
"""

import errno
import os
import time
from pathlib import Path


_RETRY_SECONDS = 0.05


def _flock(descriptor: int, *, shared: bool) -> bool:
    import fcntl

    try:
        fcntl.flock(descriptor, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
    except OSError as error:
        if error.errno in (errno.EAGAIN, errno.EACCES):
            return False
        raise
    return True


def try_lock(path: Path) -> int | None:
    """Take the lock now and return its descriptor, or return None if a process holds it."""
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        if _flock(descriptor, shared=False):
            return descriptor
    except BaseException:
        os.close(descriptor)
        raise
    os.close(descriptor)
    return None


def wait_for_lock(path: Path, seconds: float) -> int | None:
    """Keep trying briefly, because checking a lock holds it for a moment."""
    deadline = time.monotonic() + seconds
    while (descriptor := try_lock(path)) is None and time.monotonic() < deadline:
        time.sleep(_RETRY_SECONDS)
    return descriptor


def is_locked(path: Path) -> bool:
    """Whether a process holds this lock. A lock file that doesn't exist isn't held."""
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return False
    try:
        return not _flock(descriptor, shared=True)
    finally:
        os.close(descriptor)


def gpu_lock_path() -> Path:
    """One lock per user for the first GPU, shared by every data directory.

    Anything that loads a model onto the GPU must hold it, including evaluation.
    """
    state = os.environ.get("XDG_STATE_HOME")
    folder = (Path(state) if state else Path.home() / ".local" / "state") / "modelforge"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    return folder / "gpu-0.lock"
