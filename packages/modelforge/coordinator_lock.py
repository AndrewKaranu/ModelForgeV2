"""The lock that lets one controller at a time own a data directory."""

import errno
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


# flock reports a held lock as EAGAIN, and msvcrt.locking reports it as EACCES.
_LOCK_HELD = frozenset({errno.EAGAIN, errno.EACCES})


@contextmanager
def coordinator_lock(root: Path) -> Iterator[None]:
    """Own the data directory until the block or process ends."""
    with (root / "run-coordinator.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                if lock.seek(0, os.SEEK_END) == 0:
                    lock.write(b"\0")
                    lock.flush()
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno in _LOCK_HELD:
                raise RuntimeError(
                    "Another controller is using this data directory. Use a separate data directory for each controller."
                ) from None
            raise RuntimeError(
                "Could not lock the data directory. Use a local filesystem that supports file locks."
            ) from error
        yield
