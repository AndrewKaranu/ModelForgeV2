"""Start the supervisor for one published, independently authorized attempt on private scratch.

The caller supplies the authorized attempt ID, fence, and spec digest, a canonical private
scratch root, and an operator-configured command. Nothing here accepts a command or runtime
path from a request. Launching goes through `LocalAttemptHost`.

A one-shot agent can't see the child it starts, so duplicate prevention rests on durable
evidence under a per-attempt lock:

* `started.json` or a held supervisor lock means a launch already happened. Repeating the
  operation acknowledges it and starts nothing.
* A durable launch intent is written before the process is spawned. Intent without a recorded
  start is ambiguous (the spawn may have happened, may be slow to take its locks, or may have
  failed), so a repeat is refused rather than risking a second supervisor. The controller
  resolves it by probing, or retires the attempt. This fails closed and never relaunches.
"""

import os
import re
import stat
from collections.abc import Sequence
from hashlib import sha256
from pathlib import Path

from .attempt_input_receiver import _read_spec
from .attempt_preparation import (
    _check_tree, _input_layout, _locked_attempts, _parse_spec, _private_directory, _verify_stored_input,
)
from .attempt_host import SpecChangedError, WorkerSpawnError
from .local_attempt_host import LocalAttemptHost
from .worker_protocol import ATTEMPT_LOCK, KILL, STARTED, STOP, SUPERVISOR_LOCK, UnsafeFileError, write_new

LAUNCH_INTENT = "launch.intent"
LAUNCH_FAILED = "launch.failed"
_SHA256 = re.compile(r"[0-9a-f]{64}")


class LaunchRefused(Exception):
    """The launch is not authorized by the evidence on disk. Nothing was started by this call."""


class LaunchSpawnFailed(LaunchRefused):
    """The journal safely proves that this attempt never spawned."""


def _check_control(folder: Path, name: str) -> bool:
    """Whether a control file exists. An unsafe one is refused rather than trusted."""
    try:
        info = (folder / name).lstat()
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o022:
        raise UnsafeFileError("Control file must be a regular file owned by the agent account")
    return True


def launch_attempt(
    scratch_root: Path, command: Sequence[str], *, attempt_id: str, fence: str, spec_sha256: str,
) -> None:
    """Start the attempt's supervisor at most once, or raise without starting anything.

    Returns when a supervisor was started by this call or evidence shows one already was.
    """
    if not command or not all(isinstance(part, str) for part in command):
        raise LaunchRefused("No worker command is configured")
    if not isinstance(spec_sha256, str) or not _SHA256.fullmatch(spec_sha256):
        raise ValueError("Invalid attempt spec digest")
    with _locked_attempts(scratch_root, attempt_id) as attempts:
        folder = attempts / attempt_id
        # Only a published attempt can launch. A receive draft never counts.
        try:
            _private_directory(folder)
        except FileNotFoundError:
            raise LaunchRefused("Attempt is not published") from None
        content = _read_spec(folder)
        if sha256(content).hexdigest() != spec_sha256:
            raise SpecChangedError("Attempt spec bytes do not match the authorized digest")
        spec = _parse_spec(content)
        if (spec.attempt_id, spec.fence) != (attempt_id, fence):
            raise SpecChangedError("Spec does not match the authorized attempt and fence")
        if spec.encode() != content:
            raise SpecChangedError("Attempt spec is not in canonical form")

        for name in (STARTED, ATTEMPT_LOCK, SUPERVISOR_LOCK, STOP, KILL, LAUNCH_INTENT):
            _check_control(folder, name)
        # A recorded spawn refusal is an outcome, not a new launch. Replaying it
        # must work even if the controller already fenced the failed attempt.
        if _check_control(folder, LAUNCH_FAILED):
            raise LaunchSpawnFailed("The worker could not start its supervisor")
        # A cancelled or killed attempt must not start.
        if os.path.lexists(folder / STOP) or os.path.lexists(folder / KILL):
            raise LaunchRefused("A stop was requested for this attempt")

        host = LocalAttemptHost(scratch_root, command)
        state = host.probe(attempt_id)
        if state in ("running", "exited"):
            return
        if state != "not_started":
            raise LaunchRefused("Attempt processes exist without a recorded start")
        if os.path.lexists(folder / LAUNCH_INTENT):
            raise LaunchRefused("An earlier launch may still be starting")

        # The full tree is checked only before the first launch. Later files belong to the worker.
        files, children = _input_layout(spec)
        _check_tree(folder, children)
        for name, ref in files.items():
            _verify_stored_input(folder, name, ref)

        # Durable before the spawn. If anything after this point fails, the intent stays.
        write_new(folder / LAUNCH_INTENT, b"")
        try:
            host.launch(spec)
        except WorkerSpawnError:
            # Keep the one-time intent and make the confirmed refusal durable.
            write_new(folder / LAUNCH_FAILED, b"")
            raise LaunchSpawnFailed("The worker could not start its supervisor") from None
