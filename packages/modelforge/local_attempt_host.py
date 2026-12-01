"""Start, check, stop, and read training attempts on this machine.

This is the boundary for remote workers. A remote host would offer the same methods over an
authenticated connection, and wouldn't need to share any paths with the controller. POSIX only.
"""

import codecs
import os
import shutil
import signal
import subprocess
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from typing import BinaryIO, Literal

from pydantic import ValidationError

from .dataset_contracts import ArtifactRef
from .process_lock import is_locked
from .training_contracts import ArtifactFile
from .worker_protocol import (
    ATTEMPT_LOCK,
    CHECKPOINTS,
    COMPILED_CACHE,
    HEARTBEAT,
    INPUTS,
    JOURNAL,
    KILL,
    OUTBOX,
    OUTPUT,
    SPEC,
    START_CHECKPOINT,
    STARTED,
    STOP,
    SUPERVISOR_LOCK,
    AttemptSpec,
    EvalAttemptSpec,
    Heartbeat,
    UnsafeFileError,
    WorkerMessage,
    copy_new,
    measure_files,
    open_worker_file,
    read_json_file,
    remove_folder,
    sync_directory,
    write_new,
)


# not_started: nothing has run, but a launched process could still start.
# running: the supervisor is running, or is taking its locks.
# orphaned: the supervisor has exited, but another process in the attempt hasn't.
# exited: everything has exited, so the journal can't change.
ProcessState = Literal["not_started", "running", "orphaned", "exited"]

# The worker gets only these variables. Credentials must never be added.
_ENVIRONMENT = (
    "PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "CC", "CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH",
    "HF_HOME", "HF_HUB_CACHE", "XDG_CACHE_HOME", "XDG_STATE_HOME",
)
# Nothing needs these once an attempt is released.
_LARGE_FOLDERS = (INPUTS, OUTBOX, COMPILED_CACHE)
_MAX_MESSAGE_BYTES = 64 * 1024 * 1024
MAX_OUTPUT_BYTES = 64 * 1024


class JournalError(Exception):
    """A complete journal line is invalid or out of order."""


class SpecChangedError(Exception):
    """The prepared spec isn't the one this attempt must use."""


@dataclass(frozen=True)
class OutputChunk:
    text: str
    next_offset: int
    at_end: bool


def worker_environment() -> dict[str, str]:
    allowed = {name: os.environ[name] for name in _ENVIRONMENT if name in os.environ}
    return {
        **allowed,
        "PYTHONUNBUFFERED": "1",
        # Keep a saved Hugging Face token out of requests, and don't send telemetry.
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "DO_NOT_TRACK": "1",
    }


class LocalAttemptHost:
    worker_id = "local"

    def __init__(self, root: Path, command: Sequence[str] | None = None, *,
                 evaluation_command: Sequence[str] | None = None):
        """`command` starts a supervisor. Without it, existing attempts can still be managed."""
        self.root = root / "attempts"
        self.command = tuple(command) if command is not None else None
        self.evaluation_command = tuple(evaluation_command) if evaluation_command is not None else None
        self._launched: dict[str, subprocess.Popen] = {}
        # The last message read from each journal, and where the next one starts.
        self._read: dict[str, tuple[int, int]] = {}

    def _folder(self, attempt_id: str) -> Path:
        return self.root / attempt_id

    def _draft(self, attempt_id: str) -> Path:
        """Where inputs are copied before the attempt's folder appears."""
        return self.root / f".{attempt_id}"

    def prepare(
        self, spec: AttemptSpec | EvalAttemptSpec, open_input: Callable[[ArtifactRef], BinaryIO],
        open_checkpoint: Callable[[ArtifactFile], BinaryIO],
    ) -> None:
        """Create the attempt's folder and copy its inputs. Repeating this has no effect."""
        folder = self._folder(spec.attempt_id)
        if os.path.lexists(folder):
            return
        self.root.mkdir(mode=0o700, exist_ok=True)
        draft = self._draft(spec.attempt_id)
        # A stopped controller can leave a partial draft. Nothing has used it.
        shutil.rmtree(draft, ignore_errors=True)
        draft.mkdir(mode=0o700)
        # Copy instead of linking, so the worker can't change stored files.
        inputs = (*spec.suite, *spec.adapter_files) if isinstance(spec, EvalAttemptSpec) else (*spec.train, *spec.validation)
        for file in inputs:
            with open_input(file.artifact) as source:
                copy_new(source, draft / file.path)
        if isinstance(spec, AttemptSpec) and spec.start_checkpoint is not None:
            for file in spec.start_checkpoint.files:
                with open_checkpoint(file) as source:
                    copy_new(source, draft / START_CHECKPOINT / file.path)
        # Sync every copy to disk.
        measure_files(draft)
        write_new(draft / SPEC, spec.encode())
        os.rename(draft, folder)
        sync_directory(self.root)

    def launch(self, spec: AttemptSpec | EvalAttemptSpec) -> None:
        """Start a supervisor that outlives the controller. Launching again is safe.

        Raises SpecChangedError if the prepared spec isn't exactly this one. The supervisor gets
        its checksum too, because the file could still change before it's read.
        """
        command = self.evaluation_command if isinstance(spec, EvalAttemptSpec) else self.command
        if command is None:
            raise FileNotFoundError("No worker is configured for this run")
        attempt_id, content = spec.attempt_id, spec.encode()
        folder = self._folder(attempt_id)
        if read_json_file(folder, SPEC) != content:
            raise SpecChangedError
        arguments = (str(folder), sha256(content).hexdigest(), *command[1:])
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW
        output = os.open(folder / OUTPUT, flags, 0o600)
        try:
            self._launched[attempt_id] = subprocess.Popen(
                # -P keeps Python from importing modules from the attempt folder.
                [command[0], "-P", "-m", "modelforge.sft_supervisor", *arguments],
                stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                cwd=folder, env=worker_environment(), start_new_session=True,
            )
        finally:
            os.close(output)

    def is_starting(self, attempt_id: str) -> bool:
        """Whether a process launched by this controller hasn't exited. This also reaps it."""
        process = self._launched.get(attempt_id)
        return process is not None and process.poll() is None

    def probe(self, attempt_id: str) -> ProcessState:
        """Check for running processes. Read the journal after this, so `exited` means it's complete."""
        self.is_starting(attempt_id)
        folder = self._folder(attempt_id)
        # Only one start is possible, and it takes both locks first. So if it was recorded
        # before both locks were seen to be free, the attempt has ended.
        started = os.path.lexists(folder / STARTED)
        attempt_held = is_locked(folder / ATTEMPT_LOCK)
        supervisor_held = is_locked(folder / SUPERVISOR_LOCK)
        if supervisor_held:
            return "running"
        if attempt_held:
            return "orphaned"
        return "exited" if started else "not_started"

    def has_started(self, attempt_id: str) -> bool:
        """Whether the attempt recorded its start. It can record only one."""
        return os.path.lexists(self._folder(attempt_id) / STARTED)

    def _request(self, attempt_id: str, name: str) -> None:
        folder = self._folder(attempt_id)
        if folder.is_dir() and not os.path.lexists(folder / name):
            try:
                write_new(folder / name, b"")
            except FileExistsError:
                pass

    def request_stop(self, attempt_id: str) -> None:
        """Ask the attempt to stop, now or whenever it starts."""
        self._request(attempt_id, STOP)

    def kill_launched(self, attempt_id: str) -> None:
        """Kill the process this controller launched, and its group, if it hasn't exited.

        `poll` collects an exited process. While it returns None, the process hasn't been
        collected, so its ID and group ID can't be reused. Nothing else collects it.
        """
        process = self._launched.get(attempt_id)
        if process is None or process.poll() is not None:
            return
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            # It exited after `poll`. macOS reports a group with no running processes as a permission error.
            pass

    def kill(self, attempt_id: str) -> None:
        """End every process in an attempt that must not continue.

        This never signals a saved process ID. The attempt's guard kills its own group, and this
        controller can also kill a process it launched. That covers one that froze before it
        started its guard. Such a process from an earlier controller holds no locks. If it
        resumes, it sees the stop request.
        """
        self._request(attempt_id, KILL)
        self.kill_launched(attempt_id)

    def last_contact(self, attempt_id: str) -> datetime | None:
        content = read_json_file(self._folder(attempt_id), HEARTBEAT)
        try:
            return Heartbeat.model_validate_json(content).at if content is not None else None
        except ValidationError:
            return None

    def read_messages(self, attempt_id: str, after: int) -> Iterator[WorkerMessage]:
        """Return complete messages after this number. An unfinished last line is ignored."""
        number, offset = self._read.get(attempt_id, (0, 0))
        if number > after:
            # Some messages were read but not saved, so read them again.
            number, offset = 0, 0
        try:
            stream = open_worker_file(self._folder(attempt_id), JOURNAL)
        except UnsafeFileError:
            return
        with stream:
            stream.seek(offset)
            while (line := stream.readline(_MAX_MESSAGE_BYTES)).endswith(b"\n"):
                try:
                    message = WorkerMessage.model_validate_json(line)
                except ValidationError:
                    raise JournalError("A journal message can't be read") from None
                if message.number != number + 1:
                    raise JournalError("A journal message is out of order")
                number, offset = message.number, offset + len(line)
                if number > after:
                    yield message
                self._read[attempt_id] = (number, offset)
            if len(line) >= _MAX_MESSAGE_BYTES:
                raise JournalError("A journal message is too long")

    def open_output_file(self, attempt_id: str, file: ArtifactFile, folder: str = "") -> BinaryIO:
        """Open a file from the outbox. The caller checks its contents against its checksum."""
        return open_worker_file(self._folder(attempt_id), "/".join(filter(None, (OUTBOX, folder, file.path))))

    def discard_checkpoint(self, attempt_id: str, step: int) -> None:
        """Remove the outbox copy of a checkpoint that's been saved. `discard_files` also removes it."""
        remove_folder(self._folder(attempt_id), f"{OUTBOX}/{CHECKPOINTS}/{step}")

    def read_output(self, attempt_id: str, offset: int, *, final: bool) -> OutputChunk:
        """Read raw terminal output by byte position, without splitting a character.

        `final` means that nothing can write more output, so any unfinished character is included.
        """
        with open_worker_file(self._folder(attempt_id), OUTPUT) as stream:
            size = os.fstat(stream.fileno()).st_size
            if offset >= size:
                return OutputChunk(text="", next_offset=offset, at_end=True)
            stream.seek(offset)
            content = stream.read(MAX_OUTPUT_BYTES)
        at_end = offset + len(content) >= size
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        text = decoder.decode(content, final=final and at_end)
        unfinished = len(decoder.getstate()[0])
        return OutputChunk(text=text, next_offset=offset + len(content) - unfinished, at_end=at_end and not unfinished)

    def discard_files(self, attempt_id: str) -> None:
        """Remove a finished attempt's large files. Its records and training output stay.

        Anything that can't be removed now is found again by `attempts_to_clean`.
        """
        process = self._launched.get(attempt_id)
        if process is None or process.poll() is not None:
            self._launched.pop(attempt_id, None)
        self._read.pop(attempt_id, None)
        leftovers = [f"{attempt_id}/{name}" for name in _LARGE_FOLDERS]
        leftovers.append(self._draft(attempt_id).name)
        for relative in leftovers:
            # Leave failed deletions for the next sweep and keep cleaning the other folders.
            with suppress(OSError):
                remove_folder(self.root, relative)

    def attempts_to_clean(self) -> set[str]:
        """Attempts that still have large files, including unfinished input copies."""
        found = set()
        try:
            entries = list(os.scandir(self.root))
        except FileNotFoundError:
            return found
        for entry in entries:
            if not entry.is_dir(follow_symlinks=False):
                continue
            if entry.name.startswith("."):
                found.add(entry.name[1:])
            elif any(os.path.lexists(Path(entry.path) / name) for name in _LARGE_FOLDERS):
                found.add(entry.name)
        return found


def input_files(name: str, shards: Iterable[ArtifactRef]) -> tuple[ArtifactFile, ...]:
    """Where a dataset's shards are copied inside an attempt folder."""
    return tuple(
        ArtifactFile(path=f"{INPUTS}/{name}/{number}.jsonl", artifact=shard) for number, shard in enumerate(shards)
    )
