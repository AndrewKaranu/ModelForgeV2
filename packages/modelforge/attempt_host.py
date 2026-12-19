"""Controller-side interface for running and reconciling worker attempts."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime
from typing import BinaryIO, Literal, Protocol

from .dataset_contracts import ArtifactRef
from .training_contracts import ArtifactFile, RunKind
from .worker_protocol import AttemptSpec, EvalAttemptSpec, WorkerMessage


# not_started: nothing has run, but a launched process could still start.
# running: the supervisor is running, or is taking its locks.
# orphaned: the supervisor has exited, but another process in the attempt hasn't.
# exited: everything has exited, so the journal can't change.
# unknown: the host could not confirm the attempt's process state.
ProcessState = Literal["not_started", "running", "orphaned", "exited", "unknown"]


class JournalError(Exception):
    """A complete journal line is invalid or out of order."""


class WorkerSpawnError(OSError):
    """The subprocess could not be spawned; no supervisor was started."""


class SpecChangedError(Exception):
    """The prepared spec isn't the one this attempt must use."""


@dataclass(frozen=True)
class OutputChunk:
    text: str
    next_offset: int
    at_end: bool


class AttemptJournal(Protocol):
    """Read an attempt's journal and the files named by its messages."""

    def read_messages(self, attempt_id: str, after: int) -> Iterator[WorkerMessage]:
        """Yield messages after the saved cursor. Raise ConnectionError on transport failure."""
        ...

    def open_output_file(self, attempt_id: str, file: ArtifactFile, folder: str = "") -> BinaryIO:
        """Open a named artifact. Raise ConnectionError if its transport fails."""
        ...


class AttemptHost(AttemptJournal, Protocol):
    """Operate attempts on one verified worker.

    Network implementations must bound every call and map unconfirmed process
    state to ``unknown``, not ``not_started`` or ``exited``. An absent remote
    folder after an ambiguous launch is not proof that no worker exists.
    Preparation and launch must reconcile retries against the same attempt
    and spec without creating a second worker. Connection failures outside
    probe raise; a failed stop request is not an acknowledgement.
    """

    @property
    def worker_id(self) -> str: ...

    def supports(self, kind: RunKind) -> bool:
        """Report configured capabilities independently of current reachability."""
        ...

    def prepare(
        self, spec: AttemptSpec | EvalAttemptSpec, open_input: Callable[[ArtifactRef], BinaryIO],
        open_checkpoint: Callable[[ArtifactFile], BinaryIO],
    ) -> None: ...

    def launch(self, spec: AttemptSpec | EvalAttemptSpec) -> None: ...

    def probe(self, attempt_id: str) -> ProcessState: ...

    def has_started(self, attempt_id: str) -> bool: ...

    def is_starting(self, attempt_id: str) -> bool:
        """Check for a child process launched by this controller."""
        ...

    def kill_launched(self, attempt_id: str) -> None:
        """End a startup child process that this controller owns, if any."""
        ...

    def request_stop(self, attempt_id: str) -> None:
        """Return once the stop request has been acknowledged."""
        ...

    def kill(self, attempt_id: str) -> None: ...

    def last_contact(self, attempt_id: str) -> datetime | None: ...

    def read_output(self, attempt_id: str, offset: int, *, final: bool) -> OutputChunk: ...

    def discard_checkpoint(self, attempt_id: str, step: int) -> None: ...

    def discard_files(self, attempt_id: str) -> None: ...

    def attempts_to_clean(self) -> set[str]: ...
