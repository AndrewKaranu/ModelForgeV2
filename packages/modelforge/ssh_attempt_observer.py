"""Controller observations for an explicitly bound, prepared SSH attempt."""

from dataclasses import dataclass

from .attempt_host import AttemptJournal, ProcessState
from .job_ledger import AttemptOwner, TrainingAttempt
from .ssh_worker import SshWorkerError, SshWorkerTransport


@dataclass(frozen=True)
class SshAttemptObserver:
    """Bind an attempt and its original fence to a pinned SSH transport."""

    owner: AttemptOwner
    transport: SshWorkerTransport
    journal: AttemptJournal | None = None

    @property
    def worker_id(self) -> str:
        return self.transport.host_id

    def matches(self, attempt: TrainingAttempt) -> bool:
        # Once a run advances to a different attempt, only the explicit binding
        # and the agent's immutable spec still carry the old fence.
        return (
            attempt.launched
            and attempt.worker_id == self.worker_id
            and (attempt.run_id, attempt.attempt_id) == (self.owner.run_id, self.owner.attempt_id)
            and bool(self.owner.fence)
            and (not attempt.fence or attempt.fence == self.owner.fence)
        )

    def probe(self) -> ProcessState:
        try:
            return self.transport.probe(self.owner.attempt_id, fence=self.owner.fence)
        except SshWorkerError:
            return "unknown"

    def request_stop(self) -> None:
        """Propagate refusal or a lost response so the controller can retry the same stop."""
        self.transport.request_stop(self.owner.attempt_id, fence=self.owner.fence)
