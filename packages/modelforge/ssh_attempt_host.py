"""Controller-side `AttemptHost` for one pinned SSH worker (#71).

This only composes the existing fixed operations: `SshPreparationClient` (put_spec, put_input,
publish), `SshWorkerTransport` (probe, request_stop, launch) and `SshAttemptJournal`
(read_journal, read_artifact). A fixed read-only check verifies the worker's independently
installed approvals before the controller can claim a reservation.

Rules this adapter keeps:

* An unverified `probe` is `unknown`, never `not_started` or `exited`. A lost reply is not evidence.
* Identity is saved before anything is sent: worker, run, attempt, fence and the exact spec digest.
  A restarted controller rebuilds every later request from that record and never from whatever
  host happens to be configured. The record lives in a controller-private directory, because the
  ledger has no column for the digest and this slice does not change the schema.
* Failures raise `ConnectionError` subclasses. The coordinator retries the same operation.

The remote agent owns its processes, so `is_starting` and `kill_launched` have nothing to say,
and the wire has no kill, heartbeat, terminal output or cleanup operation yet. See the gaps in
`docs/tasks/remote-runner-design.md`, Part K.
"""

import json
import os
import re
import stat
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import BinaryIO

from .artifact_store import ArtifactIntegrityError
from .attempt_input_receiver import validate_input_layout
from .attempt_host import OutputChunk, ProcessState, SpecChangedError
from .dataset_contracts import ArtifactRef
from .ssh_enrollment import EnrollmentError, _directory
from .ssh_send_contract import PreparationRequest
from .ssh_preparation_client import PreparationTransport, SshPreparationClient
from .ssh_read_client import ReadTransport, SshAttemptJournal, exchange_spooled
from .ssh_worker import _TOKEN, _unique_fields, SshUnavailable, SshWorkerConfig, SshWorkerError, SshWorkerTransport
from .training_contracts import ArtifactFile, RunKind
from .worker_protocol import (
    START_CHECKPOINT, AttemptSpec, EvalAttemptSpec, UnsafeFileError, WorkerMessage, write_new,
)

_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class SavedAttempt:
    """What a restarted controller needs to talk to the same attempt on the same worker."""

    worker_id: str
    run_id: str
    attempt_id: str
    fence: str
    spec_sha256: str
    target_sha256: str


class SshPreparationDenied(ConnectionError):
    """The controller approval no longer authorizes sending attempt inputs."""


class SshAttemptHost:
    def __init__(
        self, config: SshWorkerConfig, *, state_dir: Path, preparation: PreparationTransport,
        reads: ReadTransport = exchange_spooled, target_sha256: str, recover_only: bool = False,
    ) -> None:
        if not state_dir.is_absolute():
            raise ValueError("The attempt record directory must be an absolute path")
        if not _SHA256.fullmatch(target_sha256):
            raise ValueError("The worker needs a pinned SSH target identity")
        self.target_sha256 = target_sha256
        self._config = config
        self._state_dir = state_dir
        self._preparation = preparation
        self._reads = reads
        self._recover_only = recover_only
        self._last_contact: dict[str, datetime] = {}
        self._worker = SshWorkerTransport(config)
        # The last verified process state per attempt. `has_started` answers from it, so the
        # coordinator must probe first, as it does.
        self._seen_started: set[str] = set()

    @property
    def worker_id(self) -> str:
        return self._config.host_id

    def supports(self, kind: RunKind) -> bool:
        return kind == "sft"

    # ==================== Saved identity ====================

    def _path(self, attempt_id: str) -> Path:
        if not _TOKEN.fullmatch(attempt_id):
            raise ValueError("Invalid attempt ID")
        return self._state_dir / f"{attempt_id}.json"

    def _remember(self, spec: AttemptSpec, content: bytes) -> SavedAttempt:
        """Save the attempt's identity durably before the first request. A repeat must match exactly."""
        wanted = SavedAttempt(
            self.worker_id, spec.run_id, spec.attempt_id, spec.fence, sha256(content).hexdigest(), self.target_sha256,
        )
        path = self._path(spec.attempt_id)
        if os.path.lexists(path):
            if self._load(spec.attempt_id) != wanted:
                raise SpecChangedError("The saved identity of this attempt is different")
            return wanted
        self._state_dir.mkdir(mode=0o700, exist_ok=True)
        info = self._state_dir.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise UnsafeFileError("The attempt record directory must be private")
        try:
            write_new(path, json.dumps(asdict(wanted), sort_keys=True).encode("utf-8"))
        except FileExistsError:
            if self._load(spec.attempt_id) != wanted:
                raise SpecChangedError("The saved identity of this attempt is different") from None
        return wanted

    def _load(self, attempt_id: str) -> SavedAttempt:
        path = self._path(attempt_id)
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
        with _directory(path.parent) as directory:
            parent = os.fstat(directory)
            if parent.st_uid != os.geteuid() or parent.st_mode & 0o077:
                raise UnsafeFileError("The saved attempt directory must be private")
            with os.fdopen(os.open(path.name, flags, dir_fd=directory), "rb") as stream:
                info = os.fstat(stream.fileno())
                if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077
                        or info.st_nlink != 1 or not 0 < info.st_size <= 4096):
                    raise UnsafeFileError("The saved attempt record must be private")
                content = stream.read(4097)
        if len(content) > 4096:
            raise ValueError("The saved attempt record exceeds its size limit")
        fields = json.loads(content, object_pairs_hook=_unique_fields)
        saved = SavedAttempt(**fields)
        if (
            saved.attempt_id != attempt_id or saved.worker_id != self.worker_id
            or saved.target_sha256 != self.target_sha256
            or not _TOKEN.fullmatch(saved.fence) or not _SHA256.fullmatch(saved.spec_sha256)
        ):
            raise ValueError("The saved attempt record does not belong to this worker")
        return saved

    def matches_saved_attempt(self, run_id: str, attempt_id: str, fence: str) -> bool:
        """Bind recovery to the known run and endpoint without contacting the worker."""
        try:
            saved = self._load(attempt_id)
            # Only the current attempt has a fence on the run row; for previous launched
            # attempts the immutable record carries the old fence for observation and cleanup.
            return saved.run_id == run_id and (not fence or saved.fence == fence)
        except (EnrollmentError, OSError, TypeError, UnsafeFileError, ValueError):
            return False

    def _journal(self, attempt_id: str) -> SshAttemptJournal:
        saved = self._load(attempt_id)
        return SshAttemptJournal(
            self._config, attempt_id=attempt_id, fence=saved.fence, spec_sha256=saved.spec_sha256,
            transport=self._reads,
        )

    # ==================== Preparation and launch ====================

    def validate_preparation(self, spec: AttemptSpec) -> None:
        """Check the full receiver layout and actual wire envelopes without any network access."""
        files, _ = validate_input_layout(spec)
        content = ArtifactRef.from_bytes(spec.encode())
        common = self.worker_id, spec.attempt_id, spec.fence
        PreparationRequest("put_spec", *common, size_bytes=content.size_bytes, sha256=content.sha256).encode()
        for path, ref in files.items():
            PreparationRequest("put_input", *common, size_bytes=ref.size_bytes, sha256=ref.sha256, path=path).encode()
        PreparationRequest("publish", *common).encode()

    def prepare(
        self, spec: AttemptSpec | EvalAttemptSpec, open_input: Callable[[ArtifactRef], BinaryIO],
        open_checkpoint: Callable[[ArtifactFile], BinaryIO], *, authorized: Callable[[], bool] = lambda: True,
    ) -> None:
        """Send the spec and every declared input, then publish. Each step is safe to repeat."""
        if self._recover_only:
            raise SshUnavailable("A retained remote attempt cannot prepare new work")
        if not isinstance(spec, AttemptSpec):
            raise ValueError("SSH workers run only training attempts")
        content = spec.encode()
        self._remember(spec, content)
        client = SshPreparationClient(self._config, transport=self._preparation)
        def require_receipt() -> None:
            if not authorized():
                raise SshPreparationDenied("Operator approval was removed during preparation")

        require_receipt()
        client.put_spec(attempt_id=spec.attempt_id, fence=spec.fence, spec=content)
        for file in (*spec.train, *spec.validation):
            self._send_input(client, spec, file.path, file.artifact, open_input(file.artifact), require_receipt)
        if spec.start_checkpoint is not None:
            for file in spec.start_checkpoint.files:
                self._send_input(
                    client, spec, f"{START_CHECKPOINT}/{file.path}", file.artifact, open_checkpoint(file), require_receipt,
                )
        require_receipt()
        client.publish(attempt_id=spec.attempt_id, fence=spec.fence)

    @staticmethod
    def _send_input(
        client: SshPreparationClient, spec: AttemptSpec, path: str, ref: ArtifactRef, source: BinaryIO, require_receipt: Callable[[], None],
    ) -> None:
        with source:
            content = source.read(ref.size_bytes + 1)
        if ArtifactRef.from_bytes(content) != ref:
            raise ArtifactIntegrityError("A local input does not match its declared size or digest")
        require_receipt()
        client.put_input(attempt_id=spec.attempt_id, fence=spec.fence, path=path, content=content)

    def verify_authorized(self, spec: AttemptSpec) -> bool:
        """Confirm the pinned agent's exact start/read grants without sending job inputs."""
        if self._recover_only:
            return False
        worker = SshWorkerTransport(replace(self._config, timeout=min(self._config.timeout, 8)))
        return worker.verify_authorized(spec.attempt_id, fence=spec.fence, spec_sha256=sha256(spec.encode()).hexdigest())

    def launch(self, spec: AttemptSpec | EvalAttemptSpec) -> None:
        """Ask the agent to launch the saved digest. A lost reply raises; repeating it is safe."""
        if self._recover_only:
            raise SshUnavailable("A retained remote attempt cannot launch new work")
        saved = self._load(spec.attempt_id)
        if sha256(spec.encode()).hexdigest() != saved.spec_sha256 or spec.fence != saved.fence:
            raise SpecChangedError("The attempt's spec is not the one that was sent")
        self._worker.launch(spec.attempt_id, fence=saved.fence, spec_sha256=saved.spec_sha256)

    # ==================== Observation ====================

    def probe(self, attempt_id: str) -> ProcessState:
        try:
            saved = self._load(attempt_id)
            state = self._worker.probe(attempt_id, fence=saved.fence)
        except (EnrollmentError, OSError, ValueError, TypeError, UnsafeFileError, SshWorkerError):
            # A missing or unreadable local record, or no verified answer. None of this says the attempt ended.
            return "unknown"
        self._last_contact[attempt_id] = datetime.now(UTC)
        if state == "not_started":
            self._seen_started.discard(attempt_id)
        else:
            self._seen_started.add(attempt_id)
        return state

    def has_started(self, attempt_id: str) -> bool:
        return attempt_id in self._seen_started

    def is_starting(self, attempt_id: str) -> bool:
        return False

    def kill_launched(self, attempt_id: str) -> None:
        """The remote agent owns its processes."""

    def request_stop(self, attempt_id: str) -> None:
        """Return only after the agent acknowledges the fenced stop. Anything else raises."""
        try:
            saved = self._load(attempt_id)
        except (EnrollmentError, OSError, ValueError, TypeError, UnsafeFileError):
            raise SshUnavailable("No saved identity for this attempt, so no verified stop is possible") from None
        self._worker.request_stop(attempt_id, fence=saved.fence)

    def kill(self, attempt_id: str) -> None:
        """No wire operation exists. The coordinator keeps probing and retrying the stop."""

    def last_contact(self, attempt_id: str) -> datetime | None:
        return self._last_contact.get(attempt_id)

    def read_output(self, attempt_id: str, offset: int, *, final: bool) -> OutputChunk:
        raise UnsafeFileError("Terminal output is not served over SSH yet")

    def read_messages(self, attempt_id: str, after: int) -> Iterator[WorkerMessage]:
        return self._journal(attempt_id).read_messages(attempt_id, after)

    def open_output_file(self, attempt_id: str, file: ArtifactFile, folder: str = "") -> BinaryIO:
        return self._journal(attempt_id).open_output_file(attempt_id, file, folder)

    # ==================== Cleanup ====================

    def discard_checkpoint(self, attempt_id: str, step: int) -> None:
        """No wire operation exists, so the worker keeps its copy."""

    def discard_files(self, attempt_id: str) -> None:
        """No wire operation exists, so the worker keeps its files."""
        self._last_contact.pop(attempt_id, None)
        self._seen_started.discard(attempt_id)

    def attempts_to_clean(self) -> set[str]:
        return set()
