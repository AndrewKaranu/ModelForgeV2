"""Start training attempts, save their results, and recover them after a controller restart.

Training runs in its own processes and keeps going while the controller is stopped. File
locks show what's running, and the journal shows what happened. Last contact is only shown
to the user, and never changes a run or starts another worker.
"""

import asyncio
import logging
import os
import time
from _thread import LockType
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from threading import Event
from typing import BinaryIO

from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from .artifact_store import ArtifactIntegrityError
from .attempt_host import AttemptHost, AttemptJournal, JournalError, ProcessState, SpecChangedError
from .chat_rendering import RecipeRefusedError, template_arguments
from .checkpoint_store import CheckpointError, CheckpointStore
from .dataset_contracts import ArtifactRef, ConversationRow, DatasetManifest
from .dataset_store import DatasetStore
from .eval_jobs import EvalConfigError, evaluation_spec, resolve_eval, score_evaluation
from .evaluation_contracts import EvalRequest, ResolvedEvalConfig
from .job_ledger import TRAINING_UNAVAILABLE, JobError, JobLedger, TrainingAttempt
from .local_attempt_host import LocalAttemptHost, input_files
from .local_recipes import load_recipe_catalog
from .run_contracts import JobRun, LaunchTarget, OutputPage, RetryRunRequest, SftJobRequest, TrainingOptions
from .ssh_attempt_host import SshAttemptHost, SshPreparationDenied
from .ssh_attempt_observer import SshAttemptObserver
from .ssh_read_client import _read_cancel
from .ssh_worker import SshLaunchRefused
from .sft_preflight import check_row_support
from .training_contracts import (
    CheckpointManifest,
    ConfigIssue,
    DatasetSplit,
    DatasetVersionRef,
    ModelArtifactManifest,
    ModelRecipe,
    ResolvedSftConfig,
    RunError,
    SftConfigError,
    resolve_sft_request,
)
from .worker_preflight import STAGE_FILE
from .worker_protocol import (
    CHECKPOINTS,
    MODEL,
    START_SECONDS,
    AttemptSpec,
    CheckpointReported,
    EvalAttemptSpec,
    EvaluationSaved,
    ModelSaved,
    PreflightReported,
    UnsafeFileError,
    WorkerMessage,
)


_LOGGER = logging.getLogger(__name__)
_POLL_SECONDS = 0.5
_CHOOSE_WORKER = "Choose one of the workers listed by the training options, or leave the worker out."
_LOCAL_RECIPE_REMOTE = "This recipe was tested on this machine. Use the local worker or choose a built-in recipe for SSH."
# How long an attempt has to stop before all of its processes are killed. The supervisor
# itself gives a stage 10 seconds to exit.
_KILL_SECONDS = 30.0
_SSH_STOP_RETRY_SECONDS = 2.0
_MAX_LAUNCHES = 3
# How often to look for files left by a stopped controller or a failed cleanup.
_CLEAN_SECONDS = 300.0
_ACTIVE = frozenset({"validating", "running", "finalizing"})

_DISCONNECTED = RunError(
    code="worker_disconnected", message="The training worker stopped before it finished.", retryable=True,
)
_INVALID_JOURNAL = RunError(
    code="runtime_error", message="The training worker sent a message that couldn't be used.", retryable=True,
)
_DAMAGED = RunError(
    code="artifact_invalid", message="A file from the training worker is missing or damaged.", retryable=True,
)
_NO_WORKER = RunError(
    code="worker_incompatible", message="Training isn't set up on this controller. Set it up, then retry.",
    retryable=True,
)
_NOT_STARTED = RunError(
    code="worker_incompatible", retryable=True,
    message="The training worker couldn't start. Check that the training runtime is installed, then retry.",
)
_SPEC_CHANGED = RunError(
    code="runtime_error", retryable=True,
    message="The training worker's saved settings changed before it started. Retry the run.",
)
_DATASET_UNAVAILABLE = RunError(
    code="dataset_unavailable", message="A dataset file this run needs is missing.", retryable=False,
)
_DATASET_DAMAGED = RunError(
    code="dataset_checksum_mismatch", message="A dataset file this run needs is damaged.", retryable=False,
)


@dataclass(frozen=True)
class TrainingSetup:
    """What a controller needs to start training."""

    # The training runtime's Python, then the command the supervisor uses to run each stage.
    command: Sequence[str]
    recipes: Mapping[str, ModelRecipe]
    evaluation_command: Sequence[str] | None = None
    runtime_dir: Path | None = None


def load_training_setup(runtime_dir: Path, *, data_dir: Path | None = None) -> TrainingSetup:
    """Use an installed training runtime. Raises RuntimeError if it isn't complete."""
    # Pin the release directory once so a later activation cannot hot-swap this controller.
    # Resolve the directory, not the Python link, which would lose the runtime's packages.
    runtime_dir = runtime_dir.resolve()
    python, stage = runtime_dir / ".venv" / "bin" / "python", runtime_dir / STAGE_FILE
    if not stage.is_file() or not (runtime_dir / "uv.lock").is_file():
        raise RuntimeError(f"{runtime_dir} isn't a ModelForge training runtime. Check MODELFORGE_SFT_RUNTIME.")
    if not python.is_file():
        raise RuntimeError(f"The training runtime isn't installed. In {runtime_dir}, run `uv sync --locked`.")
    recipes, warnings = load_recipe_catalog(runtime_dir, data_dir)
    for warning in warnings:
        if warning.startswith("More than one"):
            raise RuntimeError(warning)
        _LOGGER.warning("%s", warning)
    if not recipes:
        raise RuntimeError(f"{runtime_dir} doesn't have any training recipes.")
    # Start this Python directly, because `uv run` could change the runtime. -P keeps Python from
    # importing modules from the runtime's folder.
    evaluation = runtime_dir / "eval_stage.py"
    command = (str(python), str(python), "-P")
    return TrainingSetup(
        command=(*command, str(stage)), recipes=recipes,
        evaluation_command=(*command, str(evaluation)) if evaluation.is_file() else None, runtime_dir=runtime_dir,
    )


class _InputError(Exception):
    def __init__(self, error: RunError):
        super().__init__(error.message)
        self.error = error


def _open_training_input(ledger: JobLedger, ref: ArtifactRef) -> BinaryIO:
    try:
        return ledger.artifacts.open(ref)
    except FileNotFoundError:
        raise _InputError(_DATASET_UNAVAILABLE) from None
    except ArtifactIntegrityError:
        raise _InputError(_DATASET_DAMAGED) from None


def _training_spec(
    ledger: JobLedger, attempt: TrainingAttempt, config: ResolvedSftConfig, start: CheckpointManifest | None,
) -> AttemptSpec:
    # A saved config doesn't go through the current recipes, so check it here too.
    template_arguments(config.recipe)
    files = {}
    for split, dataset in _datasets(config):
        with _open_training_input(ledger, dataset.manifest) as stream:
            try:
                manifest = DatasetManifest.model_validate_json(stream.read())
            except ValidationError:
                raise _InputError(_DATASET_DAMAGED) from None
        files[split] = input_files(split, [shard.artifact for shard in manifest.shards])
    return AttemptSpec(
        schema_version=1, run_id=attempt.run_id, attempt_id=attempt.attempt_id, fence=attempt.fence,
        config=config, train=files["train"], validation=files.get("validation", ()), start_checkpoint=start,
    )


def queued_remote_spec(ledger: JobLedger, run_id: str, attempt_id: str, worker_id: str) -> AttemptSpec:
    attempt, config, start = ledger.queued_training_inputs(run_id, attempt_id, worker_id)
    if config.recipe.recipe_id.startswith("local-hf-"):
        raise JobError("config_invalid", _LOCAL_RECIPE_REMOTE)
    return _training_spec(ledger, attempt, config, start)


@dataclass(frozen=True)
class _RemoteRead:
    future: Future[RunError | None]
    cancel: Event
    after_exit: bool


class SftCoordinator:
    def __init__(
        self, ledger: JobLedger, datasets: DatasetStore, host: AttemptHost | None,
        recipes: Mapping[str, ModelRecipe] | None = None,
        *, observers: Mapping[str, SshAttemptObserver] | None = None,
        hosts: Mapping[str, AttemptHost] | None = None,
        remote_ready: Callable[[AttemptHost], bool] | None = None,
        remote_grant: Callable[[AttemptHost, AttemptSpec], bool] | None = None,
        remote_verify: Callable[[AttemptHost, AttemptSpec], bool] | None = None,
        recover_host: Callable[[TrainingAttempt], AttemptHost | None] | None = None,
        local_claim_gate: LockType | None = None,
    ):
        """Inject remote observers by attempt ID and pinned hosts by worker ID.

        New attempts start only on the launch host. An attempt whose saved launch names another worker
        is managed only by the host injected under that worker ID, and is left alone if there is none.
        """
        self.ledger, self.datasets, self.host = ledger, datasets, host
        self._observers = dict(observers or {})
        self._local_claim_gate = local_claim_gate
        self.hosts = dict(hosts or {})
        self._remote_ready = remote_ready
        # Start requires both the offline controller receipt and proof from the pinned agent.
        self._remote_grant = remote_grant
        self._remote_verify = remote_verify
        self._recover_host = recover_host
        self._next_remote_check: dict[str, float] = {}
        launch_worker_ids = {LocalAttemptHost.worker_id, host.worker_id if host is not None else None}
        if any(observer.worker_id in launch_worker_ids for observer in self._observers.values()):
            raise ValueError("SSH observers must have a different worker ID from local and launch hosts")
        injected = [worker_id.lower() for worker_id in self.hosts]
        if (
            any(worker_id != injected_host.worker_id for worker_id, injected_host in self.hosts.items())
            or len(set(injected)) != len(injected)
            or launch_worker_ids & set(self.hosts)
            or {observer.worker_id for observer in self._observers.values()} & set(self.hosts)
        ):
            raise ValueError("Injected hosts need unique worker IDs, distinct from local, launch and observer IDs")
        self._refused: set[str] = set()
        self._remote_reads: dict[str, _RemoteRead] = {}
        self._read_pool: ThreadPoolExecutor | None = None
        self.checkpoints = CheckpointStore(ledger.artifacts.root)
        self.recipes = recipes or {}
        self.recipe_catalog: Callable[[], tuple[dict[str, ModelRecipe], tuple[str, ...]]] | None = None
        self._wake = asyncio.Event()
        self._stopping = False
        self._launches: dict[str, int] = {}
        self._launched_at: dict[str, float] = {}
        # Clean up once at startup, then every few minutes.
        self._next_cleanup = 0.0
        self._stop_requested: dict[str, float] = {}
        self._next_stop_retry: dict[str, float] = {}
        self._contacts: dict[str, datetime] = {}

    @property
    def available(self) -> bool:
        return self.host is not None and self.host.supports("sft") and bool(self.recipes)

    @property
    def evaluation_available(self) -> bool:
        return self.host is not None and self.host.supports("eval")

    def options(self) -> TrainingOptions:
        """The recipes a new run can use. None are listed when training can't start."""
        recipes, warnings = self._recipe_catalog()
        # An SSH target cannot inherit smoke-test evidence from the controller's GPU.
        usable = [
            recipes[key] for key in sorted(recipes) if self._usable(recipes[key])
            and (self.available or not recipes[key].recipe_id.startswith("local-hf-"))
        ]
        remote_usable = any(not recipe.recipe_id.startswith("local-hf-") for recipe in usable)
        # Only injected, ready hosts are targets. This is configuration, not a reachability check.
        workers = tuple(
            LaunchTarget(worker_id=worker_id) for worker_id in sorted(self.hosts)
            if remote_usable and self.hosts[worker_id].supports("sft") and self._remote_ready is not None
            and self._remote_ready(self.hosts[worker_id]) is True
        )
        available = bool(usable) and (self.available or bool(workers))
        return TrainingOptions(
            available=available, recipes=tuple(usable) if available else (), workers=workers,
            local_recipe_intake_available=self.recipe_catalog is not None, recipe_warnings=warnings,
            local_available=False if workers and not self.available else None,
        )

    def _recipe_catalog(self) -> tuple[Mapping[str, ModelRecipe], tuple[str, ...]]:
        return self.recipe_catalog() if self.recipe_catalog is not None else (self.recipes, ())

    @staticmethod
    def _usable(recipe: ModelRecipe) -> bool:
        """Whether submission accepts this recipe at all. It uses the same check as `submit`."""
        if recipe.recipe_id.startswith("local-hf-") and recipe.status != "verified":
            return False
        try:
            template_arguments(recipe)
        except RecipeRefusedError:
            return False
        return True

    # ==================== Requests ====================

    def _check_available(self) -> None:
        if not self.available:
            raise JobError("training_unavailable", TRAINING_UNAVAILABLE)

    def submit(self, request: SftJobRequest, key: str, *, worker_id: str | None = None) -> JobRun:
        """Resolve and check a request, then queue it with its exact config.

        The request's optional `worker_id` is the target. It is saved as the run's requested worker and
        never in the stored request, so a replay is compared on both.
        """
        if worker_id is None:
            worker_id = request.worker_id
        elif request.worker_id not in (None, worker_id):
            raise JobError("invalid_request", _CHOOSE_WORKER)
        request = request.model_copy(update={"worker_id": None})
        # Repeating a submission must work even if recipes or datasets have changed since.
        if (prior := self.ledger.find_submission(request, key, worker_id=worker_id)) is not None:
            return prior
        return self.ledger.submit(request, key, self.resolve_training(request, worker_id=worker_id), worker_id=worker_id)

    def resolve_training(self, request: SftJobRequest, *, worker_id: str | None = None) -> ResolvedSftConfig:
        """Check a new training request against this controller's recipes and saved datasets."""
        if worker_id is None:
            self._check_available()
        else:
            host = self.hosts.get(worker_id)
            if host is None:
                # Not a configured target. Nothing is reserved, and nothing runs here instead.
                raise JobError("invalid_request", _CHOOSE_WORKER)
            if not host.supports("sft") or self._remote_ready is None or self._remote_ready(host) is not True:
                raise JobError("training_unavailable", TRAINING_UNAVAILABLE)
        recipes, _ = self._recipe_catalog()
        selected = recipes.get(request.sft.recipe.recipe_id)
        if worker_id is not None and request.sft.recipe.recipe_id.startswith("local-hf-"):
            raise SftConfigError([ConfigIssue(code="invalid_value", field_path=("recipe",), message=_LOCAL_RECIPE_REMOTE)])
        if selected is not None and selected.recipe_id.startswith("local-hf-") and selected.status != "verified":
            raise SftConfigError([ConfigIssue(
                code="invalid_value", field_path=("recipe",),
                message="Run this local recipe’s smoke test before training with it.",
            )])
        config = resolve_sft_request(request.sft, recipes)
        try:
            template_arguments(config.recipe)
        except RecipeRefusedError as error:
            issue = ConfigIssue(code="unsupported_setting", message=str(error), field_path=("recipe",))
            raise SftConfigError([issue]) from None
        if issues := self._dataset_issues(config):
            raise SftConfigError(issues)
        return config

    def retry(self, run_id: str, start: RetryRunRequest) -> JobRun:
        target = self.ledger.requested_worker(run_id)
        remote = self.hosts.get(target) if target is not None else None
        available = self.available if target is None else (
            remote is not None and remote.supports("sft") and self._remote_ready is not None
            and self._remote_ready(remote) is True
        )
        return self.ledger.retry(
            run_id, start, training_available=available, evaluation_available=self.evaluation_available,
        )

    def submit_evaluation(self, request: EvalRequest, key: str) -> JobRun:
        if (prior := self.ledger.find_submission(request, key)) is not None:
            return prior
        return self.ledger.submit(request, key, self.resolve_evaluation(request))

    def resolve_evaluation(self, request: EvalRequest) -> ResolvedEvalConfig:
        """Pin a new evaluation's suite and model lineage."""
        if not self.evaluation_available:
            raise JobError("training_unavailable", "Evaluation isn't available on this controller yet.")
        try:
            recipes, _ = self._recipe_catalog()
            return resolve_eval(request, recipes, self.ledger, self.datasets)
        except FileNotFoundError:
            issue = ConfigIssue(
                code="invalid_value", field_path=("suite",), message="A pinned evaluation input is missing.",
            )
            raise EvalConfigError([issue]) from None

    def output(self, run_id: str, attempt_id: str, offset: int) -> OutputPage:
        """Read an attempt's raw terminal output. It can include dataset text and local paths."""
        # Check this first. If the attempt was already released, its output can't change.
        released = self.ledger.attempt(run_id, attempt_id).released_at is not None
        try:
            if self.host is None:
                raise UnsafeFileError
            chunk = self.host.read_output(attempt_id, offset, final=released)
        except UnsafeFileError:
            raise JobError("output_not_found", "This attempt does not have any training output.") from None
        return OutputPage(
            run_id=run_id, attempt_id=attempt_id, offset=offset, next_offset=chunk.next_offset,
            text=chunk.text, complete=released and chunk.at_end,
        )

    def _dataset_issues(self, config: ResolvedSftConfig) -> list[ConfigIssue]:
        issues: list[ConfigIssue] = []
        for split, dataset in _datasets(config):
            if self.datasets.get_version_ref(dataset.dataset_id, dataset.version_id) != dataset.manifest:
                issues.append(ConfigIssue(
                    code="invalid_value", message="This dataset version isn't saved on this controller.",
                    field_path=(f"{split}_dataset",),
                ))
                continue
            for shard in self.datasets.read_manifest(dataset.manifest).shards:
                with self.ledger.artifacts.open(shard.artifact) as stream:
                    for line in stream:
                        row = ConversationRow.model_validate_json(line)
                        issues.extend(check_row_support(config.recipe, split, row))
        return issues

    # ==================== Coordination ====================

    def start(self) -> asyncio.Task[None]:
        self._wake = asyncio.Event()
        self._stopping = False
        return asyncio.create_task(self.run())

    def wake(self) -> None:
        self._wake.set()

    def stop(self) -> None:
        """Stop coordinating. Training keeps running, and the next controller reconnects to it."""
        self._stopping = True
        self.wake()
        for pending in tuple(self._remote_reads.values()):
            pending.cancel.set()
        if self._read_pool is not None:
            self._read_pool.shutdown(wait=False, cancel_futures=True)

    async def run(self) -> None:
        self._read_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="modelforge-ssh-read")
        while not self._stopping:
            self._wake.clear()
            claimed = False
            try:
                claimed = await run_in_threadpool(self.tick)
            except Exception as error:
                # Nothing restarts this loop, so it must outlive any single failure.
                _LOGGER.warning("Could not check training runs (%s)", type(error).__name__)
            if not claimed:
                try:
                    await asyncio.wait_for(self._wake.wait(), timeout=_POLL_SECONDS)
                except TimeoutError:
                    pass

    def tick(self) -> bool:
        """Manage every attempt once, then claim a run if nothing else could be running."""
        for attempt in self.ledger.training_attempts():
            try:
                self._manage(attempt)
            except Exception as error:
                # Storage may be unavailable. Training continues, and the next tick tries again.
                _LOGGER.warning("Could not update a training attempt (%s)", type(error).__name__)
        self._clean_finished()
        for worker_id in sorted(self.hosts):
            if (queued := self.ledger.next_reserved_training(worker_id)) is None:
                self._next_remote_check.pop(worker_id, None)
                continue
            if time.monotonic() < self._next_remote_check.get(worker_id, 0):
                continue
            try:
                self.claim_assigned(*queued, worker_id)
            except JobError as error:
                if error.code not in {"training_unavailable", "worker_busy", "stale_attempt", "config_invalid"}:
                    raise
            except ConnectionError:
                # An unavailable remote cannot move its reservation into validating.
                self._next_remote_check[worker_id] = time.monotonic() + 10
                continue
            else:
                return True
        # A configured evaluation command can evaluate a saved adapter even when its old
        # recipe is no longer advertised by the controller.
        gate = self._local_claim_gate
        if gate is not None and not gate.acquire(blocking=False):
            return False
        try:
            return (self.available or self.evaluation_available) and self.ledger.claim_training(
                include_eval=self.evaluation_available, include_sft=self.available,
            )
        finally:
            if gate is not None:
                gate.release()

    def claim_assigned(self, run_id: str, attempt_id: str, worker_id: str) -> TrainingAttempt:
        """Claim one exact queued attempt for a configured target, saving the target with the claim.

        Internal, for trusted controller code only. The target must be this coordinator's launch
        host or an injected host that supports the run's kind. Otherwise nothing changes and the
        run stays queued. A refusal is never a reason to start the attempt anywhere else.
        """
        host = self.host if self.host is not None and worker_id == self.host.worker_id else self.hosts.get(worker_id)
        kind = self.ledger.get(run_id).kind
        if host is None or kind not in ("sft", "eval") or not host.supports(kind) or (kind == "sft" and not self.recipes):
            raise JobError("training_unavailable", TRAINING_UNAVAILABLE)
        # Being injected for observation is not proof that a remote host is ready to launch.
        # With no controller-owned readiness check, leave the reservation queued.
        if host is not self.host:
            if (self._remote_ready is None or self._remote_ready(host) is not True
                    or self._remote_grant is None or self._remote_verify is None):
                raise JobError("training_unavailable", TRAINING_UNAVAILABLE)
            try:
                spec = queued_remote_spec(self.ledger, run_id, attempt_id, worker_id)
                if isinstance(host, SshAttemptHost):
                    host.validate_preparation(spec)
            except JobError as error:
                if error.code != "config_invalid":
                    raise
                self.ledger.fail_remote_reservation(run_id, attempt_id, worker_id, RunError(
                    code="config_invalid", message=str(error), retryable=False))
                raise
            except (_InputError, CheckpointError, RecipeRefusedError, ValueError) as error:
                reason = (error.error.message if isinstance(error, (_InputError, CheckpointError, RecipeRefusedError))
                          else "These inputs exceed the SSH worker's supported layout or transfer limits. "
                               "Use smaller dataset shards or a local worker.")
                self.ledger.fail_remote_reservation(run_id, attempt_id, worker_id, RunError(
                    code="config_invalid", message=reason, retryable=False))
                raise JobError("config_invalid", reason) from None
            if self._remote_grant(host, spec) is not True:
                raise JobError("training_unavailable", "An exact operator receipt is required before contacting this worker.")
            if self._remote_verify(host, spec) is not True:
                self._next_remote_check[worker_id] = time.monotonic() + 10
                raise JobError("training_unavailable", "The pinned worker hasn't confirmed the attempt's start and read receipts.")
            if self._remote_grant(host, spec) is not True:  # a receipt may have been revoked during the network call
                raise JobError("training_unavailable", "The operator receipt was removed before claiming the attempt.")
        # The ledger checks the run, attempt, idle worker and cancel ordering in the same transaction.
        return self.ledger.claim_assigned_training(
            run_id, attempt_id, worker_id, include_sft=kind == "sft", include_eval=kind == "eval",
        )

    def _clean_finished(self) -> None:
        """Retry cleanup that a stopped controller or a storage error left unfinished."""
        if self.host is None or time.monotonic() < self._next_cleanup:
            return
        self._next_cleanup = time.monotonic() + _CLEAN_SECONDS
        try:
            for attempt_id in self.ledger.finished_attempts(self.host.attempts_to_clean()):
                self.host.discard_files(attempt_id)
        except Exception as error:
            _LOGGER.warning("Could not clean up finished training attempts (%s)", type(error).__name__)
        self._clean_checkpoints()

    def _clean_checkpoints(self) -> None:
        """Delete checkpoint files that nothing can use. Anything left is found again later."""
        try:
            unused = self.ledger.unused_checkpoints(self.checkpoints.saved())
        except Exception as error:
            _LOGGER.warning("Could not find unused checkpoints (%s)", type(error).__name__)
            return
        for name in unused:
            try:
                self.checkpoints.remove(name)
            except OSError as error:
                # Keep going, so one checkpoint can't block the others.
                _LOGGER.warning("Could not delete an unused checkpoint (%s)", type(error).__name__)

    def _manage(self, attempt: TrainingAttempt) -> None:
        if observer := self._observers.get(attempt.attempt_id):
            if observer.matches(attempt):
                self._manage_observed(attempt, observer)
            return
        if not attempt.launched:
            # An unassigned attempt takes the original path. An explicit assignment is never replaced:
            # only its own host may prepare it, and any other target is refused untouched.
            if self.host is not None and attempt.worker_id in (None, self.host.worker_id):
                self._start(attempt, self.host)
            elif (remote := self.hosts.get(attempt.worker_id or "")) is not None and (
                self._remote_ready is not None and self._remote_ready(remote) is True
                and self._remote_grant is not None and self._remote_verify is not None
            ):
                self._start(attempt, remote)
            elif attempt.worker_id is not None:
                self._refuse_assignment(attempt)
            return
        # A launch saved its worker ID before it happened. That worker owns the attempt from then on.
        host = self._pinned_host(attempt)
        if host is None:
            return
        if not attempt.active and (pending := self._remote_reads.get(attempt.attempt_id)) is not None:
            pending.cancel.set()
        # Check for processes before reading the journal. If they've all exited, it's complete.
        state = host.probe(attempt.attempt_id)
        if state == "unknown":
            return
        pending = None
        try:
            if attempt.active and isinstance(host, SshAttemptHost) and self._read_pool is not None:
                pending = self._remote_reads.get(attempt.attempt_id)
                if not self._is_active(attempt):
                    if pending is not None:
                        pending.cancel.set()
                    self._finish(attempt, state, None, host)
                    return
                if pending is None:
                    cancel = Event()
                    future = self._read_pool.submit(self._collect_remote_messages, attempt, host, cancel)
                    self._remote_reads[attempt.attempt_id] = _RemoteRead(future, cancel, after_exit=state == "exited")
                    if self._stopping:
                        cancel.set()
                    return
                if not pending.future.done():
                    return
                del self._remote_reads[attempt.attempt_id]
                problem = pending.future.result()
            else:
                problem = self._save_messages(attempt, host=host) if attempt.active else None
        except ConnectionError as error:
            # No artifact or completion can be inferred from a failed read. But a cancel
            # arriving during that read must still be able to issue a fenced stop.
            _LOGGER.warning("Could not read a pinned attempt's journal (%s)", type(error).__name__)
            if not self._is_active(attempt) and self.ledger.get(attempt.run_id).state == "cancelled":
                self._finish(attempt, state, None, host)
            return
        self._save_contact(attempt, host)
        active = self._is_active(attempt)
        if active and problem is None:
            if state == "running" and host.has_started(attempt.attempt_id):
                return
            if state in ("running", "not_started"):
                if host is self.host or self.hosts.get(attempt.worker_id or "") is host:
                    self._launch(attempt, state, host)
                # A retained target may be observed or stopped but never launch or prepare.
                return
            if state == "exited" and pending is not None and not pending.after_exit:
                # The completed read may predate the terminal journal record. Drain again
                # after observing exit, starting at the latest committed cursor on the next tick.
                return
            problem = _DISCONNECTED
        self._finish(attempt, state, problem if active else None, host)

    def _pinned_host(self, attempt: TrainingAttempt) -> AttemptHost | None:
        """The host an attempt's saved launch names. Never substitute another one."""
        if self.host is not None and attempt.worker_id == self.host.worker_id:
            return self.host
        if (pinned := self.hosts.get(attempt.worker_id or "")) is not None:
            return pinned
        if (self._recover_host is not None and attempt.launched and
                (retained := self._recover_host(attempt)) is not None and retained.worker_id == attempt.worker_id):
            return retained
        if attempt.attempt_id not in self._refused:
            self._refused.add(attempt.attempt_id)
            _LOGGER.warning("Cannot recover the pinned worker for a launched attempt; restore its original profile, "
                            "host pin, credential and private route. Leaving the attempt owned.")
        return None

    def _refuse_assignment(self, attempt: TrainingAttempt) -> None:
        """Leave an assigned, unlaunched attempt owned. Nothing is prepared, written or cleaned anywhere."""
        if attempt.attempt_id not in self._refused:
            self._refused.add(attempt.attempt_id)
            _LOGGER.warning("No usable host for an assigned training attempt's worker; leaving it alone")

    def _manage_observed(self, attempt: TrainingAttempt, observer: SshAttemptObserver) -> None:
        state = observer.probe()
        if state == "unknown":
            return
        journal = observer.journal
        problem = None
        journal_unavailable = journal is None
        if attempt.active and journal is not None:
            try:
                problem = self._save_messages(attempt, journal)
            except ConnectionError as error:
                journal_unavailable = True
                _LOGGER.warning("Could not read a remote attempt journal (%s)", type(error).__name__)
        active = self._is_active(attempt)
        if active and problem is None:
            if journal_unavailable or state in ("running", "not_started"):
                return
            problem = _DISCONNECTED

        attempt_id = attempt.attempt_id
        if state == "exited":
            # The agent has checked the fence, the one-time start record, and both locks.
            # A stop receipt is unnecessary once the attempt can no longer run.
            if active and problem is not None:
                self._record(attempt, problem)
            self._release(attempt_id)
            return

        if attempt_id not in self._stop_requested:
            try:
                observer.request_stop()
            except ConnectionError as error:
                _LOGGER.warning("Could not stop a remote attempt (%s)", type(error).__name__)
                return
            self._stop_requested[attempt_id] = time.monotonic()

    def _is_active(self, attempt: TrainingAttempt) -> bool:
        run = self.ledger.get(attempt.run_id)
        return run.attempt_id == attempt.attempt_id and run.state in _ACTIVE

    def _finish(
        self, attempt: TrainingAttempt, state: ProcessState, error: RunError | None, host: AttemptHost | None = None,
    ) -> None:
        """Stop an attempt's processes. Once they've exited, interrupt the run if needed and release the attempt."""
        host = host or self.host
        assert host is not None
        attempt_id = attempt.attempt_id
        now = time.monotonic()
        if isinstance(host, SshAttemptHost):
            # An acknowledged stop marker is durable. Retry losses with a short bound,
            # but don't send the same operation every poll while the process exits.
            if attempt_id not in self._stop_requested:
                if now < self._next_stop_retry.get(attempt_id, 0):
                    return
                self._next_stop_retry[attempt_id] = now + _SSH_STOP_RETRY_SECONDS
                host.request_stop(attempt_id)
                self._next_stop_retry.pop(attempt_id, None)
        else:
            host.request_stop(attempt_id)
        requested = self._stop_requested.setdefault(attempt_id, now)
        if time.monotonic() - requested > _KILL_SECONDS:
            # If the supervisor exits first, its guard ends the stages without this.
            host.kill(attempt_id)
        # A late process could have checked for the stop file just before it was written. Check
        # again now that it exists. Any process that starts after this will see it.
        if state not in ("exited", "not_started") or host.probe(attempt_id) != state:
            return
        if host.is_starting(attempt_id):
            return
        if error is not None:
            self._record(attempt, error)
        self._release(attempt_id)
        host.discard_files(attempt_id)
        self._clean_checkpoints()

    def _release(self, attempt_id: str) -> None:
        self.ledger.mark_released(attempt_id)
        if (pending := self._remote_reads.pop(attempt_id, None)) is not None:
            pending.cancel.set()
            pending.future.cancel()
        for saved in (self._launches, self._launched_at, self._stop_requested, self._next_stop_retry, self._contacts):
            saved.pop(attempt_id, None)

    def _record(self, attempt: TrainingAttempt, error: RunError) -> None:
        """Interrupt the run if it can be retried. Otherwise, it fails."""
        record = self.ledger.interrupt if error.retryable else self.ledger.fail
        record(attempt, error)

    # ==================== Starting ====================

    def _start(self, attempt: TrainingAttempt, host: AttemptHost) -> None:
        try:
            available = host.supports(attempt.kind) and (attempt.kind == "eval" or bool(self.recipes))
            if not available:
                raise _InputError(_NO_WORKER)
            spec = self._spec(attempt)
            if host is not self.host and (
                not isinstance(spec, AttemptSpec) or self._remote_grant is None or self._remote_grant(host, spec) is not True
            ):
                raise SshPreparationDenied("Operator approval was removed before preparing the attempt")
            start = spec.start_checkpoint if isinstance(spec, AttemptSpec) else None
            if start is not None:
                # The worker checks the config, its own runtime, and its own copy of the files before training.
                self.checkpoints.check(start)
            def may_prepare() -> bool:
                return self._remote_grant is not None and self._remote_grant(host, spec) is True and self._is_active(attempt)

            if isinstance(host, SshAttemptHost):
                host.prepare(spec, self._open_input, lambda file: self.checkpoints.open(start, file), authorized=may_prepare)
                if not may_prepare():
                    raise SshPreparationDenied("Operator approval was removed after staging the attempt")
            else:
                host.prepare(spec, self._open_input, lambda file: self.checkpoints.open(start, file))
            self.ledger.mark_launched(attempt, host.worker_id)
        except (_InputError, CheckpointError, RecipeRefusedError) as problem:
            # A checkpoint problem interrupts the run. Nothing else is used in its place.
            self._record(attempt, problem.error)
            host.discard_files(attempt.attempt_id)
        except JobError as problem:
            if problem.code != "stale_attempt":
                raise
            # A run cancelled before launch has no processes to stop.
            host.discard_files(attempt.attempt_id)
        except SshPreparationDenied:
            if self._is_active(attempt):
                self._record(attempt, RunError(
                    code="worker_incompatible",
                    message="SSH launch approval was removed. Approve a new attempt to retry.",
                    retryable=True,
                ))
        except ConnectionError as error:
            # Nothing is marked launched. Preparation is repeatable, so the next tick sends it again.
            _LOGGER.warning("Could not prepare an attempt on its worker (%s)", type(error).__name__)
        else:
            self._launch(attempt, "not_started", host)

    def _launch(self, attempt: TrainingAttempt, state: ProcessState, host: AttemptHost | None = None) -> None:
        """Start the supervisor. A repeated launch is safe, but give up if it never starts."""
        host = host or self.host
        assert host is not None
        attempt_id = attempt.attempt_id
        if host.is_starting(attempt_id):
            if time.monotonic() - self._launched_at.setdefault(attempt_id, time.monotonic()) > START_SECONDS:
                # It may have frozen before starting its guard. The next tick launches another one.
                host.kill_launched(attempt_id)
            return
        if state == "running":
            # An earlier controller's supervisor is starting. If it stalls, its guard ends it.
            return
        launches = self._launches.get(attempt_id, 0)
        supported = host.supports(attempt.kind)
        if launches >= _MAX_LAUNCHES or not supported:
            self._finish(attempt, "not_started", _NOT_STARTED if supported else _NO_WORKER, host)
            return
        try:
            # Build the spec from the database for every launch. The prepared file may have changed,
            # even while no controller was running.
            spec = self._spec(attempt)
            if host is not self.host and (
                not isinstance(spec, AttemptSpec) or self._remote_ready is None or self._remote_ready(host) is not True
                or self._remote_grant is None or self._remote_grant(host, spec) is not True
            ):
                return
            self._launches[attempt_id] = launches + 1
            self._launched_at[attempt_id] = time.monotonic()
            host.launch(spec)
        except SshLaunchRefused:
            self._finish(attempt, "not_started", RunError(
                code="worker_incompatible",
                message="The SSH worker could not start its supervisor. Check its installed runtime and retry.",
                retryable=True,
            ), host)
        except ConnectionError as error:
            # No verified reply is not evidence that nothing started. Repeat the same launch, which the
            # worker acknowledges or refuses without starting a second one, and don't count it.
            self._launches[attempt_id] = launches
            _LOGGER.warning("Could not confirm an attempt launch (%s)", type(error).__name__)
        except SpecChangedError:
            self._finish(attempt, "not_started", _SPEC_CHANGED, host)
        except (_InputError, CheckpointError, RecipeRefusedError) as problem:
            self._finish(attempt, "not_started", problem.error, host)

    def _open_input(self, ref: ArtifactRef) -> BinaryIO:
        return _open_training_input(self.ledger, ref)

    def _require_current_local_evidence(self, recipe: ModelRecipe) -> None:
        if not recipe.recipe_id.startswith("local-hf-"):
            return
        catalog, _ = self._recipe_catalog()
        current = catalog.get(recipe.recipe_id)
        identity = {"display_name"}
        if (current is None or current.status != "verified" or current.local_worker_sha256 is None
                or current.model_dump(exclude=identity) != recipe.model_dump(exclude=identity)):
            raise _InputError(RunError(
                code="config_invalid", retryable=False,
                message="The local recipe's smoke-test evidence changed. Verify it and submit a new run.",
            ))

    def _spec(self, attempt: TrainingAttempt) -> AttemptSpec | EvalAttemptSpec:
        """Build exactly what this attempt must do from the database and artifact store."""
        try:
            if attempt.kind == "eval":
                spec = evaluation_spec(self.ledger, self.datasets, attempt)
                self._require_current_local_evidence(spec.config.recipe)
                return spec
            config = self.ledger.training_config(attempt)
        except FileNotFoundError:
            raise _InputError(_DATASET_UNAVAILABLE) from None
        except (ArtifactIntegrityError, ValidationError):
            raise _InputError(_DATASET_DAMAGED) from None
        except JobError as problem:
            if problem.code != "config_invalid":
                raise
            raise _InputError(RunError(code="config_invalid", message=str(problem), retryable=False)) from None
        if (config.recipe.recipe_id.startswith("local-hf-") and attempt.worker_id is not None
                and (self.host is None or attempt.worker_id != self.host.worker_id)):
            raise _InputError(RunError(code="config_invalid", retryable=False, message=_LOCAL_RECIPE_REMOTE))
        self._require_current_local_evidence(config.recipe)
        return _training_spec(self.ledger, attempt, config, self.ledger.start_checkpoint(attempt))

    # ==================== Reading ====================

    def _collect_remote_messages(self, attempt: TrainingAttempt, host: SshAttemptHost, cancel: Event) -> RunError | None:
        token = _read_cancel.set(cancel)
        try:
            return self._save_messages(attempt, host=host)
        finally:
            _read_cancel.reset(token)

    def _save_messages(
        self, attempt: TrainingAttempt, remote_journal: AttemptJournal | None = None,
        *, host: AttemptHost | None = None,
    ) -> RunError | None:
        """Save new journal messages. Returns an error if the attempt can't continue.

        Storage errors aren't caught, so the same message is tried again on the next tick.
        """
        host = host or self.host
        journal = host if remote_journal is None else remote_journal
        assert journal is not None
        try:
            for message in journal.read_messages(attempt.attempt_id, attempt.journal_position):
                if (message.attempt_id, message.fence) != (attempt.attempt_id, attempt.fence):
                    raise JournalError("A journal message belongs to a different attempt")
                report = self._collect(attempt, journal, message)
                if isinstance(message.body, EvaluationSaved):
                    self.ledger.apply(attempt, message, eval_report=report)
                else:
                    self.ledger.apply(attempt, message)
                if remote_journal is None:
                    self._discard_collected(attempt, message, host)
        except JournalError:
            return _INVALID_JOURNAL
        except CheckpointError as problem:
            return problem.error
        except (ArtifactIntegrityError, UnsafeFileError, ValidationError):
            return _DAMAGED
        except JobError as error:
            if error.code == "stale_attempt":
                # If the run was cancelled, the caller sees that it's no longer active. If it's
                # still active, the message has the wrong attempt ID or fence.
                return _INVALID_JOURNAL
            return _DAMAGED if error.code == "artifact_invalid" else _INVALID_JOURNAL
        return None

    def _collect(self, attempt: TrainingAttempt, journal: AttemptJournal, message: WorkerMessage) -> ArtifactRef | None:
        """Copy a message's files into the artifact store and check them, before saving the message."""
        match message.body:
            case PreflightReported(report=report):
                with journal.open_output_file(attempt.attempt_id, report) as stream:
                    self.ledger.artifacts.put(stream, expected=report.artifact)
            case CheckpointReported(manifest=saved):
                with journal.open_output_file(attempt.attempt_id, saved) as stream:
                    self.ledger.artifacts.put(stream, expected=saved.artifact)
                checkpoint = self.ledger.read_checkpoint(saved.artifact, attempt.run_id, attempt.attempt_id)
                folder = f"{CHECKPOINTS}/{checkpoint.global_step}"
                self.checkpoints.publish(
                    checkpoint, lambda file: journal.open_output_file(attempt.attempt_id, file, folder),
                )
            case ModelSaved(manifest=saved):
                with journal.open_output_file(attempt.attempt_id, saved) as stream:
                    self.ledger.artifacts.put(stream, expected=saved.artifact)
                with self.ledger.artifacts.open(saved.artifact) as stream:
                    manifest = ModelArtifactManifest.model_validate_json(stream.read())
                for file in manifest.files:
                    with journal.open_output_file(attempt.attempt_id, file, MODEL) as stream:
                        self.ledger.artifacts.put(stream, expected=file.artifact)
            case EvaluationSaved(output=saved):
                if attempt.kind != "eval":
                    raise JobError("journal_invalid", "Only evaluation attempts can save evaluation output.")
                try:
                    with journal.open_output_file(attempt.attempt_id, saved) as stream:
                        return score_evaluation(self.ledger, self.datasets, attempt, saved, stream.read())
                except (FileNotFoundError, ValueError):
                    raise JobError("artifact_invalid", "The evaluation output is incomplete or invalid.") from None
        return None

    def _discard_collected(self, attempt: TrainingAttempt, message: WorkerMessage, host: AttemptHost | None) -> None:
        """Free the space used by a saved checkpoint's extra copy, and by any it replaced."""
        if not isinstance(message.body, CheckpointReported):
            return
        try:
            step = self.ledger.read_checkpoint(
                message.body.manifest.artifact, attempt.run_id, attempt.attempt_id).global_step
            assert host is not None
            host.discard_checkpoint(attempt.attempt_id, step)
        except Exception as error:
            # The checkpoint is saved. This copy is removed when the attempt is released.
            _LOGGER.warning("Could not remove a saved checkpoint's extra copy (%s)", type(error).__name__)
        self._clean_checkpoints()

    def _save_contact(self, attempt: TrainingAttempt, host: AttemptHost) -> None:
        contact = host.last_contact(attempt.attempt_id)
        prior = self._contacts.get(attempt.attempt_id)
        if contact is None or contact == prior:
            return
        # Retained SSH hosts are reconstructed from their pinned owner record on each poll.
        # Rate-limit heartbeat writes while still reporting real, verified probe contact.
        if isinstance(host, SshAttemptHost) and prior is not None and (contact - prior).total_seconds() < 10:
            return
        self.ledger.record_contact(attempt.attempt_id, contact)
        self._contacts[attempt.attempt_id] = contact


def _datasets(config: ResolvedSftConfig) -> Iterator[tuple[DatasetSplit, DatasetVersionRef]]:
    yield "train", config.train_dataset
    if config.validation_dataset is not None:
        yield "validation", config.validation_dataset
