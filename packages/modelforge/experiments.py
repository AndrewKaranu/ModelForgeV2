"""Durable experiments: frozen revisions, stage approvals, cancellation, and the run each step queued.

The planner decides what is eligible. This module saves what the user decided and executes
the planner's actions on the run ledger. Every control rechecks the plan in the same write
transaction that applies it, so an action from an earlier snapshot can't queue work that is
no longer eligible, such as training before every baseline has succeeded, or anything after
cancellation. A step's run is queued and bound to the step in one transaction, and a run
that an earlier controller queued with the step's key is adopted, never queued again.
"""

import json
import logging
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from uuid import uuid4

from pydantic import ValidationError

from .artifact_store import ArtifactIntegrityError
from .dataset_contracts import ConversationRow
from .dataset_splits import conversation_sha256
from .dataset_store import DatasetStore
from .evaluation_contracts import EvalAdapterTarget, EvalBaseTarget, EvalRequest, ResolvedEvalConfig
from .experiment_contracts import ExperimentInputs, SavedDefinition
from .experiment_planner import (
    _IN_FLIGHT_RUN_STATES,
    ApproveStage,
    ExperimentDefinition,
    ExperimentMode,
    ExperimentPlan,
    RetryRun,
    RunOutcome,
    RunStage,
    StepIdentity,
    SubmitRun,
    plan_experiment,
)
from .job_ledger import JobError, JobLedger
from .run_contracts import RUN_REQUEST, RetryRunRequest, RunRequest, SftJobRequest
from .sft_jobs import SftCoordinator
from .training_contracts import ConfigIssue, DatasetVersionRef, ResolvedSftConfig, RunState, SftConfigError

_LOGGER = logging.getLogger(__name__)
_STAGES: tuple[RunStage, ...] = ("baseline", "training", "tuned")


class ExperimentConfigError(SftConfigError):
    """Experiment inputs with typed field issues. Paths start at the experiment inputs."""


@dataclass(frozen=True)
class StepError:
    """Why the last attempt to queue a step's run failed. Never includes row text or local paths."""

    code: str
    message: str


@dataclass(frozen=True)
class ExperimentStep:
    identity: StepIdentity
    submit_key: str
    # The exact request this step replays, once it has been prepared.
    request: RunRequest | None
    run_id: str | None
    state: RunState | None
    worker_active: bool
    error: StepError | None

    @property
    def stage(self) -> RunStage:
        return self.identity.stage

    @property
    def dataset(self) -> DatasetVersionRef:
        return self.identity.dataset


@dataclass(frozen=True)
class ExperimentRevision:
    experiment_id: str
    revision_id: str
    number: int
    mode: ExperimentMode
    inputs: ExperimentInputs
    baseline_quantization: str
    created_at: datetime
    cancel_requested: bool
    approvals: tuple[RunStage, ...]
    # A newer revision of the same experiment exists. This one keeps its runs but takes no controls.
    superseded: bool


@dataclass(frozen=True)
class ExperimentSnapshot:
    revision: ExperimentRevision
    definition: ExperimentDefinition
    # Every declared step, in stage order and then suite order.
    steps: tuple[ExperimentStep, ...]
    plan: ExperimentPlan
    # The planner offers `revise`, but it is withheld until no bound run is queued, running, or holds a worker.
    revise_waiting: bool = False


class _NeedsAdoption(Exception):
    """A read found a queued run that its step hasn't recorded yet."""


class _StepRefused(Exception):
    """Dispatch found the step can't be queued as the revision froze it. Saved on the step, then retried."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


# Saved data that can't be read. The exceptions can carry row text or local paths, so they are never shown.
_UNREADABLE = (FileNotFoundError, ArtifactIntegrityError, ValidationError, UnicodeDecodeError)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


def _refuse(code: str, message: str) -> JobError:
    return JobError(code, message)


_CHANGED = "The experiment has changed, so the request was not applied."
_SUPERSEDED = "A newer revision of this experiment exists, so the request was not applied."
_CANCELLED = "This experiment revision was cancelled, so the request was not applied."
_ACTIVE = "A run of this experiment revision is still queued or running. Wait for it to stop before revising."


def _active(steps: tuple[ExperimentStep, ...] | list[ExperimentStep]) -> bool:
    """Whether any bound run is queued or running, or still has a worker process that hasn't exited."""
    return any(step.state in _IN_FLIGHT_RUN_STATES or step.worker_active for step in steps)


class ExperimentService:
    def __init__(self, ledger: JobLedger, datasets: DatasetStore, training: SftCoordinator):
        self.ledger, self.datasets, self.training = ledger, datasets, training

    # ==================== Revisions ====================

    def create(self, inputs: ExperimentInputs, key: str) -> ExperimentSnapshot:
        """Freeze new inputs as revision 1 of a new experiment. Repeating the key returns it."""
        return self._new_revision(inputs, key, previous=None)

    def revise(self, revision_id: str, inputs: ExperimentInputs, key: str) -> ExperimentSnapshot:
        """Freeze edited inputs under a new revision, when the current one offers `revise`.

        The earlier revision keeps its approvals, runs, and evidence.
        """
        return self._new_revision(inputs, key, previous=revision_id)

    def _new_revision(self, inputs: ExperimentInputs, key: str, previous: str | None) -> ExperimentSnapshot:
        with self.ledger.reading() as db:
            if (repeated := self._repeated(db, inputs, key, previous)) is not None:
                return repeated
        quantization = self._check_inputs(inputs)
        definition = SavedDefinition(inputs=inputs, baseline_quantization=quantization)
        with self.ledger.transaction() as db:
            if (repeated := self._repeated(db, inputs, key, previous)) is not None:
                return repeated
            experiment_id, number = uuid4().hex, 1
            if previous is not None:
                current = self._snapshot(db, previous, adopt=True)
                self._require_current(current, allow_cancelled=True)
                if current.revise_waiting:
                    raise _refuse("experiment_active", _ACTIVE)
                if "revise" not in current.plan.actions:
                    raise _refuse("experiment_changed", _CHANGED)
                experiment_id, number = current.revision.experiment_id, current.revision.number + 1
            revision_id = uuid4().hex
            db.execute("""
                INSERT INTO experiment_revisions (
                    revision_id, experiment_id, number, request_key, mode, definition_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (revision_id, experiment_id, number, key, inputs.mode, definition.model_dump_json(), _now()))
        return self.advance(revision_id)

    def _repeated(self, db: sqlite3.Connection, inputs: ExperimentInputs, key: str,
                  previous: str | None) -> ExperimentSnapshot | None:
        row = db.execute("SELECT * FROM experiment_revisions WHERE request_key = ?", (key,)).fetchone()
        if row is None:
            return None
        saved = SavedDefinition.model_validate_json(row["definition_json"])
        same_parent = row["number"] == 1 if previous is None else db.execute("""
            SELECT 1 FROM experiment_revisions WHERE revision_id = ? AND experiment_id = ? AND number = ?
        """, (previous, row["experiment_id"], row["number"] - 1)).fetchone() is not None
        if saved.inputs != inputs or not same_parent:
            raise _refuse("idempotency_conflict", "This key is already associated with a different experiment request.")
        return self._snapshot(db, row["revision_id"], adopt=False)

    def _check_inputs(self, inputs: ExperimentInputs) -> str:
        """Check every pinned version and resolve the values the revision freezes. Returns the baseline quantization."""
        if not (self.training.available and self.training.evaluation_available):
            raise _refuse("training_unavailable", "Training and evaluation must both be available to start an experiment.")
        training = inputs.training
        # Training rows are read while resolving, and the shared resolver doesn't say which split failed.
        with self._readable(("training",)):
            config: ResolvedSftConfig = self.training.resolve_training(SftJobRequest(kind="sft", sft=training))
        trained = [(("training", "train_dataset"), training.train_dataset)] + (
            [(("training", "validation_dataset"), training.validation_dataset)] if training.validation_dataset else [])
        issues = []
        for index, suite in enumerate(inputs.suites):
            if any((suite.dataset_id, suite.version_id) == (ref.dataset_id, ref.version_id) for _, ref in trained):
                issues.append(self._issue(index, "Choose a held-out suite different from the training and validation versions."))
            elif self.datasets.get_version_ref(suite.dataset_id, suite.version_id) != suite.manifest:
                issues.append(self._issue(index, "This suite version isn't saved on this controller."))
        if issues:
            raise ExperimentConfigError(issues)

        seen: set[str] = set()
        for path, ref in trained:
            with self._readable(path):
                seen.update(conversation_sha256(row) for row in self._rows(ref))
        for index, suite in enumerate(inputs.suites):
            with self._readable(("suites", index)):
                shared = sum(conversation_sha256(row) in seen for row in self._rows(suite))
            if shared:
                issues.append(ConfigIssue(
                    code="dataset_incompatible", field_path=("suites", index),
                    message=f"{shared} of this suite's conversations also appear in the training or validation "
                            "data. Choose held-out conversations.",
                ))
        if issues:
            raise ExperimentConfigError(issues)

        quantization = config.settings.quantization
        for index, suite in enumerate(inputs.suites):
            try:
                with self._readable(("suites", index)):
                    self.training.resolve_evaluation(self._baseline(inputs, quantization, suite))
            except SftConfigError as error:
                issues.extend(issue.model_copy(update={"field_path": ("suites", index)}) for issue in error.issues)
        if issues:
            raise ExperimentConfigError(issues)
        return quantization

    @staticmethod
    def _issue(index: int, message: str) -> ConfigIssue:
        return ConfigIssue(code="invalid_value", message=message, field_path=("suites", index))

    @staticmethod
    @contextmanager
    def _readable(path: tuple[str | int, ...]) -> Iterator[None]:
        """Report saved data that can't be read as a fixed issue at `path`, never with its text or file paths."""
        try:
            yield
        except _UNREADABLE as error:
            message = ("A saved file for this dataset version is missing." if isinstance(error, FileNotFoundError)
                       else "This dataset version's saved files are damaged or can't be read.")
            # `from None` keeps the original, which can name rows or paths, out of chained tracebacks.
            raise ExperimentConfigError([ConfigIssue(code="invalid_value", message=message, field_path=path)]) from None

    def _rows(self, ref: DatasetVersionRef) -> Iterator[ConversationRow]:
        manifest = self.datasets.read_manifest(ref.manifest)
        if (manifest.dataset_id, manifest.version_id) != (ref.dataset_id, ref.version_id):
            raise ArtifactIntegrityError("The dataset manifest does not match its pinned identity.")
        for shard in manifest.shards:
            with self.datasets.artifacts.open(shard.artifact) as stream:
                for line in stream:
                    yield ConversationRow.model_validate_json(line)

    # ==================== Reading ====================

    def snapshot(self, revision_id: str) -> ExperimentSnapshot:
        """Rebuild the revision, its approvals, cancellation, bindings, and plan as one coherent view."""
        try:
            with self.ledger.reading() as db:
                return self._snapshot(db, revision_id, adopt=False)
        except _NeedsAdoption:
            with self.ledger.transaction() as db:
                return self._snapshot(db, revision_id, adopt=True)

    def _snapshot(self, db: sqlite3.Connection, revision_id: str, *, adopt: bool) -> ExperimentSnapshot:
        """Read everything in one connection. With `adopt`, the caller holds a write transaction."""
        row = db.execute("""
            SELECT revisions.*, EXISTS (
                SELECT 1 FROM experiment_revisions AS newer
                WHERE newer.experiment_id = revisions.experiment_id AND newer.number > revisions.number
            ) AS superseded
            FROM experiment_revisions AS revisions WHERE revision_id = ?
        """, (revision_id,)).fetchone()
        if row is None:
            raise _refuse("experiment_not_found", "This experiment revision could not be found.")
        saved = SavedDefinition.model_validate_json(row["definition_json"])
        inputs = saved.inputs
        definition = ExperimentDefinition(revision_id, inputs.mode, inputs.training.train_dataset, inputs.suites)
        approved = {stage for (stage,) in db.execute(
            "SELECT stage FROM experiment_approvals WHERE revision_id = ?", (revision_id,))}
        prepared = {step["submit_key"]: step for step in db.execute(
            "SELECT * FROM experiment_steps WHERE revision_id = ?", (revision_id,))}

        steps, outcomes = [], {}
        for stage in _STAGES:
            for identity in definition.steps_for(stage):
                key = SubmitRun(identity).idempotency_key
                step = prepared.get(key)
                request = RUN_REQUEST.validate_json(step["request_json"]) if step is not None else None
                run_id = step["run_id"] if step is not None else None
                if step is not None and run_id is None:
                    found = self.ledger.find_in(db, key)
                    if found is not None and found.request == request:
                        if not adopt:
                            raise _NeedsAdoption
                        self._bind(db, key, found.run_id)
                        run_id = found.run_id
                run = self.ledger.run_in(db, run_id) if run_id is not None else None
                error = None
                if step is not None and step["error_json"] is not None and run is None:
                    error = StepError(**json.loads(step["error_json"]))
                if run is not None:
                    outcomes[identity] = RunOutcome(run.run_id, run.state, run.worker_active)
                steps.append(ExperimentStep(
                    identity=identity, submit_key=key, request=request, run_id=run_id,
                    state=run.state if run else None, worker_active=run.worker_active if run else False, error=error,
                ))
        plan = plan_experiment(definition, outcomes, approvals=frozenset(approved),
                               cancelled=row["cancel_requested_at"] is not None)
        revise_waiting = "revise" in plan.actions and _active(steps)
        if revise_waiting:
            # A failed step offers a new revision while its siblings may still hold the GPU. Wait for them.
            plan = replace(plan, actions=tuple(action for action in plan.actions if action != "revise"))
        revision = ExperimentRevision(
            experiment_id=row["experiment_id"], revision_id=revision_id, number=row["number"], mode=inputs.mode,
            inputs=inputs, baseline_quantization=saved.baseline_quantization,
            created_at=datetime.fromisoformat(row["created_at"]),
            cancel_requested=row["cancel_requested_at"] is not None,
            approvals=tuple(stage for stage in _STAGES if stage in approved), superseded=bool(row["superseded"]),
        )
        return ExperimentSnapshot(revision=revision, definition=definition, steps=tuple(steps), plan=plan,
                                  revise_waiting=revise_waiting)

    def active_revisions(self) -> tuple[str, ...]:
        """The latest revision of every experiment that hasn't been cancelled."""
        with self.ledger.reading() as db:
            return tuple(revision_id for (revision_id,) in db.execute("""
                SELECT revision_id FROM experiment_revisions AS revisions
                WHERE cancel_requested_at IS NULL AND NOT EXISTS (
                    SELECT 1 FROM experiment_revisions AS newer
                    WHERE newer.experiment_id = revisions.experiment_id AND newer.number > revisions.number
                ) ORDER BY rowid
            """))

    # ==================== Dispatch ====================

    def advance(self, revision_id: str) -> ExperimentSnapshot:
        """Queue every submission the plan makes eligible. Safe to repeat, including after a restart."""
        for action in self.snapshot(revision_id).plan.actions:
            if isinstance(action, SubmitRun):
                self.dispatch(revision_id, action)
        return self.snapshot(revision_id)

    def tick(self) -> None:
        """Advance every active revision once, so automatic progress doesn't need a browser."""
        for revision_id in self.active_revisions():
            try:
                self.advance(revision_id)
            except Exception as error:
                # One experiment's storage problem must not stop the others. The next tick tries again.
                _LOGGER.warning("Could not advance an experiment (%s)", type(error).__name__)

    def dispatch(self, revision_id: str, action: SubmitRun) -> bool:
        """Queue and bind one step's run if the current plan still offers it. Returns whether it did."""
        key = action.idempotency_key
        with self.ledger.transaction() as db:
            snapshot = self._snapshot(db, revision_id, adopt=True)
            if not self._eligible(snapshot, action):
                return False
            request = self._prepare(db, revision_id, action.step, key)
        try:
            # A run this key already queued is bound below without checking the inputs again. It
            # passed the quantization check below when it was queued.
            config = None if self.ledger.find_submission(request, key) else self._resolve(request)
            if isinstance(config, ResolvedSftConfig):
                self._require_frozen_quantization(config, snapshot.revision.baseline_quantization)
            with self.ledger.transaction() as db:
                # Recheck at the queue boundary: cancellation, approvals, and prerequisites may have changed.
                if not self._eligible(self._snapshot(db, revision_id, adopt=True), action):
                    return False
                run = self.ledger.submit_in(db, request, key, config)
                self._bind(db, key, run.run_id)
        except (SftConfigError, JobError, _StepRefused, *_UNREADABLE) as error:
            if isinstance(error, JobError) and error.code == "ledger_outdated":
                raise
            with self.ledger.transaction() as db:
                db.execute("UPDATE experiment_steps SET error_json = ? WHERE submit_key = ? AND run_id IS NULL",
                           (_dump_error(_step_error(error)), key))
            return False
        return True

    @staticmethod
    def _require_frozen_quantization(config: ResolvedSftConfig, frozen: str) -> None:
        """Refuse training that would load the base model differently from the revision's baselines.

        The step replays the user's request, so settings left to the recipe resolve again here. A
        recipe whose defaults changed under the same version would otherwise train an adapter that
        can't be compared with the baselines that already ran.
        """
        if config.settings.quantization != frozen:
            raise _StepRefused("quantization_changed", (
                f"Training would now use {config.settings.quantization} quantization, but this revision's "
                f"baselines use {frozen}. Restore the recipe, or cancel and start a new experiment."
            ))

    @staticmethod
    def _eligible(snapshot: ExperimentSnapshot, action: SubmitRun) -> bool:
        return not snapshot.revision.superseded and action in snapshot.plan.actions

    def _prepare(self, db: sqlite3.Connection, revision_id: str, step: StepIdentity, key: str) -> RunRequest:
        """Save the exact request before anything is queued, and return the saved one."""
        saved = db.execute("SELECT request_json FROM experiment_steps WHERE submit_key = ?", (key,)).fetchone()
        if saved is not None:
            return RUN_REQUEST.validate_json(saved["request_json"])
        snapshot = self._snapshot(db, revision_id, adopt=True)
        inputs, request = snapshot.revision.inputs, None
        if step.stage == "baseline":
            request = self._baseline(inputs, snapshot.revision.baseline_quantization, step.dataset)
        elif step.stage == "training":
            request = SftJobRequest(kind="sft", sft=inputs.training)
        else:
            # The planner offers tuned runs only after the bound training run succeeded.
            trained = next(item for item in snapshot.steps if item.stage == "training")
            assert trained.run_id is not None and trained.state == "succeeded"
            request = EvalRequest(
                kind="eval", suite=step.dataset, max_new_tokens=inputs.max_new_tokens,
                target=EvalAdapterTarget(kind="adapter", run_id=trained.run_id),
            )
        dataset = step.dataset
        db.execute("""
            INSERT INTO experiment_steps (
                submit_key, revision_id, stage, dataset_id, version_id, manifest_sha256, manifest_size_bytes,
                request_json, prepared_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (key, revision_id, step.stage, dataset.dataset_id, dataset.version_id, dataset.manifest.sha256,
              dataset.manifest.size_bytes, request.model_dump_json(), _now()))
        return request

    @staticmethod
    def _baseline(inputs: ExperimentInputs, quantization: str, suite: DatasetVersionRef) -> EvalRequest:
        return EvalRequest(
            kind="eval", suite=suite, max_new_tokens=inputs.max_new_tokens,
            target=EvalBaseTarget(kind="base", recipe=inputs.training.recipe, quantization=quantization),
        )

    def _resolve(self, request: RunRequest) -> ResolvedSftConfig | ResolvedEvalConfig:
        if isinstance(request, SftJobRequest):
            return self.training.resolve_training(request)
        assert isinstance(request, EvalRequest)
        return self.training.resolve_evaluation(request)

    def _bind(self, db: sqlite3.Connection, key: str, run_id: str) -> None:
        db.execute("UPDATE experiment_steps SET run_id = ?, error_json = NULL WHERE submit_key = ?", (run_id, key))

    # ==================== Controls ====================

    @staticmethod
    def _require_current(snapshot: ExperimentSnapshot, *, allow_cancelled: bool = False) -> None:
        if snapshot.revision.superseded:
            raise _refuse("revision_superseded", _SUPERSEDED)
        if snapshot.revision.cancel_requested and not allow_cancelled:
            raise _refuse("experiment_cancelled", _CANCELLED)

    def approve(self, revision_id: str, stage: RunStage) -> ExperimentSnapshot:
        """Approve a stage the plan is waiting on, then queue it. Approving it again changes nothing."""
        with self.ledger.transaction() as db:
            snapshot = self._snapshot(db, revision_id, adopt=True)
            self._require_current(snapshot)
            if stage not in snapshot.revision.approvals:
                if ApproveStage(stage) not in snapshot.plan.actions:
                    raise _refuse("experiment_changed", _CHANGED)
                db.execute("INSERT INTO experiment_approvals (revision_id, stage, approved_at) VALUES (?, ?, ?)",
                           (revision_id, stage, _now()))
        return self.advance(revision_id)

    def retry(self, revision_id: str, run_id: str, start: RetryRunRequest) -> ExperimentSnapshot:
        """Start a new attempt of an interrupted run the plan offers to retry. Approvals stay."""
        with self.ledger.transaction() as db:
            snapshot = self._snapshot(db, revision_id, adopt=True)
            self._require_current(snapshot)
            if not any(isinstance(action, RetryRun) and action.run_id == run_id for action in snapshot.plan.actions):
                raise _refuse("experiment_changed", _CHANGED)
            self.ledger.retry_in(db, run_id, start, training_available=self.training.available,
                                 evaluation_available=self.training.evaluation_available)
        return self.snapshot(revision_id)

    def cancel(self, revision_id: str) -> ExperimentSnapshot:
        """Record cancellation intent and cancel every bound run that hasn't ended. Repeating it is safe.

        Runs that earlier controllers queued for this revision are adopted first, so they are cancelled too.
        The plan reports `cancelling` until every bound worker has exited. A superseded revision can
        still be cancelled, because a sibling of the step that needed a revision may still be running.
        """
        with self.ledger.transaction() as db:
            snapshot = self._snapshot(db, revision_id, adopt=True)
            db.execute("""
                UPDATE experiment_revisions SET cancel_requested_at = COALESCE(cancel_requested_at, ?)
                WHERE revision_id = ?
            """, (_now(), revision_id))
            for step in snapshot.steps:
                if step.run_id is not None:
                    self.ledger.cancel_current_in(db, step.run_id)
        return self.snapshot(revision_id)


def _step_error(error: Exception) -> StepError:
    """Fixed or issue text only. File and row errors can name local paths or row text, so they get a fixed message."""
    if isinstance(error, _StepRefused):
        return StepError(error.code, error.message)
    if isinstance(error, FileNotFoundError):
        return StepError("dispatch_failed", "A pinned input for this step is missing.")
    if isinstance(error, _UNREADABLE):
        return StepError("dispatch_failed", "A pinned input for this step is damaged.")
    return StepError("dispatch_failed", str(error))


def _dump_error(error: StepError) -> str:
    return json.dumps({"code": error.code, "message": error.message})
