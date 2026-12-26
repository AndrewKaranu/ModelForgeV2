"""Durable experiments: frozen revisions, stage approvals, cancellation, and the run each step queued.

The planner decides what is eligible. This module saves what the user decided and executes
the planner's actions on the run ledger. Every control rechecks the plan in the same write
transaction that applies it, so an action from an earlier snapshot can't queue work that is
no longer eligible, such as training before every baseline has succeeded, or anything after
cancellation. A step's run is queued and bound to the step in one transaction, and a run
that an earlier controller queued with the step's key is adopted, never queued again.
"""

import asyncio
import json
import logging
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from uuid import uuid4

from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from .artifact_store import ArtifactIntegrityError
from .dataset_contracts import ConversationRow
from .dataset_store import DatasetStore
from .eval_scoring import compare_reports
from .experiment_audit import audit_experiment
from .evaluation_contracts import (
    EvalAdapterTarget,
    EvalBaseTarget,
    EvalProtocol,
    EvalReport,
    EvalRequest,
    IncomparableEval,
    ResolvedEvalConfig,
)
from .experiment_contracts import (
    ExperimentAudit,
    ExperimentInputs,
    ExperimentRevisionComparisonItem,
    ExperimentRevisionsComparison,
    ProtocolDifference,
    RevisionSettingChange,
    SavedDefinition,
    SuiteComparison,
)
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
from .training_contracts import (
    MAX_LISTED_ISSUES,
    ConfigIssue,
    DatasetVersionRef,
    ModelArtifactManifest,
    ResolvedSftConfig,
    RunState,
    SftConfigError,
)
from .turn_identity import conversation_cohort

_LOGGER = logging.getLogger(__name__)
_STAGES: tuple[RunStage, ...] = ("baseline", "training", "tuned")

# Scheduled passes wait this long after a step's first failed dispatch, doubling up to the maximum.
_RETRY_SECONDS = 5.0
_MAX_RETRY_SECONDS = 300.0
# Delays are kept in memory for at most this many steps. The least recently failed is dropped first.
_MAX_DELAYED_STEPS = 1024
_MAX_ERROR_CHARS = 500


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
    def __init__(self, ledger: JobLedger, datasets: DatasetStore, training: SftCoordinator, *,
                 clock: Callable[[], float] = time.monotonic):
        self.ledger, self.datasets, self.training = ledger, datasets, training
        # Where the next bounded `tick` starts.
        self._cursor = 0
        # Step key -> (consecutive failed dispatches, when a scheduled pass may try it again). Not saved, so a
        # restarted controller tries every step once straight away.
        self._delays: dict[str, tuple[int, float]] = {}
        self._delays_lock = threading.Lock()
        self._clock = clock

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
                # Nothing can drive the superseded revision, so its interrupted runs must not be retried through
                # the run routes either. Nothing else can be unfinished, because revise waits for in-flight runs.
                for step in current.steps:
                    if step.state == "interrupted":
                        self.ledger.cancel_current_in(db, step.run_id)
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

        train_path, train_ref = trained[0]
        with self._readable(train_path):
            seen = {conversation_cohort(row) for row in self._rows(train_ref)}
        if len(trained) > 1:
            validation_path, validation_ref = trained[1]
            with self._readable(validation_path):
                validation: set[str] = set()
                shared = 0
                for row in self._rows(validation_ref):
                    cohort = conversation_cohort(row)
                    shared += cohort in seen
                    validation.add(cohort)
            if shared:
                rows = "row shares" if shared == 1 else "rows share"
                issues.append(ConfigIssue(
                    code="dataset_incompatible", field_path=validation_path,
                    message=f"{shared} validation {rows} an exact assistant reply and preceding context "
                            "with training. Choose independent validation data or split the combined dataset again.",
                ))
            seen.update(validation)

        for index, suite in enumerate(inputs.suites):
            with self._readable(("suites", index)):
                shared = sum(conversation_cohort(row) in seen for row in self._rows(suite))
            if shared:
                issues.append(ConfigIssue(
                    code="dataset_incompatible", field_path=("suites", index),
                    message=f"{shared} of this suite's rows share an exact assistant reply and preceding context "
                            "with training or validation. Choose a different held-out version, or split the combined "
                            "dataset again before starting the experiment.",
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
                    saved_error = json.loads(step["error_json"])
                    error = StepError(saved_error["code"], _capped(saved_error["message"]))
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

    def page(self, offset: int, limit: int) -> tuple[tuple[ExperimentSnapshot, ...], int | None]:
        """The latest revision of each experiment, newest first, and the next offset if there are more."""
        with self.ledger.reading() as db:
            found = [revision_id for (revision_id,) in db.execute("""
                SELECT revision_id FROM experiment_revisions AS revisions
                WHERE NOT EXISTS (
                    SELECT 1 FROM experiment_revisions AS newer
                    WHERE newer.experiment_id = revisions.experiment_id AND newer.number > revisions.number
                ) ORDER BY rowid DESC LIMIT ? OFFSET ?
            """, (limit + 1, offset))]
        return tuple(self.snapshot(revision_id) for revision_id in found[:limit]), \
            offset + limit if len(found) > limit else None

    # ==================== Comparison ====================

    def compare(self, revision_id: str) -> tuple[SuiteComparison, ...]:
        """Compare each suite's baseline and tuned reports, once both are published.

        The protocols are checked setting by setting first, so a comparison is only shown for
        reports that were produced the same way. Precision isn't pinned by the experiment, so a
        mismatch is reported as such, never hidden behind a pinned quantization.
        """
        snapshot = self.snapshot(revision_id)
        steps = {(step.stage, step.dataset): step for step in snapshot.steps}
        return tuple(self._compare_suite(suite, steps[("baseline", suite)], steps[("tuned", suite)],
                                         snapshot.revision.baseline_quantization)
                     for suite in snapshot.definition.suites)

    def _compare_suite(self, suite: DatasetVersionRef, base: ExperimentStep, tuned: ExperimentStep,
                       quantization: str) -> SuiteComparison:
        def result(status, reasons=(), differences=(), comparison=None) -> SuiteComparison:
            return SuiteComparison(suite=suite, base_run_id=base.run_id, tuned_run_id=tuned.run_id, status=status,
                                   reasons=reasons, differences=differences, comparison=comparison)

        if base.state != "succeeded" or tuned.state != "succeeded":
            return result("pending", ("Both the baseline and the tuned evaluation of this suite must succeed first.",))
        try:
            before, after = self.ledger.artifact(base.run_id), self.ledger.artifact(tuned.run_id)
        except (JobError, ArtifactIntegrityError, OSError, ValidationError) as error:
            # Each suite is read on its own, so one damaged report doesn't hide the others.
            _LOGGER.warning("Could not read an experiment report (%s)", type(error).__name__)
            return result("unavailable", ("A saved evaluation report for this suite is missing or damaged.",))
        if not isinstance(before, EvalReport) or not isinstance(after, EvalReport):
            return result("unavailable", ("A saved evaluation report for this suite is missing or damaged.",))
        if before.protocol.suite != suite or after.protocol.suite != suite:
            return result("incomparable", ("A report doesn't use this suite's pinned version.",))
        if differences := protocol_differences(before.protocol, after.protocol):
            return result("incomparable", tuple(_difference_reason(item, quantization) for item in differences),
                          differences)
        compared = compare_reports(before, after)
        if isinstance(compared, IncomparableEval):
            return result("incomparable", compared.reasons)
        return result("comparable", comparison=compared)

    def audit(self, revision_id: str, suites: tuple[SuiteComparison, ...] | None = None) -> ExperimentAudit:
        """Compute deterministic audit scorecard & promotion verdict for a revision."""
        snapshot = self.snapshot(revision_id)
        compared = suites if suites is not None else self.compare(revision_id)
        training_step = next((step for step in snapshot.steps if step.stage == "training"), None)
        preflight = None
        reload_verified: bool | None = None
        if training_step is not None and training_step.run_id is not None:
            try:
                run = self.ledger.get(training_step.run_id)
                try:
                    preflight = self.ledger.preflight(run.run_id, run.attempt_id)
                except (JobError, ArtifactIntegrityError, OSError, ValidationError):
                    preflight = None
                if run.state == "succeeded":
                    try:
                        artifact = self.ledger.artifact(run.run_id)
                        reload_verified = isinstance(artifact, ModelArtifactManifest) and bool(artifact.verification.passed)
                    except (JobError, ArtifactIntegrityError, OSError, ValidationError):
                        reload_verified = False
                elif run.state in ("failed", "cancelled"):
                    reload_verified = False
            except (JobError, ArtifactIntegrityError, OSError, ValidationError):
                pass
        return audit_experiment(
            phase=snapshot.plan.phase,
            training_state=training_step.state if training_step is not None else None,
            suites=compared,
            preflight=preflight,
            reload_verified=reload_verified,
        )

    def compare_revisions(self, revision_id: str) -> ExperimentRevisionsComparison:
        """Compare every revision belonging to the same experiment in ascending revision order."""
        current = self.snapshot(revision_id)
        experiment_id = current.revision.experiment_id
        with self.ledger.reading() as db:
            rows = db.execute(
                "SELECT revision_id FROM experiment_revisions WHERE experiment_id = ? ORDER BY number ASC",
                (experiment_id,),
            ).fetchall()
        revision_ids = [row["revision_id"] for row in rows]
        items: list[ExperimentRevisionComparisonItem] = []
        previous_inputs: ExperimentInputs | None = None
        for rev_id in revision_ids:
            snap = self.snapshot(rev_id)
            suites = self.compare(rev_id)
            audit = self.audit(rev_id, suites=suites)
            changes = _revision_changes(previous_inputs, snap.revision.inputs) if previous_inputs is not None else ()
            previous_inputs = snap.revision.inputs
            final_loss: float | None = None
            peak_vram: int | None = None
            sup_tokens: int | None = None
            training_step = next((step for step in snap.steps if step.stage == "training"), None)
            if training_step is not None and training_step.run_id is not None and training_step.state == "succeeded":
                try:
                    artifact = self.ledger.artifact(training_step.run_id)
                    if isinstance(artifact, ModelArtifactManifest):
                        final_loss = float(artifact.metrics.final_train_loss)
                        peak_vram = artifact.metrics.peak_vram_mib
                        sup_tokens = artifact.metrics.supervised_tokens
                except (JobError, ArtifactIntegrityError, OSError, ValidationError):
                    pass
            items.append(ExperimentRevisionComparisonItem(
                revision_id=snap.revision.revision_id,
                number=snap.revision.number,
                created_at=snap.revision.created_at,
                mode=snap.revision.mode,
                phase=snap.plan.phase,
                superseded=snap.revision.superseded,
                recipe_id=snap.revision.inputs.training.recipe.recipe_id,
                train_dataset_version_id=snap.revision.inputs.training.train_dataset.version_id,
                validation_dataset_version_id=(
                    snap.revision.inputs.training.validation_dataset.version_id
                    if snap.revision.inputs.training.validation_dataset is not None
                    else None
                ),
                suite_count=len(snap.revision.inputs.suites),
                changed_from_previous=changes,
                verdict=audit.verdict,
                total_paired_cases=audit.total_paired_cases,
                total_base_correct=audit.total_base_correct,
                total_tuned_correct=audit.total_tuned_correct,
                net_delta_correct=audit.net_delta_correct if audit.total_paired_cases > 0 else None,
                net_delta_rate=audit.net_delta_rate,
                final_train_loss=final_loss,
                peak_vram_mib=peak_vram,
                supervised_tokens=sup_tokens,
            ))
        return ExperimentRevisionsComparison(
            experiment_id=experiment_id,
            current_revision_id=revision_id,
            revisions=tuple(items),
        )

    # ==================== Dispatch ====================

    def advance(self, revision_id: str) -> ExperimentSnapshot:
        """Queue every submission the plan makes eligible. Safe to repeat, including after a restart."""
        self._advance(revision_id)
        return self.snapshot(revision_id)

    def _advance(self, revision_id: str, *, scheduled: bool = False) -> int:
        """Returns how many runs it queued. A `scheduled` pass skips steps still waiting after a failed dispatch."""
        return sum(self.dispatch(revision_id, action) for action in self.snapshot(revision_id).plan.actions
                   if isinstance(action, SubmitRun) and not (scheduled and self._delayed(action.idempotency_key)))

    def tick(self, limit: int | None = None) -> int:
        """Advance active revisions once, so automatic progress doesn't need a browser. Returns how many runs it queued.

        With `limit`, each pass advances at most that many revisions, continuing from where the
        last pass stopped, so every revision is reached and a pass stays short however many exist.
        A step whose dispatch failed is tried again only after a delay that doubles with each
        failure, because resolving a training step reads every row. Controls bypass the delay.
        """
        revisions = self.active_revisions()
        if limit is not None and len(revisions) > limit:
            start = self._cursor % len(revisions)
            self._cursor = start + limit
            revisions = (revisions + revisions)[start:start + limit]
        queued = 0
        for revision_id in revisions:
            try:
                queued += self._advance(revision_id, scheduled=True)
            except Exception as error:
                # One experiment's storage problem must not stop the others. The next tick tries again.
                _LOGGER.warning("Could not advance an experiment (%s)", type(error).__name__)
        return queued

    def dispatch(self, revision_id: str, action: SubmitRun) -> bool:
        """Queue and bind one step's run if the current plan still offers it. Returns whether it did."""
        key = action.idempotency_key
        try:
            queued = self._dispatch(revision_id, action, key)
        except Exception:
            self._delay(key)
            raise
        if queued is None:
            self._delay(key)
            return False
        with self._delays_lock:
            self._delays.pop(key, None)
        return queued

    def _delayed(self, key: str) -> bool:
        with self._delays_lock:
            delay = self._delays.get(key)
        return delay is not None and self._clock() < delay[1]

    def _delay(self, key: str) -> None:
        with self._delays_lock:
            failures = self._delays.pop(key, (0, 0.0))[0] + 1
            seconds = min(_RETRY_SECONDS * 2 ** min(failures - 1, 16), _MAX_RETRY_SECONDS)
            self._delays[key] = (failures, self._clock() + seconds)
            while len(self._delays) > _MAX_DELAYED_STEPS:
                del self._delays[next(iter(self._delays))]

    def _dispatch(self, revision_id: str, action: SubmitRun, key: str) -> bool | None:
        """Whether it queued the run, or None when it saved why the step couldn't be queued."""
        with self.ledger.transaction() as db:
            snapshot = self._snapshot(db, revision_id, adopt=True)
            if not self._eligible(snapshot, action):
                return False
            request = self._prepare(db, revision_id, action.step, key)
        try:
            # A run this key already queued is bound below without checking the inputs again. It
            # passed the quantization check below when it was queued.
            try:
                config = None if self.ledger.find_submission(request, key) else self._resolve(request)
            except OSError as error:
                if isinstance(error, _UNREADABLE):
                    raise
                # It can name a local path, so it is replaced. A failure while queueing still propagates.
                raise _StepRefused("dispatch_failed",
                                   "A file this step needs could not be read. Check local storage.") from None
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
            saved = _dump_error(_step_error(error))
            with self.ledger.transaction() as db:
                # The controller tries again later, so an unchanged error isn't written again.
                db.execute("""
                    UPDATE experiment_steps SET error_json = ?
                    WHERE submit_key = ? AND run_id IS NULL AND error_json IS NOT ?
                """, (saved, key, saved))
            return None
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
    """Fixed or issue text only, capped. File and row errors can name local paths or row text, so they get a fixed message."""
    if isinstance(error, _StepRefused):
        return StepError(error.code, _capped(error.message))
    if isinstance(error, FileNotFoundError):
        return StepError("dispatch_failed", "A pinned input for this step is missing.")
    if isinstance(error, _UNREADABLE):
        return StepError("dispatch_failed", "A pinned input for this step is damaged.")
    if isinstance(error, SftConfigError):
        # One issue per row is possible, so only the first distinct messages are kept.
        messages = list(dict.fromkeys(issue.message for issue in error.issues))
        shown = "; ".join(messages[:MAX_LISTED_ISSUES])
        if len(messages) > MAX_LISTED_ISSUES:
            shown += f"; and {len(messages) - MAX_LISTED_ISSUES} more kinds of issue"
        return StepError("dispatch_failed", _capped(shown or "Check the experiment's settings."))
    if isinstance(error, JobError):
        return StepError("dispatch_failed", _capped(str(error)))
    return StepError("dispatch_failed", "This step could not be queued.")


def _capped(message: str) -> str:
    return message if len(message) <= _MAX_ERROR_CHARS else message[:_MAX_ERROR_CHARS - 1].rstrip() + "…"


def _dump_error(error: StepError) -> str:
    return json.dumps({"code": error.code, "message": error.message})


def protocol_differences(base: EvalProtocol, tuned: EvalProtocol) -> tuple[ProtocolDifference, ...]:
    """Every evaluation setting that differs, in protocol order. Settings name models and recipes, never rows."""
    before, after = base.model_dump(mode="json"), tuned.model_dump(mode="json")
    return tuple(ProtocolDifference(setting=name, base=_shown(before[name]), tuned=_shown(after[name]))
                 for name in before if before[name] != after[name])


def _shown(value: object) -> str:
    return value if isinstance(value, str) else json.dumps(value, sort_keys=True, separators=(",", ":"))


def _difference_reason(difference: ProtocolDifference, quantization: str) -> str:
    if difference.setting == "precision":
        return (f"The baseline ran in {difference.base} and the adapter in {difference.tuned}. The experiment pins "
                f"quantization ({quantization}) but not compute precision, which each worker chooses for its GPU.")
    if difference.setting == "quantization":
        return f"The baseline used {difference.base} quantization and the adapter {difference.tuned}."
    return f"The evaluation setting {difference.setting} differs between the baseline and the adapter."


def _revision_changes(before: ExperimentInputs, after: ExperimentInputs) -> tuple[RevisionSettingChange, ...]:
    """Summarize concrete input/hyperparameter differences between consecutive experiment revisions."""
    changes: list[RevisionSettingChange] = []
    if before.mode != after.mode:
        changes.append(RevisionSettingChange(field="mode", previous=before.mode, current=after.mode))
    if before.max_new_tokens != after.max_new_tokens:
        changes.append(RevisionSettingChange(
            field="max_new_tokens", previous=str(before.max_new_tokens), current=str(after.max_new_tokens),
        ))
    b_train, a_train = before.training, after.training
    if b_train.recipe != a_train.recipe:
        changes.append(RevisionSettingChange(
            field="recipe",
            previous=f"{b_train.recipe.recipe_id} v{b_train.recipe.recipe_version}",
            current=f"{a_train.recipe.recipe_id} v{a_train.recipe.recipe_version}",
        ))
    if b_train.train_dataset.version_id != a_train.train_dataset.version_id:
        changes.append(RevisionSettingChange(
            field="train_dataset",
            previous=b_train.train_dataset.version_id[:8],
            current=a_train.train_dataset.version_id[:8],
        ))
    b_val = b_train.validation_dataset.version_id[:8] if b_train.validation_dataset else "none"
    a_val = a_train.validation_dataset.version_id[:8] if a_train.validation_dataset else "none"
    if b_val != a_val:
        changes.append(RevisionSettingChange(field="validation_dataset", previous=b_val, current=a_val))
    b_suites = ", ".join(s.version_id[:8] for s in before.suites)
    a_suites = ", ".join(s.version_id[:8] for s in after.suites)
    if b_suites != a_suites:
        changes.append(RevisionSettingChange(field="suites", previous=b_suites, current=a_suites))
    b_settings = b_train.settings.model_dump(mode="json")
    a_settings = a_train.settings.model_dump(mode="json")
    for key in sorted(set(b_settings) | set(a_settings)):
        if b_settings.get(key) != a_settings.get(key):
            changes.append(RevisionSettingChange(
                field=key,
                previous=_shown(b_settings.get(key)) if b_settings.get(key) is not None else "default",
                current=_shown(a_settings.get(key)) if a_settings.get(key) is not None else "default",
            ))
    return tuple(changes)


# ==================== Controller loop ====================

_LOOP_SECONDS = 1.0
_REVISIONS_PER_PASS = 16


class ExperimentRunner:
    """Advance experiments inside the controller, so automatic progress doesn't need a browser.

    Each pass advances a bounded number of revisions. Controls that change what is eligible
    wake it, and it otherwise checks again every second, because runs finish in the training
    coordinator. Dispatch rechecks the plan at the queue boundary and binds by key, so passes
    that overlap with route handlers never queue a step twice.
    """

    def __init__(self, service: ExperimentService, on_queued: Callable[[], None], *,
                 seconds: float = _LOOP_SECONDS, limit: int = _REVISIONS_PER_PASS):
        self.service, self.on_queued, self.seconds, self.limit = service, on_queued, seconds, limit
        self._wake = asyncio.Event()
        self._stopping = False

    def start(self) -> asyncio.Task[None]:
        self._wake = asyncio.Event()
        self._stopping = False
        return asyncio.create_task(self.run())

    def wake(self) -> None:
        self._wake.set()

    def stop(self) -> None:
        self._stopping = True
        self.wake()

    async def run(self) -> None:
        while not self._stopping:
            self._wake.clear()
            queued = 0
            try:
                queued = await run_in_threadpool(self.service.tick, self.limit)
            except Exception as error:
                # Nothing restarts this loop, so it must outlive any single failure.
                _LOGGER.warning("Could not advance experiments (%s)", type(error).__name__)
            if queued:
                self.on_queued()
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=self.seconds)
            except TimeoutError:
                pass
