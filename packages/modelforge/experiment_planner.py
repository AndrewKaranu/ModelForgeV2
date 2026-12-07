"""Derive experiment progress from a snapshot of committed inputs and current runs."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from typing import Literal

from .training_contracts import TERMINAL_STATES, DatasetVersionRef, RunState

ExperimentMode = Literal["automatic", "pause_after_baseline", "manual"]
RunStage = Literal["baseline", "training", "tuned"]
ComparisonStatus = Literal["pending", "compatible", "incompatible"]
ExperimentPhase = RunStage | Literal[
    "awaiting_approval", "needs_attention", "cancelling", "cancelled", "compare", "export", "complete",
]

_RUN_STAGES: tuple[RunStage, ...] = ("baseline", "training", "tuned")
_BLOCKED_RUN_STATES = (TERMINAL_STATES - {"succeeded"}) | {"interrupted"}
_IN_FLIGHT_RUN_STATES = frozenset({"queued", "validating", "running", "finalizing"})


@dataclass(frozen=True)
class StepIdentity:
    revision_id: str
    stage: RunStage
    dataset: DatasetVersionRef


@dataclass(frozen=True)
class ExperimentDefinition:
    """The revision ID identifies the full frozen inputs, including settings held by the caller."""

    revision_id: str
    mode: ExperimentMode
    training_dataset: DatasetVersionRef
    suites: tuple[DatasetVersionRef, ...]

    def __post_init__(self) -> None:
        if not self.revision_id.strip():
            raise ValueError("An experiment needs a revision ID.")
        if self.mode not in ("automatic", "pause_after_baseline", "manual"):
            raise ValueError("Unknown experiment mode.")
        if not 1 <= len(self.suites) <= 4:
            raise ValueError("An experiment needs one to four evaluation suites.")
        if len({(suite.dataset_id, suite.version_id) for suite in self.suites}) != len(self.suites):
            raise ValueError("Evaluation suite versions must be distinct.")

    def steps_for(self, stage: RunStage) -> tuple[StepIdentity, ...]:
        datasets = (self.training_dataset,) if stage == "training" else self.suites
        return tuple(StepIdentity(self.revision_id, stage, dataset) for dataset in datasets)


@dataclass(frozen=True)
class RunOutcome:
    """Current ledger state and worker activity for the logical run bound to a step."""

    run_id: str
    state: RunState
    worker_active: bool = False


@dataclass(frozen=True)
class ApproveStage:
    stage: RunStage


@dataclass(frozen=True)
class SubmitRun:
    step: StepIdentity

    @property
    def idempotency_key(self) -> str:
        dataset = self.step.dataset
        payload = (self.step.revision_id, self.step.stage, dataset.dataset_id, dataset.version_id,
                   dataset.manifest.sha256, dataset.manifest.size_bytes)
        canonical = json.dumps(payload, separators=(",", ":"))
        return "experiment-v1-" + sha256(canonical.encode("ascii")).hexdigest()


@dataclass(frozen=True)
class RetryRun:
    step: StepIdentity
    run_id: str


ExperimentAction = ApproveStage | SubmitRun | RetryRun | Literal["compare", "export", "revise"]


@dataclass(frozen=True)
class ExperimentPlan:
    phase: ExperimentPhase
    actions: tuple[ExperimentAction, ...] = ()
    blocked_steps: tuple[StepIdentity, ...] = ()


def plan_experiment(
    definition: ExperimentDefinition,
    outcomes: Mapping[StepIdentity, RunOutcome],
    *,
    approvals: frozenset[RunStage] = frozenset(),
    cancelled: bool = False,
    comparison: ComparisonStatus = "pending",
    export_verified: bool = False,
) -> ExperimentPlan:
    """Return eligible actions for one revision. Success denotes a committed ledger artifact.

    Approvals, cancellation intent, comparison, and verified export evidence belong to
    this revision. The caller executes actions and creates a new immutable revision
    for "revise".

    Pass cancelled=True once cancellation intent is durable. After intent, the caller
    reconciles any in-flight submission by lookup before presenting a cancelled plan.
    """
    stages = {stage: definition.steps_for(stage) for stage in _RUN_STAGES}
    declared_steps = {step for steps in stages.values() for step in steps}
    if outcomes.keys() - declared_steps:
        raise ValueError("Run outcomes must belong to the declared experiment steps.")
    if len({outcome.run_id for outcome in outcomes.values()}) != len(outcomes):
        raise ValueError("A run can belong to only one step in an experiment revision.")

    if cancelled:
        if any(outcome.state in _IN_FLIGHT_RUN_STATES or outcome.worker_active for outcome in outcomes.values()):
            return ExperimentPlan("cancelling")
        return ExperimentPlan("cancelled")

    for stage, steps in stages.items():
        blocked = tuple(step for step in steps
                        if step in outcomes and outcomes[step].state in _BLOCKED_RUN_STATES)
        if blocked:
            if any(outcomes[step].state in TERMINAL_STATES for step in blocked):
                return ExperimentPlan("needs_attention", ("revise",), blocked)
            retries = tuple(RetryRun(step, outcomes[step].run_id) for step in blocked)
            return ExperimentPlan("needs_attention", retries, blocked)
        missing = tuple(step for step in steps if step not in outcomes)
        if missing:
            requires_approval = definition.mode == "manual" or (
                definition.mode == "pause_after_baseline" and stage == "training"
            )
            if requires_approval and stage not in approvals:
                return ExperimentPlan("awaiting_approval", (ApproveStage(stage),))
            return ExperimentPlan(stage, tuple(SubmitRun(step) for step in missing))
        if any(outcomes[step].state != "succeeded" for step in steps):
            return ExperimentPlan(stage)

    if comparison == "incompatible":
        return ExperimentPlan("needs_attention", ("revise",))
    if comparison != "compatible":
        return ExperimentPlan("compare", ("compare",))
    if export_verified:
        return ExperimentPlan("complete", ("compare",))
    return ExperimentPlan("export", ("compare", "export"))
