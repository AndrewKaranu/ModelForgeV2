"""Versioned experiment inputs, as saved in a frozen revision, and the experiment API's responses."""

from typing import Annotated, Literal, Self

from pydantic import AwareDatetime, Field, NonNegativeInt, PositiveInt, model_validator

from .dataset_contracts import NonBlank, _Contract
from .evaluation_contracts import ComparableEval, MaxNewTokens
from .experiment_planner import ExperimentMode, ExperimentPhase, RunStage
from .run_contracts import RetryRunRequest
from .training_contracts import MAX_LISTED_ISSUES, ConfigIssue, DatasetVersionRef, Quantization, RunState, SftRequest


class ExperimentInputs(_Contract):
    """What a user chose. The training request pins the recipe, training and validation versions, and settings.

    Every suite is evaluated on the base model first, and on the trained adapter after.
    """

    schema_version: Literal[1] = 1
    mode: ExperimentMode
    training: SftRequest
    # FastAPI validates a parsed body, where the JSON array is a list. Each suite stays strict.
    suites: Annotated[tuple[DatasetVersionRef, ...], Field(min_length=1, max_length=4, strict=False)]
    max_new_tokens: MaxNewTokens = 256

    @model_validator(mode="after")
    def check_suites(self) -> Self:
        if len({(suite.dataset_id, suite.version_id) for suite in self.suites}) != len(self.suites):
            raise ValueError("Evaluation suite versions must be distinct")
        return self


class SavedDefinition(_Contract):
    """A revision's saved definition: the inputs and the values resolved from them when it was created."""

    schema_version: Literal[1] = 1
    inputs: ExperimentInputs
    # The training run's quantization, so the base model is evaluated the way the adapter will be.
    baseline_quantization: Quantization


# ==================== API ====================


class ExperimentStepError(_Contract):
    """Why the step's run couldn't be queued yet. Fixed or issue text only."""

    code: NonBlank
    message: NonBlank


class ExperimentStepView(_Contract):
    stage: RunStage
    dataset: DatasetVersionRef = Field(description="The suite for evaluations, or the training version.")
    run_id: NonBlank | None = Field(description="The run queued for this step. Null until it is queued.")
    state: RunState | None
    worker_active: bool
    blocked: bool = Field(description="This step's run stopped the experiment. See the actions to continue.")
    error: ExperimentStepError | None


class ExperimentActionView(_Contract):
    """Something the user can do now. Queueing is done by the controller, so it isn't listed."""

    kind: Literal["approve", "retry", "compare", "export", "revise"]
    stage: RunStage | None = None
    dataset: DatasetVersionRef | None = None
    run_id: NonBlank | None = Field(default=None, description="The run to retry.")


class ExperimentView(_Contract):
    experiment_id: NonBlank
    revision_id: NonBlank
    number: PositiveInt
    mode: ExperimentMode
    inputs: ExperimentInputs
    baseline_quantization: Quantization = Field(description=(
        "Every baseline loads the base model with this quantization, and training is refused if it would "
        "resolve to another. Compute precision isn't pinned. Each worker chooses it, so check comparisons."
    ))
    created_at: AwareDatetime
    cancel_requested: bool
    superseded: bool = Field(description="A newer revision exists. This one keeps its runs but takes only cancel.")
    approvals: tuple[RunStage, ...]
    phase: ExperimentPhase
    actions: tuple[ExperimentActionView, ...]
    revise_waiting: bool = Field(description=(
        "A run failed, but revise is withheld until no run of this revision is queued, running, or holds a worker."
    ))
    steps: tuple[ExperimentStepView, ...] = Field(description="Every step, in stage order and then suite order.")


class ExperimentSummary(_Contract):
    experiment_id: NonBlank
    revision_id: NonBlank
    number: PositiveInt
    mode: ExperimentMode
    phase: ExperimentPhase
    created_at: AwareDatetime
    cancel_requested: bool


class ExperimentPage(_Contract):
    """The latest revision of each experiment, newest first."""

    experiments: tuple[ExperimentSummary, ...]
    next_offset: NonNegativeInt | None


class ApproveExperimentStage(_Contract):
    stage: RunStage


class RetryExperimentRun(RetryRunRequest):
    """Retry an interrupted run that the experiment offers to retry, with what the client last saw of it."""

    run_id: NonBlank


class ProtocolDifference(_Contract):
    setting: NonBlank
    base: str
    tuned: str


class SuiteComparison(_Contract):
    """Base model against the trained adapter on one suite, from their published reports."""

    suite: DatasetVersionRef
    base_run_id: NonBlank | None
    tuned_run_id: NonBlank | None
    status: Literal["pending", "comparable", "incomparable", "unavailable"]
    reasons: tuple[NonBlank, ...] = ()
    differences: tuple[ProtocolDifference, ...] = Field(default=(), description=(
        "Evaluation settings that differ between the two reports. The comparison is only shown when there are none."
    ))
    comparison: ComparableEval | None = None


class ExperimentComparisons(_Contract):
    revision_id: NonBlank
    suites: tuple[SuiteComparison, ...]
    audit: "ExperimentAudit | None" = None


AuditStatus = Literal["pass", "warn", "veto", "pending"]
PromotionVerdict = Literal["promote_adapter", "retain_baseline", "inconclusive", "blocked", "pending"]


class AuditCheck(_Contract):
    id: Literal[
        "zero_leakage",
        "protocol_integrity",
        "preflight_and_truncation",
        "artifact_reload",
        "held_out_gain",
    ]
    title: NonBlank
    status: AuditStatus
    summary: NonBlank
    detail: NonBlank | None = None


class ExperimentAudit(_Contract):
    verdict: PromotionVerdict
    headline: NonBlank
    summary: NonBlank
    total_paired_cases: NonNegativeInt
    total_base_correct: NonNegativeInt
    total_tuned_correct: NonNegativeInt
    net_delta_correct: int
    net_delta_rate: float | None
    improved_cases: NonNegativeInt
    regressed_cases: NonNegativeInt
    overlap_cases: NonNegativeInt
    checks: tuple[AuditCheck, ...]


class RevisionSettingChange(_Contract):
    field: NonBlank
    previous: str
    current: str


class ExperimentRevisionComparisonItem(_Contract):
    revision_id: NonBlank
    number: PositiveInt
    created_at: AwareDatetime
    mode: ExperimentMode
    phase: ExperimentPhase
    superseded: bool
    recipe_id: NonBlank
    train_dataset_version_id: NonBlank
    validation_dataset_version_id: NonBlank | None = None
    suite_count: PositiveInt
    changed_from_previous: tuple[RevisionSettingChange, ...] = ()
    verdict: PromotionVerdict
    total_paired_cases: NonNegativeInt = 0
    total_base_correct: NonNegativeInt = 0
    total_tuned_correct: NonNegativeInt = 0
    net_delta_correct: int | None = None
    net_delta_rate: float | None = None
    final_train_loss: float | None = None
    peak_vram_mib: PositiveInt | None = None
    supervised_tokens: PositiveInt | None = None


class ExperimentRevisionsComparison(_Contract):
    experiment_id: NonBlank
    current_revision_id: NonBlank
    revisions: tuple[ExperimentRevisionComparisonItem, ...]


ExperimentComparisons.model_rebuild()


class ExperimentApiError(_Contract):
    code: Literal[
        "invalid_request",
        "config_invalid",
        "training_unavailable",
        "experiment_not_found",
        "run_not_found",
        "checkpoint_not_found",
        "idempotency_conflict",
        "experiment_changed",
        "experiment_cancelled",
        "experiment_active",
        "revision_superseded",
        "attempt_changed",
        "run_changed",
        "run_not_interrupted",
        "ledger_outdated",
        "experiment_storage_unavailable",
    ]
    message: NonBlank
    issues: Annotated[tuple[ConfigIssue, ...], Field(max_length=MAX_LISTED_ISSUES)] = ()
    total_issues: NonNegativeInt = 0

    @model_validator(mode="after")
    def check_issues(self) -> Self:
        if len(self.issues) != min(self.total_issues, MAX_LISTED_ISSUES):
            raise ValueError(f"List every issue, up to the first {MAX_LISTED_ISSUES}")
        return self
