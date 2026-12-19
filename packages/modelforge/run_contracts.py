"""Run requests and API responses shared by the job ledger, the run API, and run views."""

from collections.abc import Sequence
from typing import Annotated, Any, Literal, Self

from pydantic import (
    AwareDatetime,
    Field,
    NonNegativeInt,
    PositiveInt,
    TypeAdapter,
    model_validator,
)

from .dataset_contracts import ArtifactRef, NonBlank, Sha256Digest, _Contract
from .evaluation_contracts import EvalReport, EvalRequest
from .training_contracts import (
    MAX_LISTED_ISSUES,
    ConfigIssue,
    ModelArtifactManifest,
    ModelRecipe,
    ResolvedSftConfig,
    RunError,
    RunEvent,
    RunKind as RunKind,
    RunState,
    RuntimeFingerprint,
    SftRequest,
    WorkerContact,
    WorkerIssue,
)

# ==================== Requests ====================


class CpuJobRequest(_Contract):
    kind: Literal["cpu_test"]
    steps: Annotated[int, Field(ge=1, le=200)] = 20


class SftJobRequest(_Contract):
    kind: Literal["sft"]
    sft: SftRequest
    worker_id: str | None = Field(
        default=None, pattern=r"^[A-Za-z0-9_-]{1,128}$",
        description=(
            "Optional. One of the worker IDs listed by the training options. The run is reserved for that "
            "worker and never starts anywhere else. Leave it out to train on this machine. It is not saved "
            "in the request: the ledger saves it as the run's requested worker."
        ),
    )


RunRequest = Annotated[CpuJobRequest | SftJobRequest | EvalRequest, Field(discriminator="kind")]
RUN_REQUEST: TypeAdapter[CpuJobRequest | SftJobRequest | EvalRequest] = TypeAdapter(RunRequest)


class _ConfirmedRun(_Contract):
    """What the user saw when they confirmed a change. Both are checked in the same transaction as the change."""

    expected_attempt_id: NonBlank = Field(description="The run's current attempt.")
    # Compared as JSON. These contracts are strict, so parsing it again would reject its date.
    expected_event: dict[str, Any] = Field(
        description=(
            "The last event shown, exactly as the events endpoint returned it. A sequence number isn't "
            "enough, because a restored backup can use the same number for a different event."
        ),
    )


class CancelRunRequest(_ConfirmedRun):
    """Cancel the current attempt.

    Newer events are allowed if cancelling would still do the same thing: stop a queued
    attempt, stop active work, or give up an interrupted run. If the run has already ended,
    nothing changes.
    """


class RetryRunRequest(_ConfirmedRun):
    """Where a new attempt starts.

    `latest` uses the current attempt's most recently published available checkpoint. If
    it has none, the new attempt starts where the current one did: from the same
    checkpoint or step 0. CPU test runs always start at step 0.

    `expected_event` must still be the run's latest event.
    """

    start_from: Literal["latest", "beginning", "checkpoint"] = "latest"
    checkpoint_id: NonBlank | None = None

    @model_validator(mode="after")
    def check_checkpoint(self) -> Self:
        if (self.start_from == "checkpoint") != (self.checkpoint_id is not None):
            raise ValueError("Set checkpoint_id exactly when starting from a checkpoint")
        return self


# ==================== Artifacts ====================


class CpuJobArtifact(_Contract):
    kind: Literal["cpu_test"]
    run_id: NonBlank
    attempt_id: NonBlank
    steps: Annotated[int, Field(ge=1, le=200)]
    result_sha256: Sha256Digest


RunArtifact = Annotated[CpuJobArtifact | ModelArtifactManifest | EvalReport, Field(discriminator="kind")]


class LaunchTarget(_Contract):
    worker_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,128}$", description="The ID to send as `worker_id` when submitting a run.")


class TrainingOptions(_Contract):
    """What this controller can train without checking the GPU."""

    available: bool = Field(
        description=(
            "Whether this controller can start training. It's false when no loaded recipe can be used. "
            "Preflight still checks the GPU and the datasets when each run starts."
        ),
    )
    recipes: tuple[ModelRecipe, ...] = Field(
        description=(
            "The loaded recipes that a new run can use, sorted by recipe ID. Recipes that submission always "
            "refuses aren't listed. Empty when training isn't available."
        ),
    )
    local_available: bool | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="False when training targets are configured only on SSH workers. Omitted on older controllers.",
    )
    workers: tuple[LaunchTarget, ...] = Field(
        default=(),
        description=(
            "SSH workers this controller's operator configured as launch targets, sorted by ID. Empty unless "
            "the operator enabled the SSH launch preview. A listed worker is configured, not shown to be "
            "reachable, and a reserved run waits until the operator grants it."
        ),
    )
    local_recipe_intake_available: bool = Field(default=False, exclude_if=lambda available: not available)
    recipe_warnings: tuple[str, ...] = Field(default=(), exclude_if=lambda warnings: not warnings)


RUN_ARTIFACT: TypeAdapter[CpuJobArtifact | ModelArtifactManifest | EvalReport] = TypeAdapter(RunArtifact)


# ==================== Runs, attempts, and checkpoints ====================


class JobRun(_Contract):
    run_id: NonBlank
    attempt_id: NonBlank
    attempt_number: PositiveInt
    kind: RunKind
    request: RunRequest | None = Field(description="Null when this controller cannot read the stored request.")
    state: RunState
    error: RunError | None = Field(description="The error from the latest state change, if it had one.")
    requested_worker_id: NonBlank | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="Requested SSH target, shown even before it is approved or has made contact.",
    )
    worker: WorkerContact | None = Field(
        description=(
            "The current attempt's worker. Null before its first contact, and for CPU test runs. "
            "It can be null while worker_active is true."
        ),
    )
    worker_active: bool = Field(
        description=(
            "True until the exit of every worker process launched for this run is confirmed, including "
            "processes from earlier attempts. It can stay true after the run is cancelled. "
            "Always false for CPU test runs."
        ),
    )
    created_at: AwareDatetime
    updated_at: AwareDatetime
    last_sequence: NonNegativeInt
    artifact: ArtifactRef | None


class JobPage(_Contract):
    runs: tuple[JobRun, ...]
    next_offset: NonNegativeInt | None


class EventPage(_Contract):
    events: tuple[RunEvent, ...]
    next_after: NonNegativeInt
    has_more: bool


class RunAttempt(_Contract):
    """One attempt, with the config and runtime it saved before training."""

    run_id: NonBlank
    attempt_id: NonBlank
    number: PositiveInt
    created_at: AwareDatetime
    start_checkpoint_id: NonBlank | None = Field(description="Null when the attempt starts at step 0.")
    resolved_config: ResolvedSftConfig | None = Field(
        description="Null until training preflight passes, and for CPU test or evaluation runs.",
    )
    runtime: RuntimeFingerprint | None = Field(description="Null until preflight passes, and for CPU test runs.")
    worker: WorkerContact | None
    launched_at: AwareDatetime | None = Field(description="Null until a worker process is launched.")
    released_at: AwareDatetime | None = Field(
        description="Null until the exit of every worker process is confirmed.",
    )


class AttemptPage(_Contract):
    attempts: tuple[RunAttempt, ...]
    next_offset: NonNegativeInt | None


class RunCheckpoint(_Contract):
    checkpoint_id: NonBlank
    run_id: NonBlank
    attempt_id: NonBlank
    global_step: PositiveInt
    created_at: AwareDatetime
    manifest: ArtifactRef
    available: bool = Field(
        description="False after retention removes the files. The manifest and history remain.",
    )


class CheckpointPage(_Contract):
    checkpoints: tuple[RunCheckpoint, ...]
    next_offset: NonNegativeInt | None


class PreflightReport(_Contract):
    """Every issue an attempt's preflight found. Messages never include row content."""

    schema_version: Annotated[int, Field(ge=1, le=1)]
    run_id: NonBlank
    attempt_id: NonBlank
    created_at: AwareDatetime
    passed: bool
    worker_issues: tuple[WorkerIssue, ...] = ()
    dataset_issues: tuple[ConfigIssue, ...] = ()

    @model_validator(mode="after")
    def check_outcome(self) -> Self:
        if any(issue.code != "dataset_incompatible" for issue in self.dataset_issues):
            raise ValueError("Preflight dataset issues must be dataset_incompatible")
        if self.passed == bool(self.worker_issues or self.dataset_issues):
            raise ValueError("Preflight passes exactly when there are no issues")
        return self


class OutputPage(_Contract):
    """Raw worker terminal output. It can include dataset text and local paths.

    Show it only when the user asks, as plain text. Offsets count bytes in the stored
    output, not characters in `text`.
    """

    run_id: NonBlank
    attempt_id: NonBlank
    offset: NonNegativeInt
    next_offset: NonNegativeInt
    text: str
    complete: bool = Field(
        description="True once the attempt is released and this page reaches the end of its output.",
    )

    @model_validator(mode="after")
    def check_offsets(self) -> Self:
        if self.next_offset < self.offset:
            raise ValueError("next_offset cannot be before offset")
        return self


# ==================== Errors ====================


class RunApiError(_Contract):
    code: Literal[
        "invalid_request",
        "config_invalid",
        "training_unavailable",
        "run_not_found",
        "attempt_not_found",
        "checkpoint_not_found",
        "preflight_not_found",
        "output_not_found",
        "artifact_not_found",
        "idempotency_conflict",
        "attempt_changed",
        "run_changed",
        "run_not_interrupted",
        "export_not_ready",
        "export_artifact_invalid",
        "run_storage_unavailable",
    ]
    message: NonBlank
    issues: Annotated[tuple[ConfigIssue, ...], Field(max_length=MAX_LISTED_ISSUES)] = ()
    total_issues: NonNegativeInt = 0

    @model_validator(mode="after")
    def check_issues(self) -> Self:
        if len(self.issues) != min(self.total_issues, MAX_LISTED_ISSUES):
            raise ValueError(f"List every issue, up to the first {MAX_LISTED_ISSUES}")
        return self

    @classmethod
    def from_issues(cls, code: Literal["invalid_request", "config_invalid"], message: str,
                    issues: Sequence[ConfigIssue]) -> Self:
        """List the first issues and count them all."""
        return cls(code=code, message=message, issues=tuple(issues[:MAX_LISTED_ISSUES]), total_issues=len(issues))
