"""Local controller routes for durable experiments.

Every control goes through `ExperimentService`, which rechecks the plan in the transaction that
applies it. Creation and revision take an `Idempotency-Key`. Retry takes the attempt and event the
client last saw, exactly as the run routes do. Approve and cancel are safe to repeat.
"""

import logging
import sqlite3
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException

from .artifact_store import ArtifactIntegrityError
from .experiment_contracts import (
    ApproveExperimentStage,
    ExperimentActionView,
    ExperimentApiError,
    ExperimentComparisons,
    ExperimentInputs,
    ExperimentPage,
    ExperimentRevisionsComparison,
    ExperimentStepError,
    ExperimentStepView,
    ExperimentSummary,
    ExperimentView,
    RetryExperimentRun,
)
from .experiment_planner import ApproveStage, RetryRun, SubmitRun
from .experiments import ExperimentConfigError, ExperimentRunner, ExperimentService, ExperimentSnapshot
from .job_api import Cursor, Limit, SubmitKey
from .job_ledger import JobError
from .run_contracts import RetryRunRequest
from .sft_jobs import SftCoordinator
from .training_contracts import MAX_LISTED_ISSUES, ConfigIssue, SftConfigError, schema_issue


_LOGGER = logging.getLogger(__name__)

_ERRORS = {
    "experiment_not_found": 404, "run_not_found": 404, "checkpoint_not_found": 404,
    "idempotency_conflict": 409, "experiment_changed": 409, "experiment_cancelled": 409,
    "experiment_active": 409, "revision_superseded": 409, "attempt_changed": 409, "run_changed": 409,
    "run_not_interrupted": 409,
    "training_unavailable": 503, "ledger_outdated": 503,
}


def _error(code: str, message: str, status: int, issues: list[ConfigIssue] | tuple[ConfigIssue, ...] = ()) -> JSONResponse:
    body = ExperimentApiError(code=code, message=message, issues=tuple(issues[:MAX_LISTED_ISSUES]),
                              total_issues=len(issues))
    return JSONResponse(body.model_dump(mode="json"), status_code=status)


def _unavailable() -> JSONResponse:
    return _error("experiment_storage_unavailable",
                  "Experiment storage is unavailable. Check local storage and retry.", 503)


class _ExperimentRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def typed_handler(request: Request):
            try:
                return await handler(request)
            except RequestValidationError as error:
                # Paths start inside the body, as they do for issues the service reports.
                issues = [schema_issue(item, item["loc"][1:]) for item in error.errors()
                          if tuple(item["loc"][:1]) == ("body",) and item["type"] != "json_invalid"]
                return _error("invalid_request", "Check the experiment request and try again.", 422, issues)
            except HTTPException as error:
                if error.status_code != 400:
                    raise
                return _error("invalid_request", "The experiment request could not be read.", 400)
            except SftConfigError as error:
                message = ("Check the experiment's inputs and try again." if isinstance(error, ExperimentConfigError)
                           else "Check the experiment's settings and try again.")
                return _error("config_invalid", message, 422, error.issues)
            except JobError as error:
                status = _ERRORS.get(error.code)
                if status is None:
                    _LOGGER.warning("Unexpected experiment operation error (%s)", error.code)
                    return _unavailable()
                return _error(error.code, str(error), status)
            except (sqlite3.Error, OSError, ArtifactIntegrityError, ValidationError) as error:
                # These can name local paths or rows, so only the type is logged.
                _LOGGER.warning("Could not access experiment storage (%s)", type(error).__name__)
                return _unavailable()

        return typed_handler


def _service(request: Request) -> ExperimentService:
    return request.app.state.experiments


def _runner(request: Request) -> ExperimentRunner | None:
    return getattr(request.app.state, "experiment_runner", None)


def _training(request: Request) -> SftCoordinator:
    return request.app.state.training


Service = Annotated[ExperimentService, Depends(_service)]
Runner = Annotated[ExperimentRunner | None, Depends(_runner)]
Training = Annotated[SftCoordinator, Depends(_training)]


def _errors(*statuses: int) -> dict:
    return {status: {"model": ExperimentApiError} for status in (*statuses, 422, 503)}


def _wake(training: SftCoordinator, runner: ExperimentRunner | None) -> None:
    """Start queued work now, and let the experiment loop look again."""
    training.wake()
    if runner is not None:
        runner.wake()


def view(snapshot: ExperimentSnapshot) -> ExperimentView:
    revision, plan = snapshot.revision, snapshot.plan
    actions = []
    for action in plan.actions:
        if isinstance(action, SubmitRun):
            continue
        if isinstance(action, ApproveStage):
            actions.append(ExperimentActionView(kind="approve", stage=action.stage))
        elif isinstance(action, RetryRun):
            actions.append(ExperimentActionView(kind="retry", stage=action.step.stage, dataset=action.step.dataset,
                                                run_id=action.run_id))
        else:
            actions.append(ExperimentActionView(kind=action))
    blocked = set(plan.blocked_steps)
    return ExperimentView(
        experiment_id=revision.experiment_id, revision_id=revision.revision_id, number=revision.number,
        mode=revision.mode, inputs=revision.inputs, baseline_quantization=revision.baseline_quantization,
        created_at=revision.created_at, cancel_requested=revision.cancel_requested, superseded=revision.superseded,
        approvals=revision.approvals, phase=plan.phase, actions=tuple(actions), revise_waiting=snapshot.revise_waiting,
        steps=tuple(ExperimentStepView(
            stage=step.stage, dataset=step.dataset, run_id=step.run_id, state=step.state,
            worker_active=step.worker_active, blocked=step.identity in blocked,
            error=ExperimentStepError(code=step.error.code, message=step.error.message) if step.error else None,
        ) for step in snapshot.steps),
    )


def _summary(snapshot: ExperimentSnapshot) -> ExperimentSummary:
    revision = snapshot.revision
    return ExperimentSummary(
        experiment_id=revision.experiment_id, revision_id=revision.revision_id, number=revision.number,
        mode=revision.mode, phase=snapshot.plan.phase, created_at=revision.created_at,
        cancel_requested=revision.cancel_requested,
    )


experiment_router = APIRouter(prefix="/api/experiments", route_class=_ExperimentRoute, tags=["experiments"])


@experiment_router.get("", responses=_errors(), operation_id="listExperiments")
def list_experiments(service: Service, offset: Cursor = 0, limit: Limit = 50) -> ExperimentPage:
    snapshots, next_offset = service.page(offset, limit)
    return ExperimentPage(experiments=tuple(_summary(snapshot) for snapshot in snapshots), next_offset=next_offset)


@experiment_router.post("", status_code=201, responses=_errors(400, 409), operation_id="createExperiment")
async def create_experiment(
    inputs: ExperimentInputs, idempotency_key: SubmitKey, service: Service, training: Training, runner: Runner,
) -> ExperimentView:
    """Freeze the inputs as revision 1 and queue what its mode allows. Repeating the key returns it."""
    snapshot = await run_in_threadpool(service.create, inputs, idempotency_key)
    _wake(training, runner)
    return view(snapshot)


@experiment_router.get("/{revision_id}", responses=_errors(404), operation_id="getExperiment")
def get_experiment(revision_id: str, service: Service) -> ExperimentView:
    return view(service.snapshot(revision_id))


@experiment_router.post("/{revision_id}/approve", responses=_errors(400, 404, 409), operation_id="approveExperimentStage")
async def approve_experiment_stage(
    revision_id: str, body: ApproveExperimentStage, service: Service, training: Training, runner: Runner,
) -> ExperimentView:
    """Approve the stage the experiment is waiting on, then queue it. Approving it again changes nothing."""
    snapshot = await run_in_threadpool(service.approve, revision_id, body.stage)
    _wake(training, runner)
    return view(snapshot)


@experiment_router.post("/{revision_id}/retry", responses=_errors(400, 404, 409), operation_id="retryExperimentRun")
async def retry_experiment_run(
    revision_id: str, body: RetryExperimentRun, service: Service, training: Training, runner: Runner,
) -> ExperimentView:
    start = RetryRunRequest.model_validate(body.model_dump(exclude={"run_id"}))
    snapshot = await run_in_threadpool(service.retry, revision_id, body.run_id, start)
    _wake(training, runner)
    return view(snapshot)


@experiment_router.post("/{revision_id}/cancel", responses=_errors(404), operation_id="cancelExperiment")
async def cancel_experiment(revision_id: str, service: Service, training: Training, runner: Runner) -> ExperimentView:
    """Stop the revision's runs and queue nothing more. Repeating it is safe, and superseded revisions accept it."""
    snapshot = await run_in_threadpool(service.cancel, revision_id)
    _wake(training, runner)
    return view(snapshot)


@experiment_router.post(
    "/{revision_id}/revise", status_code=201, responses=_errors(400, 404, 409), operation_id="reviseExperiment",
)
async def revise_experiment(
    revision_id: str, inputs: ExperimentInputs, idempotency_key: SubmitKey, service: Service, training: Training,
    runner: Runner,
) -> ExperimentView:
    """Freeze edited inputs as the next revision, when this one offers `revise`. Repeating the key returns it."""
    snapshot = await run_in_threadpool(service.revise, revision_id, inputs, idempotency_key)
    _wake(training, runner)
    return view(snapshot)


@experiment_router.get("/{revision_id}/comparisons", responses=_errors(404), operation_id="compareExperiment")
def compare_experiment(revision_id: str, service: Service) -> ExperimentComparisons:
    """Each suite's base and tuned reports, compared only when their evaluation settings match, plus audit verdict."""
    suites = service.compare(revision_id)
    audit = service.audit(revision_id, suites=suites)
    return ExperimentComparisons(revision_id=revision_id, suites=suites, audit=audit)


@experiment_router.get("/{revision_id}/revisions", responses=_errors(404), operation_id="compareExperimentRevisions")
def compare_experiment_revisions(revision_id: str, service: Service) -> ExperimentRevisionsComparison:
    """Compare all revisions of this experiment side by side."""
    return service.compare_revisions(revision_id)
