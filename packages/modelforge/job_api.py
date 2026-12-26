"""Local controller routes for durable runs."""

import logging
import sqlite3
from typing import Annotated, BinaryIO
from urllib.parse import quote

from fastapi import APIRouter, Depends, Header, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.routing import APIRoute
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException

from .adapter_export import ExportArtifactError, build_export, check_export_readiness, read_published_model
from .artifact_store import ArtifactIntegrityError, ArtifactStore
from .cpu_jobs import CpuJobCoordinator
from .dataset_contracts import ArtifactRef, ConversationRow
from .eval_jobs import EvalConfigError
from .eval_scoring import compare_reports
from .evaluation_contracts import EvalComparison, EvalReport, EvalRequest, IncomparableEval
from .job_ledger import JobError
from .token_mask_preview import TokenMaskPreview, TokenMaskRequest, preview_token_masks
from .run_contracts import (
    AttemptPage,
    CancelRunRequest,
    CheckpointPage,
    EventPage,
    JobPage,
    JobRun,
    OutputPage,
    PreflightReport,
    RetryRunRequest,
    RunApiError,
    RunArtifact,
    RunRequest,
    SftJobRequest,
    TrainingOptions,
)
from .sft_jobs import SftCoordinator
from .training_contracts import ModelArtifactManifest, SftConfigError, schema_issue


_LOGGER = logging.getLogger(__name__)

_ERRORS = {
    "run_not_found": 404, "attempt_not_found": 404, "checkpoint_not_found": 404,
    "preflight_not_found": 404, "output_not_found": 404, "artifact_not_found": 404,
    "idempotency_conflict": 409, "attempt_changed": 409, "run_changed": 409,
    "run_not_interrupted": 409,
    "invalid_request": 422,
    "export_not_ready": 409,
    "training_unavailable": 503,
}
_CHECK_SETTINGS = "Check the training settings and try again."
# Where FastAPI reports errors inside SftJobRequest.sft: the body, the union tag, then the field.
_SFT_FIELD = ("body", "sft", "sft")


def _invalid_request(error: RequestValidationError) -> RunApiError:
    """Keep the issue codes and paths parse_sft_request would report for the training request."""
    errors = error.errors()
    issues = [
        schema_issue(item, item["loc"][len(_SFT_FIELD):])
        for item in errors if tuple(item["loc"][:len(_SFT_FIELD)]) == _SFT_FIELD
    ]
    if issues and len(issues) == len(errors):
        return RunApiError.from_issues("config_invalid", _CHECK_SETTINGS, issues)
    return RunApiError.from_issues("invalid_request", "Check the run request and try again.", issues)


def _unavailable() -> JSONResponse:
    error = RunApiError(code="run_storage_unavailable", message="Run storage is unavailable. Check local storage and retry.")
    return JSONResponse(error.model_dump(mode="json"), status_code=503)


class _JobRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def typed_handler(request: Request):
            try:
                return await handler(request)
            except RequestValidationError as error:
                return JSONResponse(_invalid_request(error).model_dump(mode="json"), status_code=422)
            except HTTPException as error:
                if error.status_code != 400:
                    raise
                body = RunApiError(code="invalid_request", message="The run request could not be read.")
                return JSONResponse(body.model_dump(mode="json"), status_code=400)
            except SftConfigError as error:
                message = "Check the evaluation settings and try again." if isinstance(error, EvalConfigError) else _CHECK_SETTINGS
                body = RunApiError.from_issues("config_invalid", message, error.issues)
                return JSONResponse(body.model_dump(mode="json"), status_code=422)
            except ExportArtifactError as error:
                body = RunApiError(code="export_artifact_invalid", message=str(error))
                return JSONResponse(body.model_dump(mode="json"), status_code=409)
            except JobError as error:
                status = _ERRORS.get(error.code)
                if status is None:
                    _LOGGER.warning("Unexpected run operation error (%s)", error.code)
                    return _unavailable()
                body = RunApiError(code=error.code, message=str(error))
                return JSONResponse(body.model_dump(mode="json"), status_code=status)
            except (sqlite3.Error, OSError, ArtifactIntegrityError, ValidationError) as error:
                _LOGGER.warning("Could not access run storage (%s)", type(error).__name__)
                return _unavailable()

        return typed_handler


def _coordinator(request: Request) -> CpuJobCoordinator:
    return request.app.state.job_coordinator


def _training(request: Request) -> SftCoordinator:
    return request.app.state.training


Coordinator = Annotated[CpuJobCoordinator, Depends(_coordinator)]
Training = Annotated[SftCoordinator, Depends(_training)]
Cursor = Annotated[int, Query(ge=0, le=(1 << 63) - 1)]
Limit = Annotated[int, Query(ge=1, le=100)]
SubmitKey = Annotated[str, Header(alias="Idempotency-Key", min_length=1, max_length=128, pattern=r"^[!-~]+$")]


def _errors(*statuses: int) -> dict:
    return {status: {"model": RunApiError} for status in (*statuses, 422, 503)}


_CANCEL_CONFLICT = {
    "model": RunApiError,
    "description": (
        "Nothing was changed. The run is on another attempt (attempt_changed), or the expected event "
        "isn't in its history or cancelling would now do something else (run_changed)."
    ),
}
_RETRY_CONFLICT = {
    "model": RunApiError,
    "description": (
        "Nothing was changed. The run is on another attempt (attempt_changed), the expected event isn't "
        "its latest (run_changed), or it isn't interrupted (run_not_interrupted)."
    ),
}


job_router = APIRouter(prefix="/api/runs", route_class=_JobRoute, tags=["runs"])
# A separate prefix, so that a name such as "options" is never read as a run ID.
training_router = APIRouter(prefix="/api/training", route_class=_JobRoute, tags=["training"])
evaluation_router = APIRouter(prefix="/api/evaluations", route_class=_JobRoute, tags=["evaluations"])


@training_router.get("/options", operation_id="getTrainingOptions")
async def training_options(training: Training) -> TrainingOptions:
    """The recipes that a new training run can use. This doesn't check the GPU."""
    return training.options()


@training_router.post("/preview-tokens", responses=_errors(404), operation_id="previewTokenMasks")
async def preview_training_tokens(body: TokenMaskRequest, training: Training) -> TokenMaskPreview:
    """Preview role-tagged supervised vs. masked tokens and truncation for sample dataset rows."""
    def _build() -> TokenMaskPreview:
        ref = training.datasets.get_version_ref(body.dataset_id, body.version_id)
        if ref is None:
            raise JobError("artifact_not_found", "This dataset version isn't saved on this controller.")
        manifest = training.datasets.read_manifest(ref)
        rows: list[ConversationRow] = []
        for shard in manifest.shards:
            if len(rows) >= body.limit:
                break
            with training.datasets.artifacts.open(shard.artifact) as stream:
                for line in stream:
                    rows.append(ConversationRow.model_validate_json(line))
                    if len(rows) >= body.limit:
                        break
        recipes = training.recipes
        if training.recipe_catalog is not None:
            try:
                recipes, _ = training.recipe_catalog()
            except Exception:
                pass
        recipe = recipes.get(body.recipe_id) if body.recipe_id else None
        return preview_token_masks(rows, recipe, max_seq_length=body.max_seq_length, max_rows=body.limit)

    return await run_in_threadpool(_build)


@job_router.post("", status_code=201, responses=_errors(400, 409), operation_id="submitRun")
async def submit_run(
    request: RunRequest, idempotency_key: SubmitKey, coordinator: Coordinator, training: Training,
) -> JobRun:
    if isinstance(request, SftJobRequest):
        run = await run_in_threadpool(training.submit, request, idempotency_key)
        training.wake()
        return run
    if isinstance(request, EvalRequest):
        run = await run_in_threadpool(training.submit_evaluation, request, idempotency_key)
        training.wake()
        return run
    run = await run_in_threadpool(coordinator.ledger.submit, request, idempotency_key)
    coordinator.wake()
    return run


@job_router.get("", responses=_errors(), operation_id="listRuns")
def list_runs(coordinator: Coordinator, offset: Cursor = 0, limit: Limit = 50) -> JobPage:
    return coordinator.ledger.list(offset, limit)


@job_router.get("/{run_id}", responses=_errors(404), operation_id="getRun")
def get_run(run_id: str, coordinator: Coordinator) -> JobRun:
    return coordinator.ledger.get(run_id)


@job_router.get("/{run_id}/events", responses=_errors(404), operation_id="listRunEvents")
def list_run_events(run_id: str, coordinator: Coordinator, after: Cursor = 0, limit: Limit = 50) -> EventPage:
    return coordinator.ledger.events(run_id, after, limit)


@job_router.get("/{run_id}/attempts", responses=_errors(404), operation_id="listRunAttempts")
def list_run_attempts(run_id: str, coordinator: Coordinator, offset: Cursor = 0, limit: Limit = 50) -> AttemptPage:
    return coordinator.ledger.attempts(run_id, offset, limit)


@job_router.get(
    "/{run_id}/attempts/{attempt_id}/preflight", responses=_errors(404), operation_id="getRunAttemptPreflight",
)
def get_run_attempt_preflight(run_id: str, attempt_id: str, coordinator: Coordinator) -> PreflightReport:
    return coordinator.ledger.preflight(run_id, attempt_id)


@job_router.get(
    "/{run_id}/attempts/{attempt_id}/output", responses=_errors(404), operation_id="getRunAttemptOutput",
)
def get_run_attempt_output(
    run_id: str, attempt_id: str, training: Training, offset: Cursor = 0,
) -> OutputPage:
    return training.output(run_id, attempt_id, offset)


@job_router.get("/{run_id}/checkpoints", responses=_errors(404), operation_id="listRunCheckpoints")
def list_run_checkpoints(
    run_id: str, coordinator: Coordinator, offset: Cursor = 0, limit: Limit = 50,
) -> CheckpointPage:
    return coordinator.ledger.checkpoints(run_id, offset, limit)


@job_router.post(
    "/{run_id}/cancel", responses={**_errors(400, 404), 409: _CANCEL_CONFLICT}, operation_id="cancelRun",
)
async def cancel_run(run_id: str, body: CancelRunRequest, coordinator: Coordinator, training: Training) -> JobRun:
    run = await run_in_threadpool(coordinator.ledger.cancel, run_id, body)
    training.wake()
    return run


@job_router.post(
    "/{run_id}/retry", responses={**_errors(400, 404), 409: _RETRY_CONFLICT}, operation_id="retryRun",
)
async def retry_run(run_id: str, start: RetryRunRequest, coordinator: Coordinator, training: Training) -> JobRun:
    run = await run_in_threadpool(training.retry, run_id, start)
    coordinator.wake()
    training.wake()
    return run


@job_router.get("/{run_id}/artifact", responses=_errors(404), operation_id="getRunArtifact")
def get_run_artifact(run_id: str, coordinator: Coordinator) -> RunArtifact:
    return coordinator.ledger.artifact(run_id)


class _ExportResponse(StreamingResponse):
    def __init__(self, stream: BinaryIO, *, filename: str, size: int, digest: str):
        self.stream = stream
        super().__init__(iter(lambda: stream.read(1024 * 1024), b""), media_type="application/zip", headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Content-Length": str(size),
            "X-Content-SHA256": digest,
            "Cache-Control": "no-store",
        })

    async def __call__(self, scope, receive, send):
        # A background task may be skipped when the client disconnects during the stream.
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.stream.close()


def _published_export(
    run_id: str, coordinator: Coordinator,
) -> tuple[ArtifactStore, ArtifactRef, bytes, ModelArtifactManifest]:
    ledger = coordinator.ledger
    run = ledger.get(run_id)
    if run.kind != "sft" or run.state != "succeeded":
        raise JobError("export_not_ready", "Only succeeded training runs can export an adapter.")
    if run.artifact is None:
        raise ExportArtifactError("The published model manifest is missing. Restore the saved files or train a new adapter.")
    raw, manifest = read_published_model(ledger.artifacts, run.artifact, ledger.attempt(run_id, run.attempt_id))
    return ledger.artifacts, run.artifact, raw, manifest


@job_router.get(
    "/{run_id}/export/readiness", operation_id="checkRunExportReadiness", status_code=204, response_class=Response,
    responses=_errors(404, 409),
)
def check_run_export_readiness(run_id: str, coordinator: Coordinator) -> Response:
    """Check that the published adapter files are available before starting a download."""
    store, _, _, manifest = _published_export(run_id, coordinator)
    check_export_readiness(store, manifest)
    return Response(status_code=204, headers={"Cache-Control": "no-store"})


@job_router.get(
    "/{run_id}/export", operation_id="downloadRunExport", response_class=Response,
    responses={
        **_errors(404, 409),
        200: {
            "description": "Verified, uncompressed adapter ZIP for the published training attempt.",
            "content": {"application/zip": {"schema": {"type": "string", "format": "binary"}}},
            "headers": {
                "Content-Length": {"schema": {"type": "integer"}},
                "Content-Disposition": {"schema": {"type": "string"}},
                "X-Content-SHA256": {"description": "SHA-256 of the complete ZIP in lowercase hex.",
                                     "schema": {"type": "string", "pattern": "^[0-9a-f]{64}$"}},
            },
        },
    },
)
def download_run_export(run_id: str, coordinator: Coordinator) -> Response:
    """Download the committed model and reproducibility metadata for a succeeded training run."""
    store, reference, raw, manifest = _published_export(run_id, coordinator)
    stream, size, digest = build_export(store, reference, raw, manifest)
    return _ExportResponse(stream, filename=f"modelforge-{quote(manifest.run_id, safe='')}.zip", size=size, digest=digest)


@evaluation_router.get("/compare", responses=_errors(404), operation_id="compareEvaluations")
def compare_evaluations(
    coordinator: Coordinator, base: Annotated[str, Query(min_length=1)], tuned: Annotated[str, Query(min_length=1)],
) -> EvalComparison:
    """Compare the reports published by two completed evaluations."""
    ledger = coordinator.ledger
    runs = ledger.get(base), ledger.get(tuned)
    if any(run.kind != "eval" or run.state != "succeeded" or run.artifact is None for run in runs):
        return IncomparableEval(reasons=("Choose two completed evaluations with saved reports.",))
    before, after = ledger.artifact(base), ledger.artifact(tuned)
    if not isinstance(before, EvalReport) or not isinstance(after, EvalReport):
        return IncomparableEval(reasons=("Choose two saved evaluation reports.",))
    return compare_reports(before, after)
