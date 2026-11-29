"""Local controller routes for durable CPU test runs."""

import logging
import sqlite3
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Header, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException

from .artifact_store import ArtifactIntegrityError
from .cpu_jobs import CpuJobCoordinator
from .dataset_contracts import NonBlank, _Contract
from .job_ledger import CpuJobArtifact, CpuJobRequest, EventPage, JobError, JobPage, JobRun


_LOGGER = logging.getLogger(__name__)


class RunApiError(_Contract):
    code: Literal[
        "invalid_request", "run_not_found", "artifact_not_found", "idempotency_conflict",
        "run_not_interrupted", "run_storage_unavailable",
    ]
    message: NonBlank


_ERRORS = {
    "run_not_found": 404, "artifact_not_found": 404,
    "idempotency_conflict": 409, "run_not_interrupted": 409,
}


def _unavailable() -> JSONResponse:
    error = RunApiError(code="run_storage_unavailable", message="Run storage is unavailable. Check local storage and retry.")
    return JSONResponse(error.model_dump(), status_code=503)


class _JobRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def typed_handler(request: Request):
            try:
                return await handler(request)
            except RequestValidationError:
                error = RunApiError(code="invalid_request", message="Check the run request and try again.")
                return JSONResponse(error.model_dump(), status_code=422)
            except HTTPException as error:
                if error.status_code != 400:
                    raise
                body = RunApiError(code="invalid_request", message="The run request could not be read.")
                return JSONResponse(body.model_dump(), status_code=400)
            except JobError as error:
                status = _ERRORS.get(error.code)
                if status is None:
                    _LOGGER.warning("Unexpected run operation error (%s)", error.code)
                    return _unavailable()
                body = RunApiError(code=error.code, message=str(error))
                return JSONResponse(body.model_dump(), status_code=status)
            except (sqlite3.Error, OSError, ArtifactIntegrityError, ValidationError) as error:
                _LOGGER.warning("Could not access run storage (%s)", type(error).__name__)
                return _unavailable()

        return typed_handler


def _coordinator(request: Request) -> CpuJobCoordinator:
    return request.app.state.job_coordinator


Coordinator = Annotated[CpuJobCoordinator, Depends(_coordinator)]
Cursor = Annotated[int, Query(ge=0, le=(1 << 63) - 1)]
Limit = Annotated[int, Query(ge=1, le=100)]
SubmitKey = Annotated[str, Header(alias="Idempotency-Key", min_length=1, max_length=128, pattern=r"^[!-~]+$")]


def _errors(*statuses: int) -> dict:
    return {status: {"model": RunApiError} for status in (*statuses, 422, 503)}


job_router = APIRouter(prefix="/api/runs", route_class=_JobRoute, tags=["runs"])


@job_router.post("", status_code=201, responses=_errors(400, 409), operation_id="submitRun")
async def submit_run(request: CpuJobRequest, idempotency_key: SubmitKey, coordinator: Coordinator) -> JobRun:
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


@job_router.post("/{run_id}/cancel", responses=_errors(404), operation_id="cancelRun")
def cancel_run(run_id: str, coordinator: Coordinator) -> JobRun:
    return coordinator.ledger.cancel(run_id)


@job_router.post("/{run_id}/retry", responses=_errors(404, 409), operation_id="retryRun")
async def retry_run(run_id: str, coordinator: Coordinator) -> JobRun:
    run = await run_in_threadpool(coordinator.ledger.retry, run_id)
    coordinator.wake()
    return run


@job_router.get("/{run_id}/artifact", responses=_errors(404), operation_id="getRunArtifact")
def get_run_artifact(run_id: str, coordinator: Coordinator) -> CpuJobArtifact:
    return coordinator.ledger.artifact(run_id)
