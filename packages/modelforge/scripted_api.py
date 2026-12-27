"""FastAPI routes for Milestone 4 Linux Bubblewrap Sandboxed Scripts (#13, #18)."""

from __future__ import annotations

import logging
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from .dataset_contracts import NonBlank, _Contract
from .linux_sandbox import SandboxCapabilities, SandboxRunResult, SandboxUnavailableError
from .runtime_registry import EngineId
from .scripted_jobs import (
    STARTER_TEMPLATES,
    ScriptAuthor,
    ScriptJobRecord,
    ScriptJobType,
    ScriptedRunService,
)
from .training_contracts import DatasetVersionRef

_LOGGER = logging.getLogger(__name__)


class ScriptedApiError(_Contract):
    code: NonBlank
    message: NonBlank


class ScriptListResponse(_Contract):
    capabilities: SandboxCapabilities
    scripts: tuple[ScriptJobRecord, ...]
    templates: dict[str, str]


class CreateScriptRequest(_Contract):
    title: NonBlank
    job_type: ScriptJobType
    source_code: str | None = None
    engine_id: EngineId = "pytorch_sandbox"
    author: ScriptAuthor = "user"


class UpdateScriptRequest(_Contract):
    source_code: str
    approve: bool | None = None


class ApproveScriptRequest(_Contract):
    approved: bool = True


class ExecuteScriptRequest(_Contract):
    parent_dataset: DatasetVersionRef | None = None
    eval_cases: list[dict[str, Any]] | None = None
    allow_gpu: bool = False


class PromoteScriptRequest(_Contract):
    display_name: str | None = None


class ScriptExecutionResponse(_Contract):
    script: ScriptJobRecord
    result: SandboxRunResult


class _ScriptedRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def typed_handler(request: Request):
            try:
                return await handler(request)
            except SandboxUnavailableError as exc:
                return JSONResponse(
                    ScriptedApiError(code=exc.code, message=exc.message).model_dump(mode="json"),
                    status_code=503,
                )
            except ValueError as exc:
                return JSONResponse(
                    ScriptedApiError(code="invalid_request", message=str(exc)).model_dump(mode="json"),
                    status_code=422,
                )
            except (OSError, ValidationError) as exc:
                _LOGGER.warning("Scripted execution storage error (%s)", type(exc).__name__)
                return JSONResponse(
                    ScriptedApiError(code="storage_error", message="Script storage could not be accessed.").model_dump(mode="json"),
                    status_code=503,
                )

        return typed_handler


def _service(request: Request) -> ScriptedRunService:
    return request.app.state.scripted_runs


Service = Annotated[ScriptedRunService, Depends(_service)]
scripted_router = APIRouter(route_class=_ScriptedRoute, tags=["scripts"])


@scripted_router.get("/api/scripts", operation_id="listSandboxedScripts")
async def list_sandboxed_scripts(service: Service) -> ScriptListResponse:
    def _load() -> ScriptListResponse:
        return ScriptListResponse(
            capabilities=service.capabilities(),
            scripts=service.list(),
            templates=dict(STARTER_TEMPLATES),
        )

    return await run_in_threadpool(_load)


@scripted_router.post("/api/scripts", status_code=201, operation_id="createSandboxedScript")
async def create_sandboxed_script(body: CreateScriptRequest, service: Service) -> ScriptJobRecord:
    return await run_in_threadpool(
        service.create,
        title=body.title,
        job_type=body.job_type,
        source_code=body.source_code,
        engine_id=body.engine_id,
        author=body.author,
    )


@scripted_router.put("/api/scripts/{script_id}", operation_id="updateSandboxedScript")
async def update_sandboxed_script(script_id: str, body: UpdateScriptRequest, service: Service) -> ScriptJobRecord:
    return await run_in_threadpool(service.update_source, script_id, source_code=body.source_code, approve=body.approve)


@scripted_router.post("/api/scripts/{script_id}/approve", operation_id="approveSandboxedScript")
async def approve_sandboxed_script(script_id: str, body: ApproveScriptRequest, service: Service) -> ScriptJobRecord:
    return await run_in_threadpool(service.approve, script_id, approved=body.approved)


@scripted_router.post("/api/scripts/{script_id}/smoke-test", operation_id="smokeTestSandboxedScript")
async def smoke_test_sandboxed_script(script_id: str, service: Service) -> ScriptExecutionResponse:
    script, result = await run_in_threadpool(service.run_smoke_test, script_id)
    return ScriptExecutionResponse(script=script, result=result)


@scripted_router.post("/api/scripts/{script_id}/execute", operation_id="executeSandboxedScript")
async def execute_sandboxed_script(
    script_id: str,
    body: ExecuteScriptRequest,
    service: Service,
) -> ScriptExecutionResponse:
    script, result = await run_in_threadpool(
        service.execute,
        script_id,
        parent_dataset=body.parent_dataset,
        eval_cases=body.eval_cases,
        allow_gpu=body.allow_gpu,
    )
    return ScriptExecutionResponse(script=script, result=result)


@scripted_router.post("/api/scripts/{script_id}/promote", operation_id="promoteSandboxedScript")
async def promote_sandboxed_script(
    script_id: str,
    body: PromoteScriptRequest,
    service: Service,
) -> ScriptJobRecord:
    return await run_in_threadpool(service.promote_to_recipe, script_id, display_name=body.display_name)
