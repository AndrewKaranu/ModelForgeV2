"""Read-only status/download and explicit start actions for deployment exports."""

from typing import Annotated, Literal
from urllib.parse import quote

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from .deployment_exports import DeploymentExports, DeploymentStatus, ExportBlocked, ExportStatus, StartExport
from .job_api import Coordinator, _errors, _JobRoute, _published_export
from .run_contracts import RunApiError


def _exports(request: Request) -> DeploymentExports:
    return request.app.state.deployment_exports


Exports = Annotated[DeploymentExports, Depends(_exports)]
deployment_export_router = APIRouter(prefix="/api/runs", route_class=_JobRoute, tags=["deployment-exports"])
_HEADERS = {"Cache-Control": "no-store"}


@deployment_export_router.get(
    "/{run_id}/deployment-exports", operation_id="getDeploymentExports", responses=_errors(404, 409),
)
def get_deployment_exports(run_id: str, coordinator: Coordinator, exports: Exports, response: Response) -> DeploymentStatus:
    _, ref, _, _ = _published_export(run_id, coordinator)
    response.headers.update(_HEADERS)
    return DeploymentStatus(**{name: exports.status(ref, name) for name in ("merged", "gguf", "ollama")})


@deployment_export_router.post(
    "/{run_id}/deployment-exports", operation_id="startDeploymentExport", status_code=202, responses=_errors(404, 409),
)
def start_deployment_export(
    run_id: str, body: StartExport, coordinator: Coordinator, exports: Exports, response: Response,
) -> ExportStatus:
    store, ref, raw, manifest = _published_export(run_id, coordinator)
    try:
        exports.start(ref, raw, manifest, store, body.target)
    except ExportBlocked as exc:
        error = RunApiError(code="export_not_ready", message=str(exc))
        return JSONResponse(error.model_dump(mode="json"), status_code=409, headers=_HEADERS)  # type: ignore[return-value]
    response.headers.update(_HEADERS)
    return exports.status(ref, body.target)


@deployment_export_router.get(
    "/{run_id}/deployment-exports/{target}", operation_id="downloadDeploymentExport", response_class=Response,
    responses={
        **_errors(404, 409),
        200: {
            "description": "Completed deployment artifact.",
            "content": {mime: {"schema": {"type": "string", "format": "binary"}}
                        for mime in ("application/zip", "application/octet-stream")},
        },
    },
)
def download_deployment_export(
    run_id: str, target: Literal["merged", "gguf"], coordinator: Coordinator, exports: Exports,
) -> Response:
    _, ref, _, _ = _published_export(run_id, coordinator)
    try:
        handle, size, digest = exports.download(ref, target)
    except ExportBlocked as exc:
        error = RunApiError(code="export_not_ready", message=str(exc))
        return JSONResponse(error.model_dump(mode="json"), status_code=409, headers=_HEADERS)
    suffix = "merged-safetensors.zip" if target == "merged" else "q4_k_m.gguf"

    class Download(StreamingResponse):
        async def __call__(self, scope, receive, send):
            try:
                await super().__call__(scope, receive, send)
            finally:
                handle.close()

    return Download(iter(lambda: handle.read(1024 * 1024), b""),
                    media_type="application/zip" if target == "merged" else "application/octet-stream",
                    headers={**_HEADERS, "X-Content-SHA256": digest, "Content-Length": str(size),
                             "Content-Disposition": f'attachment; filename="modelforge-{quote(run_id, safe="")}-{suffix}"'})
