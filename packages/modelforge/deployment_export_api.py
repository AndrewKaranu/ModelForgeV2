"""Read-only status/download and explicit start actions for deployment exports."""

from re import fullmatch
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
    _, ref, _, manifest = _published_export(run_id, coordinator)
    response.headers.update(_HEADERS)
    return DeploymentStatus(**{name: exports.status(ref, name, manifest) for name in ("merged", "gguf", "ollama")})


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
    return exports.status(ref, body.target, manifest)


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
    run_id: str, target: Literal["merged", "gguf"], coordinator: Coordinator, exports: Exports, request: Request,
) -> Response:
    _, ref, _, _ = _published_export(run_id, coordinator)
    try:
        handle, size, digest = exports.download(ref, target)
    except ExportBlocked as exc:
        error = RunApiError(code="export_not_ready", message=str(exc))
        return JSONResponse(error.model_dump(mode="json"), status_code=409, headers=_HEADERS)
    suffix = "merged-safetensors.zip" if target == "merged" else "q4_k_m.gguf"
    etag = f'"{digest}"'
    headers = {**_HEADERS, "X-Content-SHA256": digest, "Accept-Ranges": "bytes", "ETag": etag,
               "Content-Disposition": f'attachment; filename="modelforge-{quote(run_id, safe="")}-{suffix}"'}
    start, end, status_code = 0, size - 1, 200
    range_value = request.headers.get("range")
    if range_value and request.headers.get("if-range", etag) == etag:
        # Support a single bounded range only; multi-range deliberately falls back
        # to a normal download rather than constructing a multipart response.
        if "," not in range_value:
            bounds = _byte_range(range_value, size)
            if bounds is None:
                handle.close()
                return Response(status_code=416, headers={**headers, "Content-Range": f"bytes */{size}"})
            start, end = bounds
            status_code = 206
            headers["Content-Range"] = f"bytes {start}-{end}/{size}"
    headers["Content-Length"] = str(end - start + 1)

    def body():
        handle.seek(start)
        left = end - start + 1
        while left and (chunk := handle.read(min(left, 1024 * 1024))):
            left -= len(chunk)
            yield chunk

    class Download(StreamingResponse):
        async def __call__(self, scope, receive, send):
            try:
                await super().__call__(scope, receive, send)
            finally:
                handle.close()

    return Download(body(), status_code=status_code,
                    media_type="application/zip" if target == "merged" else "application/octet-stream",
                    headers=headers)


def _byte_range(header: str, size: int) -> tuple[int, int] | None:
    bounds = fullmatch(r"bytes=([0-9]{0,20})-([0-9]{0,20})", header)
    if bounds is None or not any(bounds.groups()) or size <= 0:
        return None
    low, high = bounds.groups()
    if not low:
        if int(high) == 0:
            return None
        return max(0, size - int(high)), size - 1
    start, end = int(low), min(int(high), size - 1) if high else size - 1
    return (start, end) if start <= end else None
