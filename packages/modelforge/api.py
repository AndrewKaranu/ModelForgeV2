import os
from pathlib import Path
from typing import Literal

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


def create_app(web_dist: Path | None = None) -> FastAPI:
    app = FastAPI(title="ModelForge")

    @app.get("/api/health")
    def health() -> HealthResponse:
        return HealthResponse()

    if web_dist is not None:
        if not (web_dist / "index.html").is_file():
            raise RuntimeError(f"ModelForge browser build not found in {web_dist}")
        app.mount("/", StaticFiles(directory=web_dist, html=True), name="workbench")

    return app


def local_app() -> FastAPI:
    web_dist = os.environ.get("MODELFORGE_WEB_DIST")
    return create_app(Path(web_dist) if web_dist else None)
