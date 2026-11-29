import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from starlette.types import Lifespan

from .cpu_jobs import CpuJobCoordinator, coordinator_lock
from .dataset_import_api import DatasetImportService, dataset_import_router
from .dataset_store import DatasetStore
from .job_api import job_router
from .job_ledger import JobLedger
from .local_dataset_import import LocalDatasetImportService


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


def create_app(
    web_dist: Path | None = None, *, dataset_imports: DatasetImportService | None = None,
    jobs: CpuJobCoordinator | None = None,
    lifespan: Lifespan[FastAPI] | None = None,
) -> FastAPI:
    app = FastAPI(title="ModelForge", lifespan=lifespan)

    @app.get("/api/health")
    def health() -> HealthResponse:
        return HealthResponse()

    if dataset_imports is not None:
        app.state.dataset_imports = dataset_imports
        app.include_router(dataset_import_router)

    if jobs is not None:
        app.state.job_coordinator = jobs
        app.include_router(job_router)

    if web_dist is not None:
        if not (web_dist / "index.html").is_file():
            raise RuntimeError(f"ModelForge browser build not found in {web_dist}")
        app.mount("/", StaticFiles(directory=web_dist, html=True), name="workbench")

    return app


def local_app() -> FastAPI:
    web_dist = os.environ.get("MODELFORGE_WEB_DIST")
    data_dir = Path(os.environ.get("MODELFORGE_DATA_DIR") or Path.home() / ".modelforge").expanduser()
    dataset_store = DatasetStore(data_dir)
    service = LocalDatasetImportService(dataset_store)
    ledger = JobLedger(dataset_store.artifacts)
    jobs = CpuJobCoordinator(ledger)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        with coordinator_lock(dataset_store.artifacts.root):
            await run_in_threadpool(ledger.interrupt_active)
            await service.resume_pending()
            runner = asyncio.create_task(jobs.run())
            try:
                yield
            finally:
                jobs.stop()
                try:
                    await runner
                    await run_in_threadpool(ledger.interrupt_active)
                finally:
                    await service.finish_pending()

    return create_app(Path(web_dist) if web_dist else None, dataset_imports=service, jobs=jobs, lifespan=lifespan)
