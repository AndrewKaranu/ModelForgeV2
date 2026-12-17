import asyncio
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from starlette.types import Lifespan

from .compute_install_plan import install_plan_router
from .compute_inventory import ComputeInventoryService, compute_router
from .compute_workers import ssh_worker_router
from .coordinator_lock import coordinator_lock
from .cpu_jobs import CpuJobCoordinator
from .dataset_import_api import DatasetImportService, dataset_import_router
from .dataset_store import DatasetStore
from .experiment_api import experiment_router
from .experiments import ExperimentRunner, ExperimentService
from .job_api import evaluation_router, job_router, training_router
from .job_ledger import JobLedger
from .local_attempt_host import LocalAttemptHost
from .local_dataset_import import LocalDatasetImportService
from .local_requests import LocalRequestMiddleware
from .sft_jobs import SftCoordinator, TrainingSetup, load_training_setup
from .ssh_enrollment import EnrollmentError
from .ssh_enrollment_api import BrowserSshEnrollment, ssh_enrollment_router
from .ssh_launch_preview import ENV as SSH_LAUNCH_PREVIEW_ENV, load_ssh_launch_preview, retained_ssh_host
from .ssh_preparation_client import PreparationTransport
from .ssh_read_client import ReadTransport
from .ssh_recipe_metadata import load_pinned_remote_recipes
from .ssh_recheck import ssh_recheck_router


_LOGGER = logging.getLogger(__name__)


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


def create_app(
    web_dist: Path | None = None, *, dataset_imports: DatasetImportService | None = None,
    jobs: CpuJobCoordinator | None = None, training: SftCoordinator | None = None,
    experiments: ExperimentService | None = None, experiment_runner: ExperimentRunner | None = None,
    lifespan: Lifespan[FastAPI] | None = None, compute: ComputeInventoryService | None = None,
    ssh_enrollment_config: str | None = None,
) -> FastAPI:
    # FastAPI's docs pages load CDN scripts, which would have the same access as the app.
    app = FastAPI(title="ModelForge", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.add_middleware(LocalRequestMiddleware)

    @app.get("/api/health")
    def health() -> HealthResponse:
        return HealthResponse()

    if compute is not None:
        app.state.compute = compute
        app.state.ssh_enrollment = BrowserSshEnrollment(compute.data_dir, ssh_enrollment_config)
        app.include_router(compute_router)
        app.include_router(install_plan_router)
        app.include_router(ssh_worker_router)
        app.include_router(ssh_recheck_router)
        app.include_router(ssh_enrollment_router)

    if dataset_imports is not None:
        app.state.dataset_imports = dataset_imports
        app.include_router(dataset_import_router)

    if jobs is not None and training is not None:
        app.state.job_coordinator = jobs
        app.state.training = training
        app.include_router(job_router)
        app.include_router(training_router)
        app.include_router(evaluation_router)
        if experiments is not None:
            app.state.experiments = experiments
            app.state.experiment_runner = experiment_runner
            app.include_router(experiment_router)

    if web_dist is not None:
        if not (web_dist / "index.html").is_file():
            raise RuntimeError(f"ModelForge browser build not found in {web_dist}")
        app.mount("/", StaticFiles(directory=web_dist, html=True), name="workbench")

    return app


def local_app() -> FastAPI:
    """Training is available only when MODELFORGE_SFT_RUNTIME names an installed training runtime."""
    runtime = os.environ.get("MODELFORGE_SFT_RUNTIME")
    return build_local_app(load_training_setup(Path(runtime).expanduser()) if runtime else None)


def build_local_app(
    setup: TrainingSetup | None, *, data_dir: Path | None = None, web_dist: Path | None = None,
    ssh_launch_preview: str | None = None, ssh_preparation: PreparationTransport | None = None,
    ssh_reads: ReadTransport | None = None,
) -> FastAPI:
    """Paths that aren't passed come from MODELFORGE_DATA_DIR and MODELFORGE_WEB_DIST.

    The SSH launch preview is off unless `ssh_launch_preview` or MODELFORGE_SSH_LAUNCH_PREVIEW lists worker IDs.
    The transports are for tests. They default to the pinned SSH client.
    """
    if web_dist is None and (configured := os.environ.get("MODELFORGE_WEB_DIST")):
        web_dist = Path(configured)
    if data_dir is None:
        data_dir = Path(os.environ.get("MODELFORGE_DATA_DIR") or Path.home() / ".modelforge").expanduser()
    dataset_store = DatasetStore(data_dir)
    service = LocalDatasetImportService(dataset_store)
    ledger = JobLedger(dataset_store.artifacts)
    jobs = CpuJobCoordinator(ledger)
    # Training needs POSIX locks and process groups, so Windows uses it through WSL2.
    host = LocalAttemptHost(
        dataset_store.artifacts.root, (setup.command or None) if setup is not None else None,
        evaluation_command=setup.evaluation_command if setup is not None else None,
    ) if os.name == "posix" else None
    preview = load_ssh_launch_preview(
        data_dir, ssh_launch_preview if ssh_launch_preview is not None else os.environ.get(SSH_LAUNCH_PREVIEW_ENV),
        preparation=ssh_preparation, reads=ssh_reads,
    )
    recipes = setup.recipes if setup is not None else None
    if setup is None and preview is not None and (configured := os.environ.get("MODELFORGE_SSH_RECIPE_RUNTIME")):
        try:
            recipes = load_pinned_remote_recipes(Path(configured).expanduser().absolute())
        except (EnrollmentError, KeyError, OSError, TypeError, ValueError):
            _LOGGER.warning("SSH training metadata is unavailable; check the controller's pinned recipe runtime")
    training = SftCoordinator(
        ledger, dataset_store, host, recipes,
        hosts=preview.hosts if preview is not None else None,
        remote_ready=preview.ready if preview is not None else None,
        remote_grant=preview.grant if preview is not None else None,
        remote_verify=preview.verify if preview is not None else None,
        recover_host=lambda attempt: retained_ssh_host(data_dir, attempt, reads=ssh_reads),
    )
    experiments = ExperimentService(ledger, dataset_store, training)
    # Wake training as soon as an experiment queues a run, rather than at its next poll.
    experiment_runner = ExperimentRunner(experiments, training.wake)

    def discard_abandoned_staging() -> None:
        try:
            dataset_store.artifacts.discard_abandoned_staging()
        except OSError as error:
            _LOGGER.warning("Could not remove abandoned staging files (%s)", type(error).__name__)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        with coordinator_lock(dataset_store.artifacts.root):
            # Upgrade run metadata under the lock this controller keeps until it stops.
            await run_in_threadpool(ledger.migrate)
            # The lock guarantees that no other controller is staging artifacts here.
            await run_in_threadpool(discard_abandoned_staging)
            await run_in_threadpool(ledger.interrupt_active)
            await service.resume_pending()
            runner, trainer = jobs.start(), training.start()
            # Started after training, so a run it queues is picked up by this controller.
            advancer = experiment_runner.start()
            try:
                yield
            finally:
                experiment_runner.stop()
                jobs.stop()
                # Training keeps running after this. The next controller reconnects to it.
                training.stop()
                try:
                    await asyncio.gather(advancer, runner, trainer)
                    await run_in_threadpool(ledger.interrupt_active)
                finally:
                    await service.finish_pending()

    return create_app(web_dist, dataset_imports=service, jobs=jobs, training=training, experiments=experiments,
                      experiment_runner=experiment_runner, lifespan=lifespan,
                      ssh_enrollment_config=os.environ.get("MODELFORGE_SSH_ENROLLMENT"),
                      compute=ComputeInventoryService(
                          data_dir, training, gpu_test_python=Path(setup.command[0]) if setup is not None and setup.command else None))
