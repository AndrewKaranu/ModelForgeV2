from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Literal

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from starlette.types import Lifespan

from .agent_api import agent_router
from .agent_bus import AgentSecretStore
from .agent_orchestrator import AgentOrchestrator
from .agent_store import AgentStudioStore
from .blind_review_store import EvalIntelligenceStore
from .compute_install_plan import install_plan_router
from .compute_inventory import ComputeInventoryService, compute_router
from .compute_workers import ssh_worker_router
from .coordinator_lock import coordinator_lock
from .cpu_jobs import CpuJobCoordinator
from .dataset_import_api import DatasetImportService, dataset_import_router
from .dataset_store import DatasetStore
from .deployment_export_api import deployment_export_router
from .deployment_exports import DeploymentExports, ExportConfig
from .eval_intelligence_api import eval_intelligence_router
from .experiment_api import experiment_router
from .experiments import ExperimentRunner, ExperimentService
from .job_api import evaluation_router, job_router, training_router
from .job_ledger import JobLedger
from .local_attempt_host import LocalAttemptHost
from .local_dataset_import import LocalDatasetImportService
from .local_requests import LocalRequestMiddleware
from .local_recipe_api import BrowserLocalRecipes, local_recipe_router
from .local_recipes import load_recipe_catalog
from .playground_api import PromptPlayground, playground_router
from .runtime_api import runtime_router
from .runtime_launch import read_runtime_config
from .runtime_registry import RuntimeRegistry
from .scripted_api import scripted_router
from .scripted_jobs import ScriptedRunService
from .failure_synthesis import SyntheticJobStore
from .synthetic_api import synthetic_router
from .tabular_baseline import TabularBaselineStore
from .sft_jobs import SftCoordinator, TrainingSetup, load_training_setup
from .ssh_enrollment import EnrollmentError
from .ssh_enrollment_api import BrowserSshEnrollment, ssh_enrollment_router
from .ssh_launch_preview import ENV as SSH_LAUNCH_PREVIEW_ENV, load_ssh_launch_preview, retained_ssh_host
from .ssh_preparation_client import PreparationTransport
from .ssh_read_client import ReadTransport
from .ssh_recipe_metadata import load_pinned_remote_recipes
from .ssh_recheck import ssh_recheck_router


if TYPE_CHECKING:
    from .runtime_apply_api import RuntimeApplyService


_LOGGER = logging.getLogger(__name__)


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


def create_app(
    web_dist: Path | None = None, *, dataset_imports: DatasetImportService | None = None,
    jobs: CpuJobCoordinator | None = None, training: SftCoordinator | None = None,
    experiments: ExperimentService | None = None, experiment_runner: ExperimentRunner | None = None,
    lifespan: Lifespan[FastAPI] | None = None, compute: ComputeInventoryService | None = None,
    ssh_enrollment_config: str | None = None, deployment_exports: DeploymentExports | None = None,
    local_recipes: BrowserLocalRecipes | None = None, prompt_playground: PromptPlayground | None = None,
    runtime_apply: RuntimeApplyService | None = None, eval_intelligence: EvalIntelligenceStore | None = None,
    agent_orchestrator: AgentOrchestrator | None = None, agent_secrets: AgentSecretStore | None = None,
    runtime_registry: RuntimeRegistry | None = None, tabular_baselines: TabularBaselineStore | None = None,
    scripted_runs: ScriptedRunService | None = None, synthetic_jobs: SyntheticJobStore | None = None,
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

    # Browser Apply is opt-in. Do not import the Linux-only payload modules on the disabled path.
    if runtime_apply is not None:
        from .runtime_apply_api import runtime_apply_router

        app.state.runtime_apply = runtime_apply
        app.include_router(runtime_apply_router)

    app.state.local_recipes = local_recipes
    app.include_router(local_recipe_router)
    app.state.prompt_playground = prompt_playground
    app.include_router(playground_router)

    if dataset_imports is not None:
        app.state.dataset_imports = dataset_imports
        app.include_router(dataset_import_router)

    if jobs is not None and training is not None:
        app.state.job_coordinator = jobs
        app.state.training = training
        app.include_router(job_router)
        if deployment_exports is not None:
            app.state.deployment_exports = deployment_exports
            app.include_router(deployment_export_router)
        app.include_router(training_router)
        app.include_router(evaluation_router)
        if experiments is not None:
            app.state.experiments = experiments
            app.state.experiment_runner = experiment_runner
            app.include_router(experiment_router)
        if eval_intelligence is not None:
            app.state.eval_intelligence = eval_intelligence
            app.include_router(eval_intelligence_router)
    if agent_orchestrator is not None and agent_secrets is not None:
        app.state.agent_orchestrator = agent_orchestrator
        app.state.agent_secrets = agent_secrets
        app.include_router(agent_router)
    if runtime_registry is not None and tabular_baselines is not None:
        app.state.runtime_registry = runtime_registry
        app.state.tabular_baselines = tabular_baselines
        app.include_router(runtime_router)
    if scripted_runs is not None:
        app.state.scripted_runs = scripted_runs
        app.include_router(scripted_router)
    if synthetic_jobs is not None:
        app.state.synthetic_jobs = synthetic_jobs
        app.include_router(synthetic_router)

    if web_dist is not None:
        if not (web_dist / "index.html").is_file():
            raise RuntimeError(f"ModelForge browser build not found in {web_dist}")
        app.mount("/", StaticFiles(directory=web_dist, html=True), name="workbench")

    return app


def local_app() -> FastAPI:
    """ASGI factory equivalent of the normal launcher, with an explicitly configured pinned managed release."""
    runtime = os.environ.get("MODELFORGE_SFT_RUNTIME")
    data_dir = Path(os.environ.get("MODELFORGE_DATA_DIR") or Path.home() / ".modelforge").expanduser()
    installer = read_runtime_config(os.environ, data_dir)
    active = installer.active_runtime() if installer and not runtime else None
    selected = Path(runtime).expanduser() if runtime else active.path if active else None
    setup = load_training_setup(selected, data_dir=data_dir) if selected is not None else None
    runtime_apply = installer.service(active, use_managed=not runtime) if installer is not None else None
    return build_local_app(setup, data_dir=data_dir, runtime_apply=runtime_apply)


def build_local_app(
    setup: TrainingSetup | None, *, data_dir: Path | None = None, web_dist: Path | None = None,
    ssh_launch_preview: str | None = None, ssh_preparation: PreparationTransport | None = None,
    ssh_reads: ReadTransport | None = None,
    runtime_apply: RuntimeApplyService | None = None,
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
    playground_gate = Lock()
    prompt_playground = None
    if host is not None and setup is not None and setup.evaluation_command is not None:
        prompt_playground = PromptPlayground(
            ledger, Path(setup.evaluation_command[0]), Path(setup.evaluation_command[-1]).parent, playground_gate,
        )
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
        local_claim_gate=playground_gate if prompt_playground is not None else None,
    )
    deployment_exports = DeploymentExports(dataset_store.artifacts.root, ExportConfig(setup.command[0] if setup else None))
    recipe_setup = BrowserLocalRecipes(setup, data_dir) if setup is not None and setup.runtime_dir is not None else None
    if recipe_setup is not None:
        training.recipe_catalog = lambda: load_recipe_catalog(recipe_setup.setup.runtime_dir, data_dir)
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
            if runtime_apply is not None:
                await run_in_threadpool(runtime_apply.startup)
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
                    try:
                        await service.finish_pending()
                    finally:
                        try:
                            await run_in_threadpool(deployment_exports.close)
                        finally:
                            if runtime_apply is not None:
                                await run_in_threadpool(runtime_apply.shutdown)

    runtime_registry = RuntimeRegistry(legacy_sft_runtime=setup.runtime_dir if setup is not None else None)
    tabular_baselines = TabularBaselineStore(data_dir)
    scripted_runs = ScriptedRunService(data_dir, datasets=dataset_store, registry=runtime_registry)
    synthetic_jobs = SyntheticJobStore(data_dir)
    agent_secrets = AgentSecretStore(data_dir)
    agent_orchestrator = AgentOrchestrator(
        AgentStudioStore(data_dir),
        agent_secrets,
        datasets=dataset_store,
        experiments=experiments,
        data_dir=data_dir,
    )
    return create_app(web_dist, dataset_imports=service, jobs=jobs, training=training, experiments=experiments,
                      experiment_runner=experiment_runner, lifespan=lifespan, deployment_exports=deployment_exports,
                      ssh_enrollment_config=os.environ.get("MODELFORGE_SSH_ENROLLMENT"), local_recipes=recipe_setup,
                      prompt_playground=prompt_playground, runtime_apply=runtime_apply,
                      eval_intelligence=EvalIntelligenceStore(data_dir),
                      agent_orchestrator=agent_orchestrator, agent_secrets=agent_secrets,
                      runtime_registry=runtime_registry, tabular_baselines=tabular_baselines,
                      scripted_runs=scripted_runs, synthetic_jobs=synthetic_jobs,
                      compute=ComputeInventoryService(
                          data_dir, training, gpu_test_python=Path(setup.command[0]) if setup is not None and setup.command else None))
