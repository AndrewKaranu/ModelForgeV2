"""FastAPI routes for Milestone 6:
- Failure-Driven Synthetic Data Factory V2 with zero-leakage quarantine (#8)
- Deterministic Axolotl YAML Config Compiler (#14)
- Deterministic verl HybridFlow GRPO/RLVR Spec Compiler (#14)
"""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from .agent_bus.secrets import AgentSecretStore
from .artifact_store import ArtifactIntegrityError
from .axolotl_compiler import AxolotlCompileRequest, CompiledAxolotlConfig, compile_axolotl_config
from .cpu_jobs import CpuJobCoordinator
from .dataset_contracts import ConversationRow, NonBlank, _Contract
from .dataset_store import DatasetStore
from .evaluation_contracts import EvalReport
from .failure_synthesis import (
    FailureSynthesisRequest,
    SyntheticJobReport,
    SyntheticJobStore,
    synthesize_failure_dataset,
)
from .job_ledger import JobError
from .openrouter_adapter import SpendLimitExceededError
from .training_contracts import DatasetVersionRef
from .verl_contracts import CompiledVerlSpec, VerlGrpoRequest, compile_verl_spec

_LOGGER = logging.getLogger(__name__)


class SyntheticApiError(_Contract):
    code: NonBlank
    message: NonBlank


class SyntheticJobsResponse(_Contract):
    jobs: tuple[SyntheticJobReport, ...]


class _SyntheticRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def typed_handler(request: Request):
            try:
                return await handler(request)
            except SpendLimitExceededError as error:
                body = SyntheticApiError(code="spend_limit_exceeded", message=str(error))
                return JSONResponse(body.model_dump(mode="json"), status_code=422)
            except ValueError as error:
                body = SyntheticApiError(code="invalid_request", message=str(error))
                return JSONResponse(body.model_dump(mode="json"), status_code=422)
            except JobError as error:
                status = 404 if "not_found" in error.code else 409
                body = SyntheticApiError(code=error.code, message=str(error))
                return JSONResponse(body.model_dump(mode="json"), status_code=status)
            except (ArtifactIntegrityError, OSError, ValidationError) as error:
                _LOGGER.warning("Synthetic factory storage error (%s)", type(error).__name__)
                body = SyntheticApiError(code="storage_unavailable", message="Synthetic storage could not be read.")
                return JSONResponse(body.model_dump(mode="json"), status_code=503)

        return typed_handler


def _store(request: Request) -> SyntheticJobStore:
    return request.app.state.synthetic_jobs


def _datasets(request: Request) -> DatasetStore:
    training = getattr(request.app.state, "training", None)
    if training is not None:
        return training.datasets
    return request.app.state.dataset_imports.store


def _coordinator(request: Request) -> CpuJobCoordinator | None:
    return getattr(request.app.state, "job_coordinator", None)


def _secrets(request: Request) -> AgentSecretStore | None:
    return getattr(request.app.state, "agent_secrets", None)


SynthStore = Annotated[SyntheticJobStore, Depends(_store)]
Datasets = Annotated[DatasetStore, Depends(_datasets)]
OptCoordinator = Annotated[CpuJobCoordinator | None, Depends(_coordinator)]
OptSecrets = Annotated[AgentSecretStore | None, Depends(_secrets)]

synthetic_router = APIRouter(route_class=_SyntheticRoute, tags=["synthetic-and-scale"])


def _read_version_rows(datasets: DatasetStore, ref: DatasetVersionRef) -> list[ConversationRow]:
    pinned = datasets.get_version_ref(ref.dataset_id, ref.version_id)
    if pinned is None or pinned != ref.manifest:
        raise JobError("artifact_not_found", "This pinned dataset version is not saved on this controller.")
    manifest = datasets.read_manifest(pinned)
    rows: list[ConversationRow] = []
    for shard in manifest.shards:
        with datasets.artifacts.open(shard.artifact) as stream:
            for line in stream:
                rows.append(ConversationRow.model_validate_json(line))
    return rows


@synthetic_router.get("/api/synthetic/jobs", operation_id="listSyntheticJobs")
async def list_synthetic_jobs(store: SynthStore) -> SyntheticJobsResponse:
    jobs = await run_in_threadpool(store.list)
    return SyntheticJobsResponse(jobs=jobs)


@synthetic_router.post(
    "/api/synthetic/failure-batch",
    status_code=201,
    operation_id="synthesizeFailureBatch",
)
async def synthesize_failure_batch(
    body: FailureSynthesisRequest,
    store: SynthStore,
    datasets: Datasets,
    coordinator: OptCoordinator,
    secrets: OptSecrets,
) -> SyntheticJobReport:
    def _run() -> SyntheticJobReport:
        parent_train = _read_version_rows(datasets, body.parent_train_dataset) if body.parent_train_dataset else []
        protected_val = (
            _read_version_rows(datasets, body.protected_validation_dataset)
            if body.protected_validation_dataset
            else []
        )
        protected_test: list[ConversationRow] = (
            _read_version_rows(datasets, body.protected_test_suite)
            if body.protected_test_suite
            else []
        )
        # Automatically quarantine against the held-out evaluation suite of the compared runs!
        if coordinator is not None:
            seen_suites: set[tuple[str, str]] = set()
            for run_id in (body.base_run_id, body.tuned_run_id):
                if not run_id:
                    continue
                try:
                    artifact = coordinator.ledger.artifact(run_id)
                except JobError:
                    continue
                if isinstance(artifact, EvalReport):
                    suite_ref = artifact.protocol.suite
                    key = (suite_ref.dataset_id, suite_ref.version_id)
                    if key not in seen_suites:
                        seen_suites.add(key)
                        try:
                            protected_test.extend(_read_version_rows(datasets, suite_ref))
                        except JobError:
                            pass

        report = synthesize_failure_dataset(
            body,
            datasets=datasets,
            secret_store=secrets,
            parent_train_rows=parent_train,
            protected_val_rows=protected_val,
            protected_test_rows=protected_test,
        )
        store.save(report)
        return report

    return await run_in_threadpool(_run)


@synthetic_router.post("/api/runtimes/axolotl/compile", operation_id="compileAxolotlConfig")
async def compile_axolotl_route(body: AxolotlCompileRequest) -> CompiledAxolotlConfig:
    return compile_axolotl_config(body)


@synthetic_router.post("/api/runtimes/verl/compile", operation_id="compileVerlGrpoSpec")
async def compile_verl_route(body: VerlGrpoRequest) -> CompiledVerlSpec:
    return compile_verl_spec(body)
