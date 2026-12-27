"""FastAPI routes for Milestone 2 Pluggable Runtimes, Engine Recommendations, and Tabular ML Baselines."""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import NonNegativeInt, ValidationError
from starlette.concurrency import run_in_threadpool

from .dataset_contracts import ConversationRow, NonBlank, _Contract
from .dataset_store import DatasetStore
from .runtime_registry import (
    EngineRecommendation,
    RuntimeCatalogResponse,
    RuntimeRegistry,
    TrainingMethod,
    recommend_engine,
)
from .tabular_baseline import (
    TabularBaselineReport,
    TabularBaselineRequest,
    TabularBaselineStore,
    run_tabular_baseline,
)
from .training_contracts import DatasetVersionRef

_LOGGER = logging.getLogger(__name__)


class RuntimeApiError(_Contract):
    code: NonBlank
    message: NonBlank


class RecommendEngineRequest(_Contract):
    method: TrainingMethod = "sft"
    dataset_rows: NonNegativeInt = 0
    has_gpu: bool = True
    require_dense_export: bool = False
    num_gpus: NonNegativeInt = 1


class TabularBaselineListResponse(_Contract):
    baselines: tuple[TabularBaselineReport, ...]


class _RuntimeRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def typed_handler(request: Request):
            try:
                return await handler(request)
            except ValueError as exc:
                return JSONResponse(
                    RuntimeApiError(code="invalid_request", message=str(exc)).model_dump(mode="json"),
                    status_code=422,
                )
            except (OSError, ValidationError) as exc:
                _LOGGER.warning("Runtime API storage error (%s)", type(exc).__name__)
                return JSONResponse(
                    RuntimeApiError(code="storage_error", message="Runtime storage could not be accessed.").model_dump(mode="json"),
                    status_code=503,
                )

        return typed_handler


def _registry(request: Request) -> RuntimeRegistry:
    return request.app.state.runtime_registry


def _tabular_store(request: Request) -> TabularBaselineStore:
    return request.app.state.tabular_baselines


def _datasets(request: Request) -> DatasetStore:
    return request.app.state.training.datasets


Registry = Annotated[RuntimeRegistry, Depends(_registry)]
TabularStore = Annotated[TabularBaselineStore, Depends(_tabular_store)]
Datasets = Annotated[DatasetStore, Depends(_datasets)]

runtime_router = APIRouter(route_class=_RuntimeRoute, tags=["runtimes"])


def _read_rows(datasets: DatasetStore, ref: DatasetVersionRef) -> list[ConversationRow]:
    pinned = datasets.get_version_ref(ref.dataset_id, ref.version_id)
    if pinned is None or pinned != ref.manifest:
        raise ValueError("This pinned dataset version is not saved on this controller.")
    manifest = datasets.read_manifest(pinned)
    rows: list[ConversationRow] = []
    for shard in manifest.shards:
        with datasets.artifacts.open(shard.artifact) as stream:
            for line in stream:
                rows.append(ConversationRow.model_validate_json(line))
    return rows


@runtime_router.get("/api/runtimes", operation_id="listRuntimes")
async def list_runtimes(registry: Registry) -> RuntimeCatalogResponse:
    def _load() -> RuntimeCatalogResponse:
        registry.refresh()
        return registry.catalog()

    return await run_in_threadpool(_load)


@runtime_router.get("/api/runtimes/recommend", operation_id="recommendRuntime")
async def recommend_runtime_route(
    registry: Registry,
    method: Annotated[TrainingMethod, Query()] = "sft",
    dataset_rows: Annotated[int, Query(ge=0)] = 0,
    has_gpu: Annotated[bool, Query()] = True,
    require_dense_export: Annotated[bool, Query()] = False,
    num_gpus: Annotated[int, Query(ge=1)] = 1,
) -> EngineRecommendation:
    def _rec() -> EngineRecommendation:
        installed = {s.manifest.engine_id: s.usable for s in registry.statuses()}
        return recommend_engine(
            method=method,
            dataset_rows=dataset_rows,
            has_gpu=has_gpu,
            require_dense_export=require_dense_export,
            num_gpus=max(1, num_gpus),
            installed_engines=installed,
        )

    return await run_in_threadpool(_rec)


@runtime_router.get("/api/runtimes/tabular-ml/baselines", operation_id="listTabularBaselines")
async def list_tabular_baselines(
    store: TabularStore,
    experiment_revision_id: Annotated[str | None, Query()] = None,
) -> TabularBaselineListResponse:
    return TabularBaselineListResponse(baselines=await run_in_threadpool(store.list, experiment_revision_id))


@runtime_router.post("/api/runtimes/tabular-ml/run", status_code=201, operation_id="runTabularBaseline")
async def run_tabular_baseline_route(
    body: TabularBaselineRequest,
    registry: Registry,
    store: TabularStore,
    datasets: Datasets,
) -> TabularBaselineReport:
    def _run() -> TabularBaselineReport:
        train_rows = _read_rows(datasets, body.train_dataset)
        test_rows = _read_rows(datasets, body.test_suite)
        report = run_tabular_baseline(
            body,
            train_rows,
            test_rows,
            data_dir=store.data_dir,
            registry=registry,
        )
        store.save(report)
        return report

    return await run_in_threadpool(_run)
