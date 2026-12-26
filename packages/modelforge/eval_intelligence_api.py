"""FastAPI routes for Milestone 3 Evaluation Intelligence:
- Expanded deterministic metrics (Classification Macro-F1 / Confusion Matrix & JSON Field Accuracy)
- Persistent Blind Review ballot sync
- Opt-in position-swapped Calibrated Rubric Judge
- Automated Prompt Optimization (APO) stage
- Public Regression Canary diagnostics & experiment toggles
"""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from .apo_jobs import ApoRunReport, ApoRunRequest, run_apo_optimization
from .artifact_store import ArtifactIntegrityError
from .blind_review_store import (
    BlindVoteRequest,
    BlindVotesResponse,
    EvalIntelligenceStore,
    SavedBlindVote,
)
from .canary_diagnostics import (
    CanaryDiagnosticRecord,
    CanaryImportRequest,
    CanaryPreferenceRequest,
    CanaryPreferenceResponse,
    CanaryStatus,
    inspect_canary_status,
    validate_and_build_canary_record,
)
from .cpu_jobs import CpuJobCoordinator
from .dataset_contracts import ConversationRow, NonBlank, _Contract
from .dataset_store import DatasetStore
from .eval_advanced_metrics import ComparisonAdvancedMetrics, compare_advanced_metrics
from .evaluation_contracts import EvalReport
from .experiments import ExperimentService
from .job_ledger import JobError
from .rubric_judge import RubricJudgeReport, RubricJudgeRequest, run_rubric_judge
from .training_contracts import DatasetVersionRef

_LOGGER = logging.getLogger(__name__)


class EvalIntelligenceError(_Contract):
    code: NonBlank
    message: NonBlank


class RubricJudgeListResponse(_Contract):
    reports: tuple[RubricJudgeReport, ...]


class ApoListResponse(_Contract):
    runs: tuple[ApoRunReport, ...]


class CanaryListResponse(_Contract):
    records: tuple[CanaryDiagnosticRecord, ...]
    preference_enabled: bool | None = None


class _EvalIntelRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def typed_handler(request: Request):
            try:
                return await handler(request)
            except ValueError as error:
                body = EvalIntelligenceError(code="invalid_request", message=str(error))
                return JSONResponse(body.model_dump(mode="json"), status_code=422)
            except JobError as error:
                status = 404 if "not_found" in error.code else 409
                body = EvalIntelligenceError(code=error.code, message=str(error))
                return JSONResponse(body.model_dump(mode="json"), status_code=status)
            except (ArtifactIntegrityError, OSError, ValidationError) as error:
                _LOGGER.warning("Evaluation intelligence storage error (%s)", type(error).__name__)
                body = EvalIntelligenceError(code="storage_unavailable", message="Evaluation storage could not be read.")
                return JSONResponse(body.model_dump(mode="json"), status_code=503)

        return typed_handler


def _store(request: Request) -> EvalIntelligenceStore:
    return request.app.state.eval_intelligence


def _coordinator(request: Request) -> CpuJobCoordinator:
    return request.app.state.job_coordinator


def _datasets(request: Request) -> DatasetStore:
    return request.app.state.training.datasets


def _experiments(request: Request) -> ExperimentService | None:
    return getattr(request.app.state, "experiments", None)


IntelStore = Annotated[EvalIntelligenceStore, Depends(_store)]
Coordinator = Annotated[CpuJobCoordinator, Depends(_coordinator)]
Datasets = Annotated[DatasetStore, Depends(_datasets)]
Experiments = Annotated[ExperimentService | None, Depends(_experiments)]


eval_intelligence_router = APIRouter(route_class=_EvalIntelRoute, tags=["evaluation-intelligence"])


def _load_eval_report(coordinator: CpuJobCoordinator, run_id: str) -> EvalReport:
    artifact = coordinator.ledger.artifact(run_id)
    if not isinstance(artifact, EvalReport):
        raise JobError("artifact_not_found", "This run does not have a saved evaluation report.")
    return artifact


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


# ==================== #20 Advanced Metrics ====================


@eval_intelligence_router.get(
    "/api/evaluations/compare/{base_run_id}/{tuned_run_id}/metrics",
    operation_id="getComparisonMetrics",
)
async def get_comparison_metrics(
    base_run_id: str, tuned_run_id: str, coordinator: Coordinator, datasets: Datasets,
) -> ComparisonAdvancedMetrics:
    def _compute() -> ComparisonAdvancedMetrics:
        base = _load_eval_report(coordinator, base_run_id)
        tuned = _load_eval_report(coordinator, tuned_run_id)
        rows = _read_version_rows(datasets, base.protocol.suite)
        return compare_advanced_metrics(base, tuned, {row.row_id: row for row in rows})

    return await run_in_threadpool(_compute)


# ==================== #20 Persistent Blind Review Votes ====================


@eval_intelligence_router.get("/api/evaluations/blind-votes", operation_id="listBlindVotes")
async def list_blind_votes(
    store: IntelStore,
    base_run_id: Annotated[str, Query(min_length=1)],
    tuned_run_id: Annotated[str, Query(min_length=1)],
) -> BlindVotesResponse:
    return await run_in_threadpool(store.list_blind_votes, base_run_id, tuned_run_id)


@eval_intelligence_router.post("/api/evaluations/blind-votes", status_code=201, operation_id="saveBlindVote")
async def save_blind_vote(body: BlindVoteRequest, store: IntelStore) -> SavedBlindVote:
    return await run_in_threadpool(store.save_blind_vote, body)


# ==================== #20 Calibrated Position-Swapped Rubric Judge ====================


@eval_intelligence_router.get(
    "/api/evaluations/judge/{base_run_id}/{tuned_run_id}",
    operation_id="listRubricJudgments",
)
async def list_rubric_judgments(base_run_id: str, tuned_run_id: str, store: IntelStore) -> RubricJudgeListResponse:
    raw = await run_in_threadpool(store.list_rubric_judgments, base_run_id, tuned_run_id)
    return RubricJudgeListResponse(reports=tuple(RubricJudgeReport.model_validate_json(item) for item in raw))


@eval_intelligence_router.post("/api/evaluations/judge", status_code=201, operation_id="runRubricJudge")
async def create_rubric_judgment(
    body: RubricJudgeRequest, store: IntelStore, coordinator: Coordinator, datasets: Datasets,
) -> RubricJudgeReport:
    def _run() -> RubricJudgeReport:
        base = _load_eval_report(coordinator, body.base_run_id)
        tuned = _load_eval_report(coordinator, body.tuned_run_id)
        rows = _read_version_rows(datasets, base.protocol.suite)
        votes = store.list_blind_votes(body.base_run_id, body.tuned_run_id).votes
        report = run_rubric_judge(body, base, tuned, {row.row_id: row for row in rows}, human_votes=votes)
        store.save_rubric_judgment(
            report.judge_run_id,
            report.base_run_id,
            report.tuned_run_id,
            report.rubric_id,
            report.created_at.isoformat(),
            report.model_dump_json(),
        )
        return report

    return await run_in_threadpool(_run)


# ==================== #21 Automated Prompt Optimization (APO) ====================


@eval_intelligence_router.get("/api/apo", operation_id="listApoRuns")
async def list_apo_runs(
    store: IntelStore,
    experiment_revision_id: Annotated[str | None, Query()] = None,
) -> ApoListResponse:
    raw = await run_in_threadpool(store.list_apo_runs, experiment_revision_id)
    return ApoListResponse(runs=tuple(ApoRunReport.model_validate_json(item) for item in raw))


@eval_intelligence_router.get("/api/apo/{apo_id}", operation_id="getApoRun")
async def get_apo_run(apo_id: str, store: IntelStore) -> ApoRunReport:
    raw = await run_in_threadpool(store.get_apo_run, apo_id)
    if raw is None:
        raise JobError("artifact_not_found", "This APO optimization run was not found.")
    return ApoRunReport.model_validate_json(raw)


@eval_intelligence_router.post("/api/apo", status_code=201, operation_id="runApoOptimization")
async def create_apo_run(
    body: ApoRunRequest, store: IntelStore, datasets: Datasets, experiments: Experiments,
) -> ApoRunReport:
    def _run() -> ApoRunReport:
        val_rows = _read_version_rows(datasets, body.validation_dataset)
        test_rows = _read_version_rows(datasets, body.test_suite)
        tuned_correct: int | None = None
        if body.experiment_revision_id and experiments is not None:
            try:
                suites = experiments.compare(body.experiment_revision_id)
                matching = next(
                    (s for s in suites if s.suite == body.test_suite and s.status == "comparable" and s.comparison),
                    None,
                )
                if matching is not None and matching.comparison is not None:
                    overall = next((c for c in matching.comparison.counts if c.kind == "overall"), None)
                    if overall is not None:
                        tuned_correct = overall.paired_tuned_correct
            except JobError:
                pass
        report = run_apo_optimization(body, val_rows, test_rows, tuned_adapter_correct=tuned_correct)
        store.save_apo_run(
            report.apo_id,
            report.experiment_revision_id,
            report.created_at.isoformat(),
            report.model_dump_json(),
        )
        return report

    return await run_in_threadpool(_run)


# ==================== #22 Public Regression Canaries ====================


@eval_intelligence_router.get("/api/canaries/status", operation_id="getCanaryStatus")
async def get_canary_status() -> CanaryStatus:
    return await run_in_threadpool(inspect_canary_status)


@eval_intelligence_router.get("/api/canaries/records", operation_id="listCanaryRecords")
async def list_canary_records(
    store: IntelStore,
    revision_id: Annotated[str | None, Query()] = None,
    adapter_run_id: Annotated[str | None, Query()] = None,
) -> CanaryListResponse:
    def _load() -> CanaryListResponse:
        raw = store.list_canary_records(revision_id=revision_id, adapter_run_id=adapter_run_id)
        pref = store.get_canary_preference(revision_id) if revision_id else None
        return CanaryListResponse(
            records=tuple(CanaryDiagnosticRecord.model_validate_json(item) for item in raw),
            preference_enabled=pref,
        )

    return await run_in_threadpool(_load)


@eval_intelligence_router.post("/api/canaries/import", status_code=201, operation_id="importCanaryReport")
async def import_canary_report(body: CanaryImportRequest, store: IntelStore) -> CanaryDiagnosticRecord:
    def _save() -> CanaryDiagnosticRecord:
        record = validate_and_build_canary_record(body)
        store.save_canary_record(
            record.record_id,
            record.revision_id,
            record.adapter_run_id,
            record.created_at.isoformat(),
            record.model_dump_json(),
        )
        return record

    return await run_in_threadpool(_save)


@eval_intelligence_router.post("/api/canaries/preferences", operation_id="setExperimentCanaryPreference")
async def set_canary_preference(body: CanaryPreferenceRequest, store: IntelStore) -> CanaryPreferenceResponse:
    enabled = await run_in_threadpool(store.set_canary_preference, body.revision_id, body.enabled)
    return CanaryPreferenceResponse(revision_id=body.revision_id, enabled=enabled)
