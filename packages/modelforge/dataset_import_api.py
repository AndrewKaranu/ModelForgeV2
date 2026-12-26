"""HTTP contract for staging, reviewing, and publishing a dataset import."""

from collections.abc import AsyncIterable, Iterable
from typing import Annotated, Literal, Protocol

from fastapi import APIRouter, Depends, File, Form, Header, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.routing import APIRoute
from starlette.concurrency import run_in_threadpool
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, NonNegativeInt
from starlette.exceptions import HTTPException

from .dataset_contracts import (
    ColumnMapping,
    ConversationRow,
    DatasetFormat,
    DatasetManifest,
    DatasetSource,
    NonBlank,
    RejectedRow,
    RemoteSourceProvenance,
    Sha256Digest,
    SourceContainer,
    SplitRole,
    SplitSeed,
    ValidationSummary,
)
from .dataset_profiler import DatasetProfile
from .evaluation_contracts import CaseKind
from .training_contracts import DatasetVersionRef


ImportFormat = Literal["auto"] | DatasetFormat
RowFilter = Literal["all", "accepted", "rejected"]
NDJSON = "application/x-ndjson"


class _ApiModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class SourceInspection(_ApiModel):
    container: SourceContainer
    columns: tuple[str, ...]


HubDatasetId = Annotated[str, Field(
    max_length=193, pattern=r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,95}(/[A-Za-z0-9_][A-Za-z0-9_.-]{0,95})?$",
)]
HubRevision = Annotated[str, Field(max_length=96, pattern=r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")]
HubCommit = Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
HubSplit = Annotated[str, Field(min_length=1, max_length=128, pattern=r"^[^\p{Cc}]+$")]


class HuggingFaceDatasetRequest(_ApiModel):
    dataset_id: HubDatasetId
    revision: HubRevision = "main"


class HuggingFaceDataset(_ApiModel):
    dataset_id: HubDatasetId
    revision: HubCommit
    files: tuple[str, ...]
    files_truncated: bool


class HuggingFaceSampleRequest(HuggingFaceDatasetRequest):
    mode: Literal["sample"]
    config: HubSplit
    split: HubSplit
    offset: Annotated[int, Field(ge=0, le=1_000_000_000)]
    length: Annotated[int, Field(ge=1, le=100)]


class HuggingFaceFileRequest(HuggingFaceDatasetRequest):
    mode: Literal["file"]
    file_path: Annotated[NonBlank, Field(max_length=512)]


HuggingFaceImportRequest = Annotated[
    HuggingFaceSampleRequest | HuggingFaceFileRequest, Field(discriminator="mode"),
]


class KaggleSourceRequest(_ApiModel):
    dataset_id: Annotated[str, Field(min_length=1, max_length=256)]
    version: Annotated[int, Field(ge=1, le=2_147_483_647)]
    file_path: Annotated[str, Field(min_length=1, max_length=512)]


class PreparedRemoteSource(_ApiModel):
    source_id: NonBlank
    filename: NonBlank
    inspection: SourceInspection
    provenance: RemoteSourceProvenance
    expires_at: AwareDatetime


class ValidateRemoteSource(_ApiModel):
    format_hint: ImportFormat = "auto"
    mapping: ColumnMapping | None = None


class ImportPending(_ApiModel):
    import_id: NonBlank
    state: Literal["validating"]


class ImportReady(_ApiModel):
    import_id: NonBlank
    state: Literal["ready"]
    source: DatasetSource
    validation: ValidationSummary
    expires_at: AwareDatetime


class ImportFailure(_ApiModel):
    code: Literal[
        "empty_file", "unsupported_format", "ambiguous_format", "mixed_format",
        "file_unreadable", "validation_failed",
    ]
    message: NonBlank


class ImportFailed(_ApiModel):
    import_id: NonBlank
    state: Literal["failed"]
    error: ImportFailure


ImportStatus = Annotated[ImportPending | ImportReady | ImportFailed, Field(discriminator="state")]


class AcceptedPreviewRow(_ApiModel):
    status: Literal["accepted"]
    row: ConversationRow


class RejectedPreviewRow(_ApiModel):
    status: Literal["rejected"]
    row: RejectedRow


PreviewRow = Annotated[AcceptedPreviewRow | RejectedPreviewRow, Field(discriminator="status")]


class ImportRowsPage(_ApiModel):
    rows: tuple[PreviewRow, ...]
    next_offset: NonNegativeInt | None


class PublishImportRequest(_ApiModel):
    name: Annotated[NonBlank, Field(max_length=200)]
    allow_excluded_rows: bool = False


class DatasetListItem(_ApiModel):
    dataset_id: NonBlank
    name: NonBlank
    latest_version_id: NonBlank


class DatasetListPage(_ApiModel):
    datasets: tuple[DatasetListItem, ...]
    next_offset: NonNegativeInt | None


class DatasetVersionRowsPage(_ApiModel):
    rows: tuple[ConversationRow, ...]
    next_offset: NonNegativeInt | None


class SplitSettings(_ApiModel):
    seed: SplitSeed
    balance_test_kinds: bool = False


class PublishSplitRequest(SplitSettings):
    plan_sha256: Sha256Digest


class SplitKindCount(_ApiModel):
    kind: CaseKind | Literal["not_scoreable"]
    rows: NonNegativeInt


class SplitSummary(_ApiModel):
    role: SplitRole
    target_rows: NonNegativeInt
    rows: NonNegativeInt
    kinds: tuple[SplitKindCount, ...]


class DuplicateSummary(_ApiModel):
    """Exact duplicate conversations. Every copy stays in train, so validation and test rows are distinct."""

    groups: NonNegativeInt
    rows: NonNegativeInt


class SharedTurnSummary(_ApiModel):
    """Cohorts containing different conversations that share an exact assistant turn and context."""

    groups: NonNegativeInt
    rows: NonNegativeInt


class SplitFailure(_ApiModel):
    code: Literal["too_few_rows", "too_few_scoreable_rows", "already_split"]
    role: SplitRole | None = None
    message: NonBlank


class SplitPreview(_ApiModel):
    """The exact plan a publish request with the same settings commits. There's no plan when anything fails."""

    parent: DatasetVersionRef
    splitter_version: Literal[2]
    seed: SplitSeed
    balance_test_kinds: bool
    total_rows: NonNegativeInt
    scoreable_rows: NonNegativeInt
    held_out_eligible_rows: NonNegativeInt = Field(description="Scoreable rows in singleton cohorts, before assignment.")
    not_scoreable_rows: NonNegativeInt
    duplicates: DuplicateSummary
    shared_turns: SharedTurnSummary
    splits: tuple[SplitSummary, SplitSummary, SplitSummary]
    failures: tuple[SplitFailure, ...]
    plan_sha256: Sha256Digest | None


class SplitPublication(_ApiModel):
    plan_sha256: Sha256Digest
    train: DatasetVersionRef
    validation: DatasetVersionRef
    test: DatasetVersionRef


ImportConflictCode = Literal["import_not_ready", "exclusion_confirmation_required", "idempotency_conflict"]
ImportApiErrorCode = Literal[
    "invalid_request", "payload_too_large", "import_not_found", "import_expired",
    ImportConflictCode, "no_valid_rows", "dataset_version_not_found", "save_failed",
    "split_not_possible", "split_plan_changed", "split_publication_not_found", "provider_unavailable", "provider_rate_limited",
    "provider_access_denied", "provider_not_found", "provider_revision_mismatch",
]


class ImportApiError(_ApiModel):
    code: ImportApiErrorCode
    message: NonBlank


class ImportConflictError(_ApiModel):
    code: ImportConflictCode
    message: NonBlank


class PublishedImportError(_ApiModel):
    code: Literal["import_already_published"]
    message: NonBlank
    dataset_id: NonBlank
    version_id: NonBlank


PublishConflict = Annotated[ImportConflictError | PublishedImportError, Field(discriminator="code")]


ERROR_STATUS: dict[ImportApiErrorCode, int] = {
    "invalid_request": 422,
    "payload_too_large": 413,
    "import_not_found": 404,
    "import_expired": 410,
    "import_not_ready": 409,
    "exclusion_confirmation_required": 409,
    "no_valid_rows": 422,
    "idempotency_conflict": 409,
    "dataset_version_not_found": 404,
    "save_failed": 503,
    "split_not_possible": 422,
    "split_plan_changed": 409,
    "split_publication_not_found": 404,
    "provider_unavailable": 502,
    "provider_rate_limited": 429,
    "provider_access_denied": 403,
    "provider_not_found": 404,
    "provider_revision_mismatch": 409,
}


class DatasetImportError(Exception):
    def __init__(self, code: ImportApiErrorCode, message: str):
        super().__init__(message)
        self.body = ImportApiError(code=code, message=message)


class DatasetImportAlreadyPublished(Exception):
    def __init__(self, dataset_id: str, version_id: str):
        message = "This import is already published. Open the saved dataset version."
        super().__init__(message)
        self.body = PublishedImportError(
            code="import_already_published", message=message, dataset_id=dataset_id, version_id=version_id,
        )


class _ImportRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def typed_handler(request: Request):
            try:
                response = await handler(request)
            except DatasetImportError as error:
                response = JSONResponse(error.body.model_dump(), status_code=ERROR_STATUS[error.body.code])
            except RequestValidationError:
                error = ImportApiError(code="invalid_request", message="Check the request fields and try again")
                response = JSONResponse(error.model_dump(), status_code=422)
            except HTTPException as error:
                if error.status_code != 400:
                    raise
                body = ImportApiError(code="invalid_request", message="The upload request could not be read")
                response = JSONResponse(body.model_dump(), status_code=400)
            if self.operation_id == "recoverDatasetSplits":
                # Results depend on a request header and a pending commit may become visible,
                # so neither a match nor a missing receipt may be served from a cache.
                response.headers["Cache-Control"] = "no-store"
            return response

        return typed_handler


class DatasetImportService(Protocol):
    async def inspect_file(self, file: UploadFile) -> SourceInspection: ...

    async def prepare_remote_source(
        self, filename: str, payload: bytes, provenance: RemoteSourceProvenance,
    ) -> PreparedRemoteSource: ...

    async def validate_remote_source(
        self, source_id: str, request: ValidateRemoteSource,
    ) -> ImportPending: ...

    async def start_import(self, file: UploadFile, format_hint: ImportFormat | ColumnMapping) -> ImportPending: ...

    async def import_status(self, import_id: str) -> ImportStatus: ...

    async def import_rows(self, import_id: str, status: RowFilter, offset: int, limit: int) -> ImportRowsPage: ...

    async def rejection_report(self, import_id: str) -> AsyncIterable[bytes] | Iterable[bytes]: ...

    async def publish_import(
        self, import_id: str, request: PublishImportRequest, idempotency_key: str,
    ) -> DatasetManifest:
        """Replay a matching commit or raise DatasetImportAlreadyPublished for a fresh key."""
        ...

    async def list_datasets(self, offset: int, limit: int) -> DatasetListPage: ...

    async def dataset_version(self, dataset_id: str, version_id: str) -> DatasetManifest: ...

    async def dataset_version_ref(self, dataset_id: str, version_id: str) -> DatasetVersionRef: ...

    async def dataset_version_rows(
        self, dataset_id: str, version_id: str, offset: int, limit: int,
    ) -> DatasetVersionRowsPage: ...

    async def dataset_version_rejections(
        self, dataset_id: str, version_id: str,
    ) -> AsyncIterable[bytes] | Iterable[bytes]: ...

    async def profile_version(
        self, dataset_id: str, version_id: str, context_limit: int | None = 2048,
    ) -> DatasetProfile: ...

    async def preview_split(self, dataset_id: str, version_id: str, settings: SplitSettings) -> SplitPreview: ...

    async def publish_split(
        self, dataset_id: str, version_id: str, request: PublishSplitRequest, idempotency_key: str,
    ) -> SplitPublication:
        """Commit all three versions or none, and replay the same versions for a matching key."""
        ...

    async def recover_split(
        self, dataset_id: str, version_id: str, plan_sha256: str, idempotency_key: str,
    ) -> SplitPublication:
        """Return an already committed split; never plan or publish."""
        ...


def _service(request: Request) -> DatasetImportService:
    return request.app.state.dataset_imports


Service = Annotated[DatasetImportService, Depends(_service)]
Offset = Annotated[int, Query(ge=0)]
Limit = Annotated[int, Query(ge=1, le=100)]
AttemptKey = Annotated[str, Header(alias="Idempotency-Key", min_length=1, max_length=128, pattern=r"^[!-~]+$")]


def _errors(*statuses: int):
    return {status: {"model": ImportApiError} for status in statuses}


def _report_responses(*error_statuses: int):
    return {
        200: {
            "description": "UTF-8 JSON Lines attachment. Each line is a RejectedRow.",
            "content": {
                NDJSON: {
                    "schema": {"type": "string", "format": "binary"},
                    "x-ndjson-item-schema": {"$ref": "#/components/schemas/RejectedRow"},
                },
            },
        },
        **_errors(*error_statuses),
    }


def _report_response(rows: AsyncIterable[bytes] | Iterable[bytes]) -> StreamingResponse:
    return StreamingResponse(
        rows,
        media_type=NDJSON,
        headers={"Content-Disposition": 'attachment; filename="rejected-rows.jsonl"'},
    )


dataset_import_router = APIRouter(prefix="/api/datasets", route_class=_ImportRoute, tags=["datasets"])


@dataset_import_router.post(
    "/imports/inspect", responses=_errors(400, 413, 422), operation_id="inspectDatasetFile",
)
async def inspect_file(
    service: Service, file: Annotated[UploadFile, File(json_schema_extra={"format": "binary"})],
) -> SourceInspection:
    """Inspect a local upload for column mapping without staging or publishing it."""
    return await service.inspect_file(file)


@dataset_import_router.post(
    "/imports", status_code=202, responses=_errors(400, 413, 422, 503), operation_id="startDatasetImport",
)
async def start_import(
    service: Service,
    file: Annotated[UploadFile, File(json_schema_extra={"format": "binary"})],
    format_hint: Annotated[ImportFormat, Form()] = "auto",
    mapping: Annotated[str | None, Form(max_length=8192, description="ColumnMapping as JSON.")] = None,
) -> ImportPending:
    if mapping is None:
        return await service.start_import(file, format_hint)
    if format_hint != "auto":
        raise DatasetImportError("invalid_request", "Choose either automatic column mapping or a fixed JSONL format.")
    try:
        plan = ColumnMapping.model_validate_json(mapping)
    except ValueError:
        raise DatasetImportError("invalid_request", "Map messages or choose distinct user and assistant columns.") from None
    return await service.start_import(file, plan)


@dataset_import_router.post(
    "/imports/hugging-face/info", responses=_errors(403, 404, 409, 413, 422, 429, 502),
    operation_id="getHuggingFaceDataset",
)
async def hugging_face_info(request: HuggingFaceDatasetRequest) -> HuggingFaceDataset:
    from .hugging_face_datasets import dataset_info

    return await run_in_threadpool(dataset_info, request)


@dataset_import_router.post(
    "/imports/hugging-face", status_code=201, responses=_errors(403, 404, 409, 413, 422, 429, 502, 503),
    operation_id="prepareHuggingFaceImport",
)
async def prepare_hugging_face_import(request: HuggingFaceImportRequest, service: Service) -> PreparedRemoteSource:
    from .hugging_face_datasets import download_source

    filename, payload, provenance = await run_in_threadpool(download_source, request)
    return await service.prepare_remote_source(filename, payload, provenance)


@dataset_import_router.post(
    "/imports/kaggle", status_code=201, responses=_errors(403, 404, 413, 422, 429, 502, 503),
    operation_id="prepareKaggleDatasetSource",
)
async def prepare_kaggle_import(request: KaggleSourceRequest, service: Service) -> PreparedRemoteSource:
    from .kaggle_source import download_source

    filename, payload, provenance = await run_in_threadpool(
        download_source, request.dataset_id, request.version, request.file_path,
    )
    return await service.prepare_remote_source(filename, payload, provenance)


@dataset_import_router.post(
    "/imports/remote/{source_id}/validate", status_code=202, responses=_errors(404, 410, 422, 503),
    operation_id="validateRemoteDatasetSource",
)
async def validate_remote_source(source_id: str, request: ValidateRemoteSource, service: Service) -> ImportPending:
    return await service.validate_remote_source(source_id, request)


@dataset_import_router.get("/imports/{import_id}", responses=_errors(404, 410, 422), operation_id="getDatasetImport")
async def import_status(import_id: str, service: Service) -> ImportStatus:
    return await service.import_status(import_id)


@dataset_import_router.get(
    "/imports/{import_id}/rows", responses=_errors(404, 409, 410, 422), operation_id="listImportRows",
)
async def import_rows(
    import_id: str, service: Service, status: RowFilter = "all", offset: Offset = 0, limit: Limit = 50,
) -> ImportRowsPage:
    return await service.import_rows(import_id, status, offset, limit)


@dataset_import_router.get(
    "/imports/{import_id}/rejections",
    response_class=StreamingResponse,
    responses=_report_responses(404, 409, 410, 422),
    operation_id="downloadImportRejections",
)
async def rejection_report(import_id: str, service: Service) -> StreamingResponse:
    return _report_response(await service.rejection_report(import_id))


@dataset_import_router.post(
    "/imports/{import_id}/publish", status_code=201, response_model=DatasetManifest,
    responses={**_errors(404, 410, 422, 503), 409: {"model": PublishConflict}},
    operation_id="publishDatasetImport",
)
async def publish_import(
    import_id: str, request: PublishImportRequest, idempotency_key: AttemptKey, service: Service,
) -> DatasetManifest | JSONResponse:
    try:
        return await service.publish_import(import_id, request, idempotency_key)
    except DatasetImportAlreadyPublished as error:
        return JSONResponse(error.body.model_dump(), status_code=409)


@dataset_import_router.get("", responses=_errors(422), operation_id="listDatasets")
async def list_datasets(service: Service, offset: Offset = 0, limit: Limit = 50) -> DatasetListPage:
    return await service.list_datasets(offset, limit)


@dataset_import_router.get(
    "/{dataset_id}/versions/{version_id}", responses=_errors(404, 422), operation_id="getDatasetVersion",
)
async def dataset_version(dataset_id: str, version_id: str, service: Service) -> DatasetManifest:
    return await service.dataset_version(dataset_id, version_id)


@dataset_import_router.get(
    "/{dataset_id}/versions/{version_id}/ref", responses=_errors(404, 422), operation_id="getDatasetVersionRef",
)
async def dataset_version_ref(dataset_id: str, version_id: str, service: Service) -> DatasetVersionRef:
    """Return the exact reference to use for this version in a training request."""
    return await service.dataset_version_ref(dataset_id, version_id)


@dataset_import_router.get(
    "/{dataset_id}/versions/{version_id}/rows", responses=_errors(404, 422), operation_id="listDatasetVersionRows",
)
async def dataset_version_rows(
    dataset_id: str, version_id: str, service: Service, offset: Offset = 0, limit: Limit = 50,
) -> DatasetVersionRowsPage:
    return await service.dataset_version_rows(dataset_id, version_id, offset, limit)


@dataset_import_router.get(
    "/{dataset_id}/versions/{version_id}/rejections",
    response_class=StreamingResponse,
    responses=_report_responses(404, 422),
    operation_id="downloadDatasetVersionRejections",
)
async def dataset_version_rejections(dataset_id: str, version_id: str, service: Service) -> StreamingResponse:
    return _report_response(await service.dataset_version_rejections(dataset_id, version_id))


@dataset_import_router.get(
    "/{dataset_id}/versions/{version_id}/profile", responses=_errors(404, 422, 503),
    operation_id="getDatasetVersionProfile",
)
async def dataset_version_profile(
    dataset_id: str,
    version_id: str,
    service: Service,
    context_limit: Annotated[int | None, Query(ge=128, le=131072)] = 2048,
) -> DatasetProfile:
    """Compute a deterministic Data Doctor profile for a saved dataset version."""
    return await service.profile_version(dataset_id, version_id, context_limit)


@dataset_import_router.post(
    "/{dataset_id}/versions/{version_id}/splits/preview", responses=_errors(404, 422, 503),
    operation_id="previewDatasetSplits",
)
async def preview_split(dataset_id: str, version_id: str, settings: SplitSettings, service: Service) -> SplitPreview:
    """Plan train, validation, and test splits without saving anything."""
    return await service.preview_split(dataset_id, version_id, settings)


@dataset_import_router.post(
    "/{dataset_id}/versions/{version_id}/splits", status_code=201, responses=_errors(404, 409, 422, 503),
    operation_id="publishDatasetSplits",
)
async def publish_split(
    dataset_id: str, version_id: str, request: PublishSplitRequest, idempotency_key: AttemptKey, service: Service,
) -> SplitPublication:
    """Save the previewed plan as three new datasets, each with one version."""
    return await service.publish_split(dataset_id, version_id, request, idempotency_key)


@dataset_import_router.get(
    "/{dataset_id}/versions/{version_id}/splits/saved/{plan_sha256}",
    responses=_errors(404, 409, 422, 503), operation_id="recoverDatasetSplits",
)
async def recover_split(
    dataset_id: str, version_id: str, plan_sha256: Sha256Digest, idempotency_key: AttemptKey, service: Service,
) -> SplitPublication:
    """Find the original saved group after a lost response, without writing a new one."""
    return await service.recover_split(dataset_id, version_id, plan_sha256, idempotency_key)
