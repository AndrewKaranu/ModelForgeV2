"""Filesystem and SQLite implementation of the dataset import API."""

import asyncio
import heapq
import logging
import os
import sqlite3
import sys
from io import BytesIO
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import ExitStack, closing
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from itertools import islice
from tempfile import TemporaryFile
from uuid import uuid4

from fastapi import UploadFile
from pydantic import TypeAdapter, ValidationError
from starlette.concurrency import run_in_threadpool

from .artifact_store import ArtifactIntegrityError
from .dataset_contracts import (
    SPLIT_ROLES,
    ArtifactRef,
    ColumnMapping,
    ConversationRow,
    DatasetManifest,
    DatasetShard,
    RejectedRow,
    RemoteSourceProvenance,
    SplitDerivation,
    SplitMember,
    SplitParent,
    SplitRole,
    ValidationSummary,
)
from .dataset_import_api import (
    AcceptedPreviewRow,
    DatasetImportAlreadyPublished,
    DatasetImportError,
    DatasetListItem,
    DatasetListPage,
    DatasetVersionRowsPage,
    ImportFailed,
    ImportFailure,
    ImportFormat,
    ImportPending,
    ImportReady,
    ImportRowsPage,
    ImportStatus,
    PreparedRemoteSource,
    PublishImportRequest,
    PublishSplitRequest,
    RejectedPreviewRow,
    RowFilter,
    SourceInspection,
    SplitPreview,
    SplitPublication,
    SplitSettings,
    ValidateRemoteSource,
)
from .dataset_intake import inspect_source
from .dataset_jsonl import ParsedDataset, validate_jsonl
from .dataset_splits import SPLITTER_VERSION, SplitPlan, plan_split
from .dataset_store import DatasetStore, DatasetVersionConflict, InvalidDatasetArtifact
from .training_contracts import DatasetVersionRef, _canonical_sha256


MAX_UPLOAD_BYTES = 64 * 1024 * 1024
_STORAGE_ERRORS = (sqlite3.Error, OSError, ArtifactIntegrityError, ValidationError)
_VALIDATION_RESULT = TypeAdapter(ParsedDataset | ImportFailure)
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class _StagedImport:
    filename: str
    hint: ImportFormat | ColumnMapping
    source: ArtifactRef
    expires_at: datetime
    result: ParsedDataset | ImportFailure | None
    provenance: RemoteSourceProvenance | None


def _split_id(kind: str, parent: DatasetVersionRef, key: str, role: SplitRole) -> str:
    return _canonical_sha256(["modelforge.split.v1", kind, parent.dataset_id, parent.version_id, key, role])[:32]


class _Replay(Exception):
    def __init__(self, version: tuple[str, str]):
        self.version = version


class LocalDatasetImportService:
    def __init__(
        self,
        store: DatasetStore,
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        ttl: timedelta = timedelta(days=1),
        max_upload_bytes: int = MAX_UPLOAD_BYTES,
    ):
        self.store = store
        self.clock = clock
        self.ttl = ttl
        self.max_upload_bytes = max_upload_bytes
        self._jobs: dict[str, asyncio.Task] = {}

    async def resume_pending(self) -> None:
        for import_id in await run_in_threadpool(self._pending_ids):
            self._schedule(import_id)

    async def finish_pending(self) -> None:
        await asyncio.gather(*tuple(self._jobs.values()))

    def _pending_ids(self) -> list[str]:
        with self.store.connection() as connection:
            return [row[0] for row in connection.execute("""
                SELECT import_id FROM dataset_imports
                WHERE result_json IS NULL AND expires_at > ?
            """, (self.clock().astimezone(UTC).isoformat(timespec="microseconds"),))]

    def _schedule(self, import_id: str) -> None:
        if import_id not in self._jobs:
            task = asyncio.create_task(self._validate(import_id))
            self._jobs[import_id] = task
            task.add_done_callback(lambda _: self._jobs.pop(import_id, None))

    async def _validate(self, import_id: str) -> None:
        try:
            await run_in_threadpool(self._complete_validation, import_id)
        except _STORAGE_ERRORS as error:
            _LOGGER.warning("Could not persist import validation state (%s)", type(error).__name__)

    async def inspect_file(self, file: UploadFile) -> SourceInspection:
        return await run_in_threadpool(inspect_source, file.file, self.max_upload_bytes, file.filename)

    async def prepare_remote_source(
        self, filename: str, payload: bytes, provenance: RemoteSourceProvenance,
    ) -> PreparedRemoteSource:
        try:
            return await run_in_threadpool(self._prepare_remote_source, filename, payload, provenance)
        except _STORAGE_ERRORS as error:
            _LOGGER.warning("Could not stage a hosted dataset (%s)", type(error).__name__)
            raise DatasetImportError("save_failed", "The hosted source could not be saved for review. Check local storage.") from None

    async def prepare_remote_file(self, download) -> PreparedRemoteSource:
        from .hosted_jsonl import DiskBudgetWriter, MAX_BYTES, SLOTS, check_lines

        def stage():
            if not SLOTS.acquire(blocking=False):
                raise DatasetImportError("provider_rate_limited", "Other large dataset imports are running. Try again shortly.")
            try:
                with TemporaryFile(dir=self.store.artifacts.staging) as stream:
                    filename, provenance = download(DiskBudgetWriter(stream, self.store.artifacts.staging))
                    check_lines(stream)
                    return self._stage_seekable(filename, stream, provenance, MAX_BYTES)
            finally:
                SLOTS.release()

        try:
            return await run_in_threadpool(stage)
        except _STORAGE_ERRORS as error:
            _LOGGER.warning("Could not stage a hosted dataset (%s)", type(error).__name__)
            raise DatasetImportError("save_failed", "Check free space on the ModelForge host and retry.") from None

    def _prepare_remote_source(
        self, filename: str, payload: bytes, provenance: RemoteSourceProvenance,
    ) -> PreparedRemoteSource:
        with BytesIO(payload) as stream:
            return self._stage_seekable(filename, stream, provenance, self.max_upload_bytes)

    def _stage_seekable(self, filename, stream, provenance, limit):
        inspection = inspect_source(stream, limit, filename)
        stream.seek(0)
        source = self.store.artifacts.put(stream)
        source_id = uuid4().hex
        expiry = (self.clock() + self.ttl).astimezone(UTC)
        with self.store.connection() as connection, connection:
            connection.execute("""
                INSERT INTO dataset_remote_sources (
                    source_id, filename, source_sha256, source_size_bytes, provenance_json, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?)
            """, (source_id, filename, source.sha256, source.size_bytes, provenance.model_dump_json(),
                  expiry.isoformat(timespec="microseconds")))
        return PreparedRemoteSource(
            source_id=source_id, filename=filename, inspection=inspection, provenance=provenance, expires_at=expiry,
        )

    async def validate_remote_source(self, source_id: str, request: ValidateRemoteSource) -> ImportPending:
        import_id = uuid4().hex
        try:
            await run_in_threadpool(self._stage_remote_import, import_id, source_id, request)
        except _STORAGE_ERRORS as error:
            _LOGGER.warning("Could not open the hosted dataset stage (%s)", type(error).__name__)
            raise DatasetImportError("save_failed", "The hosted source could not be opened for review.") from None
        self._schedule(import_id)
        return ImportPending(import_id=import_id, state="validating")

    def _stage_remote_import(self, import_id: str, source_id: str, request: ValidateRemoteSource) -> None:
        if request.mapping is not None and request.format_hint != "auto":
            raise DatasetImportError("invalid_request", "Choose a column mapping or a native format, not both.")
        hint = request.mapping.model_dump_json() if request.mapping is not None else request.format_hint
        with self.store.connection() as connection, connection:
            row = connection.execute("""
                SELECT filename, source_sha256, source_size_bytes, expires_at, provenance_json
                FROM dataset_remote_sources WHERE source_id = ?
            """, (source_id,)).fetchone()
            if row is None:
                raise DatasetImportError("import_not_found", "Fetch the hosted source first.")
            filename, digest, size, expiry, provenance = row
            self._check_expiry(datetime.fromisoformat(expiry))
            connection.execute("""
                INSERT INTO dataset_imports (
                    import_id, filename, format_hint, source_sha256, source_size_bytes, expires_at, provenance_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (import_id, filename, hint, digest, size, expiry, provenance))

    async def start_import(self, file: UploadFile, format_hint: ImportFormat | ColumnMapping) -> ImportPending:
        import_id = uuid4().hex
        try:
            await run_in_threadpool(self._stage, import_id, file, format_hint)
        except _STORAGE_ERRORS as error:
            _LOGGER.warning("Could not stage dataset upload (%s)", type(error).__name__)
            raise DatasetImportError("save_failed", "The upload could not be staged. Check local storage and try again.") from None
        self._schedule(import_id)
        return ImportPending(import_id=import_id, state="validating")

    def _stage(self, import_id: str, upload: UploadFile, hint: ImportFormat | ColumnMapping) -> None:
        if upload.file.seek(0, os.SEEK_END) > self.max_upload_bytes:
            raise DatasetImportError("payload_too_large", f"Choose a file no larger than {self.max_upload_bytes} bytes.")
        upload.file.seek(0)
        source = self.store.artifacts.put(upload.file)
        filename = upload.filename if upload.filename and upload.filename.strip() else "upload.jsonl"
        # The hint column is opaque TEXT. Persist the plan before scheduling, so a controller
        # restart replays exactly the selected mapping rather than inferring a new one.
        stored_hint = hint.model_dump_json() if isinstance(hint, ColumnMapping) else hint
        expiry = (self.clock() + self.ttl).astimezone(UTC).isoformat(timespec="microseconds")
        with self.store.connection() as connection, connection:
            connection.execute("""
                INSERT INTO dataset_imports (
                    import_id, filename, format_hint, source_sha256, source_size_bytes, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?)
            """, (import_id, filename, stored_hint, source.sha256, source.size_bytes, expiry))

    def _get_stage(self, import_id: str) -> _StagedImport:
        with self.store.connection() as connection:
            row = connection.execute("""
                SELECT filename, format_hint, source_sha256, source_size_bytes, expires_at, result_json, provenance_json
                FROM dataset_imports WHERE import_id = ?
            """, (import_id,)).fetchone()
        if row is None:
            raise DatasetImportError("import_not_found", "Choose a file to start a new import.")
        filename, hint, digest, size, expiry, result, provenance = row
        if hint.startswith("{"):
            hint = ColumnMapping.model_validate_json(hint)
        expires_at = datetime.fromisoformat(expiry)
        self._check_expiry(expires_at)
        return _StagedImport(
            filename, hint, ArtifactRef(sha256=digest, size_bytes=size), expires_at,
            _VALIDATION_RESULT.validate_json(result) if result is not None else None,
            RemoteSourceProvenance.model_validate_json(provenance) if provenance is not None else None,
        )

    def _check_expiry(self, expiry: datetime) -> None:
        if self.clock() >= expiry:
            raise DatasetImportError("import_expired", "The review expired. Choose the file or fetch the hosted source again.")

    def _complete_validation(self, import_id: str) -> None:
        try:
            stage = self._get_stage(import_id)
        except DatasetImportError:
            return
        if stage.result is not None:
            return
        try:
            result = validate_jsonl(self.store.artifacts, stage.source, import_id, stage.filename, stage.hint, stage.provenance)
        except _STORAGE_ERRORS as error:
            _LOGGER.warning("Could not validate dataset upload (%s)", type(error).__name__)
            result = ImportFailure(code="validation_failed", message="The file could not be validated. Check local storage and try again.")
        with self.store.connection() as connection, connection:
            connection.execute("""
                UPDATE dataset_imports SET result_json = ? WHERE import_id = ? AND result_json IS NULL
            """, (result.model_dump_json(), import_id))

    async def import_status(self, import_id: str) -> ImportStatus:
        stage = await run_in_threadpool(self._get_stage, import_id)
        if stage.result is None:
            self._schedule(import_id)
            return ImportPending(import_id=import_id, state="validating")
        if isinstance(stage.result, ImportFailure):
            return ImportFailed(import_id=import_id, state="failed", error=stage.result)
        return ImportReady(
            import_id=import_id, state="ready", source=stage.result.source,
            validation=stage.result.validation, expires_at=stage.expires_at,
        )

    def _ready_stage(self, import_id: str) -> tuple[ParsedDataset, datetime]:
        stage = self._get_stage(import_id)
        if not isinstance(stage.result, ParsedDataset):
            raise DatasetImportError("import_not_ready", "Wait for validation or choose a valid file.")
        return stage.result, stage.expires_at

    async def import_rows(self, import_id: str, status: RowFilter, offset: int, limit: int) -> ImportRowsPage:
        return await run_in_threadpool(self._import_rows, import_id, status, offset, limit)

    def _import_rows(self, import_id: str, status: RowFilter, offset: int, limit: int) -> ImportRowsPage:
        data, _ = self._ready_stage(import_id)
        totals = {"all": data.validation.total_rows, "accepted": data.validation.accepted_rows, "rejected": data.validation.rejected_rows}
        total = totals[status]
        if offset >= total:
            return ImportRowsPage(rows=(), next_offset=None)

        with ExitStack() as stack:
            accepted = rejected = iter(())
            if data.shard is not None and status != "rejected":
                stream = stack.enter_context(self.store.artifacts.open(data.shard.artifact))
                accepted = (AcceptedPreviewRow(status="accepted", row=ConversationRow.model_validate_json(line)) for line in stream)
            if data.rejection_report is not None and status != "accepted":
                report = stack.enter_context(self.store.artifacts.open(data.rejection_report))
                rejected = (RejectedPreviewRow(status="rejected", row=RejectedRow.model_validate_json(line)) for line in report)
            rows = heapq.merge(accepted, rejected, key=lambda item: item.row.source.line_number)
            return ImportRowsPage(
                rows=tuple(islice(rows, offset, offset + limit)),
                next_offset=offset + limit if offset + limit < total else None,
            )

    async def rejection_report(self, import_id: str):
        data, _ = await run_in_threadpool(self._ready_stage, import_id)
        return await self._report(data.rejection_report)

    @staticmethod
    def _recovery(
        connection: sqlite3.Connection, import_id: str, key: str, fingerprint: str,
    ) -> tuple[str, str] | None:
        matching_key = connection.execute("""
            SELECT attempt.import_id, attempt.request_sha256, receipt.dataset_id, receipt.version_id
            FROM dataset_publish_attempts AS attempt
            LEFT JOIN dataset_publish_receipts AS receipt USING (idempotency_key)
            WHERE attempt.idempotency_key = ?
        """, (key,)).fetchone()
        if matching_key is not None:
            original_import, original_request, dataset_id, version_id = matching_key
            if original_import != import_id or original_request != fingerprint:
                raise DatasetImportError("idempotency_conflict", "This key is already associated with different publish inputs.")
            if dataset_id is not None:
                return dataset_id, version_id
        existing = connection.execute("""
            SELECT dataset_id, version_id FROM dataset_publish_receipts WHERE import_id = ?
        """, (import_id,)).fetchone()
        if existing is not None:
            raise DatasetImportAlreadyPublished(*existing)
        return None

    def _find_previous(self, import_id: str, key: str, fingerprint: str) -> tuple[str, str] | None:
        with self.store.connection() as connection, connection:
            connection.execute("BEGIN")
            return self._recovery(connection, import_id, key, fingerprint)

    def _bind_attempt(
        self, import_id: str, key: str, fingerprint: str, expires: datetime,
    ) -> tuple[str, str] | None:
        with self.store.connection() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            previous = self._recovery(connection, import_id, key, fingerprint)
            if previous is not None:
                return previous
            self._check_expiry(expires)
            connection.execute("""
                INSERT INTO dataset_publish_attempts (idempotency_key, import_id, request_sha256)
                VALUES (?, ?, ?) ON CONFLICT (idempotency_key) DO NOTHING
            """, (key, import_id, fingerprint))
        return None

    async def publish_import(
        self, import_id: str, request: PublishImportRequest, idempotency_key: str,
    ) -> DatasetManifest:
        try:
            return await run_in_threadpool(self._publish, import_id, request, idempotency_key)
        except (*_STORAGE_ERRORS, DatasetVersionConflict, InvalidDatasetArtifact) as error:
            _LOGGER.warning("Could not publish dataset (%s)", type(error).__name__)
            raise DatasetImportError("save_failed", "The dataset could not be saved. Retry using the same attempt.") from None

    def _publish(self, import_id: str, request: PublishImportRequest, key: str) -> DatasetManifest:
        fingerprint = sha256(request.model_dump_json().encode("utf-8")).hexdigest()
        previous = self._find_previous(import_id, key, fingerprint)
        if previous is not None:
            return self._version(*previous)

        try:
            data, expires = self._ready_stage(import_id)
        except DatasetImportError:
            # A concurrent publisher may have committed while the staged review expired.
            previous = self._find_previous(import_id, key, fingerprint)
            if previous is not None:
                return self._version(*previous)
            raise

        previous = self._bind_attempt(import_id, key, fingerprint, expires)
        if previous is not None:
            return self._version(*previous)
        if data.shard is None:
            raise DatasetImportError("no_valid_rows", "Fix the rejected rows and upload a file with at least one valid row.")
        if data.validation.rejected_rows and not request.allow_excluded_rows:
            raise DatasetImportError("exclusion_confirmation_required", "Confirm that the rejected rows should be excluded.")

        manifest = DatasetManifest(
            schema_version=4 if data.source.provenance else 3 if data.source.mapping else 1,
            dataset_id=uuid4().hex, version_id=uuid4().hex, version_number=1,
            name=request.name, created_at=self.clock(), sources=(data.source,), shards=(data.shard,),
            validation=data.validation, rejection_report=data.rejection_report,
        )

        def write_receipt(connection: sqlite3.Connection) -> None:
            existing = self._recovery(connection, import_id, key, fingerprint)
            if existing is not None:
                raise _Replay(existing)
            self._check_expiry(expires)
            connection.execute("""
                INSERT INTO dataset_publish_receipts (
                    import_id, idempotency_key, dataset_id, version_id
                ) VALUES (?, ?, ?, ?)
            """, (import_id, key, manifest.dataset_id, manifest.version_id))

        try:
            self.store.publish(manifest, before_commit=write_receipt)
        except _Replay as replay:
            return self._version(*replay.version)
        return manifest

    async def list_datasets(self, offset: int, limit: int) -> DatasetListPage:
        return await run_in_threadpool(self._list_datasets, offset, limit)

    def _list_datasets(self, offset: int, limit: int) -> DatasetListPage:
        refs = self.store.list_latest_refs(offset, limit + 1) if offset <= sys.maxsize else ()
        versions = (self.store.read_manifest(ref) for ref in refs[:limit])
        return DatasetListPage(
            datasets=tuple(DatasetListItem(dataset_id=v.dataset_id, name=v.name, latest_version_id=v.version_id) for v in versions),
            next_offset=offset + limit if len(refs) > limit else None,
        )

    async def dataset_version(self, dataset_id: str, version_id: str) -> DatasetManifest:
        return await run_in_threadpool(self._version, dataset_id, version_id)

    def _version(self, dataset_id: str, version_id: str) -> DatasetManifest:
        return self.store.read_manifest(self._version_ref(dataset_id, version_id).manifest)

    async def dataset_version_ref(self, dataset_id: str, version_id: str) -> DatasetVersionRef:
        return await run_in_threadpool(self._version_ref, dataset_id, version_id)

    def _version_ref(self, dataset_id: str, version_id: str) -> DatasetVersionRef:
        ref = self.store.get_version_ref(dataset_id, version_id)
        if ref is None:
            raise DatasetImportError("dataset_version_not_found", "This dataset version could not be found. Check its link and retry.")
        return DatasetVersionRef(dataset_id=dataset_id, version_id=version_id, manifest=ref)

    async def dataset_version_rows(
        self, dataset_id: str, version_id: str, offset: int, limit: int,
    ) -> DatasetVersionRowsPage:
        return await run_in_threadpool(self._version_rows, dataset_id, version_id, offset, limit)

    def _version_rows(self, dataset_id: str, version_id: str, offset: int, limit: int) -> DatasetVersionRowsPage:
        manifest = self._version(dataset_id, version_id)
        total = manifest.validation.accepted_rows
        if offset >= total:
            return DatasetVersionRowsPage(rows=(), next_offset=None)

        def rows():
            skip = offset
            for shard in manifest.shards:
                if skip >= shard.row_count:
                    skip -= shard.row_count
                    continue
                with self.store.artifacts.open(shard.artifact) as stream:
                    for line in islice(stream, skip, None):
                        yield ConversationRow.model_validate_json(line)
                skip = 0

        with closing(rows()) as contents:
            return DatasetVersionRowsPage(
                rows=tuple(islice(contents, limit)), next_offset=offset + limit if offset + limit < total else None,
            )

    async def dataset_version_rejections(self, dataset_id: str, version_id: str):
        manifest = await run_in_threadpool(self._version, dataset_id, version_id)
        return await self._report(manifest.rejection_report)

    async def preview_split(self, dataset_id: str, version_id: str, settings: SplitSettings) -> SplitPreview:
        def preview() -> SplitPreview:
            return self._plan_split(self._version_ref(dataset_id, version_id), settings)[1].preview

        try:
            return await run_in_threadpool(preview)
        except _STORAGE_ERRORS as error:
            _LOGGER.warning("Could not plan dataset splits (%s)", type(error).__name__)
            raise DatasetImportError("save_failed", "The version could not be read. Check local storage and try again.") from None

    def _plan_split(self, ref: DatasetVersionRef, settings: SplitSettings) -> tuple[DatasetManifest, SplitPlan]:
        manifest = self.store.read_manifest(ref.manifest)
        with closing(self._shard_lines(manifest)) as lines:
            rows = (ConversationRow.model_validate_json(line) for line in lines)
            return manifest, plan_split(ref, rows, settings, derived=manifest.derivation is not None)

    def _shard_lines(self, manifest: DatasetManifest) -> Iterator[bytes]:
        for shard in manifest.shards:
            with self.store.artifacts.open(shard.artifact) as stream:
                yield from stream

    async def publish_split(
        self, dataset_id: str, version_id: str, request: PublishSplitRequest, idempotency_key: str,
    ) -> SplitPublication:
        try:
            return await run_in_threadpool(self._publish_split, dataset_id, version_id, request, idempotency_key)
        except (*_STORAGE_ERRORS, DatasetVersionConflict, InvalidDatasetArtifact) as error:
            _LOGGER.warning("Could not publish dataset splits (%s)", type(error).__name__)
            raise DatasetImportError("save_failed", "The splits could not be saved. Retry using the same attempt.") from None

    @staticmethod
    def _split_members(parent: DatasetVersionRef, key: str) -> tuple[SplitMember, ...]:
        # Deriving IDs from the original key lets a retry find a commit whose response was lost.
        return tuple(SplitMember(
            role=role, dataset_id=_split_id("dataset", parent, key, role),
            version_id=_split_id("version", parent, key, role),
        ) for role in SPLIT_ROLES)

    async def recover_split(
        self, dataset_id: str, version_id: str, plan_sha256: str, idempotency_key: str,
    ) -> SplitPublication:
        def recover() -> SplitPublication:
            parent = self._version_ref(dataset_id, version_id)
            members = self._split_members(parent, idempotency_key)
            saved = self._split_replay(parent, members, plan_sha256)
            if saved is None:
                raise DatasetImportError("split_publication_not_found", "No saved splits were found for this attempt.")
            return saved

        try:
            return await run_in_threadpool(recover)
        except (*_STORAGE_ERRORS, DatasetVersionConflict, InvalidDatasetArtifact) as error:
            _LOGGER.warning("Could not recover dataset splits (%s)", type(error).__name__)
            raise DatasetImportError("save_failed", "Saved splits could not be checked. Try again.") from None

    def _publish_split(
        self, dataset_id: str, version_id: str, request: PublishSplitRequest, key: str,
    ) -> SplitPublication:
        ref = self._version_ref(dataset_id, version_id)
        members = self._split_members(ref, key)
        previous = self._split_replay(ref, members, request.plan_sha256, settings=request)
        if previous is not None:
            return previous

        settings = SplitSettings(seed=request.seed, balance_test_kinds=request.balance_test_kinds)
        parent, plan = self._plan_split(ref, settings)
        if plan.preview.failures:
            raise DatasetImportError("split_not_possible", plan.preview.failures[0].message)
        if plan.preview.plan_sha256 != request.plan_sha256:
            raise DatasetImportError("split_plan_changed", "These settings give a different plan. Preview the splits again, then save.")

        shards = self._write_split_shards(parent, plan.roles)
        created_at = self.clock()
        manifests = tuple(DatasetManifest(
            schema_version=max(parent.schema_version, 2),
            dataset_id=member.dataset_id, version_id=member.version_id, version_number=1,
            name=f"{parent.name} · {member.role}", created_at=created_at, sources=parent.sources,
            shards=(shards[member.role],),
            validation=ValidationSummary(
                total_rows=shards[member.role].row_count, accepted_rows=shards[member.role].row_count, rejected_rows=0,
            ),
            derivation=SplitDerivation(
                kind="split", splitter_version=SPLITTER_VERSION, parent=SplitParent(**ref.model_dump()),
                role=member.role, seed=request.seed, balance_test_kinds=request.balance_test_kinds,
                plan_sha256=request.plan_sha256, members=members,
            ),
        ) for member in members)
        try:
            refs = self.store.publish_all(manifests)
        except DatasetVersionConflict:
            # A concurrent request with the same key committed first.
            previous = self._split_replay(ref, members, request.plan_sha256, settings=request)
            if previous is None:
                raise
            return previous
        return SplitPublication(plan_sha256=request.plan_sha256, **{
            member.role: DatasetVersionRef(dataset_id=member.dataset_id, version_id=member.version_id, manifest=manifest)
            for member, manifest in zip(members, refs)
        })

    def _split_replay(
        self, parent: DatasetVersionRef, members: tuple[SplitMember, ...], plan_sha256: str,
        *, settings: SplitSettings | None = None,
    ) -> SplitPublication | None:
        refs = self.store.get_version_refs([(member.dataset_id, member.version_id) for member in members])
        if all(ref is None for ref in refs):
            return None
        expected_parent = SplitParent(**parent.model_dump())
        results = {}
        for member, ref in zip(members, refs, strict=True):
            if ref is None:
                raise DatasetVersionConflict("version_exists", "Only some versions of this split are committed")
            derivation = self.store.read_manifest(ref).derivation
            if (
                derivation is None or derivation.parent != expected_parent or derivation.role != member.role
                or derivation.members != members
            ):
                raise DatasetVersionConflict("version_exists", "The saved split versions do not form the expected group")
            if derivation.plan_sha256 != plan_sha256 or (settings is not None
                    and (derivation.seed, derivation.balance_test_kinds) != (settings.seed, settings.balance_test_kinds)):
                raise DatasetImportError("idempotency_conflict", "This key is already associated with different split settings.")
            results[member.role] = DatasetVersionRef(dataset_id=member.dataset_id, version_id=member.version_id, manifest=ref)
        return SplitPublication(plan_sha256=plan_sha256, **results)

    def _write_split_shards(self, parent: DatasetManifest, roles: tuple[SplitRole, ...]) -> dict[SplitRole, DatasetShard]:
        """Copy each parent row's exact bytes into its split's shard."""
        with ExitStack() as stack:
            files = {role: stack.enter_context(TemporaryFile(dir=self.store.artifacts.staging)) for role in SPLIT_ROLES}
            with closing(self._shard_lines(parent)) as lines:
                for line, role in zip(lines, roles, strict=True):
                    files[role].write(line if line.endswith(b"\n") else line + b"\n")
            counts = Counter(roles)
            shards = {}
            for role, file in files.items():
                file.seek(0)
                shards[role] = DatasetShard(artifact=self.store.artifacts.put(file), row_count=counts[role])
            return shards

    async def _report(self, ref: ArtifactRef | None):
        if ref is None:
            return ()
        stream = await run_in_threadpool(self.store.artifacts.open, ref)

        async def chunks():
            with stream:
                while chunk := await run_in_threadpool(stream.read, 64 * 1024):
                    yield chunk

        return chunks()
