"""Publish immutable dataset manifests through a transactional local version index."""

import io
import sqlite3
from collections.abc import Callable, Iterator, Sequence
from contextlib import closing, contextmanager
from pathlib import Path

from pydantic import ValidationError

from .artifact_store import ArtifactStore
from .dataset_contracts import ArtifactRef, ConversationRow, DatasetManifest, RejectedRow
from .dataset_migrations import migrate_dataset_metadata


class DatasetVersionConflict(ValueError):
    """Publication conflicts with a committed version."""

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


class InvalidDatasetArtifact(ValueError):
    """Verified bytes do not satisfy the manifest's row contract."""


class DatasetStore:
    def __init__(self, root: Path):
        self.artifacts = ArtifactStore(root)
        self.database_path = self.artifacts.root / "datasets.sqlite3"
        with self.connection() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            migrate_dataset_metadata(connection)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        try:
            connection.execute("PRAGMA synchronous = FULL")
            connection.execute("PRAGMA foreign_keys = ON")
        except sqlite3.Error:
            connection.close()
            raise
        return connection

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        with closing(self._connect()) as connection:
            yield connection

    def publish(
        self, manifest: DatasetManifest, *, before_commit: Callable[[sqlite3.Connection], None] | None = None,
    ) -> ArtifactRef:
        """Verify stored inputs and atomically commit the version and before_commit writes."""
        return self.publish_all((manifest,), before_commit=before_commit)[0]

    def publish_all(
        self,
        manifests: Sequence[DatasetManifest],
        *,
        before_commit: Callable[[sqlite3.Connection], None] | None = None,
    ) -> tuple[ArtifactRef, ...]:
        """Commit every version and the before_commit writes in one transaction, or none of them."""
        payloads = tuple(manifest.model_dump_json().encode("utf-8") for manifest in manifests)
        manifests = tuple(DatasetManifest.model_validate_json(payload) for payload in payloads)
        if len({manifest.dataset_id for manifest in manifests}) != len(manifests):
            raise DatasetVersionConflict("invalid_version_number", "Publish one version per dataset at a time")
        for manifest in manifests:
            self._verify_dataset(manifest)

        refs = []
        with self.connection() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            for manifest, payload in zip(manifests, payloads):
                if connection.execute("""
                    SELECT 1 FROM dataset_versions WHERE dataset_id = ? AND version_id = ?
                """, (manifest.dataset_id, manifest.version_id)).fetchone():
                    raise DatasetVersionConflict("version_exists", "This dataset version ID is already committed")

                head = connection.execute("""
                    SELECT version_id, version_number FROM dataset_versions
                    WHERE dataset_id = ? ORDER BY version_number DESC LIMIT 1
                """, (manifest.dataset_id,)).fetchone()
                parent_id, parent_number = head if head is not None else (None, 0)
                if manifest.parent_version_id != parent_id:
                    raise DatasetVersionConflict("stale_parent", "The parent must be the current version of this dataset")
                if manifest.version_number != parent_number + 1:
                    raise DatasetVersionConflict("invalid_version_number", "The dataset version number must advance by one")

                ref = self.artifacts.put(io.BytesIO(payload))
                connection.execute("""
                    INSERT INTO dataset_versions (
                        dataset_id, version_id, version_number, manifest_sha256, manifest_size_bytes
                    ) VALUES (?, ?, ?, ?, ?)
                """, (manifest.dataset_id, manifest.version_id, manifest.version_number, ref.sha256, ref.size_bytes))
                refs.append(ref)
            if before_commit is not None:
                before_commit(connection)
        return tuple(refs)

    def _verify_dataset(self, manifest: DatasetManifest) -> None:
        source_ids = {source.source_id for source in manifest.sources}
        for ref in {source.artifact for source in manifest.sources}:
            with self.artifacts.open(ref):
                pass
        for shard in manifest.shards:
            self._verify_rows(shard.artifact, "Dataset shard", ConversationRow, source_ids, shard.row_count)
        if manifest.rejection_report is not None:
            self._verify_rows(
                manifest.rejection_report, "Rejection report", RejectedRow, source_ids, manifest.validation.rejected_rows,
            )

    def _verify_rows(
        self,
        ref: ArtifactRef,
        label: str,
        row_type: type[ConversationRow] | type[RejectedRow],
        source_ids: set[str],
        expected_count: int,
    ) -> None:
        count = 0
        with self.artifacts.open(ref) as stream:
            for count, line in enumerate(stream, start=1):
                try:
                    row = row_type.model_validate_json(line)
                except ValidationError:
                    raise InvalidDatasetArtifact(f"{label} contains an invalid row at line {count}") from None
                if row.source.source_id not in source_ids:
                    raise InvalidDatasetArtifact(f"{label} references an unknown source at line {count}")
                if count > expected_count:
                    break
        if count != expected_count:
            raise InvalidDatasetArtifact(f"{label} row count does not match the manifest")

    @staticmethod
    def _get_version_ref(connection: sqlite3.Connection, dataset_id: str, version_id: str) -> ArtifactRef | None:
        row = connection.execute("""
            SELECT manifest_sha256, manifest_size_bytes FROM dataset_versions
            WHERE dataset_id = ? AND version_id = ?
        """, (dataset_id, version_id)).fetchone()
        return ArtifactRef(sha256=row[0], size_bytes=row[1]) if row is not None else None

    def get_version_ref(self, dataset_id: str, version_id: str) -> ArtifactRef | None:
        with self.connection() as connection:
            return self._get_version_ref(connection, dataset_id, version_id)

    def get_version_refs(self, versions: Sequence[tuple[str, str]]) -> tuple[ArtifactRef | None, ...]:
        """Read a whole publication from one SQLite snapshot, even during a concurrent commit."""
        with self.connection() as connection, connection:
            connection.execute("BEGIN")
            return tuple(self._get_version_ref(connection, *version) for version in versions)

    def get_latest_ref(self, dataset_id: str) -> ArtifactRef | None:
        with self.connection() as connection:
            row = connection.execute("""
                SELECT manifest_sha256, manifest_size_bytes FROM dataset_versions
                WHERE dataset_id = ? ORDER BY version_number DESC LIMIT 1
            """, (dataset_id,)).fetchone()
        return ArtifactRef(sha256=row[0], size_bytes=row[1]) if row is not None else None

    def list_latest_refs(self, offset: int, limit: int) -> tuple[ArtifactRef, ...]:
        with self.connection() as connection:
            rows = connection.execute("""
                SELECT v.manifest_sha256, v.manifest_size_bytes FROM dataset_versions AS v
                WHERE v.version_number = (
                    SELECT MAX(version_number) FROM dataset_versions WHERE dataset_id = v.dataset_id
                )
                ORDER BY v.rowid DESC LIMIT ? OFFSET ?
            """, (limit, offset)).fetchall()
        return tuple(ArtifactRef(sha256=digest, size_bytes=size) for digest, size in rows)

    def read_manifest(self, ref: ArtifactRef) -> DatasetManifest:
        with self.artifacts.open(ref) as stream:
            return DatasetManifest.model_validate_json(stream.read())
