"""Publish immutable dataset manifests through a transactional local version index."""

import io
import sqlite3
from contextlib import closing
from pathlib import Path

from pydantic import ValidationError

from .artifact_store import ArtifactStore
from .dataset_contracts import ArtifactRef, ConversationRow, DatasetManifest, RejectedRow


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
        with closing(self._connect()) as connection, connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute("""
                CREATE TABLE IF NOT EXISTS dataset_versions (
                    dataset_id TEXT NOT NULL,
                    version_id TEXT NOT NULL,
                    version_number INTEGER NOT NULL CHECK (version_number > 0),
                    manifest_sha256 TEXT NOT NULL,
                    manifest_size_bytes INTEGER NOT NULL CHECK (manifest_size_bytes >= 0),
                    PRIMARY KEY (dataset_id, version_id),
                    UNIQUE (dataset_id, version_number)
                )
            """)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        try:
            connection.execute("PRAGMA synchronous = FULL")
        except sqlite3.Error:
            connection.close()
            raise
        return connection

    def publish(self, manifest: DatasetManifest) -> ArtifactRef:
        """Verify stored inputs and atomically make a new version visible."""
        payload = manifest.model_dump_json().encode("utf-8")
        manifest = DatasetManifest.model_validate_json(payload)
        self._verify_dataset(manifest)

        with closing(self._connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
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
        return ref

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

    def get_version_ref(self, dataset_id: str, version_id: str) -> ArtifactRef | None:
        with closing(self._connect()) as connection:
            row = connection.execute("""
                SELECT manifest_sha256, manifest_size_bytes FROM dataset_versions
                WHERE dataset_id = ? AND version_id = ?
            """, (dataset_id, version_id)).fetchone()
        return ArtifactRef(sha256=row[0], size_bytes=row[1]) if row is not None else None

    def get_latest_ref(self, dataset_id: str) -> ArtifactRef | None:
        with closing(self._connect()) as connection:
            row = connection.execute("""
                SELECT manifest_sha256, manifest_size_bytes FROM dataset_versions
                WHERE dataset_id = ? ORDER BY version_number DESC LIMIT 1
            """, (dataset_id,)).fetchone()
        return ArtifactRef(sha256=row[0], size_bytes=row[1]) if row is not None else None

    def read_manifest(self, ref: ArtifactRef) -> DatasetManifest:
        with self.artifacts.open(ref) as stream:
            return DatasetManifest.model_validate_json(stream.read())
