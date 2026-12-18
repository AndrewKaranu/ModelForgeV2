"""SQLite migrations for the dataset metadata database."""

import sqlite3


_MIGRATIONS = (
    ("""
        CREATE TABLE IF NOT EXISTS dataset_versions (
            dataset_id TEXT NOT NULL,
            version_id TEXT NOT NULL,
            version_number INTEGER NOT NULL CHECK (version_number > 0),
            manifest_sha256 TEXT NOT NULL,
            manifest_size_bytes INTEGER NOT NULL CHECK (manifest_size_bytes >= 0),
            PRIMARY KEY (dataset_id, version_id),
            UNIQUE (dataset_id, version_number)
        )
    """,),
    ("""
        CREATE TABLE dataset_imports (
            import_id TEXT PRIMARY KEY NOT NULL,
            filename TEXT NOT NULL,
            format_hint TEXT NOT NULL,
            source_sha256 TEXT NOT NULL,
            source_size_bytes INTEGER NOT NULL CHECK (source_size_bytes >= 0),
            expires_at TEXT NOT NULL,
            result_json TEXT
        )
    """, """
        CREATE TABLE dataset_publish_attempts (
            idempotency_key TEXT PRIMARY KEY NOT NULL,
            import_id TEXT NOT NULL,
            request_sha256 TEXT NOT NULL
        )
    """, """
        CREATE TABLE dataset_publish_receipts (
            import_id TEXT PRIMARY KEY NOT NULL,
            idempotency_key TEXT UNIQUE NOT NULL,
            dataset_id TEXT NOT NULL,
            version_id TEXT NOT NULL,
            FOREIGN KEY (idempotency_key) REFERENCES dataset_publish_attempts (idempotency_key),
            FOREIGN KEY (dataset_id, version_id) REFERENCES dataset_versions (dataset_id, version_id)
        )
    """),
    ("""
        CREATE TABLE dataset_remote_sources (
            source_id TEXT PRIMARY KEY NOT NULL,
            filename TEXT NOT NULL,
            source_sha256 TEXT NOT NULL,
            source_size_bytes INTEGER NOT NULL CHECK (source_size_bytes >= 0),
            provenance_json TEXT NOT NULL,
            expires_at TEXT NOT NULL
        )
    """, """
        ALTER TABLE dataset_imports ADD COLUMN provenance_json TEXT
    """),
)


def migrate_dataset_metadata(connection: sqlite3.Connection) -> None:
    """Adopt a pre-migration MF-005a index and apply later schema changes atomically."""
    with connection:
        connection.execute("BEGIN IMMEDIATE")
        (version,) = connection.execute("PRAGMA user_version").fetchone()
        if version > len(_MIGRATIONS):
            raise RuntimeError("Dataset metadata was created by a newer ModelForge version")
        for number, statements in enumerate(_MIGRATIONS[version:], start=version + 1):
            for statement in statements:
                connection.execute(statement)
            connection.execute(f"PRAGMA user_version = {number}")
