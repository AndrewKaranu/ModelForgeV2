"""SQLite migrations for the run metadata database."""

import sqlite3
from pathlib import Path

from .coordinator_lock import coordinator_lock


def _write_once(table: str, column: str) -> str:
    return f"""
        CREATE TRIGGER {table}_{column}_write_once BEFORE UPDATE OF {column} ON {table}
        WHEN OLD.{column} IS NOT NULL AND NEW.{column} IS NOT OLD.{column}
        BEGIN SELECT RAISE(ABORT, '{table}.{column} is already saved and cannot be changed'); END
    """


_MIGRATIONS = (
    ("""
        CREATE TABLE runs (
            run_id TEXT PRIMARY KEY NOT NULL,
            submit_key TEXT UNIQUE NOT NULL,
            request_json TEXT NOT NULL,
            attempt_id TEXT NOT NULL,
            fence TEXT NOT NULL,
            state TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            last_sequence INTEGER NOT NULL DEFAULT 0,
            artifact_json TEXT
        )
    """, """
        CREATE INDEX runs_by_state ON runs (state, created_at)
    """, """
        CREATE TABLE run_events (
            run_id TEXT NOT NULL REFERENCES runs (run_id),
            sequence INTEGER NOT NULL,
            attempt_id TEXT NOT NULL,
            event_key TEXT,
            event_json TEXT NOT NULL,
            PRIMARY KEY (run_id, sequence),
            UNIQUE (run_id, attempt_id, event_key)
        )
    """),
    ("""
        ALTER TABLE runs ADD COLUMN kind TEXT NOT NULL DEFAULT 'cpu_test'
    """, """
        ALTER TABLE runs ADD COLUMN config_json TEXT
    """, """
        ALTER TABLE runs ADD COLUMN error_json TEXT
    """, """
        CREATE TABLE run_attempts (
            attempt_id TEXT PRIMARY KEY NOT NULL,
            run_id TEXT NOT NULL REFERENCES runs (run_id),
            number INTEGER NOT NULL CHECK (number > 0),
            created_at TEXT NOT NULL,
            start_checkpoint_id TEXT,
            config_json TEXT,
            runtime_json TEXT,
            preflight_json TEXT,
            worker_id TEXT,
            journal_position INTEGER NOT NULL DEFAULT 0 CHECK (journal_position >= 0),
            last_contact_at TEXT,
            launched_at TEXT,
            released_at TEXT,
            UNIQUE (run_id, number),
            UNIQUE (run_id, attempt_id),
            FOREIGN KEY (run_id, start_checkpoint_id) REFERENCES run_checkpoints (run_id, checkpoint_id)
        )
    """, """
        CREATE TABLE run_checkpoints (
            checkpoint_id TEXT PRIMARY KEY NOT NULL,
            run_id TEXT NOT NULL,
            attempt_id TEXT NOT NULL,
            global_step INTEGER NOT NULL CHECK (global_step > 0),
            manifest_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            expired_at TEXT,
            UNIQUE (run_id, checkpoint_id),
            UNIQUE (attempt_id, global_step),
            FOREIGN KEY (run_id, attempt_id) REFERENCES run_attempts (run_id, attempt_id)
        )
    """, _write_once("runs", "config_json"),
     _write_once("run_attempts", "config_json"),
     _write_once("run_attempts", "runtime_json"),
     _write_once("run_attempts", "preflight_json"),
     # Every attempt starts with the event that queues it.
     """
        INSERT INTO run_attempts (attempt_id, run_id, number, created_at)
        SELECT first.attempt_id, first.run_id,
               ROW_NUMBER() OVER (PARTITION BY first.run_id ORDER BY first.sequence),
               json_extract(run_events.event_json, '$.at')
        FROM (
            SELECT run_id, attempt_id, MIN(sequence) AS sequence FROM run_events GROUP BY run_id, attempt_id
        ) AS first
        JOIN run_events ON run_events.run_id = first.run_id AND run_events.sequence = first.sequence
        ORDER BY first.run_id, first.sequence
    """, """
        UPDATE runs SET error_json = (
            SELECT json_extract(event_json, '$.payload.error') FROM run_events
            WHERE run_events.run_id = runs.run_id AND json_extract(event_json, '$.payload.type') = 'state_changed'
            ORDER BY sequence DESC LIMIT 1
        )
    """),
)


def _version(db: sqlite3.Connection) -> int:
    (version,) = db.execute("PRAGMA user_version").fetchone()
    if version > len(_MIGRATIONS):
        raise RuntimeError("Run metadata was created by a newer ModelForge version")
    return version


def migrate_run_metadata(db: sqlite3.Connection, root: Path) -> None:
    """Apply missing schema changes atomically while no controller is using the database."""
    if _version(db) == len(_MIGRATIONS):
        return
    with coordinator_lock(root), db:
        db.execute("BEGIN IMMEDIATE")
        version = _version(db)
        for number, statements in enumerate(_MIGRATIONS[version:], start=version + 1):
            for statement in statements:
                db.execute(statement)
            db.execute(f"PRAGMA user_version = {number}")
