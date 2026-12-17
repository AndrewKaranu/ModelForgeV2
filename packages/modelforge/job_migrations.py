"""SQLite migrations for the run metadata database."""

import sqlite3


def _write_once(table: str, column: str) -> str:
    return f"""
        CREATE TRIGGER {table}_{column}_write_once BEFORE UPDATE OF {column} ON {table}
        WHEN OLD.{column} IS NOT NULL AND NEW.{column} IS NOT OLD.{column}
        BEGIN SELECT RAISE(ABORT, '{table}.{column} is already saved and cannot be changed'); END
    """


def _current_attempt_exists(name: str, change: str) -> str:
    return f"""
        CREATE TRIGGER runs_current_attempt_{name} BEFORE {change} ON runs
        WHEN NOT EXISTS (
            SELECT 1 FROM run_attempts WHERE run_id = NEW.run_id AND attempt_id = NEW.attempt_id
        )
        BEGIN SELECT RAISE(ABORT, 'A run needs a saved row for its current attempt'); END
    """


def _only_written_by(version: int) -> str:
    """Reject writes from a ledger that opened the database before it was upgraded.

    Every ledger write adds an event, and version 1 can't check the schema again after
    opening it. Each later migration must drop this trigger and add one for its version.
    """
    return f"""
        CREATE TRIGGER run_events_ledger_version BEFORE INSERT ON run_events
        WHEN NEW.ledger_version IS NOT {version}
        BEGIN SELECT RAISE(ABORT, 'Another ModelForge version upgraded this run database. Restart ModelForge'); END
    """


def _frozen(table: str, label: str, columns: str) -> tuple[str, str]:
    """Reject changes to saved columns, and deleting saved rows."""
    return (f"""
        CREATE TRIGGER {table}_frozen BEFORE UPDATE OF {columns} ON {table}
        BEGIN SELECT RAISE(ABORT, '{label} cannot be changed'); END
    """, f"""
        CREATE TRIGGER {table}_kept BEFORE DELETE ON {table}
        BEGIN SELECT RAISE(ABORT, '{label} cannot be changed'); END
    """)


_STAGE = "stage TEXT NOT NULL CHECK (stage IN ('baseline', 'training', 'tuned'))"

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
        ALTER TABLE run_events ADD COLUMN ledger_version INTEGER
    """, """
        CREATE TABLE run_attempts (
            attempt_id TEXT PRIMARY KEY NOT NULL,
            run_id TEXT NOT NULL REFERENCES runs (run_id) DEFERRABLE INITIALLY DEFERRED,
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
    """, _current_attempt_exists("insert", "INSERT"),
     _current_attempt_exists("update", "UPDATE OF run_id, attempt_id"),
     _only_written_by(2)),
    # Experiments. A revision freezes its inputs. Each step keeps the exact request it replays,
    # and is bound once to the run that request queued. Nothing here is ever deleted.
    ("""
        CREATE TABLE experiment_revisions (
            revision_id TEXT PRIMARY KEY NOT NULL,
            experiment_id TEXT NOT NULL,
            number INTEGER NOT NULL CHECK (number > 0),
            request_key TEXT UNIQUE NOT NULL,
            mode TEXT NOT NULL CHECK (mode IN ('automatic', 'pause_after_baseline', 'manual')),
            definition_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            cancel_requested_at TEXT,
            UNIQUE (experiment_id, number)
        )
    """, *_frozen("experiment_revisions", "Experiment revisions",
                  "revision_id, experiment_id, number, request_key, mode, definition_json, created_at"),
     _write_once("experiment_revisions", "cancel_requested_at"),
     f"""
        CREATE TABLE experiment_approvals (
            revision_id TEXT NOT NULL REFERENCES experiment_revisions (revision_id),
            {_STAGE},
            approved_at TEXT NOT NULL,
            PRIMARY KEY (revision_id, stage)
        )
    """, *_frozen("experiment_approvals", "Experiment approvals", "revision_id, stage, approved_at"),
     f"""
        CREATE TABLE experiment_steps (
            submit_key TEXT PRIMARY KEY NOT NULL,
            revision_id TEXT NOT NULL REFERENCES experiment_revisions (revision_id),
            {_STAGE},
            dataset_id TEXT NOT NULL,
            version_id TEXT NOT NULL,
            manifest_sha256 TEXT NOT NULL,
            manifest_size_bytes INTEGER NOT NULL CHECK (manifest_size_bytes >= 0),
            request_json TEXT NOT NULL,
            prepared_at TEXT NOT NULL,
            run_id TEXT UNIQUE REFERENCES runs (run_id),
            error_json TEXT,
            UNIQUE (revision_id, stage, dataset_id, version_id)
        )
    """, *_frozen("experiment_steps", "Experiment steps",
                  "submit_key, revision_id, stage, dataset_id, version_id, manifest_sha256, "
                  "manifest_size_bytes, request_json, prepared_at"),
     _write_once("experiment_steps", "run_id"),
     "DROP TRIGGER run_events_ledger_version",
     _only_written_by(3)),
    # Targeted submissions. The worker a submission asked for is saved with the run, once, and apart
    # from the worker an attempt is later observed on. Runs saved earlier keep NULL: they asked for none.
    ("""
        ALTER TABLE runs ADD COLUMN requested_worker_id TEXT
    """, """
        CREATE TRIGGER runs_requested_worker_id_frozen BEFORE UPDATE OF requested_worker_id ON runs
        WHEN NEW.requested_worker_id IS NOT OLD.requested_worker_id
        BEGIN SELECT RAISE(ABORT, 'runs.requested_worker_id cannot be changed'); END
    """, "DROP TRIGGER run_events_ledger_version",
     _only_written_by(4)),
)
LEDGER_VERSION = len(_MIGRATIONS)


def migrate_run_metadata(db: sqlite3.Connection) -> None:
    """Apply missing schema changes atomically.

    The caller must hold the coordinator lock, and keep it for as long as it uses the database.
    """
    with db:
        db.execute("BEGIN IMMEDIATE")
        (version,) = db.execute("PRAGMA user_version").fetchone()
        if version > len(_MIGRATIONS):
            raise RuntimeError("Run metadata was created by a newer ModelForge version")
        for number, statements in enumerate(_MIGRATIONS[version:], start=version + 1):
            for statement in statements:
                db.execute(statement)
            db.execute(f"PRAGMA user_version = {number}")
