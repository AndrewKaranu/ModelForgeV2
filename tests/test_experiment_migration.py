"""Version 3 of the run database adds experiments. Every case uses a scratch database."""

import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from modelforge import job_migrations
from modelforge.artifact_store import ArtifactStore
from modelforge.job_ledger import JobLedger

V1 = Path(__file__).parent / "fixtures" / "run-metadata-v1.sql"
RUN_TABLES = ("runs", "run_events", "run_attempts", "run_checkpoints")
EXPERIMENT_TABLES = ("experiment_revisions", "experiment_approvals", "experiment_steps")


def build_version_2(path: Path) -> None:
    """A database exactly as the version 2 ledger left it, upgraded from the version 1 fixture."""
    with closing(sqlite3.connect(path)) as db:
        db.executescript(V1.read_text(encoding="utf-8"))
        db.execute("PRAGMA user_version = 1")
        with patch.object(job_migrations, "_MIGRATIONS", job_migrations._MIGRATIONS[:2]):
            job_migrations.migrate_run_metadata(db)


class ExperimentMigrationTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.store = ArtifactStore(self.root)
        self.path = self.root / "runs.sqlite3"
        build_version_2(self.path)
        self.version_2 = self.snapshot()
        self.assertEqual(self.version_2[0], 2)

    def connect(self):
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        return closing(db)

    def snapshot(self):
        with self.connect() as db:
            (version,) = db.execute("PRAGMA user_version").fetchone()
            return version, list(db.iterdump())

    def rows(self, tables):
        with self.connect() as db:
            return {table: [tuple(row) for row in db.execute(f"SELECT * FROM {table} ORDER BY rowid")]
                    for table in tables}

    def upgrade(self, store=None):
        ledger = JobLedger(store or self.store)
        ledger.migrate()
        return ledger

    def test_version_2_upgrade_keeps_every_run_and_adds_empty_experiment_tables(self):
        saved = self.rows(RUN_TABLES)
        self.assertTrue(saved["runs"] and saved["run_events"] and saved["run_attempts"])
        ledger = self.upgrade()
        self.assertEqual(self.snapshot()[0], job_migrations.LEDGER_VERSION)
        self.assertEqual(job_migrations.LEDGER_VERSION, 4)
        # Version 4 adds one empty column to runs, so compare the rows saved before it.
        upgraded = self.rows(RUN_TABLES)
        self.assertEqual([row[:-1] for row in upgraded["runs"]], saved["runs"])
        self.assertEqual([row[-1] for row in upgraded["runs"]], [None] * len(saved["runs"]))
        self.assertEqual({t: upgraded[t] for t in RUN_TABLES if t != "runs"},
                         {t: saved[t] for t in RUN_TABLES if t != "runs"})
        self.assertEqual(self.rows(EXPERIMENT_TABLES), {table: [] for table in EXPERIMENT_TABLES})
        with self.connect() as db:
            self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])
            self.assertEqual(db.execute("PRAGMA integrity_check").fetchone()[0], "ok")
        self.assertEqual(len(ledger.list(0, 100).runs), len(saved["runs"]))

    def test_a_failure_at_any_step_of_version_3_leaves_version_2_unchanged(self):
        first, second, third, _fourth = job_migrations._MIGRATIONS
        for step in range(len(third) + 1):
            failing = (first, second, (*third[:step], "SELECT injected_failure()", *third[step:]))
            with self.subTest(step=step):
                with patch.object(job_migrations, "_MIGRATIONS", failing):
                    with self.assertRaisesRegex(sqlite3.OperationalError, "injected_failure"):
                        self.upgrade()
                self.assertEqual(self.snapshot(), self.version_2)
        self.upgrade()
        self.assertEqual(self.snapshot()[0], job_migrations.LEDGER_VERSION)

    def test_a_fresh_database_matches_an_upgraded_version_2_database(self):
        self.upgrade()
        fresh = self.upgrade(ArtifactStore(Path(self.enterContext(TemporaryDirectory()))))
        # The version 1 fixture's SQL text has different whitespace, so compare text only for version 3's objects.
        schema = """
            SELECT type, name, tbl_name,
                CASE WHEN name LIKE 'experiment%' OR name = 'run_events_ledger_version' THEN sql END
            FROM sqlite_master ORDER BY type, name
        """
        columns = "SELECT m.name, c.name, c.type, c.[notnull], c.dflt_value, c.pk FROM sqlite_master AS m " \
            "JOIN pragma_table_info(m.name) AS c WHERE m.type = 'table' ORDER BY m.name, c.cid"
        with self.connect() as upgraded, closing(sqlite3.connect(fresh.database_path)) as created:
            for query in (schema, columns):
                self.assertEqual([tuple(row) for row in upgraded.execute(query)], created.execute(query).fetchall())
            self.assertEqual(created.execute("PRAGMA user_version").fetchone()[0], job_migrations.LEDGER_VERSION)

    def test_reopening_changes_nothing_and_version_2_refuses_the_upgraded_database(self):
        self.upgrade()
        upgraded = self.snapshot()
        self.upgrade()
        self.assertEqual(self.snapshot(), upgraded)
        # Rolling back the code without restoring a backup must refuse, not write.
        with patch.object(job_migrations, "_MIGRATIONS", job_migrations._MIGRATIONS[:2]):
            with self.assertRaisesRegex(RuntimeError, "newer ModelForge version"):
                self.upgrade()
        self.assertEqual(self.snapshot(), upgraded)

    def test_a_version_2_ledger_cannot_write_after_the_upgrade(self):
        ledger = self.upgrade()
        run = next(run for run in ledger.list(0, 100).runs if run.state == "running")
        upgraded = self.snapshot()
        with self.connect() as db:
            with self.assertRaisesRegex(sqlite3.IntegrityError, "Another ModelForge version"), db:
                db.execute("""
                    INSERT INTO run_events (run_id, sequence, attempt_id, event_key, event_json, ledger_version)
                    VALUES (?, ?, ?, NULL, '{}', 2)
                """, (run.run_id, run.last_sequence + 1, run.attempt_id))
        self.assertEqual(self.snapshot(), upgraded)

    def test_experiment_records_keep_their_frozen_values(self):
        ledger = self.upgrade()
        run_id = ledger.list(0, 1).runs[0].run_id
        with self.connect() as db:
            db.execute("PRAGMA foreign_keys = ON")
            with db:
                db.execute("""
                    INSERT INTO experiment_revisions (
                        revision_id, experiment_id, number, request_key, mode, definition_json, created_at
                    ) VALUES ('rev', 'exp', 1, 'key', 'manual', '{}', 'now')
                """)
                db.execute("INSERT INTO experiment_approvals VALUES ('rev', 'baseline', 'now')")
                db.execute("""
                    INSERT INTO experiment_steps (
                        submit_key, revision_id, stage, dataset_id, version_id, manifest_sha256,
                        manifest_size_bytes, request_json, prepared_at
                    ) VALUES ('step', 'rev', 'baseline', 'd', 'v', ?, 1, '{}', 'now')
                """, ("a" * 64,))
                db.execute("UPDATE experiment_revisions SET cancel_requested_at = 'later'")
                db.execute("UPDATE experiment_steps SET run_id = ?", (run_id,))
                # Saving the same value again is allowed, so a repeated write has no effect.
                db.execute("UPDATE experiment_steps SET run_id = ?", (run_id,))
            refused = {
                "revisions cannot be changed": [
                    "UPDATE experiment_revisions SET definition_json = '{\"other\":1}'",
                    "UPDATE experiment_revisions SET mode = 'automatic'",
                    "DELETE FROM experiment_revisions"],
                "cancel_requested_at is already saved": [
                    "UPDATE experiment_revisions SET cancel_requested_at = NULL"],
                "approvals cannot be changed": [
                    "UPDATE experiment_approvals SET stage = 'training'", "DELETE FROM experiment_approvals"],
                "steps cannot be changed": [
                    "UPDATE experiment_steps SET request_json = '{\"other\":1}'", "DELETE FROM experiment_steps"],
                "run_id is already saved": ["UPDATE experiment_steps SET run_id = NULL"],
                "FOREIGN KEY": [
                    "INSERT INTO experiment_approvals VALUES ('missing', 'baseline', 'now')"],
                "CHECK": [
                    "INSERT INTO experiment_approvals VALUES ('rev', 'export', 'now')"],
            }
            saved = self.snapshot()
            for message, statements in refused.items():
                for statement in statements:
                    with self.subTest(statement=statement):
                        with self.assertRaisesRegex(sqlite3.IntegrityError, message), db:
                            db.execute(statement)
            with self.assertRaisesRegex(sqlite3.IntegrityError, "FOREIGN KEY"), db:
                db.execute("""
                    INSERT INTO experiment_steps (
                        submit_key, revision_id, stage, dataset_id, version_id, manifest_sha256,
                        manifest_size_bytes, request_json, prepared_at, run_id
                    ) VALUES ('other', 'rev', 'tuned', 'd', 'v', ?, 1, '{}', 'now', 'missing-run')
                """, ("a" * 64,))
        self.assertEqual(self.snapshot(), saved)
