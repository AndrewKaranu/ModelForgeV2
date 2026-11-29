"""Upgrades of the run database, starting from one written by the version 1 ledger."""

import io
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient

from modelforge import job_migrations
from modelforge.api import local_app
from modelforge.artifact_store import ArtifactStore
from modelforge.coordinator_lock import coordinator_lock
from modelforge.job_ledger import JobLedger
from modelforge.run_contracts import CpuJobArtifact
from modelforge.training_contracts import RunEvent, validate_run_events

V1 = Path(__file__).parent / "fixtures" / "run-metadata-v1.sql"
V1_COLUMNS = (
    "run_id, submit_key, request_json, attempt_id, fence, state, created_at, updated_at, last_sequence, artifact_json"
)
ATTEMPTS = {"retried": 4, "requeued": 2}
ERRORS = {
    "failed": "runtime_error", "cancelled": "cancelled_by_user", "interrupted": "worker_disconnected",
    "unreadable": "config_invalid",
}


class RunMigrationTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.store = ArtifactStore(self.root)
        self.path = self.root / "runs.sqlite3"
        with self.connect() as db:
            db.executescript(V1.read_text(encoding="utf-8"))
            db.execute("PRAGMA user_version = 1")
        self.before = self.snapshot()

    def connect(self):
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        return closing(db)

    def snapshot(self):
        with self.connect() as db:
            (version,) = db.execute("PRAGMA user_version").fetchone()
            return version, list(db.iterdump())

    def saved(self):
        """Everything version 1 stored."""
        with self.connect() as db:
            return [
                [tuple(row) for row in db.execute(f"SELECT {V1_COLUMNS} FROM runs ORDER BY rowid")],
                [tuple(row) for row in db.execute("SELECT * FROM run_events ORDER BY run_id, sequence")],
            ]

    def runs(self):
        with self.connect() as db:
            return {row["submit_key"]: row["run_id"] for row in db.execute("SELECT submit_key, run_id FROM runs")}

    def test_upgrade_keeps_every_saved_value_and_adds_attempts_and_errors(self):
        saved = self.saved()
        ledger = JobLedger(self.store)
        self.assertEqual(self.saved(), saved)
        self.assertEqual(self.snapshot()[0], len(job_migrations._MIGRATIONS))
        with self.connect() as db:
            self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])
            self.assertEqual(db.execute("PRAGMA integrity_check").fetchone()[0], "ok")

        states = set()
        for key, run_id in self.runs().items():
            with self.subTest(run=key):
                run, events = ledger.get(run_id), ledger.events(run_id, 0, 100).events
                self.assertEqual(validate_run_events(events), run.state)
                states.add(run.state)
                self.assertEqual((run.kind, run.worker, run.worker_active), ("cpu_test", None, False))
                self.assertEqual(run.request is None, key == "unreadable")
                self.assertEqual(run.error.code if run.error else None, ERRORS.get(key))

                attempts = ledger.attempts(run_id, 0, 100).attempts
                queued = [e for e in events if e.payload.type == "state_changed" and e.payload.to_state == "queued"]
                self.assertEqual(len(attempts), ATTEMPTS.get(key, 1))
                self.assertEqual(
                    [(a.number, a.attempt_id, a.created_at) for a in reversed(attempts)],
                    [(number, e.attempt_id, e.at) for number, e in enumerate(queued, start=1)],
                )
                self.assertEqual((attempts[0].attempt_id, attempts[0].number), (run.attempt_id, run.attempt_number))
                for attempt in attempts:
                    self.assertEqual(
                        (attempt.start_checkpoint_id, attempt.resolved_config, attempt.runtime, attempt.worker,
                         attempt.launched_at, attempt.released_at), (None,) * 6)
                self.assertEqual(ledger.checkpoints(run_id, 0, 100).checkpoints, ())
        self.assertEqual(states, {
            "queued", "validating", "running", "finalizing", "succeeded", "failed", "cancelled", "interrupted",
        })

    def test_upgraded_runs_recover_retry_and_return_their_artifacts_through_the_api(self):
        runs = self.runs()
        for key in ("succeeded", "retried"):
            with self.connect() as db:
                row = db.execute("SELECT * FROM runs WHERE run_id = ?", (runs[key],)).fetchone()
            artifact = CpuJobArtifact(
                kind="cpu_test", run_id=row["run_id"], attempt_id=row["attempt_id"], steps=2, result_sha256="a" * 64,
            )
            stored = self.store.put(io.BytesIO(artifact.model_dump_json().encode("utf-8")))
            self.assertEqual(json.loads(row["artifact_json"]), stored.model_dump())

        with patch.dict("os.environ", {"MODELFORGE_DATA_DIR": str(self.root), "MODELFORGE_WEB_DIST": ""}):
            with TestClient(local_app()) as client:
                for key in ("validating", "running", "finalizing"):
                    run = client.get(f"/api/runs/{runs[key]}").json()
                    self.assertEqual((run["state"], run["error"]["code"]), ("interrupted", "worker_disconnected"))
                for key in ("succeeded", "retried"):
                    self.assertEqual(client.get(f"/api/runs/{runs[key]}/artifact").json()["run_id"], runs[key])
                retried = client.post(f"/api/runs/{runs['interrupted']}/retry").json()
                self.assertEqual((retried["attempt_number"], retried["error"]), (2, None))

    def test_a_failure_at_any_step_leaves_version_1_unchanged(self):
        first, second = job_migrations._MIGRATIONS
        for step in range(len(second) + 1):
            failing = (first, (*second[:step], "SELECT injected_failure()", *second[step:]))
            with self.subTest(step=step):
                with patch.object(job_migrations, "_MIGRATIONS", failing):
                    with self.assertRaisesRegex(sqlite3.OperationalError, "injected_failure"):
                        JobLedger(self.store)
                self.assertEqual(self.snapshot(), self.before)
        self.assertEqual(len(JobLedger(self.store).list(0, 100).runs), len(self.runs()))

    def test_reopening_an_upgraded_database_changes_nothing_and_needs_no_lock(self):
        JobLedger(self.store)
        upgraded = self.snapshot()
        with coordinator_lock(self.root):
            JobLedger(self.store)
        self.assertEqual(self.snapshot(), upgraded)

    def test_upgrade_stops_while_another_controller_owns_the_directory(self):
        with coordinator_lock(self.root):
            with self.assertRaisesRegex(RuntimeError, "Another controller"):
                JobLedger(self.store)
            self.assertEqual(self.snapshot(), self.before)
        JobLedger(self.store)

    def test_a_newer_database_is_refused_without_changes(self):
        with self.connect() as db:
            db.execute(f"PRAGMA user_version = {len(job_migrations._MIGRATIONS) + 1}")
        newer = self.snapshot()
        with self.assertRaisesRegex(RuntimeError, "newer ModelForge version"):
            JobLedger(self.store)
        self.assertEqual(self.snapshot(), newer)

    def test_a_new_database_matches_an_upgraded_one(self):
        JobLedger(self.store)
        other = JobLedger(ArtifactStore(Path(self.enterContext(TemporaryDirectory()))))
        schema = "SELECT type, name, tbl_name FROM sqlite_master ORDER BY type, name"
        columns = "SELECT m.name, c.name, c.type, c.[notnull], c.dflt_value FROM sqlite_master AS m " \
            "JOIN pragma_table_info(m.name) AS c WHERE m.type = 'table' ORDER BY m.name, c.cid"
        with self.connect() as upgraded, closing(sqlite3.connect(other.database_path)) as created:
            for query in (schema, columns):
                self.assertEqual(
                    [tuple(row) for row in upgraded.execute(query)], created.execute(query).fetchall())

    def test_saved_values_can_be_set_once_and_never_changed(self):
        JobLedger(self.store)
        for table, column in (
            ("runs", "config_json"), ("run_attempts", "config_json"),
            ("run_attempts", "runtime_json"), ("run_attempts", "preflight_json"),
        ):
            with self.subTest(table=table, column=column), self.connect() as db:
                update = f"UPDATE {table} SET {column} = ?"
                with db:
                    db.execute(update, ("first",))
                    db.execute(update, ("first",))
                for changed in ("second", None):
                    with self.assertRaisesRegex(sqlite3.IntegrityError, "cannot be changed"), db:
                        db.execute(update, (changed,))
                self.assertEqual({row[0] for row in db.execute(f"SELECT {column} FROM {table}")}, {"first"})

    def test_attempts_and_checkpoints_cannot_belong_to_another_run(self):
        ledger = JobLedger(self.store)
        runs = self.runs()
        first, second = ledger.get(runs["failed"]), ledger.get(runs["interrupted"])
        insert = """
            INSERT INTO run_checkpoints (checkpoint_id, run_id, attempt_id, global_step, manifest_json, created_at)
            VALUES (?, ?, ?, ?, '{}', '2026-11-29T00:00:00+00:00')
        """
        with self.connect() as db:
            db.execute("PRAGMA foreign_keys = ON")
            with db:
                db.execute(insert, ("ckpt", first.run_id, first.attempt_id, 10))
            for statement, values in (
                (insert, ("foreign", second.run_id, first.attempt_id, 20)),
                (insert, ("repeat", first.run_id, first.attempt_id, 10)),
                ("UPDATE run_attempts SET start_checkpoint_id = 'ckpt' WHERE attempt_id = ?", (second.attempt_id,)),
                ("INSERT INTO run_attempts (attempt_id, run_id, number, created_at) VALUES ('x', ?, 1, '')",
                 (first.run_id,)),
            ):
                with self.subTest(values=values), self.assertRaises(sqlite3.IntegrityError), db:
                    db.execute(statement, values)

    def test_event_fixtures_are_version_1_events(self):
        with self.connect() as db:
            for row in db.execute("SELECT event_json FROM run_events"):
                self.assertEqual(RunEvent.model_validate_json(row["event_json"]).model_dump_json(), row["event_json"])
