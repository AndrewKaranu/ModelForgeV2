"""Internal targeted submission: the requested worker is saved with the run and reserves its attempt.

Every case uses a scratch database. Nothing here starts a worker, an SSH connection or a GPU job.
"""

import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from run_controls import cancel, retry
from test_experiment_migration import build_version_2
from test_training_ledger import DRAFT, LOST, REQUEST

from modelforge import job_migrations
from modelforge.artifact_store import ArtifactStore
from modelforge.job_ledger import JobError, JobLedger
from modelforge.run_contracts import CpuJobRequest


class TargetedSubmissionTests(TestCase):
    def setUp(self):
        self.store = ArtifactStore(Path(self.enterContext(TemporaryDirectory())))
        self.ledger = JobLedger(self.store)
        self.ledger.migrate()

    def counts(self):
        with closing(sqlite3.connect(self.ledger.database_path)) as db:
            return tuple(db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                         for table in ("runs", "run_attempts", "run_events"))

    def observed(self, run):
        return self.ledger._attempt(run.run_id, run.attempt_id)["worker_id"]

    def refused(self, code, call, *args, **kwargs):
        before = self.counts()
        with self.assertRaises(JobError) as refused:
            call(*args, **kwargs)
        self.assertEqual(refused.exception.code, code)
        self.assertEqual(self.counts(), before)

    def test_one_transaction_saves_the_target_and_reserves_the_queued_attempt(self):
        run = self.ledger.submit(REQUEST, "run", DRAFT, worker_id="ssh-1")
        self.assertEqual(run.state, "queued")
        self.assertEqual(self.ledger.requested_worker(run.run_id), "ssh-1")
        self.assertEqual(self.observed(run), "ssh-1")
        self.assertIsNone(self.ledger.attempt(run.run_id, run.attempt_id).launched_at)
        self.assertEqual(self.counts(), (1, 1, 1))

    def test_a_failed_submission_leaves_no_run_no_key_and_no_reservation(self):
        with patch.object(JobLedger, "_append", side_effect=OSError("disk")), self.assertRaises(OSError):
            self.ledger.submit(REQUEST, "run", DRAFT, worker_id="ssh-1")
        self.assertEqual(self.counts(), (0, 0, 0))
        self.assertIsNone(self.ledger.find_submission(REQUEST, "run", "ssh-1"))
        # The key is free, so the same submission can be made again.
        self.assertEqual(self.ledger.requested_worker(self.ledger.submit(REQUEST, "run", DRAFT, worker_id="ssh-1").run_id), "ssh-1")

    def test_a_replay_of_the_same_target_returns_the_same_run_and_writes_nothing(self):
        run = self.ledger.submit(REQUEST, "run", DRAFT, worker_id="ssh-1")
        before = self.counts()
        self.assertEqual(self.ledger.submit(REQUEST, "run", DRAFT, worker_id="ssh-1"), run)
        self.assertEqual(self.ledger.find_submission(REQUEST, "run", "ssh-1"), run)
        self.assertEqual(self.counts(), before)

    def test_a_replay_with_another_target_or_none_conflicts_and_changes_nothing(self):
        run = self.ledger.submit(REQUEST, "run", DRAFT, worker_id="ssh-1")
        for replay in ({"worker_id": "ssh-2"}, {"worker_id": None}, {}):
            with self.subTest(replay=replay):
                self.refused("idempotency_conflict", self.ledger.submit, REQUEST, "run", DRAFT, **replay)
        for target in ("ssh-2", None):
            with self.subTest(find=target):
                self.refused("idempotency_conflict", self.ledger.find_submission, REQUEST, "run", target)
        self.assertEqual((self.ledger.requested_worker(run.run_id), self.observed(run)), ("ssh-1", "ssh-1"))

    def test_a_local_submission_never_answers_a_targeted_replay(self):
        local = self.ledger.submit(REQUEST, "run", DRAFT)
        self.assertIsNone(self.ledger.requested_worker(local.run_id))
        self.assertIsNone(self.observed(local))
        self.refused("idempotency_conflict", self.ledger.submit, REQUEST, "run", DRAFT, worker_id="ssh-1")
        self.assertIsNone(self.ledger.requested_worker(local.run_id))

    def test_the_reservation_keeps_the_local_queue_away_and_only_its_target_claims_it(self):
        run = self.ledger.submit(REQUEST, "run", DRAFT, worker_id="ssh-1")
        self.assertFalse(JobLedger(self.store).claim_training())
        self.assertEqual(self.ledger.get(run.run_id).state, "queued")
        self.refused("stale_attempt", self.ledger.claim_assigned_training, run.run_id, run.attempt_id, "ssh-2")
        claimed = self.ledger.claim_assigned_training(run.run_id, run.attempt_id, "ssh-1")
        self.assertEqual(claimed.worker_id, "ssh-1")
        # The request is a separate saved fact. A claim doesn't rewrite it.
        self.assertEqual(self.ledger.requested_worker(run.run_id), "ssh-1")

    def test_the_requested_worker_is_not_the_observed_worker(self):
        run = self.ledger.submit(REQUEST, "run", DRAFT, worker_id="ssh-1")
        with closing(sqlite3.connect(self.ledger.database_path)) as db:
            with self.assertRaisesRegex(sqlite3.IntegrityError, "cannot be changed"), db:
                db.execute("UPDATE runs SET requested_worker_id = 'ssh-2'")
            with self.assertRaisesRegex(sqlite3.IntegrityError, "cannot be changed"), db:
                db.execute("UPDATE runs SET requested_worker_id = NULL")
        self.assertEqual(self.ledger.requested_worker(run.run_id), "ssh-1")

    def test_a_retry_stays_reserved_for_the_requested_worker(self):
        run = self.ledger.submit(REQUEST, "run", DRAFT, worker_id="ssh-1")
        claimed = self.ledger.claim_assigned_training(run.run_id, run.attempt_id, "ssh-1")
        self.ledger.mark_launched(claimed, "ssh-1")
        self.ledger.interrupt(claimed, LOST)
        self.ledger.mark_released(claimed.attempt_id)
        newer = retry(self.ledger, run.run_id, start_from="beginning")
        self.assertNotEqual(newer.attempt_id, run.attempt_id)
        self.assertEqual(self.observed(newer), "ssh-1")
        self.assertFalse(self.ledger.claim_training())
        self.assertEqual(self.ledger.get(run.run_id).state, "queued")
        local = self.ledger.submit(REQUEST, "local", DRAFT)
        self.assertTrue(self.ledger.claim_training())
        self.assertEqual(self.ledger.get(local.run_id).state, "validating")
        self.assertEqual(self.ledger.get(run.run_id).state, "queued")

    def test_queued_target_can_be_cancelled_without_its_worker(self):
        run = self.ledger.submit(REQUEST, "run", DRAFT, worker_id="ssh-1")
        self.assertEqual(cancel(self.ledger, run.run_id).state, "cancelled")
        self.refused("stale_attempt", self.ledger.claim_assigned_training, run.run_id, run.attempt_id, "ssh-1")
        self.assertIsNone(self.ledger.attempt(run.run_id, run.attempt_id).launched_at)

    def test_invalid_targets_save_nothing(self):
        for invalid in ("", "  ", " ssh-1", "ssh-1 ", "ssh/one", "x" * 129):
            with self.subTest(target=invalid):
                self.refused("invalid_request", self.ledger.submit, REQUEST, "invalid", DRAFT, worker_id=invalid)
        self.refused("invalid_transition", self.ledger.submit, CpuJobRequest(kind="cpu_test", steps=1), "cpu",
                     worker_id="ssh-1")
        self.refused("training_unavailable", self.ledger.submit, REQUEST, "no-config", None, worker_id="ssh-1")


class TargetedUpgradeTests(TestCase):
    """Version 4 adds the requested worker to a version 3 database without touching what it saved."""

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.store = ArtifactStore(self.root)
        self.path = self.root / "runs.sqlite3"
        build_version_2(self.path)
        with closing(sqlite3.connect(self.path)) as db:
            with patch.object(job_migrations, "_MIGRATIONS", job_migrations._MIGRATIONS[:3]):
                job_migrations.migrate_run_metadata(db)
        self.version_3 = self.snapshot()
        self.assertEqual(self.version_3[0], 3)

    def snapshot(self):
        with closing(sqlite3.connect(self.path)) as db:
            return db.execute("PRAGMA user_version").fetchone()[0], list(db.iterdump())

    def test_a_failure_at_any_step_of_version_4_leaves_version_3_unchanged(self):
        *earlier, fourth = job_migrations._MIGRATIONS
        for step in range(len(fourth) + 1):
            failing = (*earlier, (*fourth[:step], "SELECT injected_failure()", *fourth[step:]))
            with self.subTest(step=step):
                with patch.object(job_migrations, "_MIGRATIONS", failing):
                    with self.assertRaisesRegex(sqlite3.OperationalError, "injected_failure"):
                        JobLedger(self.store).migrate()
                self.assertEqual(self.snapshot(), self.version_3)

    def test_upgraded_runs_asked_for_no_worker_and_new_ones_can_target_one(self):
        ledger = JobLedger(self.store)
        ledger.migrate()
        legacy = ledger.list(0, 100).runs
        self.assertTrue(legacy)
        self.assertEqual({ledger.requested_worker(run.run_id) for run in legacy}, {None})
        run = ledger.submit(REQUEST, "after-upgrade", DRAFT, worker_id="ssh-1")
        self.assertEqual((ledger.requested_worker(run.run_id), run.state), ("ssh-1", "queued"))

    def test_a_version_3_ledger_cannot_write_after_the_upgrade(self):
        ledger = JobLedger(self.store)
        ledger.migrate()
        run = next(run for run in ledger.list(0, 100).runs if run.state == "running")
        upgraded = self.snapshot()
        with closing(sqlite3.connect(self.path)) as db:
            with self.assertRaisesRegex(sqlite3.IntegrityError, "Another ModelForge version"), db:
                db.execute("""
                    INSERT INTO run_events (run_id, sequence, attempt_id, event_key, event_json, ledger_version)
                    VALUES (?, ?, ?, NULL, '{}', 3)
                """, (run.run_id, run.last_sequence + 1, run.attempt_id))
        self.assertEqual(self.snapshot(), upgraded)
