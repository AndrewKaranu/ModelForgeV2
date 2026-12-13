"""Journal, file, and lock rules for training attempts, without running a supervisor."""

import io
import json
import os
import signal
import sqlite3
import subprocess
import sys
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory
from threading import Timer
from unittest import TestCase, skipUnless
from unittest.mock import patch

from run_controls import cancel, retry

from modelforge.artifact_store import ArtifactIntegrityError, ArtifactStore
from modelforge.checkpoint_store import CheckpointError, CheckpointStore, checkpoint_id, matches
from modelforge.dataset_contracts import ArtifactRef
from modelforge.job_ledger import Attempt, JobError, JobLedger
from modelforge.local_attempt_host import JournalError, LocalAttemptHost, worker_environment
from modelforge.process_lock import gpu_lock_path, is_locked, try_lock, wait_for_lock
from modelforge.run_contracts import CpuJobRequest, PreflightReport, SftJobRequest
from modelforge.training_contracts import (
    ArtifactFile,
    CheckpointManifest,
    LogLine,
    MetricPoint,
    ModelArtifactManifest,
    ModelRecipe,
    RunError,
    finalize_precision,
    resolve_sft_request,
    validate_run_events,
)
from modelforge.worker_protocol import (
    AttemptFailed,
    AttemptSpec,
    CheckpointReported,
    ModelSaved,
    PreflightOutcome,
    PreflightReported,
    StateEntered,
    UnsafeFileError,
    ValuesPinned,
    WorkerMessage,
    measure_files,
    open_worker_file,
    remove_folder,
    write_new,
)

FIXTURES = Path(__file__).resolve().parents[1] / "contracts" / "fixtures" / "training"
MODEL = ModelArtifactManifest.model_validate_json((FIXTURES / "model-artifact.json").read_bytes())
RECIPE = ModelRecipe.model_validate_json((FIXTURES / "recipe-llama32-1b-qlora.json").read_bytes())
REQUEST = SftJobRequest.model_validate_json(json.dumps(
    {"kind": "sft", "sft": json.loads((FIXTURES / "sft-request-full.json").read_text())}))
DRAFT = resolve_sft_request(REQUEST.sft, {RECIPE.recipe_id: RECIPE})
CONFIG = finalize_precision(DRAFT, "bf16")
RUNTIME = MODEL.runtime
CHECKPOINT = CheckpointManifest.model_validate_json((FIXTURES / "checkpoint-resumable.json").read_bytes())
LOST = RunError(code="worker_disconnected", message="Lost.", retryable=True)
START = datetime(2026, 11, 29, tzinfo=UTC)


class JournalTests(TestCase):
    def setUp(self):
        self.store = ArtifactStore(Path(self.enterContext(TemporaryDirectory())))
        self.ledger = JobLedger(self.store)
        self.ledger.migrate()
        self.run_id = self.ledger.submit(REQUEST, "run", DRAFT).run_id
        self.claim()

    def claim(self):
        self.assertTrue(self.ledger.claim_training())
        (self.attempt,) = [a for a in self.ledger.training_attempts() if a.active]
        self.number = 0

    def message(self, body, number=None, **changes):
        return WorkerMessage(**{
            "schema_version": 1, "attempt_id": self.attempt.attempt_id, "fence": self.attempt.fence,
            "number": number or self.number + 1, "at": START + timedelta(seconds=number or self.number + 1),
            "body": body, **changes,
        })

    def apply(self, body, **changes):
        message = self.message(body, **changes)
        self.ledger.apply(self.attempt, message)
        self.number = message.number
        return message

    def put(self, document):
        ref = self.store.put(io.BytesIO(document.model_dump_json().encode()))
        return ArtifactFile(path="document.json", artifact=ref)

    def preflight(self, passed=True, **changes):
        issues = {} if passed else {"worker_issues": ({"code": "gpu_busy", "message": "Busy."},)}
        report = PreflightReport.model_validate_json(json.dumps({
            "schema_version": 1, "run_id": self.run_id, "attempt_id": self.attempt.attempt_id,
            "created_at": START.isoformat(), "passed": passed, **issues, **changes,
        }))
        return PreflightReported(report=self.put(report))

    def model(self, **changes):
        manifest = MODEL.model_copy(update={
            "run_id": self.run_id, "attempt_id": self.attempt.attempt_id, "resolved_config": CONFIG, **changes})
        return ModelSaved(manifest=self.put(manifest))

    def checkpoint(self, step, **changes):
        return CheckpointReported(manifest=self.put(CHECKPOINT.model_copy(update={
            "checkpoint_id": checkpoint_id(self.attempt.attempt_id, step), "run_id": self.run_id,
            "attempt_id": self.attempt.attempt_id, "global_step": step, "config_sha256": CONFIG.config_sha256,
            "train_dataset": CONFIG.train_dataset, "runtime": RUNTIME, **changes,
        })))

    def resume(self, step):
        """Interrupt the run after saving a checkpoint, then start an attempt from it."""
        self.to_running()
        self.apply(self.checkpoint(step))
        source = checkpoint_id(self.attempt.attempt_id, step)
        self.ledger.interrupt(self.attempt, LOST)
        retry(self.ledger, self.run_id, self.attempt.attempt_id)
        self.claim()
        self.apply(self.preflight())
        return source

    def snapshot(self):
        with closing(sqlite3.connect(self.ledger.database_path)) as db:
            return list(db.iterdump())

    def assert_refused(self, body, code="journal_invalid", **changes):
        before = self.snapshot()
        with self.assertRaises(JobError) as refused:
            self.ledger.apply(self.attempt, self.message(body, **changes))
        self.assertEqual(refused.exception.code, code)
        self.assertEqual(self.snapshot(), before)

    def to_running(self):
        for body in (self.preflight(), ValuesPinned(config=CONFIG, runtime=RUNTIME), StateEntered(state="running")):
            self.apply(body)

    def to_finalizing(self):
        self.to_running()
        self.apply(StateEntered(state="finalizing"))

    def assert_saved_all_or_nothing(self, message, triggers):
        """A failure at any of these writes must change nothing, and the message can be saved later."""
        before = self.snapshot()
        for number, trigger in enumerate(triggers):
            name = f"injected_{number}"
            with closing(sqlite3.connect(self.ledger.database_path)) as db, db:
                event, _, condition = trigger.partition(" WHEN ")
                db.execute(f"CREATE TRIGGER {name} {event} {'WHEN ' + condition if condition else ''} "
                           "BEGIN SELECT RAISE(FAIL, 'injected'); END")
            with self.subTest(trigger), self.assertRaisesRegex(sqlite3.IntegrityError, "injected"):
                self.ledger.apply(self.attempt, message)
            with closing(sqlite3.connect(self.ledger.database_path)) as db, db:
                db.execute(f"DROP TRIGGER {name}")
            self.assertEqual(self.snapshot(), before)
        self.ledger.apply(self.attempt, message)

    def test_messages_are_saved_once_in_order_with_their_own_times(self):
        saved = [self.apply(body) for body in (
            self.preflight(), ValuesPinned(config=CONFIG, runtime=RUNTIME), StateEntered(state="running"),
            MetricPoint(type="metric", step=1, epoch=1.0, loss=1.0), StateEntered(state="finalizing"), self.model(),
        )]
        run, after = self.ledger.get(self.run_id), self.snapshot()
        self.assertEqual(run.state, "succeeded")
        self.assertGreater(run.updated_at, START + timedelta(seconds=10))
        events = self.ledger.events(self.run_id, 0, 100).events
        self.assertEqual(validate_run_events(events), "succeeded")
        self.assertEqual([event.at for event in events[2:]], [m.at for m in saved] + [saved[-1].at])

        for message in saved:
            self.ledger.apply(self.attempt, message)
        self.assertEqual(self.snapshot(), after)
        changed = LogLine(type="log", stream="system", text="changed")
        for number in range(1, 7):
            self.assert_refused(changed, number=number)
        self.assert_refused(changed, number=8)
        self.assert_refused(changed, "stale_attempt", number=7)

    def test_every_message_needs_the_current_attempt_and_fence(self):
        old = self.attempt
        log = LogLine(type="log", stream="system", text="old")
        for changes in ({"attempt_id": "other"}, {"fence": "other"}):
            self.assert_refused(log, "stale_attempt", **changes)
        self.ledger.interrupt(old, LOST)
        bodies = (
            log, self.preflight(), ValuesPinned(config=CONFIG, runtime=RUNTIME), StateEntered(state="running"),
            MetricPoint(type="metric", step=1, epoch=1.0, loss=1.0), self.checkpoint(1), self.model(),
            AttemptFailed(error=LOST),
        )
        retry(self.ledger, self.run_id, self.attempt.attempt_id)
        self.claim()
        current, before = self.attempt, self.snapshot()
        mixed = type(old)(**{**vars(current), "fence": old.fence})
        for owner in (old, mixed):
            for body in bodies:
                message = WorkerMessage(
                    schema_version=1, attempt_id=owner.attempt_id, fence=owner.fence, number=1, at=START, body=body)
                with self.subTest(owner=owner.attempt_id == current.attempt_id, body=body.type):
                    with self.assertRaises(JobError) as refused:
                        self.ledger.apply(owner, message)
                    self.assertEqual(refused.exception.code, "stale_attempt")
            for change in (self.ledger.interrupt, self.ledger.fail):
                with self.assertRaises(JobError):
                    change(owner, LOST)
            for change in (lambda: self.ledger.mark_launched(owner, "x"), lambda: self.ledger.training_config(owner)):
                with self.assertRaises(JobError):
                    change()
        self.assertEqual(self.snapshot(), before)

    def test_preflight_and_saved_values_must_come_before_training(self):
        values = ValuesPinned(config=CONFIG, runtime=RUNTIME)
        metric = MetricPoint(type="metric", step=1, epoch=1.0, loss=1.0)
        for body in (values, StateEntered(state="running"), StateEntered(state="finalizing"), metric, self.model()):
            self.assert_refused(body)
        self.apply(self.preflight())
        for body in (self.preflight(), StateEntered(state="running"), metric):
            self.assert_refused(body)
        self.apply(values)
        for body in (values, StateEntered(state="finalizing"), metric, self.model()):
            self.assert_refused(body)
        self.apply(StateEntered(state="running"))
        for body in (self.preflight(), values, StateEntered(state="running"), self.model()):
            self.assert_refused(body)
        self.apply(metric)

    def test_values_are_not_saved_after_a_failed_preflight(self):
        self.apply(self.preflight(passed=False))
        self.assert_refused(ValuesPinned(config=CONFIG, runtime=RUNTIME))

    def test_saved_values_must_match_the_run(self):
        self.apply(self.preflight())
        other = resolve_sft_request(REQUEST.sft.model_copy(update={
            "settings": REQUEST.sft.settings.model_copy(update={"seed": 99})}), {RECIPE.recipe_id: RECIPE})
        for config, runtime in (
            (DRAFT, RUNTIME), (finalize_precision(other, "bf16"), RUNTIME),
            (CONFIG, RUNTIME.model_copy(update={"runtime_id": "other"})),
        ):
            self.assert_refused(ValuesPinned(config=config, runtime=runtime))
        self.apply(ValuesPinned(config=CONFIG, runtime=RUNTIME))

        self.ledger.interrupt(self.attempt, LOST)
        retry(self.ledger, self.run_id, self.attempt.attempt_id)
        self.claim()
        self.assertEqual(self.ledger.training_config(self.attempt), CONFIG)
        self.apply(self.preflight())
        self.assert_refused(ValuesPinned(config=finalize_precision(DRAFT, "fp16"), runtime=RUNTIME))
        # Another worker can have another runtime. That matters only when resuming from a checkpoint.
        self.apply(ValuesPinned(config=CONFIG, runtime=RUNTIME.model_copy(update={"driver_version": "new"})))

    def test_reports_and_models_must_belong_to_the_attempt(self):
        for changes in ({"run_id": "other"}, {"attempt_id": "other"}):
            before = self.snapshot()
            with self.assertRaises(ArtifactIntegrityError):
                self.ledger.apply(self.attempt, self.message(self.preflight(**changes)))
            self.assertEqual(self.snapshot(), before)
        self.to_finalizing()
        for changes in (
            {"run_id": "other"}, {"attempt_id": "other"}, {"runtime": RUNTIME.model_copy(update={"gpu_name": "other"})},
            {"resolved_config": finalize_precision(DRAFT, "fp16")},
        ):
            with self.subTest(changes=list(changes)):
                self.assert_refused(self.model(**changes), "artifact_invalid")
        invalid = ArtifactFile(path="x", artifact=self.store.put(io.BytesIO(b"{}")))
        self.assert_refused(ModelSaved(manifest=invalid), "artifact_invalid")

    def test_a_failed_save_keeps_nothing_and_can_be_repeated(self):
        self.to_finalizing()
        self.assert_saved_all_or_nothing(self.message(self.model()), (
            "AFTER INSERT ON run_events", "AFTER UPDATE OF artifact_json ON runs",
            "AFTER UPDATE OF state ON runs WHEN NEW.state = 'succeeded'",
            "AFTER UPDATE OF journal_position ON run_attempts",
        ))
        self.assertEqual(self.ledger.get(self.run_id).state, "succeeded")

    def test_a_checkpoint_and_the_ones_it_replaces_change_together(self):
        self.to_running()
        for step in (1, 2, 3):
            self.apply(self.checkpoint(step))
        message = self.message(self.checkpoint(4))
        self.assert_saved_all_or_nothing(message, (
            "AFTER INSERT ON run_checkpoints", "AFTER UPDATE OF expired_at ON run_checkpoints",
            "AFTER INSERT ON run_events", "AFTER UPDATE OF journal_position ON run_attempts",
        ))
        after = self.snapshot()
        self.ledger.apply(self.attempt, message)
        self.assertEqual(self.snapshot(), after)
        saved = self.ledger.checkpoints(self.run_id, 0, 10).checkpoints
        self.assertEqual([(item.global_step, item.available) for item in saved],
                         [(4, True), (3, True), (2, True), (1, False)])
        self.assertEqual(saved[0].created_at, CHECKPOINT.created_at)
        validate_run_events(self.ledger.events(self.run_id, 0, 100).events)

    def test_a_checkpoint_needs_the_right_state_owner_values_and_step(self):
        self.assert_refused(self.checkpoint(1))
        self.to_running()
        for changes in (
            {"run_id": "other"}, {"attempt_id": "other"}, {"checkpoint_id": "../../outside"},
            {"checkpoint_id": checkpoint_id(self.attempt.attempt_id, 2)}, {"kind": "weights_only"},
            {"config_sha256": DRAFT.config_sha256},
            {"train_dataset": CONFIG.train_dataset.model_copy(update={"version_id": "other"})},
            {"runtime": RUNTIME.model_copy(update={"gpu_name": "other"})},
        ):
            with self.subTest(changes=changes):
                self.assert_refused(self.checkpoint(1, **changes), "artifact_invalid")
        invalid = ArtifactFile(path="x", artifact=self.store.put(io.BytesIO(b"{}")))
        self.assert_refused(CheckpointReported(manifest=invalid), "artifact_invalid")
        self.apply(self.checkpoint(5))
        for step in (5, 4):
            self.assert_refused(self.checkpoint(step))
        self.apply(StateEntered(state="finalizing"))
        self.apply(self.checkpoint(6))

    def test_a_resumed_attempt_saves_where_it_started(self):
        source = self.resume(5)
        for start in (None, "other"):
            self.assert_refused(ValuesPinned(config=CONFIG, runtime=RUNTIME, start_checkpoint_id=start))
        before = self.snapshot()
        with self.assertRaises(CheckpointError) as refused:
            self.ledger.apply(self.attempt, self.message(ValuesPinned(
                config=CONFIG, runtime=RUNTIME.model_copy(update={"packages": {"other": "1"}}),
                start_checkpoint_id=source,
            )))
        self.assertEqual(refused.exception.error.code, "checkpoint_incompatible")
        self.assertEqual(self.snapshot(), before)
        # Another GPU can resume.
        runtime = RUNTIME.model_copy(update={"gpu_name": "other"})
        self.apply(ValuesPinned(config=CONFIG, runtime=runtime, start_checkpoint_id=source))
        pinned = self.ledger.events(self.run_id, 0, 100).events[-1].payload
        self.assertEqual((pinned.start_checkpoint_id, pinned.start_step), (source, 5))
        self.apply(StateEntered(state="running"))
        for step in (4, 5):
            self.assert_refused(self.checkpoint(step, runtime=runtime))
        self.apply(self.checkpoint(6, runtime=runtime))

    def test_an_attempt_without_a_checkpoint_cannot_claim_one(self):
        self.to_running()
        self.apply(self.checkpoint(5))
        source = checkpoint_id(self.attempt.attempt_id, 5)
        self.ledger.interrupt(self.attempt, LOST)
        retry(self.ledger, self.run_id, start_from="beginning")
        self.claim()
        self.apply(self.preflight())
        self.assertIsNone(self.ledger.start_checkpoint(self.attempt))
        self.assert_refused(ValuesPinned(config=CONFIG, runtime=RUNTIME, start_checkpoint_id=source))

    def test_a_final_error_interrupts_or_fails_the_run(self):
        self.apply(AttemptFailed(error=LOST))
        self.assertEqual(self.ledger.get(self.run_id).state, "interrupted")
        retry(self.ledger, self.run_id, self.attempt.attempt_id)
        self.claim()
        self.apply(AttemptFailed(error=RunError(code="out_of_memory", message="Full.", retryable=False)))
        self.assertEqual(self.ledger.get(self.run_id).state, "failed")

    def test_cpu_methods_cannot_change_training(self):
        attempt = Attempt(self.attempt.run_id, self.attempt.attempt_id, self.attempt.fence, 1)
        before = self.snapshot()
        for change in (
            lambda: self.ledger.advance(attempt, "running"),
            lambda: self.ledger.log(attempt, "key", LogLine(type="log", stream="system", text="x")),
            lambda: self.ledger.finalize(attempt, ArtifactRef.from_bytes(b"x")),
        ):
            with self.assertRaises(JobError) as refused:
                change()
            self.assertEqual(refused.exception.code, "invalid_transition")
        self.assertEqual(self.snapshot(), before)

    def test_only_one_attempt_can_be_claimed_or_unreleased(self):
        second = self.ledger.submit(REQUEST, "second", DRAFT)
        self.assertFalse(self.ledger.claim_training())
        self.ledger.mark_launched(self.attempt, "local")
        launched = self.ledger.attempt(self.run_id, self.attempt.attempt_id).launched_at
        self.ledger.mark_launched(self.attempt, "local")
        self.assertEqual(self.ledger.attempt(self.run_id, self.attempt.attempt_id).launched_at, launched)
        cancel(self.ledger, self.run_id, self.attempt.attempt_id)
        self.assertFalse(self.ledger.claim_training())
        (leftover,) = self.ledger.training_attempts()
        self.assertEqual((leftover.active, leftover.fence, leftover.worker_id), (False, self.attempt.fence, "local"))
        self.ledger.mark_released(self.attempt.attempt_id)
        released = self.ledger.attempt(self.run_id, self.attempt.attempt_id).released_at
        self.ledger.mark_released(self.attempt.attempt_id)
        self.assertEqual(self.ledger.attempt(self.run_id, self.attempt.attempt_id).released_at, released)
        self.assertTrue(self.ledger.claim_training())
        self.assertEqual(self.ledger.get(second.run_id).state, "validating")

    def test_launch_cannot_reassign_an_attempt_to_a_different_worker(self):
        self.ledger.mark_launched(self.attempt, "ssh-1")
        restarted = JobLedger(self.store)
        with self.assertRaises(JobError) as refused:
            restarted.mark_launched(self.attempt, "ssh-2")
        self.assertEqual(refused.exception.code, "stale_attempt")
        (saved,) = restarted.training_attempts()
        self.assertEqual(saved.worker_id, "ssh-1")

    def test_an_assignment_is_saved_before_launch_and_is_not_a_launch(self):
        self.ledger.assign_worker(self.attempt, "ssh-1")
        self.ledger.assign_worker(self.attempt, "ssh-1")
        saved = self.ledger.attempt(self.run_id, self.attempt.attempt_id)
        self.assertIsNone(saved.launched_at)
        self.assertFalse(self.ledger.get(self.run_id).worker_active)
        (assigned,) = JobLedger(self.store).training_attempts()
        self.assertEqual((assigned.worker_id, assigned.launched, assigned.active), ("ssh-1", False, True))
        with self.assertRaises(JobError) as refused:
            self.ledger.mark_launched(self.attempt, "ssh-2")
        self.assertEqual(refused.exception.code, "stale_attempt")
        self.ledger.mark_launched(self.attempt, "ssh-1")
        self.assertIsNotNone(self.ledger.attempt(self.run_id, self.attempt.attempt_id).launched_at)

    def test_an_assignment_cannot_change_or_follow_a_cancel_or_a_launch(self):
        self.ledger.assign_worker(self.attempt, "ssh-1")
        with self.assertRaises(JobError) as refused:
            self.ledger.assign_worker(self.attempt, "ssh-2")
        self.assertEqual(refused.exception.code, "stale_attempt")
        for bad in ("", "  "):
            with self.assertRaises(JobError):
                self.ledger.assign_worker(self.attempt, bad)
        self.assertEqual(self.ledger.training_attempts()[0].worker_id, "ssh-1")
        cancel(self.ledger, self.run_id, self.attempt.attempt_id)
        with self.assertRaises(JobError) as late:
            self.ledger.assign_worker(self.attempt, "ssh-1")
        self.assertEqual(late.exception.code, "stale_attempt")

    def test_a_launched_unassigned_attempt_cannot_be_assigned_elsewhere(self):
        self.ledger.mark_launched(self.attempt, "local")
        with self.assertRaises(JobError) as refused:
            self.ledger.assign_worker(self.attempt, "ssh-1")
        self.assertEqual(refused.exception.code, "stale_attempt")
        self.assertEqual(self.ledger.training_attempts()[0].worker_id, "local")

    def test_training_needs_a_saved_config_to_be_queued(self):
        with self.assertRaises(JobError) as refused:
            self.ledger.submit(REQUEST, "no config")
        self.assertEqual(refused.exception.code, "training_unavailable")
        # The saved config is used, whatever the request says now.
        self.assertEqual(self.ledger.training_config(self.attempt), DRAFT)

    def test_a_passing_preflight_needs_its_measurements(self):
        with self.assertRaises(ValueError):
            PreflightOutcome()
        PreflightOutcome(runtime=RUNTIME, precision="bf16")


class ClaimAssignedTests(TestCase):
    """One transaction binds the exact queued attempt to its worker. No validating run lacks the target."""

    def setUp(self):
        self.store = ArtifactStore(Path(self.enterContext(TemporaryDirectory())))
        self.ledger = JobLedger(self.store)
        self.ledger.migrate()
        self.run = self.ledger.submit(REQUEST, "run", DRAFT)

    def saved(self, run=None):
        run = run or self.run
        return self.ledger.get(run.run_id).state, self.ledger._attempt(run.run_id, run.attempt_id)["worker_id"]

    def refused(self, code, *args, **kwargs):
        before = self.saved()
        with self.assertRaises(JobError) as refused:
            self.ledger.claim_assigned_training(*args, **kwargs)
        self.assertEqual(refused.exception.code, code)
        self.assertEqual(self.saved(), before)

    def test_it_claims_the_exact_attempt_and_saves_its_worker_together(self):
        claimed = self.ledger.claim_assigned_training(self.run.run_id, self.run.attempt_id, "ssh-1")
        self.assertEqual(self.saved(), ("validating", "ssh-1"))
        self.assertEqual((claimed.run_id, claimed.attempt_id, claimed.worker_id), (self.run.run_id, self.run.attempt_id, "ssh-1"))
        self.assertEqual((claimed.active, claimed.launched, claimed.kind), (True, False, "sft"))
        (listed,) = JobLedger(self.store).training_attempts()
        self.assertEqual(listed, claimed)
        self.assertIsNone(self.ledger.attempt(self.run.run_id, self.run.attempt_id).launched_at)
        # The returned owner is the current fence, so it can be assigned again but never to another worker.
        self.ledger.assign_worker(claimed, "ssh-1")
        with self.assertRaises(JobError):
            self.ledger.assign_worker(claimed, "ssh-2")

    def test_a_failed_claim_leaves_neither_the_state_nor_the_worker(self):
        with patch.object(JobLedger, "_append", side_effect=OSError("disk")), self.assertRaises(OSError):
            self.ledger.claim_assigned_training(self.run.run_id, self.run.attempt_id, "ssh-1")
        self.assertEqual(self.saved(), ("queued", None))

    def test_it_never_substitutes_an_older_queued_run(self):
        later = self.ledger.submit(REQUEST, "later", DRAFT)
        self.ledger.claim_assigned_training(later.run_id, later.attempt_id, "ssh-1")
        self.assertEqual(self.saved(), ("queued", None))
        self.assertEqual(self.saved(later), ("validating", "ssh-1"))

    def test_a_busy_worker_refuses_without_assigning(self):
        other = self.ledger.submit(REQUEST, "other", DRAFT)
        self.assertTrue(self.ledger.claim_training())
        self.assertEqual(self.saved(), ("validating", None))
        before = self.saved(other)
        with self.assertRaises(JobError) as refused:
            self.ledger.claim_assigned_training(other.run_id, other.attempt_id, "ssh-1")
        self.assertEqual(refused.exception.code, "worker_busy")
        self.assertEqual(self.saved(other), before)

    def test_stale_or_replayed_requests_change_nothing(self):
        self.refused("stale_attempt", self.run.run_id, "not-the-attempt", "ssh-1")
        self.refused("run_not_found", "missing", self.run.attempt_id, "ssh-1")
        self.ledger.claim_assigned_training(self.run.run_id, self.run.attempt_id, "ssh-1")
        # A replay is refused even for the same worker. The recorded attempt is the only source of truth.
        self.refused("stale_attempt", self.run.run_id, self.run.attempt_id, "ssh-1")
        self.refused("stale_attempt", self.run.run_id, self.run.attempt_id, "ssh-2")

    def test_a_newer_attempt_makes_the_old_one_stale(self):
        claimed = self.ledger.claim_assigned_training(self.run.run_id, self.run.attempt_id, "ssh-1")
        self.ledger.mark_launched(claimed, "ssh-1")
        self.ledger.interrupt(claimed, LOST)
        newer = retry(self.ledger, self.run.run_id, start_from="beginning")
        self.assertNotEqual(newer.attempt_id, self.run.attempt_id)
        self.refused("stale_attempt", self.run.run_id, self.run.attempt_id, "ssh-1")
        self.assertEqual(self.saved(newer), ("queued", None))

    def test_unsupported_requests_leave_the_run_queued_and_unassigned(self):
        self.refused("training_unavailable", self.run.run_id, self.run.attempt_id, "ssh-1", include_sft=False)
        for bad in ("", "  "):
            self.refused("invalid_request", self.run.run_id, self.run.attempt_id, bad)
        self.assertEqual(self.ledger.training_attempts(), ())

    def test_cpu_runs_are_never_claimed_this_way(self):
        cpu = self.ledger.submit(CpuJobRequest(kind="cpu_test", steps=1), "cpu")
        with self.assertRaises(JobError) as refused:
            self.ledger.claim_assigned_training(cpu.run_id, cpu.attempt_id, "ssh-1")
        self.assertEqual(refused.exception.code, "invalid_transition")
        self.assertEqual(self.ledger.get(cpu.run_id).state, "queued")

    def test_a_cancel_before_the_claim_wins(self):
        cancel(self.ledger, self.run.run_id)
        self.refused("stale_attempt", self.run.run_id, self.run.attempt_id, "ssh-1")

    def test_a_cancel_after_the_claim_keeps_the_target_and_nothing_launched(self):
        self.ledger.claim_assigned_training(self.run.run_id, self.run.attempt_id, "ssh-1")
        cancel(self.ledger, self.run.run_id)
        self.assertEqual(self.saved(), ("cancelled", "ssh-1"))
        self.assertEqual(self.ledger.training_attempts(), ())
        self.assertIsNone(self.ledger.attempt(self.run.run_id, self.run.attempt_id).launched_at)

    def test_reserved_attempt_stays_out_of_local_queue_after_busy_claim_and_restart(self):
        later = self.ledger.submit(REQUEST, "local", DRAFT)
        self.ledger.reserve_queued_worker(self.run.run_id, self.run.attempt_id, "ssh-1")
        restarted = JobLedger(self.store)
        self.assertTrue(restarted.claim_training())
        self.assertEqual(self.saved(later), ("validating", None))
        with self.assertRaises(JobError) as refused:
            restarted.claim_assigned_training(self.run.run_id, self.run.attempt_id, "ssh-1")
        self.assertEqual(refused.exception.code, "worker_busy")
        self.assertEqual(self.saved(), ("queued", "ssh-1"))
        cancel(restarted, later.run_id)
        self.assertFalse(restarted.claim_training())
        with self.assertRaises(JobError) as different:
            restarted.reserve_queued_worker(self.run.run_id, self.run.attempt_id, "ssh-2")
        self.assertEqual(different.exception.code, "stale_attempt")
        claimed = restarted.claim_assigned_training(self.run.run_id, self.run.attempt_id, "ssh-1")
        self.assertEqual(claimed.worker_id, "ssh-1")

    def test_the_unassigned_claim_still_leaves_the_worker_empty(self):
        self.assertTrue(self.ledger.claim_training())
        self.assertEqual(self.saved(), ("validating", None))


@skipUnless(os.name == "posix", "training needs POSIX locks and process groups")
class HostTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.host = LocalAttemptHost(self.root)
        self.store = ArtifactStore(self.root)
        ref = self.store.put(io.BytesIO(b"rows"))
        files = (ArtifactFile(path="inputs/train/0.jsonl", artifact=ref),)
        self.spec = AttemptSpec(
            schema_version=1, run_id="run", attempt_id="attempt", fence="fence", config=DRAFT, train=files,
            validation=(ArtifactFile(path="inputs/validation/0.jsonl", artifact=ref),),
        )
        self.folder = self.root / "attempts" / "attempt"

    def prepare(self):
        self.host.prepare(self.spec, self.store.open, self.fail)

    def line(self, number, text="x"):
        return WorkerMessage(
            schema_version=1, attempt_id="attempt", fence="fence", number=number, at=START,
            body=LogLine(type="log", stream="system", text=text),
        ).model_dump_json().encode() + b"\n"

    def test_prepared_inputs_are_private_copies_and_appear_all_at_once(self):
        calls = []

        def fail_second(ref):
            calls.append(ref)
            if len(calls) == 2:
                raise OSError("stopped")
            return self.store.open(ref)

        with self.assertRaises(OSError):
            self.host.prepare(self.spec, fail_second, self.fail)
        self.assertFalse(self.folder.exists())
        self.prepare()
        copied = self.folder / "inputs/train/0.jsonl"
        self.assertEqual((copied.read_bytes(), copied.stat().st_nlink), (b"rows", 1))
        copied.write_bytes(b"changed")
        self.prepare()
        self.assertEqual(copied.read_bytes(), b"changed")
        with self.store.open(self.spec.train[0].artifact) as stored:
            self.assertEqual(stored.read(), b"rows")
        self.assertEqual([path.name for path in (self.root / "attempts").iterdir()], ["attempt"])

    def test_process_state_comes_from_locks_and_the_start_record(self):
        self.prepare()
        self.assertEqual(self.host.probe("attempt"), "not_started")
        supervisor = try_lock(self.folder / "supervisor.lock")
        self.assertEqual(self.host.probe("attempt"), "running")
        attempt = try_lock(self.folder / "attempt.lock")
        self.assertEqual(self.host.probe("attempt"), "running")
        write_new(self.folder / "started.json", b"{}")
        os.close(supervisor)
        self.assertEqual(self.host.probe("attempt"), "orphaned")
        os.close(attempt)
        self.assertEqual(self.host.probe("attempt"), "exited")

    def test_a_start_during_a_probe_is_never_mistaken_for_an_exit(self):
        # Run a whole start just before each lock check. It must never look exited or orphaned.
        for before in ("attempt.lock", "supervisor.lock"):
            with self.subTest(before=before), TemporaryDirectory() as directory:
                host = LocalAttemptHost(Path(directory))
                folder = Path(directory) / "attempts" / "attempt"
                folder.mkdir(parents=True)
                held = []

                def check(path):
                    if path.name == before and not held:
                        held.extend((try_lock(folder / "supervisor.lock"), try_lock(folder / "attempt.lock")))
                        write_new(folder / "started.json", b"{}")
                    return is_locked(path)

                with patch("modelforge.local_attempt_host.is_locked", check):
                    self.assertEqual(host.probe("attempt"), "running")
                for descriptor in held:
                    os.close(descriptor)

    def test_a_start_after_both_lock_checks_is_never_mistaken_for_an_exit(self):
        self.prepare()
        held, real = [], is_locked

        def check(path):
            result = real(path)
            if path.name == "supervisor.lock" and not held:
                held.extend((try_lock(self.folder / "supervisor.lock"), try_lock(self.folder / "attempt.lock")))
                write_new(self.folder / "started.json", b"{}")
            return result

        with patch("modelforge.local_attempt_host.is_locked", check):
            self.assertEqual(self.host.probe("attempt"), "not_started")
        for descriptor in held:
            os.close(descriptor)

    def test_a_saved_process_id_is_never_signalled(self):
        # Review finding: the ID could belong to another process by the time the signal is sent.
        self.prepare()
        write_new(self.folder / "started.json", b'{"pid": 4242}')
        held = try_lock(self.folder / "attempt.lock")
        with patch("os.killpg") as group, patch("os.kill") as single:
            self.host.kill("attempt")
            self.host.kill("attempt")
            group.assert_not_called()
            single.assert_not_called()
        self.assertTrue((self.folder / "kill").exists())
        os.close(held)

    def test_only_an_uncollected_launched_process_is_signalled(self):
        self.prepare()
        process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
        self.host._launched["attempt"] = process
        self.host.kill_launched("other")
        self.assertIsNone(process.poll())
        self.host.kill_launched("attempt")
        self.assertFalse((self.folder / "kill").exists())
        self.assertEqual(process.wait(timeout=5), -signal.SIGKILL)
        with patch("os.killpg") as group:
            self.host.kill_launched("attempt")
            group.assert_not_called()

        # It can exit after the check, but its ID can't be reused until it's collected.
        exited = subprocess.Popen([sys.executable, "-c", ""], start_new_session=True)
        self.host._launched["attempt"] = exited
        for error in (ProcessLookupError, PermissionError):
            with patch.object(exited, "poll", return_value=None), patch("os.killpg", side_effect=error):
                self.host.kill_launched("attempt")
        exited.wait(timeout=5)

    def test_cleanup_never_follows_a_linked_attempt_folder(self):
        # This could have removed folders outside the data directory.
        outside = self.root / "outside"
        large = ("inputs", "outbox", "unsloth_compiled_cache")
        for name in large:
            (outside / name).mkdir(parents=True)
        self.folder.parent.mkdir()
        self.folder.symlink_to(outside, target_is_directory=True)
        self.assertEqual(self.host.attempts_to_clean(), set())
        self.host.discard_files("attempt")
        self.assertEqual(sorted(path.name for path in outside.iterdir()), sorted(large))

        self.folder.unlink()
        self.folder.parent.rmdir()
        for name in large:
            (self.root / "elsewhere/attempt" / name).mkdir(parents=True)
        self.folder.parent.symlink_to(self.root / "elsewhere", target_is_directory=True)
        self.host.discard_files("attempt")
        self.assertTrue(all((self.root / "elsewhere/attempt" / name).exists() for name in large))

        # A linked folder inside a real attempt isn't followed either.
        self.folder.parent.unlink()
        self.folder.mkdir(parents=True)
        for name in large:
            (self.folder / name).symlink_to(outside / name, target_is_directory=True)
            (outside / name / "kept").touch()
        self.host.discard_files("attempt")
        self.assertTrue(all((outside / name / "kept").exists() for name in large))

    def test_links_inside_a_removed_folder_are_not_followed(self):
        outside = self.root / "outside"
        outside.mkdir()
        (outside / "kept").touch()
        for name in ("inputs", "outbox", "unsloth_compiled_cache"):
            (self.folder / name).mkdir(parents=True)
            (self.folder / name / "link").symlink_to(outside, target_is_directory=True)
        self.host.discard_files("attempt")
        self.assertEqual((list(self.folder.iterdir()), self.host.attempts_to_clean()), ([], set()))
        self.assertTrue((outside / "kept").exists())

    def test_cleanup_uses_verified_parent_directories_for_deletion(self):
        draft = self.folder.with_name(".attempt")
        draft.mkdir(parents=True)
        for name in ("inputs", "outbox", "unsloth_compiled_cache"):
            (self.folder / name).mkdir(parents=True)

        def checked_remove(name, *, dir_fd=None, **kwargs):
            self.assertIsNotNone(dir_fd)
            parent = draft.parent if name == draft.name else self.folder
            self.assertTrue(os.path.samestat(os.fstat(dir_fd), parent.stat()))
            rmtree(name, dir_fd=dir_fd, **kwargs)

        with patch("modelforge.worker_protocol.shutil.rmtree", side_effect=checked_remove):
            self.host.discard_files("attempt")
        self.assertEqual(list(self.folder.iterdir()), [])
        self.assertFalse(draft.exists())

    def test_a_running_process_is_still_tracked_after_its_files_are_removed(self):
        self.prepare()
        process = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE)
        self.host._launched["attempt"] = process
        self.host.discard_files("attempt")
        self.assertTrue(self.host.is_starting("attempt"))
        process.communicate()
        self.host.discard_files("attempt")
        self.assertEqual(self.host._launched, {})

    def test_journal_reading_continues_rereads_and_finds_problems(self):
        self.assertEqual(list(self.host.read_messages("attempt", 0)), [])
        self.prepare()
        journal = self.folder / "journal.jsonl"
        journal.write_bytes(self.line(1) + self.line(2) + self.line(3)[:20])

        def numbers(after):
            return [message.number for message in self.host.read_messages("attempt", after)]

        self.assertEqual(numbers(0), [1, 2])
        self.assertEqual(numbers(2), [])
        journal.write_bytes(self.line(1) + self.line(2) + self.line(3))
        self.assertEqual(numbers(2), [3])
        # If saving failed, the ledger asks for the same messages again.
        self.assertEqual(numbers(1), [2, 3])
        self.assertEqual([m.number for m in LocalAttemptHost(self.root).read_messages("attempt", 2)], [3])
        for bad in (b"not json\n", self.line(3), self.line(5)):
            journal.write_bytes(self.line(1) + self.line(2) + self.line(3) + bad)
            for _ in range(2):
                with self.assertRaises(JournalError):
                    numbers(3)
        with patch("modelforge.local_attempt_host._MAX_MESSAGE_BYTES", 10), self.assertRaises(JournalError):
            list(LocalAttemptHost(self.root).read_messages("attempt", 0))

    def test_worker_files_cannot_be_links_or_outside_the_folder(self):
        folder, outside = self.root / "folder", self.root / "outside"
        (folder / "inner").mkdir(parents=True)
        outside.mkdir()
        (outside / "secret").write_text("secret")
        (folder / "inner" / "file").write_text("ok")
        with open_worker_file(folder, "inner/file") as stream:
            self.assertEqual(stream.read(), b"ok")
        (folder / "file-link").symlink_to(outside / "secret")
        (folder / "folder-link").symlink_to(outside, target_is_directory=True)
        (self.root / "root-link").symlink_to(folder, target_is_directory=True)
        os.mkfifo(folder / "pipe")
        for base, path in (
            (folder, "file-link"), (folder, "folder-link/secret"), (folder, "../outside/secret"), (folder, "missing"),
            (folder, "inner"), (folder, "pipe"), (folder, "/etc/hosts"), (folder, ""), (folder, "inner//file"),
            (folder, "inner/file/x"), (self.root / "root-link", "inner/file"),
        ):
            with self.subTest(path=path), self.assertRaises(UnsafeFileError):
                open_worker_file(base, path).close()
        with self.assertRaises(UnsafeFileError):
            measure_files(folder)

        # Links are also refused between the base folder and the one being measured.
        self.assertEqual([file.path for file in measure_files(folder, "inner")], ["file"])
        (folder / "linked-inner").symlink_to(folder / "inner", target_is_directory=True)
        (outside / "inner").mkdir()
        (outside / "inner/file").write_text("ok")
        for base, name in (
            (folder, "linked-inner"), (folder, "folder-link/inner"), (self.root / "root-link", "inner"),
        ):
            with self.subTest(base=base.name, name=name), self.assertRaises(UnsafeFileError):
                measure_files(base, name)

    def test_removing_a_folder_never_follows_links(self):
        outside = self.root / "outside"
        (outside / "inner").mkdir(parents=True)
        (outside / "inner/file").touch()
        base = self.root / "base"
        (base / "a/b").mkdir(parents=True)
        (base / "a/b/link").symlink_to(outside, target_is_directory=True)
        (base / "link").symlink_to(outside, target_is_directory=True)
        (base / "file").touch()
        (self.root / "root-link").symlink_to(outside, target_is_directory=True)
        for folder, path in (
            (base, "link"), (base, "link/inner"), (base, "file"), (base, "missing"), (base, "a/missing/b"),
            (base, "../outside"), (base, ""), (self.root / "root-link", "inner"), (self.root / "missing", "a"),
        ):
            with self.subTest(path=path):
                remove_folder(folder, path)
        self.assertEqual(sorted(path.name for path in base.iterdir()), ["a", "file", "link"])
        remove_folder(base, "a/b")
        self.assertEqual(list((base / "a").iterdir()), [])
        self.assertTrue((outside / "inner/file").exists())

    def test_every_folder_that_holds_a_measured_file_is_synced(self):
        (self.root / "measured/a/b").mkdir(parents=True)
        (self.root / "measured/a/b/file").write_text("x")
        with patch("modelforge.worker_protocol.sync_directory") as synced, patch("os.fsync") as files:
            measured = measure_files(self.root / "measured")
            self.assertEqual(files.call_count, 1)
            self.assertEqual({call.args[0] for call in synced.call_args_list}, {
                self.root, *(self.root / path for path in ("measured", "measured/a", "measured/a/b"))})
            synced.reset_mock()
            self.assertEqual(measure_files(self.root / "measured", sync=False), measured)
            self.assertEqual((synced.call_count, files.call_count), (0, 1))

    def test_a_published_checkpoint_is_reused_only_if_it_matches(self):
        content = {file.path: file.path.encode() for file in CHECKPOINT.files}
        manifest = CHECKPOINT.model_copy(update={"checkpoint_id": checkpoint_id("a" * 32, 1), "files": tuple(
            ArtifactFile(path=path, artifact=ArtifactRef.from_bytes(data)) for path, data in content.items())})
        store, opened = CheckpointStore(self.root), []

        def open_file(file):
            opened.append(file.path)
            return io.BytesIO(content[file.path])

        # A stopped controller can leave a partial copy.
        (store.root / f".{manifest.checkpoint_id}/old").mkdir(parents=True)
        order = []
        rename, measure = os.rename, measure_files

        def renamed(*paths):
            order.append("rename")
            rename(*paths)

        def measured(base, name, *, sync):
            order.append((base, name, sync))
            return measure(base, name, sync=sync)

        with patch("modelforge.checkpoint_store.os.rename", renamed), \
                patch("modelforge.checkpoint_store.measure_files", measured):
            store.publish(manifest, open_file)
        # The whole copy is checked and on disk before the folder appears.
        self.assertEqual(order, [(store.root, f".{manifest.checkpoint_id}", True), "rename"])
        self.assertEqual((sorted(opened), store.saved()), (sorted(content), {manifest.checkpoint_id: "a" * 32}))
        store.publish(manifest, self.fail)
        store.check(manifest)

        # Neither the files nor their checks can go through a linked folder.
        self.assertTrue(matches(store.root, manifest.checkpoint_id, manifest.files))
        linked = CheckpointStore(self.root / "linked")
        linked.root.parent.mkdir()
        linked.root.symlink_to(store.root, target_is_directory=True)
        self.assertFalse(matches(linked.root, manifest.checkpoint_id, manifest.files))
        with self.assertRaises(UnsafeFileError):
            linked.open(manifest, manifest.files[0]).close()
        with self.assertRaisesRegex(CheckpointError, "is a link"):
            linked.check(manifest)

        path = store.root / manifest.checkpoint_id / "optimizer.pt"
        path.write_bytes(b"x" * path.stat().st_size)
        with self.assertRaises(ArtifactIntegrityError):
            store.publish(manifest, open_file)
        self.assertEqual(path.read_bytes(), b"x" * path.stat().st_size)
        with self.assertRaises(CheckpointError) as damaged:
            store.check(manifest)
        self.assertEqual(damaged.exception.error.code, "checkpoint_invalid")
        store.remove(manifest.checkpoint_id)
        self.assertEqual(store.saved(), {})

        content["optimizer.pt"] = b"changed"
        with self.assertRaises(ArtifactIntegrityError):
            store.publish(manifest, open_file)
        self.assertEqual(list(store.root.iterdir()), [])

    def test_an_attempt_cannot_start_from_another_runs_checkpoint(self):
        with self.assertRaisesRegex(ValueError, "must belong to this run"):
            AttemptSpec(**{**dict(self.spec), "start_checkpoint": CHECKPOINT})

    def test_new_files_are_complete_and_never_replace_others(self):
        path = self.root / "file"
        write_new(path, b"first")
        with self.assertRaises(FileExistsError):
            write_new(path, b"second")
        self.assertEqual(path.read_bytes(), b"first")
        self.assertEqual([item.name for item in self.root.glob(".file*")], [])

    def test_a_lock_is_held_until_every_process_that_inherited_it_exits(self):
        path = self.root / "lock"
        self.assertFalse(is_locked(path))
        held = try_lock(path)
        self.assertIsNone(try_lock(path))
        self.assertIsNone(wait_for_lock(path, 0.1))
        child = subprocess.Popen(
            [sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE, pass_fds=(held,))
        unrelated = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE)
        os.close(held)
        self.assertTrue(is_locked(path))
        child.communicate()
        self.assertFalse(is_locked(path))
        os.close(wait_for_lock(path, 1))
        unrelated.communicate()

    def test_waiting_for_a_lock_outlasts_a_brief_check(self):
        path = self.root / "lock"
        held = try_lock(path)
        timer = Timer(0.3, os.close, (held,))
        timer.start()
        taken = wait_for_lock(path, 5)
        timer.join()
        self.assertIsNotNone(taken)
        os.close(taken)

    def test_the_gpu_lock_is_outside_every_data_directory(self):
        with patch.dict(os.environ, {"XDG_STATE_HOME": str(self.root / "state")}):
            self.assertEqual(gpu_lock_path(), self.root / "state" / "modelforge" / "gpu-0.lock")
        with patch.dict(os.environ, {"XDG_STATE_HOME": ""}), patch("pathlib.Path.home", return_value=self.root):
            self.assertEqual(gpu_lock_path(), self.root / ".local/state/modelforge/gpu-0.lock")

    def test_only_listed_variables_reach_the_worker(self):
        with patch.dict(os.environ, {"PATH": "/bin", "HTTPS_PROXY": "http://user:pass@proxy", "HF_TOKEN": "x",
                                     "PYTHONPATH": "/x", "CC": "cc"}, clear=True):
            self.assertEqual(worker_environment(), {
                "PATH": "/bin", "CC": "cc", "PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
                "HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1",
            })
