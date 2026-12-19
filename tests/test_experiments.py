"""Durable experiments on the run ledger, with stand-in stages and scratch data folders only."""

import io
import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from unittest.mock import patch

from pydantic import ValidationError
from run_controls import confirmed
from sft_controller import setup
from test_sft_jobs import FIXTURES, TrainingTestCase, publish

from modelforge.dataset_contracts import ConversationRow, DatasetManifest
from modelforge.dataset_jsonl import ParsedDataset, validate_jsonl
from modelforge.eval_scoring import compare_reports
from modelforge.evaluation_contracts import EvalAdapterTarget, EvalBaseTarget, EvalRequest
from modelforge.experiment_contracts import ExperimentInputs
from modelforge.experiment_planner import ApproveStage, RetryRun, SubmitRun
from modelforge.experiments import ExperimentConfigError, ExperimentService
from modelforge.job_ledger import JobError
from modelforge.job_migrations import LEDGER_VERSION
from modelforge.local_attempt_host import LocalAttemptHost
from modelforge.run_contracts import RetryRunRequest, SftJobRequest
from modelforge.sft_jobs import SftCoordinator
from modelforge.training_contracts import DatasetVersionRef, RunError

STOPPED = RunError(code="worker_disconnected", message="Stopped.", retryable=True)
BROKEN = RunError(code="runtime_error", message="Broken.", retryable=False)


def publish_as(store, name, dataset_id):
    """Publish a fixture's rows again as the first version of another dataset."""
    manifest = DatasetManifest.model_validate_json((FIXTURES / f"spike-{name}.manifest.json").read_bytes())
    for suffix in ("messages", "rows"):
        store.artifacts.put(io.BytesIO((FIXTURES / f"spike-{name}.{suffix}.jsonl").read_bytes()))
    copy = manifest.model_copy(update={"dataset_id": dataset_id, "version_id": f"{dataset_id}_1"})
    ref = store.publish(copy)
    return DatasetVersionRef(dataset_id=dataset_id, version_id=copy.version_id, manifest=ref)


def publish_messages(store, dataset_id, *rows):
    raw = b"".join(json.dumps({"messages": row}).encode() + b"\n" for row in rows)
    source = store.artifacts.put(io.BytesIO(raw))
    parsed = validate_jsonl(store.artifacts, source, dataset_id, "synthetic.jsonl", "messages_jsonl")
    assert isinstance(parsed, ParsedDataset) and parsed.shard and not parsed.validation.rejected_rows
    manifest = DatasetManifest(
        schema_version=1, dataset_id=dataset_id, version_id=f"{dataset_id}_1", version_number=1,
        name=dataset_id, created_at=datetime.now(UTC), sources=(parsed.source,), shards=(parsed.shard,),
        validation=parsed.validation,
    )
    return DatasetVersionRef(dataset_id=dataset_id, version_id=manifest.version_id, manifest=store.publish(manifest))


class ExperimentTestCase(TrainingTestCase):
    def setUp(self):
        super().setUp()
        self.suite_a = DatasetVersionRef.model_validate(publish(self.store, "test"))
        self.suite_b = publish_as(self.store, "test", "ds_mf008a_suite_b")
        self.service = self.new_service()

    def new_coordinator(self, root=None):
        worker = setup(self.control)
        host = LocalAttemptHost(root or self.root, worker.command, evaluation_command=worker.evaluation_command)
        return SftCoordinator(self.ledger, self.store, host, worker.recipes)

    def new_service(self, training=None):
        """As after a restart: only the databases and artifacts are shared."""
        return ExperimentService(self.ledger, self.store, training or self.training)

    def inputs(self, mode="automatic", suites=None, **changes):
        return ExperimentInputs(
            mode=mode, training=self.request.sft, suites=tuple(suites or (self.suite_a, self.suite_b)), **changes,
        )

    def runs(self, kind=None):
        return [run for run in self.ledger.list(0, 100).runs if kind in (None, run.kind)]

    def step(self, snapshot, stage, suite=None):
        return next(step for step in snapshot.steps if step.stage == stage
                    and (suite is None or step.dataset == suite))

    def start_attempt(self, run_id, *, launched=False):
        """Move the oldest queued GPU run to validating and return its attempt."""
        self.assertTrue(self.ledger.claim_training())
        attempt = next(attempt for attempt in self.ledger.training_attempts() if attempt.run_id == run_id)
        if launched:
            self.ledger.mark_launched(attempt, "worker")
        return attempt

    def count_rows(self, table):
        with closing(sqlite3.connect(self.ledger.database_path)) as db:
            return db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


class CreationTests(ExperimentTestCase):
    def test_creation_freezes_exact_inputs_and_repeats_with_the_same_key(self):
        first = self.service.create(self.inputs("manual"), "create-1")
        again = self.new_service().create(self.inputs("manual"), "create-1")
        self.assertEqual(again.revision.revision_id, first.revision.revision_id)
        self.assertEqual((first.revision.number, first.revision.mode, first.revision.superseded), (1, "manual", False))
        self.assertEqual(first.revision.inputs, self.inputs("manual"))
        self.assertEqual(first.revision.inputs.suites, (self.suite_a, self.suite_b))
        self.assertEqual(first.revision.baseline_quantization, "4bit")
        self.assertEqual(first.plan.phase, "awaiting_approval")
        self.assertEqual(self.runs(), [])
        with self.assertRaises(JobError) as refused:
            self.service.create(self.inputs("automatic"), "create-1")
        self.assertEqual(refused.exception.code, "idempotency_conflict")
        self.assertEqual(self.count_rows("experiment_revisions"), 1)

    def test_creation_refuses_versions_that_are_not_committed_or_not_held_out(self):
        unsaved = self.suite_a.model_copy(update={"version_id": "dsv_missing"})
        train = self.request.sft.train_dataset
        validation = self.request.sft.validation_dataset
        for suites, path in (((self.suite_a, unsaved), ("suites", 1)), ((train,), ("suites", 0)),
                             ((self.suite_b, validation), ("suites", 1))):
            with self.subTest(path=path), self.assertRaises(ExperimentConfigError) as refused:
                self.service.create(self.inputs(suites=suites), f"bad-{path}")
            self.assertEqual(refused.exception.issues[0].field_path, path)
        self.assertEqual((self.count_rows("experiment_revisions"), self.runs()), (0, []))

    def test_exact_training_or_validation_conversations_in_a_suite_are_refused_without_their_text(self):
        copied_train = publish_as(self.store, "train", "ds_copied_train")
        copied_validation = publish_as(self.store, "validation", "ds_copied_validation")
        for index, suite in ((1, copied_train), (0, copied_validation)):
            suites = (self.suite_a, suite) if index else (suite,)
            with self.subTest(suite=suite.dataset_id), self.assertRaises(ExperimentConfigError) as refused:
                self.service.create(self.inputs(suites=suites), suite.dataset_id)
            issue, = refused.exception.issues
            self.assertEqual((issue.code, issue.field_path), ("dataset_incompatible", ("suites", index)))
            self.assertRegex(issue.message, r"^[1-9]\d* of this suite's rows share an exact assistant reply")
            rows = (FIXTURES / "spike-train.messages.jsonl").read_text()
            first_user_text = json.loads(rows.splitlines()[0])["messages"][-2]["content"]
            self.assertNotIn(first_user_text, str(refused.exception) + issue.model_dump_json())
        self.assertEqual((self.count_rows("experiment_revisions"), self.runs()), (0, []))

    def test_shorter_suite_prefix_is_refused_before_queueing_any_runs(self):
        user = {"role": "user", "content": "PRIVATE-SYNTHETIC-PROMPT"}
        reply = {"role": "assistant", "content": "PRIVATE-SYNTHETIC-REPLY"}
        train = publish_messages(self.store, "long_train", [
            user, reply, {"role": "user", "content": "A separate follow-up"},
            {"role": "assistant", "content": "Different reply for second message"},
        ])
        held = publish_messages(self.store, "short_held_out", [user, reply])
        training = self.request.sft.model_copy(update={"train_dataset": train})
        inputs = ExperimentInputs(mode="automatic", training=training, suites=(held,))
        with self.assertRaises(ExperimentConfigError) as refused:
            self.service.create(inputs, "prefix-leak")
        issue, = refused.exception.issues
        self.assertEqual((issue.code, issue.field_path), ("dataset_incompatible", ("suites", 0)))
        self.assertIn("1 of this suite's rows", issue.message)
        self.assertNotIn("PRIVATE-SYNTHETIC", str(refused.exception) + issue.model_dump_json())
        self.assertEqual((self.count_rows("experiment_revisions"), self.runs()), (0, []))

        different_answer = publish_messages(self.store, "different_answer", [
            user, {"role": "assistant", "content": "A different answer to the same prompt"},
        ])
        created = self.service.create(inputs.model_copy(update={"suites": (different_answer,)}), "distinct-reply")
        self.assertEqual(created.plan.phase, "baseline")

    def test_validation_prefix_in_training_is_refused_before_queueing(self):
        prompt = {"role": "user", "content": "Synthetic prefix"}
        reply = {"role": "assistant", "content": "Synthetic shared reply"}
        train = publish_messages(self.store, "validation_leaking_train", [
            prompt, reply, {"role": "user", "content": "Extra context"},
            {"role": "assistant", "content": "Extra answer"},
        ])
        validation = publish_messages(self.store, "validation_prefix", [prompt, reply])
        training = self.request.sft.model_copy(update={"train_dataset": train, "validation_dataset": validation})
        inputs = ExperimentInputs(mode="automatic", training=training, suites=(self.suite_a,))
        with self.assertRaises(ExperimentConfigError) as refused:
            self.service.create(inputs, "validation-prefix-leak")
        issue, = refused.exception.issues
        self.assertEqual((issue.code, issue.field_path), ("dataset_incompatible", ("training", "validation_dataset")))
        self.assertIn("1 validation row shares", issue.message)
        self.assertEqual((self.count_rows("experiment_revisions"), self.runs()), (0, []))

    def test_unreadable_saved_rows_or_files_are_typed_issues_without_row_text_or_paths(self):
        secret_text = "MF008A-PRIVATE-ROW-TEXT"
        secret_path = str(self.temporary / "MF008A-PRIVATE-PATH" / "objects" / "abc")
        suite_shard = self.store.read_manifest(self.suite_b.manifest).shards[0].artifact.sha256
        train_ref = self.request.sft.train_dataset
        train_shard = self.store.read_manifest(train_ref.manifest).shards[0].artifact.sha256
        real_open = type(self.store.artifacts).open

        def damaged_suite(store, ref):
            if ref.sha256 == suite_shard:
                return io.BytesIO(json.dumps({"messages": secret_text, "path": secret_path}).encode() + b"\n")
            return real_open(store, ref)

        def missing_suite(store, ref):
            if ref.sha256 == suite_shard:
                raise FileNotFoundError(2, "No such file or directory", secret_path)
            return real_open(store, ref)

        def undecodable_suite(store, ref):
            if ref.sha256 == suite_shard:
                return io.BytesIO(b"\xff\xfe" + secret_text.encode() + b"\n")
            return real_open(store, ref)

        def missing_training(store, ref):
            if ref.sha256 == train_shard:
                raise FileNotFoundError(2, "No such file or directory", secret_path)
            return real_open(store, ref)

        def damaged_training(store, ref):
            if ref.sha256 == train_shard:
                return io.BytesIO(json.dumps({"messages": secret_text}).encode() + b"\n")
            return real_open(store, ref)

        # Both suites were published from the same fixture bytes, so they share a shard and the first suite fails first.
        self.assertEqual(self.store.read_manifest(self.suite_a.manifest).shards[0].artifact.sha256, suite_shard)
        cases = (
            (damaged_suite, ("suites", 0)), (missing_suite, ("suites", 0)), (undecodable_suite, ("suites", 0)),
            (missing_training, ("training",)), (damaged_training, ("training",)),
        )
        for opener, path in cases:
            with (self.subTest(opener=opener.__name__),
                  patch.object(type(self.store.artifacts), "open", opener),
                  self.assertRaises(ExperimentConfigError) as refused):
                self.service.create(self.inputs(), opener.__name__)
            issue, = refused.exception.issues
            self.assertEqual((issue.code, issue.field_path), ("invalid_value", path))
            shown = " ".join((str(refused.exception), repr(refused.exception), issue.model_dump_json()))
            for private in (secret_text, secret_path, str(self.temporary), str(self.root)):
                self.assertNotIn(private, shown)
            self.assertIsNone(refused.exception.__cause__)
        self.assertEqual((self.count_rows("experiment_revisions"), self.runs()), (0, []))


class DispatchTests(ExperimentTestCase):
    def test_automatic_mode_queues_every_baseline_once_and_never_training(self):
        created = self.service.create(self.inputs(), "auto")
        baselines = self.runs("eval")
        self.assertEqual((len(baselines), self.runs("sft")), (2, []))
        self.assertEqual(created.plan.phase, "baseline")
        self.assertEqual(created.plan.actions, ())
        for suite in (self.suite_a, self.suite_b):
            step = self.step(created, "baseline", suite)
            run = self.ledger.get(step.run_id)
            self.assertEqual(run.request, EvalRequest(
                kind="eval", suite=suite, max_new_tokens=256,
                target=EvalBaseTarget(kind="base", recipe=self.request.sft.recipe, quantization="4bit"),
            ))
            self.assertEqual(step.submit_key, SubmitRun(step.identity).idempotency_key)
        # Repeating, and restarting, finds the same bindings and submits nothing else.
        for service in (self.service, self.new_service(self.new_coordinator())):
            self.assertEqual(service.advance(created.revision.revision_id).steps, created.steps)
            service.tick()
        self.assertEqual(len(self.runs()), 2)
        # A stale action for a later stage is rechecked at the queue boundary and refused.
        training_step, = created.definition.steps_for("training")
        self.assertFalse(self.service.dispatch(created.revision.revision_id, SubmitRun(training_step)))
        self.assertEqual(self.runs("sft"), [])

    def test_a_failure_after_queueing_rolls_back_the_run_and_the_next_pass_submits_once(self):
        revision = self.service.create(self.inputs("manual"), "manual").revision.revision_id
        real_bind = ExperimentService._bind
        calls = []

        def crash_once(service, db, step, run_id):
            real_bind(service, db, step, run_id)
            calls.append(run_id)
            if len(calls) == 1:
                raise OSError("storage stopped after queueing")

        with patch.object(ExperimentService, "_bind", crash_once), self.assertRaises(OSError):
            self.service.approve(revision, "baseline")
        self.assertEqual(self.runs(), [])
        snapshot = self.new_service().snapshot(revision)
        self.assertEqual(snapshot.revision.approvals, ("baseline",))
        self.assertEqual({step.run_id for step in snapshot.steps}, {None})
        self.assertEqual([type(action) for action in snapshot.plan.actions], [SubmitRun, SubmitRun])
        self.assertEqual(len(calls), 1)
        recovered = self.new_service().advance(revision)
        self.assertEqual(len(self.runs("eval")), 2)
        self.assertEqual({self.ledger.get(step.run_id).state for step in recovered.steps if step.stage == "baseline"},
                         {"queued"})
        self.new_service().advance(revision)
        self.assertEqual(len(self.runs()), 2)

    def test_a_queued_run_whose_binding_was_lost_is_adopted_not_duplicated(self):
        revision = self.service.create(self.inputs("manual", suites=(self.suite_a,)), "manual").revision.revision_id
        with patch.object(type(self.training), "resolve_evaluation", side_effect=FileNotFoundError):
            prepared = self.service.approve(revision, "baseline")
        step = self.step(prepared, "baseline")
        self.assertEqual((step.run_id, step.error.code), (None, "dispatch_failed"))
        self.assertEqual(prepared.plan.actions, (SubmitRun(step.identity),))
        # An earlier controller queued the exact prepared request, then stopped before binding it.
        request = EvalRequest.model_validate_json(step.request.model_dump_json())
        earlier = self.training.submit_evaluation(request, step.submit_key)
        adopted = self.new_service().snapshot(revision)
        self.assertEqual((self.step(adopted, "baseline").run_id, adopted.plan.phase), (earlier.run_id, "baseline"))
        self.new_service().advance(revision)
        self.assertEqual([run.run_id for run in self.runs()], [earlier.run_id])
        self.assertIsNone(self.step(self.service.snapshot(revision), "baseline").error)


    def test_unreadable_rows_at_dispatch_are_saved_as_fixed_step_errors(self):
        revision = self.service.create(self.inputs("manual", suites=(self.suite_a,)), "manual").revision.revision_id
        secret = "MF008A-PRIVATE-ROW-TEXT"
        try:
            ConversationRow.model_validate_json(json.dumps({"messages": secret}))
        except ValidationError as error:
            damaged = error
        self.assertIn(secret, str(damaged))
        with patch.object(type(self.training), "resolve_evaluation", side_effect=damaged):
            step = self.step(self.service.approve(revision, "baseline"), "baseline")
        self.assertEqual((step.run_id, step.error.code), (None, "dispatch_failed"))
        self.assertNotIn(secret, step.error.message)
        with closing(sqlite3.connect(self.ledger.database_path)) as db:
            saved = db.execute("SELECT error_json FROM experiment_steps").fetchone()[0]
        self.assertNotIn(secret, saved)
        self.assertEqual(self.runs(), [])


class ControlTests(ExperimentTestCase):
    def test_approvals_are_scoped_to_the_offered_stage_and_repeat_safely(self):
        revision = self.service.create(self.inputs("manual"), "manual").revision.revision_id
        for stage in ("training", "tuned"):
            with self.subTest(stage=stage), self.assertRaises(JobError) as refused:
                self.service.approve(revision, stage)
            self.assertEqual(refused.exception.code, "experiment_changed")
        approved = self.service.approve(revision, "baseline")
        self.assertEqual((approved.revision.approvals, len(self.runs("eval"))), (("baseline",), 2))
        # A client that lost the reply sends it again.
        self.assertEqual(self.service.approve(revision, "baseline").steps, approved.steps)
        self.assertEqual(len(self.runs()), 2)
        with self.assertRaises(JobError) as refused:
            self.service.approve("missing", "baseline")
        self.assertEqual(refused.exception.code, "experiment_not_found")

    def test_interrupted_runs_retry_in_place_and_stale_retries_change_nothing(self):
        created = self.service.create(self.inputs("manual", suites=(self.suite_a,)), "manual")
        revision = created.revision.revision_id
        run_id = self.step(self.service.approve(revision, "baseline"), "baseline").run_id
        shown = RetryRunRequest(**confirmed(self.ledger, run_id))
        with self.assertRaises(JobError) as refused:
            self.service.retry(revision, run_id, shown)
        self.assertEqual(refused.exception.code, "experiment_changed")
        self.ledger.interrupt(self.start_attempt(run_id), STOPPED)
        stopped = self.service.snapshot(revision)
        step = self.step(stopped, "baseline")
        self.assertEqual(stopped.plan.actions, (RetryRun(step.identity, run_id),))
        with self.assertRaises(JobError) as refused:
            self.service.retry(revision, run_id, shown)
        self.assertEqual(refused.exception.code, "run_changed")
        current = RetryRunRequest(**confirmed(self.ledger, run_id))
        retried = self.service.retry(revision, run_id, current)
        self.assertEqual((self.step(retried, "baseline").run_id, retried.revision.approvals), (run_id, ("baseline",)))
        self.assertEqual((self.ledger.get(run_id).attempt_number, self.ledger.get(run_id).state), (2, "queued"))
        with self.assertRaises(JobError) as refused:
            self.service.retry(revision, run_id, current)
        self.assertEqual(refused.exception.code, "experiment_changed")
        other = self.service.create(self.inputs("automatic", suites=(self.suite_b,)), "other")
        with self.assertRaises(JobError) as refused:
            self.service.retry(revision, self.step(other, "baseline").run_id, current)
        self.assertEqual(refused.exception.code, "experiment_changed")
        self.assertEqual(self.ledger.get(run_id).attempt_number, 2)

    def test_terminal_failure_offers_only_a_new_revision_and_the_old_one_keeps_its_runs(self):
        created = self.service.create(self.inputs("automatic", suites=(self.suite_a,)), "auto")
        revision = created.revision.revision_id
        run_id = self.step(created, "baseline").run_id
        with self.assertRaises(JobError) as refused:
            self.service.revise(revision, self.inputs("automatic", suites=(self.suite_b,)), "too-early")
        self.assertEqual(refused.exception.code, "experiment_changed")
        self.ledger.fail(self.start_attempt(run_id), BROKEN)
        failed = self.service.snapshot(revision)
        self.assertEqual((failed.plan.phase, failed.plan.actions), ("needs_attention", ("revise",)))
        with self.assertRaises(JobError) as refused:
            self.service.retry(revision, run_id, RetryRunRequest(**confirmed(self.ledger, run_id)))
        self.assertEqual(refused.exception.code, "experiment_changed")

        revised = self.service.revise(revision, self.inputs("manual", suites=(self.suite_b,)), "revise-1")
        self.assertEqual(self.service.revise(revision, self.inputs("manual", suites=(self.suite_b,)), "revise-1"),
                         revised)
        self.assertEqual((revised.revision.experiment_id, revised.revision.number),
                         (created.revision.experiment_id, 2))
        self.assertNotEqual(revised.revision.revision_id, revision)
        self.assertEqual((revised.revision.approvals, revised.plan.actions), ((), (ApproveStage("baseline"),)))
        old = self.service.snapshot(revision)
        self.assertTrue(old.revision.superseded)
        self.assertEqual((self.step(old, "baseline").run_id, old.plan.phase), (run_id, "needs_attention"))
        for control in (lambda: self.service.approve(revision, "baseline"),
                        lambda: self.service.revise(revision, self.inputs(), "revise-again")):
            with self.assertRaises(JobError) as refused:
                control()
            self.assertEqual(refused.exception.code, "revision_superseded")
        self.assertEqual(len(self.runs()), 1)
        # Cancelling an old revision stays possible, and leaves its ended runs as they were.
        self.assertEqual(self.service.cancel(revision).plan.phase, "cancelled")
        self.assertEqual(self.ledger.get(run_id).state, "failed")
        self.assertFalse(self.service.snapshot(revised.revision.revision_id).revision.cancel_requested)

    def test_revise_waits_until_no_run_of_the_revision_is_in_flight_or_holds_a_worker(self):
        created = self.service.create(self.inputs("automatic"), "auto")
        revision = created.revision.revision_id
        first, second = (self.step(created, "baseline", suite).run_id for suite in (self.suite_a, self.suite_b))
        self.ledger.fail(self.start_attempt(first), BROKEN)
        # The sibling is still queued for the GPU, so a new revision would compete with it.
        waiting = self.service.snapshot(revision)
        self.assertEqual((waiting.plan.phase, waiting.plan.actions, waiting.revise_waiting),
                         ("needs_attention", (), True))
        with self.assertRaises(JobError) as refused:
            self.service.revise(revision, self.inputs("manual"), "revise-early")
        self.assertEqual(refused.exception.code, "experiment_active")
        # It ended, but its worker hasn't exited yet.
        attempt = self.start_attempt(second, launched=True)
        self.ledger.fail(attempt, BROKEN)
        self.assertTrue(self.ledger.get(second).worker_active)
        self.assertEqual(self.service.snapshot(revision).plan.actions, ())
        with self.assertRaises(JobError) as refused:
            self.service.revise(revision, self.inputs("manual"), "revise-early")
        self.assertEqual(refused.exception.code, "experiment_active")
        self.assertEqual(self.count_rows("experiment_revisions"), 1)
        self.ledger.mark_released(attempt.attempt_id)
        released = self.service.snapshot(revision)
        self.assertEqual((released.plan.actions, released.revise_waiting), (("revise",), False))
        revised =self.service.revise(revision, self.inputs("manual"), "revise-early")
        self.assertEqual(revised.revision.number, 2)

    def test_step_keys_are_scoped_to_the_revision_so_a_revision_with_the_same_suites_queues_new_runs(self):
        created = self.service.create(self.inputs("automatic", suites=(self.suite_a,)), "auto")
        old_step = self.step(created, "baseline")
        self.ledger.fail(self.start_attempt(old_step.run_id), BROKEN)
        revised = self.service.revise(created.revision.revision_id, self.inputs("automatic", suites=(self.suite_a,)),
                                      "same-suites")
        new_step = self.step(revised, "baseline")
        self.assertEqual(new_step.identity.revision_id, revised.revision.revision_id)
        self.assertEqual(new_step.submit_key, SubmitRun(new_step.identity).idempotency_key)
        self.assertNotEqual(new_step.submit_key, old_step.submit_key)
        self.assertNotEqual(new_step.run_id, old_step.run_id)
        self.assertEqual(new_step.request, old_step.request)
        self.assertEqual((self.ledger.get(old_step.run_id).state, self.ledger.get(new_step.run_id).state),
                         ("failed", "queued"))
        old_keys = {step.submit_key for step in self.service.snapshot(created.revision.revision_id).steps}
        self.assertFalse(old_keys & {step.submit_key for step in revised.steps})

    def test_writes_from_a_controller_older_than_the_database_are_refused(self):
        revision = self.service.create(self.inputs("manual"), "manual").revision.revision_id
        with closing(sqlite3.connect(self.ledger.database_path)) as db:
            db.execute(f"PRAGMA user_version = {LEDGER_VERSION + 1}")
        for control in (lambda: self.service.approve(revision, "baseline"),
                        lambda: self.service.cancel(revision),
                        lambda: self.service.create(self.inputs(), "other")):
            with self.assertRaises(JobError) as refused:
                control()
            self.assertEqual(refused.exception.code, "ledger_outdated")
        self.assertEqual((self.count_rows("experiment_approvals"), self.count_rows("experiment_revisions")), (0, 1))
        self.assertEqual(self.runs(), [])


class CancellationTests(ExperimentTestCase):
    def test_cancellation_stops_bound_work_and_reports_cancelling_until_workers_exit(self):
        created = self.service.create(self.inputs(), "auto")
        revision = created.revision.revision_id
        first, second = (self.step(created, "baseline", suite).run_id for suite in (self.suite_a, self.suite_b))
        attempt = self.start_attempt(first, launched=True)
        cancelling = self.service.cancel(revision)
        self.assertEqual((cancelling.plan.phase, cancelling.plan.actions), ("cancelling", ()))
        self.assertEqual({self.ledger.get(run_id).state for run_id in (first, second)}, {"cancelled"})
        self.assertTrue(cancelling.revision.cancel_requested)
        self.assertEqual(self.service.cancel(revision).steps, cancelling.steps)
        self.ledger.mark_released(attempt.attempt_id)
        self.assertEqual(self.new_service().snapshot(revision).plan.phase, "cancelled")
        self.new_service().tick()
        self.assertEqual(len(self.runs()), 2)

    def test_repeated_cancellation_keeps_the_first_intent_and_changes_no_run(self):
        created = self.service.create(self.inputs(), "auto")
        revision = created.revision.revision_id
        run_ids = [step.run_id for step in created.steps if step.run_id]
        self.service.cancel(revision)

        def saved():
            with closing(sqlite3.connect(self.ledger.database_path)) as db:
                (requested,) = db.execute("SELECT cancel_requested_at FROM experiment_revisions WHERE revision_id = ?",
                                          (revision,)).fetchone()
            return requested, [(self.ledger.get(run_id).last_sequence, self.ledger.get(run_id).state)
                               for run_id in run_ids]

        first = saved()
        self.assertIsNotNone(first[0])
        for service in (self.service, self.new_service(self.new_coordinator())):
            self.assertEqual(service.cancel(revision).plan.phase, "cancelled")
            self.assertEqual(saved(), first)
        # The trigger, not just COALESCE, keeps the first time.
        with closing(sqlite3.connect(self.ledger.database_path)) as db, self.assertRaises(sqlite3.IntegrityError):
            db.execute("UPDATE experiment_revisions SET cancel_requested_at = ? WHERE revision_id = ?",
                       ("2000-01-01T00:00:00+00:00", revision))
        self.assertEqual(saved(), first)

    def test_cancellation_that_commits_before_the_queue_write_wins_over_an_earlier_snapshot(self):
        revision = self.service.create(self.inputs("manual"), "manual").revision.revision_id
        real = type(self.training).resolve_evaluation

        def cancel_during_resolution(training, request):
            self.new_service().cancel(revision)
            return real(training, request)

        with patch.object(type(self.training), "resolve_evaluation", cancel_during_resolution):
            approved = self.service.approve(revision, "baseline")
        self.assertEqual((approved.plan.phase, self.runs()), ("cancelled", []))
        self.assertEqual({step.run_id for step in approved.steps}, {None})
        with self.assertRaises(JobError) as refused:
            self.service.approve(revision, "baseline")
        self.assertEqual(refused.exception.code, "experiment_cancelled")
        self.service.advance(revision)
        self.assertEqual(self.runs(), [])

    def test_cancellation_adopts_and_cancels_a_queued_run_whose_binding_was_lost(self):
        revision = self.service.create(self.inputs("manual", suites=(self.suite_a,)), "manual").revision.revision_id
        with patch.object(type(self.training), "resolve_evaluation", side_effect=FileNotFoundError):
            step = self.step(self.service.approve(revision, "baseline"), "baseline")
        request = EvalRequest.model_validate_json(step.request.model_dump_json())
        earlier = self.training.submit_evaluation(request, step.submit_key)
        cancelled = self.new_service().cancel(revision)
        self.assertEqual(self.step(cancelled, "baseline").run_id, earlier.run_id)
        self.assertEqual((self.ledger.get(earlier.run_id).state, cancelled.plan.phase), ("cancelled", "cancelled"))


class ProgressionTests(ExperimentTestCase):
    def created_after(self, run_id, earlier):
        """Whether the run was queued after every earlier run had succeeded."""
        queued = self.ledger.get(run_id).created_at
        for other in earlier:
            succeeded = [event.at for event in self.ledger.events(other, 0, 100).events
                         if event.payload.type == "state_changed" and event.payload.to_state == "succeeded"]
            if len(succeeded) != 1 or succeeded[0] > queued:
                return False
        return True

    def test_training_is_refused_when_changed_recipe_defaults_would_change_the_frozen_quantization(self):
        self.assertIsNone(self.request.sft.settings.quantization)  # It comes from the recipe default.
        created = self.service.create(self.inputs("manual", suites=(self.suite_a,)), "manual")
        revision = created.revision.revision_id
        self.assertEqual(created.revision.baseline_quantization, "4bit")
        base_run = self.step(self.service.approve(revision, "baseline"), "baseline").run_id
        self.drive(lambda: self.ledger.get(base_run).state == "succeeded"
                   and not self.ledger.get(base_run).worker_active, seconds=30)
        self.assertEqual(self.service.snapshot(revision).plan.actions, (ApproveStage("training"),))

        # The same recipe ID and version now defaults to another quantization on this controller.
        original = self.training.recipes
        (recipe_id, recipe), = original.items()
        changed = recipe.model_copy(update={
            "allowed_quantization": ("4bit", "none"),
            "defaults": recipe.defaults.model_copy(update={"quantization": "none"}),
        })
        self.training.recipes = {recipe_id: type(recipe).model_validate_json(changed.model_dump_json())}
        self.assertEqual((self.training.recipes[recipe_id].recipe_version, self.training.recipes[recipe_id]
                          .defaults.quantization), (recipe.recipe_version, "none"))
        refused = self.service.approve(revision, "training")
        step = self.step(refused, "training")
        self.assertEqual((step.run_id, step.error.code), (None, "quantization_changed"))
        self.assertIn("4bit", step.error.message)
        self.assertIn("none", step.error.message)
        self.assertEqual(self.runs("sft"), [])
        self.assertEqual(refused.plan.actions, (SubmitRun(step.identity),))
        for service in (self.service, self.new_service()):
            service.tick()
        self.assertEqual(self.runs("sft"), [])
        self.assertEqual(self.step(self.service.snapshot(revision), "training").error.code, "quantization_changed")

        # Once the effective quantization matches the baselines again, the same prepared request is queued.
        self.training.recipes = original
        queued = self.service.advance(revision)
        step = self.step(queued, "training")
        self.assertIsNone(step.error)
        sft, = self.runs("sft")
        self.assertEqual((sft.run_id, sft.request), (step.run_id, SftJobRequest(kind="sft", sft=self.request.sft)))
        with closing(sqlite3.connect(self.ledger.database_path)) as db:
            (config,) = db.execute("SELECT config_json FROM runs WHERE run_id = ?", (sft.run_id,)).fetchone()
        self.assertEqual(json.loads(config)["settings"]["quantization"], "4bit")

    def test_manual_experiment_runs_every_baseline_before_training_and_pairs_comparable_reports(self):
        created = self.service.create(self.inputs("manual"), "manual")
        revision = created.revision.revision_id

        def settle():
            def done():
                self.training.tick()
                snapshot = self.new_service().snapshot(revision)
                active = [step for step in snapshot.steps if step.run_id and step.state not in ("succeeded",)]
                if any(step.state in ("failed", "cancelled", "interrupted") for step in active):
                    self.fail(f"A run ended unexpectedly: {[step.error for step in active]}")
                return snapshot if not active and not any(step.worker_active for step in snapshot.steps) else None
            return self.drive(done, seconds=60)

        baselines = self.service.approve(revision, "baseline")
        base_runs = [self.step(baselines, "baseline", s).run_id for s in (self.suite_a, self.suite_b)]
        self.assertEqual((len(self.runs("eval")), self.runs("sft")), (2, []))
        # The worker runs one job at a time. Stop ticking as soon as the first baseline succeeds.
        self.drive(lambda: [self.ledger.get(run_id).state for run_id in base_runs].count("succeeded") == 1,
                   seconds=30)
        self.service.approve(revision, "baseline")
        self.service.tick()
        self.assertEqual(self.service.snapshot(revision).plan.phase, "baseline")
        self.assertEqual(self.runs("sft"), [])
        waiting = settle()
        self.assertEqual((waiting.plan.phase, waiting.plan.actions), ("awaiting_approval", (ApproveStage("training"),)))
        self.assertEqual(self.runs("sft"), [])

        training = self.service.approve(revision, "training")
        train_run = self.step(training, "training").run_id
        self.assertEqual(self.ledger.get(train_run).request, SftJobRequest(kind="sft", sft=self.request.sft))
        self.assertTrue(self.created_after(train_run, base_runs))
        trained = settle()
        self.assertEqual(trained.plan.actions, (ApproveStage("tuned"),))
        tuned = self.service.approve(revision, "tuned")
        for suite in (self.suite_a, self.suite_b):
            run = self.ledger.get(self.step(tuned, "tuned", suite).run_id)
            self.assertEqual(run.request.target, EvalAdapterTarget(kind="adapter", run_id=train_run))
            self.assertTrue(self.created_after(run.run_id, [train_run]))
        finished = settle()
        self.assertEqual((finished.plan.phase, finished.plan.actions), ("compare", ("compare",)))
        self.assertEqual(len(self.runs()), 5)
        for suite in (self.suite_a, self.suite_b):
            base = self.ledger.artifact(self.step(finished, "baseline", suite).run_id)
            adapted = self.ledger.artifact(self.step(finished, "tuned", suite).run_id)
            self.assertTrue(compare_reports(base, adapted).comparable, suite.dataset_id)
