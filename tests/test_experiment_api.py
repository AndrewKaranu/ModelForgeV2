"""The experiment API and the controller loop that advances experiments, with stand-in stages only.

Every controller here uses a scratch data folder. Nothing opens ~/.modelforge, a GPU, or the network.
"""

import json
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from unittest import TestCase
from unittest.mock import patch

from fastapi import FastAPI
from local_client import TestClient
from run_controls import confirmed
from sft_controller import setup
from test_experiments import BROKEN, STOPPED, ExperimentTestCase, publish_as
from test_sft_jobs import FIXTURES

from modelforge.api import build_local_app
from modelforge.experiment_api import experiment_router
from modelforge.experiments import ExperimentService
from modelforge.job_api import evaluation_router, job_router, training_router
from modelforge.job_ledger import JobError
from modelforge.run_contracts import RetryRunRequest
from modelforge.training_contracts import ConfigIssue, SftConfigError

ENDED = ("failed", "cancelled", "interrupted", "succeeded")
# Long enough for the experiment loop to make at least two passes.
LOOP_PASSES = 2.5


class LoopTests(ExperimentTestCase):
    """`ExperimentService.tick`, as the controller loop calls it."""

    def pending(self, count, mode="automatic"):
        """Revisions whose baselines are eligible but not queued, as if the controller stopped after creating them."""
        with patch.object(ExperimentService, "dispatch", return_value=False):
            return [self.service.create(self.inputs(mode, suites=(self.suite_a,)), f"pending-{index}").revision.revision_id
                    for index in range(count)]

    def test_tick_reports_what_it_queued_and_one_failing_experiment_does_not_stop_the_others(self):
        first, second = self.pending(2)
        self.assertEqual(self.runs(), [])
        real = ExperimentService.snapshot

        def broken_first(service, revision_id):
            if revision_id == first:
                raise sqlite3.OperationalError("disk I/O error at /private/MF008A-PATH")
            return real(service, revision_id)

        with patch.object(ExperimentService, "snapshot", broken_first), self.assertLogs("modelforge.experiments") as logs:
            self.assertEqual(self.service.tick(), 1)
        self.assertNotIn("MF008A-PATH", "\n".join(logs.output))
        self.assertEqual([run.request.suite for run in self.runs()], [self.suite_a])
        self.assertIsNone(self.step(self.service.snapshot(first), "baseline").run_id)
        self.assertIsNotNone(self.step(self.service.snapshot(second), "baseline").run_id)
        # The next pass picks up the one that failed, and queues nothing twice.
        self.assertEqual(self.service.tick(), 1)
        self.assertEqual(self.service.tick(), 0)
        self.assertEqual(len(self.runs()), 2)

    def test_each_tick_is_bounded_and_rotates_through_every_active_revision(self):
        revisions = self.pending(3)
        seen = []
        real = ExperimentService._advance

        def recorded(service, revision_id, **options):
            seen.append(revision_id)
            return real(service, revision_id, **options)

        with patch.object(ExperimentService, "_advance", recorded):
            self.assertEqual(self.service.tick(limit=2), 2)
            self.assertEqual(len(seen), 2)
            self.assertEqual(self.service.tick(limit=2), 1)
        self.assertEqual(set(seen), set(revisions))
        self.assertEqual(len(self.runs()), 3)

    def test_concurrent_passes_from_two_controllers_queue_each_step_once(self):
        revisions = self.pending(2)
        services = [self.new_service(), self.new_service(self.new_coordinator())]
        with ThreadPoolExecutor(max_workers=4) as pool:
            counts = list(pool.map(lambda service: service.tick(), services * 2))
        self.assertEqual(sum(counts), 2)
        self.assertEqual(len(self.runs()), 2)
        for revision in revisions:
            self.assertIsNotNone(self.step(self.service.snapshot(revision), "baseline").run_id)

    def test_a_step_error_that_has_not_changed_is_not_written_again(self):
        revision, = self.pending(1)
        with patch.object(type(self.training), "resolve_evaluation", side_effect=FileNotFoundError):
            self.service.tick()
            with closing(sqlite3.connect(self.ledger.database_path)) as db:
                before = db.execute("PRAGMA data_version").fetchone()[0]
                self.service.tick()
                self.service.tick()
                after = db.execute("PRAGMA data_version").fetchone()[0]
        self.assertEqual(before, after)
        self.assertEqual(self.step(self.service.snapshot(revision), "baseline").error.code, "dispatch_failed")

    def test_a_failing_step_waits_longer_after_each_failure_and_is_tried_at_once_after_a_restart(self):
        now = [0.0]
        self.service = ExperimentService(self.ledger, self.store, self.training, clock=lambda: now[0])
        revision, = self.pending(1)
        with patch.object(type(self.training), "resolve_evaluation", side_effect=FileNotFoundError) as resolve:
            for _ in range(3):
                self.service.tick()
            self.assertEqual(resolve.call_count, 1)
            now[0] = 5.0
            self.service.tick()
            self.service.tick()
            self.assertEqual(resolve.call_count, 2)
            now[0] = 14.9
            self.service.tick()
            self.assertEqual(resolve.call_count, 2)
            now[0] = 15.0
            self.service.tick()
            self.assertEqual(resolve.call_count, 3)
            # The delay stops growing at five minutes.
            for _ in range(8):
                now[0] += 300.0
                self.service.tick()
                self.service.tick()
            self.assertEqual(resolve.call_count, 11)
            # A control doesn't wait.
            self.service.advance(revision)
            self.assertEqual(resolve.call_count, 12)
            # Delays aren't saved, so a restarted controller tries straight away.
            self.new_service().tick()
            self.assertEqual(resolve.call_count, 13)
        self.assertEqual(self.service.tick(), 0)
        now[0] += 300.0
        self.assertEqual(self.service.tick(), 1)
        self.assertEqual(self.service._delays, {})
        step = self.step(self.service.snapshot(revision), "baseline")
        self.assertIsNotNone(step.run_id)
        self.assertIsNone(step.error)

    def test_delays_are_kept_for_a_bounded_number_of_steps(self):
        self.pending(3)
        with patch("modelforge.experiments._MAX_DELAYED_STEPS", 2), \
                patch.object(type(self.training), "resolve_evaluation", side_effect=FileNotFoundError) as resolve:
            self.service.tick()
            self.assertEqual((resolve.call_count, len(self.service._delays)), (3, 2))
            # A dropped step is tried again on the next pass, which drops another, but the count stays bounded.
            self.service.tick()
            self.assertEqual((resolve.call_count, len(self.service._delays)), (6, 2))

    def test_other_file_errors_are_saved_on_the_step_with_a_fixed_message(self):
        revision, = self.pending(1)
        secret = str(self.temporary / "MF008A-PRIVATE-PATH")
        with patch.object(type(self.training), "resolve_evaluation",
                          side_effect=PermissionError(13, "Permission denied", secret)), \
                self.assertNoLogs("modelforge.experiments"):
            self.assertEqual(self.service.tick(), 0)
        error = self.step(self.service.snapshot(revision), "baseline").error
        self.assertEqual(error.code, "dispatch_failed")
        self.assertNotIn("MF008A", error.message)
        self.assertIn("could not be read", error.message)

    def test_saved_step_errors_are_capped_including_ones_saved_before_the_cap(self):
        revision, = self.pending(1)
        issues = [ConfigIssue(code="invalid_value", message=f"Issue {index}: " + "x" * 200) for index in range(50)]
        with patch.object(type(self.training), "resolve_evaluation", side_effect=SftConfigError(issues * 20)):
            self.service.tick()
        error = self.step(self.service.snapshot(revision), "baseline").error
        self.assertLessEqual(len(error.message), 500)
        self.assertTrue(error.message.startswith("Issue 0: "))
        with closing(sqlite3.connect(self.ledger.database_path)) as db, db:
            db.execute("UPDATE experiment_steps SET error_json = ?",
                       (json.dumps({"code": "dispatch_failed", "message": "y" * 100_000}),))
        self.assertLessEqual(len(self.step(self.service.snapshot(revision), "baseline").error.message), 500)


class SupersededRunTests(ExperimentTestCase):
    def test_revising_cancels_the_old_revisions_interrupted_runs_so_the_run_routes_cannot_retry_them(self):
        created = self.service.create(self.inputs("automatic"), "auto")
        revision = created.revision.revision_id
        first, second = (self.step(created, "baseline", suite).run_id for suite in (self.suite_a, self.suite_b))
        self.ledger.fail(self.start_attempt(first), BROKEN)
        self.ledger.interrupt(self.start_attempt(second), STOPPED)
        self.assertEqual(self.service.snapshot(revision).plan.actions, ("revise",))
        self.service.revise(revision, self.inputs("manual"), "revise-1")
        self.assertEqual((self.ledger.get(first).state, self.ledger.get(second).state), ("failed", "cancelled"))
        with self.assertRaises(JobError) as refused:
            self.ledger.retry(second, RetryRunRequest(**confirmed(self.ledger, second)))
        self.assertEqual(refused.exception.code, "run_not_interrupted")
        self.assertEqual(self.ledger.get(second).attempt_number, 1)


class ControllerTestCase(ExperimentTestCase):
    def controller(self):
        return TestClient(build_local_app(setup(self.control)))

    def body(self, mode="automatic", suites=None, **changes):
        return self.inputs(mode, suites=suites or (self.suite_a,), **changes).model_dump(mode="json")

    def create(self, client, key="experiment", **inputs):
        response = client.post("/api/experiments", json=self.body(**inputs), headers={"Idempotency-Key": key})
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()

    def get(self, client, revision_id):
        response = client.get(f"/api/experiments/{revision_id}")
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def until(self, client, revision_id, phase, seconds=60):
        def reached():
            view = self.get(client, revision_id)
            failed = [step for step in view["steps"] if step["state"] in ("failed", "cancelled")]
            if failed and phase not in ("needs_attention", "cancelled", "cancelling"):
                self.fail(f"A run ended unexpectedly: {failed}")
            return view if view["phase"] == phase and not any(step["worker_active"] for step in view["steps"]) else None
        return self.wait(reached, seconds=seconds)

    def settle(self):
        """Give the experiment loop time for a few passes."""
        time.sleep(LOOP_PASSES)

    def run_of(self, view, stage):
        return next(step["run_id"] for step in view["steps"] if step["stage"] == stage)

    def kinds(self):
        return sorted(run.kind for run in self.runs())


class ControllerLoopTests(ControllerTestCase):
    def test_automatic_mode_progresses_without_a_browser_and_resumes_after_a_restart_while_pending(self):
        self.plan(evaluate={"wait_for": "release-baseline"})
        with self.controller() as client:
            created = self.create(client)
            revision = created["revision_id"]
            self.assertEqual((created["number"], created["phase"], created["mode"]), (1, "baseline", "automatic"))
            self.assertEqual(self.create(client)["revision_id"], revision)
            self.wait(lambda: (self.control / "evaluate.waiting").exists(), seconds=30)
            self.assertEqual(self.kinds(), ["eval"])
        # The controller stopped while the baseline was still running.
        with self.controller() as client:
            self.assertEqual(self.get(client, revision)["phase"], "baseline")
            self.release("release-baseline")
            # Only reads from here: the controller loop queues training and the tuned evaluation.
            finished = self.until(client, revision, "compare")
            self.assertEqual(self.kinds(), ["eval", "eval", "sft"])
            self.assertEqual([action["kind"] for action in finished["actions"]], ["compare"])
            self.settle()
            self.assertEqual(len(self.runs()), 3)
            compared = client.get(f"/api/experiments/{revision}/comparisons")
            self.assertEqual(compared.status_code, 200, compared.text)
            suite, = compared.json()["suites"]
            self.assertEqual((suite["status"], suite["differences"]), ("comparable", []), suite)
            self.assertEqual(suite["base_run_id"], self.run_of(finished, "baseline"))
            self.assertEqual(suite["tuned_run_id"], self.run_of(finished, "tuned"))
            self.assertEqual(suite["comparison"]["counts"][0]["kind"], "overall")
            listed = client.get("/api/experiments").json()
            self.assertEqual([item["revision_id"] for item in listed["experiments"]], [revision])
            self.assertEqual(listed["experiments"][0]["phase"], "compare")

    def test_pause_after_baseline_waits_for_training_approval_then_continues_on_its_own(self):
        with self.controller() as client:
            revision = self.create(client, mode="pause_after_baseline")["revision_id"]
            waiting = self.until(client, revision, "awaiting_approval")
            self.assertEqual(waiting["actions"], [{"kind": "approve", "stage": "training", "dataset": None,
                                                   "run_id": None}])
            self.settle()
            self.assertEqual(self.kinds(), ["eval"])
            approved = client.post(f"/api/experiments/{revision}/approve", json={"stage": "training"})
            self.assertEqual(approved.status_code, 200, approved.text)
            self.assertEqual(approved.json()["approvals"], ["training"])
            self.assertEqual(self.kinds(), ["eval", "sft"])
            # A client that lost the reply sends it again.
            again = client.post(f"/api/experiments/{revision}/approve", json={"stage": "training"})
            self.assertEqual(again.status_code, 200, again.text)
            self.until(client, revision, "compare")
            self.assertEqual(self.kinds(), ["eval", "eval", "sft"])

    def test_manual_mode_queues_nothing_unapproved_and_cancellation_stops_the_running_baseline(self):
        self.plan(evaluate={"wait_for": "never"})
        with self.controller() as client:
            revision = self.create(client, mode="manual")["revision_id"]
            self.settle()
            self.assertEqual(self.runs(), [])
            refused = client.post(f"/api/experiments/{revision}/approve", json={"stage": "training"})
            self.assertEqual((refused.status_code, refused.json()["code"]), (409, "experiment_changed"))
            approved = client.post(f"/api/experiments/{revision}/approve", json={"stage": "baseline"})
            self.assertEqual(approved.status_code, 200, approved.text)
            run_id = self.run_of(approved.json(), "baseline")
            self.wait(lambda: (self.control / "evaluate.waiting").exists(), seconds=30)
            cancelled = client.post(f"/api/experiments/{revision}/cancel")
            self.assertEqual(cancelled.status_code, 200, cancelled.text)
            self.assertIn(cancelled.json()["phase"], ("cancelling", "cancelled"))
            self.assertTrue(cancelled.json()["cancel_requested"])
            self.assertEqual(self.ledger.get(run_id).state, "cancelled")
            self.until(client, revision, "cancelled", seconds=45)
            sequence = self.ledger.get(run_id).last_sequence
            self.assertEqual(client.post(f"/api/experiments/{revision}/cancel").status_code, 200)
            self.assertEqual(self.ledger.get(run_id).last_sequence, sequence)
            refused = client.post(f"/api/experiments/{revision}/approve", json={"stage": "training"})
            self.assertEqual((refused.status_code, refused.json()["code"]), (409, "experiment_cancelled"))
            self.settle()
            self.assertEqual(len(self.runs()), 1)

    def test_a_failed_baseline_never_queues_training_and_a_confirmed_retry_lets_it_continue(self):
        self.plan(evaluate={"runtime_fault": True})
        with self.controller() as client:
            revision = self.create(client)["revision_id"]
            stopped = self.until(client, revision, "needs_attention")
            run_id = self.run_of(stopped, "baseline")
            self.assertEqual(stopped["actions"], [{"kind": "retry", "stage": "baseline", "dataset": stopped["steps"][0]
                                                   ["dataset"], "run_id": run_id}])
            self.assertEqual([step["blocked"] for step in stopped["steps"]], [True, False, False])
            self.settle()
            self.assertEqual(self.kinds(), ["eval"])
            stale = client.post(f"/api/experiments/{revision}/retry",
                                json={"run_id": run_id, **confirmed(self.ledger, run_id, "attempt-not-shown")})
            self.assertEqual((stale.status_code, stale.json()["code"]), (409, "attempt_changed"))
            self.assertEqual(self.ledger.get(run_id).attempt_number, 1)
            self.plan()
            retried = client.post(f"/api/experiments/{revision}/retry",
                                  json={"run_id": run_id, **confirmed(self.ledger, run_id)})
            self.assertEqual(retried.status_code, 200, retried.text)
            self.until(client, revision, "compare")
            self.assertEqual(self.kinds(), ["eval", "eval", "sft"])
            self.assertEqual((self.ledger.get(run_id).attempt_number, self.ledger.get(run_id).state), (2, "succeeded"))

    def test_terminal_training_failure_offers_a_revision_and_the_old_revision_refuses_controls(self):
        self.plan(train={"fail": {"code": "out_of_memory", "message": "Safe message.", "retryable": False}})
        with self.controller() as client:
            revision = self.create(client)["revision_id"]
            failed = self.until(client, revision, "needs_attention")
            self.assertEqual(failed["actions"], [{"kind": "revise", "stage": None, "dataset": None, "run_id": None}])
            self.assertFalse(failed["revise_waiting"])
            self.settle()
            self.assertEqual(self.kinds(), ["eval", "sft"])
            self.plan()
            body = self.body("manual")
            revised = client.post(f"/api/experiments/{revision}/revise", json=body, headers={"Idempotency-Key": "r2"})
            self.assertEqual(revised.status_code, 201, revised.text)
            new = revised.json()
            self.assertEqual((new["number"], new["experiment_id"], new["phase"]),
                             (2, failed["experiment_id"], "awaiting_approval"))
            repeat = client.post(f"/api/experiments/{revision}/revise", json=body, headers={"Idempotency-Key": "r2"})
            self.assertEqual(repeat.json()["revision_id"], new["revision_id"])
            conflict = client.post(f"/api/experiments/{revision}/revise", json=self.body("automatic"),
                                   headers={"Idempotency-Key": "r2"})
            self.assertEqual((conflict.status_code, conflict.json()["code"]), (409, "idempotency_conflict"))
            old = self.get(client, revision)
            self.assertTrue(old["superseded"])
            refused = client.post(f"/api/experiments/{revision}/approve", json={"stage": "baseline"})
            self.assertEqual((refused.status_code, refused.json()["code"]), (409, "revision_superseded"))
            listed = client.get("/api/experiments").json()["experiments"]
            self.assertEqual([(item["revision_id"], item["number"]) for item in listed], [(new["revision_id"], 2)])
            self.settle()
            self.assertEqual(self.kinds(), ["eval", "sft"])

    def test_a_precision_mismatch_is_reported_as_incomparable_and_names_the_setting(self):
        # The baseline worker chooses bf16. The training worker chooses fp16, and the adapter keeps it.
        self.plan(preflight={"precision": "fp16"})
        with self.controller() as client:
            revision = self.create(client)["revision_id"]
            finished = self.until(client, revision, "compare")
            self.assertEqual(finished["baseline_quantization"], "4bit")
            self.assertNotIn("precision", json.dumps(finished))
            suite, = client.get(f"/api/experiments/{revision}/comparisons").json()["suites"]
            self.assertEqual(suite["status"], "incomparable")
            self.assertIsNone(suite["comparison"])
            self.assertIn({"setting": "precision", "base": "bf16", "tuned": "fp16"}, suite["differences"])
            self.assertTrue(any("bf16" in reason and "fp16" in reason and "pin" in reason
                                for reason in suite["reasons"]), suite["reasons"])


class ApiErrorTests(ControllerTestCase):
    def test_errors_are_typed_and_never_show_row_text_or_local_paths(self):
        with self.controller() as client:
            missing = client.get("/api/experiments/missing")
            self.assertEqual((missing.status_code, missing.json()["code"]), (404, "experiment_not_found"))
            no_key = client.post("/api/experiments", json=self.body())
            self.assertEqual((no_key.status_code, no_key.json()["code"]), (422, "invalid_request"))
            unreadable = client.post("/api/experiments", content=b"{", headers={
                "Idempotency-Key": "bad", "Content-Type": "application/json"})
            self.assertIn(unreadable.status_code, (400, 422))
            self.assertEqual(unreadable.json()["code"], "invalid_request")
            unknown = client.post("/api/experiments", json={**self.body(), "extra": 1},
                                  headers={"Idempotency-Key": "extra"})
            self.assertEqual((unknown.status_code, unknown.json()["code"]), (422, "invalid_request"))
            self.assertEqual(unknown.json()["issues"][0]["field_path"], ["extra"])

            copied = publish_as(self.store, "train", "ds_copied_train")
            overlap = client.post("/api/experiments", json=self.body(suites=(copied,)), headers={"Idempotency-Key": "o"})
            self.assertEqual((overlap.status_code, overlap.json()["code"]), (422, "config_invalid"))
            self.assertEqual(overlap.json()["issues"][0]["field_path"], ["suites", 0])
            rows = (FIXTURES / "spike-train.messages.jsonl").read_text()
            self.assertNotIn(json.loads(rows.splitlines()[0])["messages"][-2]["content"], overlap.text)

            self.create(client, key="k", mode="manual")
            conflict = client.post("/api/experiments", json=self.body("automatic"), headers={"Idempotency-Key": "k"})
            self.assertEqual((conflict.status_code, conflict.json()["code"]), (409, "idempotency_conflict"))

            secret = str(self.temporary / "MF008A-PRIVATE-PATH")
            with patch.object(ExperimentService, "page", side_effect=sqlite3.OperationalError(secret)), \
                    self.assertLogs("modelforge.experiment_api") as logs:
                failed = client.get("/api/experiments")
            self.assertEqual((failed.status_code, failed.json()["code"]), (503, "experiment_storage_unavailable"))
            self.assertNotIn(secret, failed.text + "\n".join(logs.output))

            with closing(sqlite3.connect(self.ledger.database_path)) as db:
                version = db.execute("PRAGMA user_version").fetchone()[0]
                db.execute(f"PRAGMA user_version = {version + 1}")
            revision = client.get("/api/experiments").json()["experiments"][0]["revision_id"]
            outdated = client.post(f"/api/experiments/{revision}/approve", json={"stage": "baseline"})
            self.assertEqual((outdated.status_code, outdated.json()["code"]), (503, "ledger_outdated"))
            with closing(sqlite3.connect(self.ledger.database_path)) as db:
                db.execute(f"PRAGMA user_version = {version}")

    def test_without_training_the_routes_exist_and_creation_is_unavailable(self):
        with TestClient(build_local_app(None)) as client:
            self.assertEqual(client.get("/api/experiments").json(), {"experiments": [], "next_offset": None})
            refused = client.post("/api/experiments", json=self.body(), headers={"Idempotency-Key": "k"})
            self.assertEqual((refused.status_code, refused.json()["code"]), (503, "training_unavailable"))


class ExistingRouteTests(TestCase):
    def test_adding_the_experiment_routes_changes_no_existing_operation_or_schema(self):
        def schema(*routers):
            app = FastAPI(title="ModelForge Run API", version="1.0.0")
            for router in routers:
                app.include_router(router)
            return app.openapi()

        before = schema(job_router, training_router, evaluation_router)
        after = schema(job_router, training_router, evaluation_router, experiment_router)
        for path, operations in before["paths"].items():
            self.assertEqual(after["paths"][path], operations, path)
        for name, component in before["components"]["schemas"].items():
            self.assertEqual(after["components"]["schemas"].get(name), component, name)
        self.assertTrue(all(path.startswith("/api/experiments") for path in after["paths"].keys() - before["paths"]))
