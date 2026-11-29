import errno
import io
import json
import os
import socket
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import replace
from hashlib import sha256
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase, skipIf
from unittest.mock import patch

from fastapi.testclient import TestClient

from modelforge.api import local_app
from modelforge.artifact_store import ArtifactIntegrityError, ArtifactStore
from modelforge.cpu_jobs import coordinator_lock
from modelforge.job_ledger import CpuJobArtifact, CpuJobRequest, JobError, JobLedger
from modelforge.training_contracts import LogLine, validate_run_events


RUNS = "/api/runs"
REQUEST = CpuJobRequest(kind="cpu_test", steps=2)


class JobLedgerTests(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.store = ArtifactStore(root)
        self.ledger = JobLedger(self.store)

    def artifact(self, attempt, *, owner=None):
        payload = CpuJobArtifact(
            kind="cpu_test", run_id=owner or attempt.run_id, attempt_id=attempt.attempt_id,
            steps=attempt.steps, result_sha256="a" * 64,
        )
        return self.store.put(io.BytesIO(payload.model_dump_json().encode("utf-8")))

    def finalizing(self, ledger=None):
        ledger = ledger or self.ledger
        attempt = ledger.claim_next()
        ledger.advance(attempt, "running")
        ledger.advance(attempt, "finalizing")
        return attempt

    def test_persisted_deduplication_is_atomic_for_submissions_and_logs(self):
        with ThreadPoolExecutor(max_workers=2) as executor:
            runs = list(executor.map(lambda _: self.ledger.submit(REQUEST, "same"), range(2)))
        self.assertEqual(runs[0], runs[1])
        run_id = runs[0].run_id
        ledger = JobLedger(self.store)
        self.assertEqual(ledger.submit(REQUEST, "same").run_id, run_id)
        self.assertEqual(len(ledger.list(0, 50).runs), 1)
        with self.assertRaises(JobError) as changed:
            ledger.submit(CpuJobRequest(kind="cpu_test", steps=3), "same")
        self.assertEqual(changed.exception.code, "idempotency_conflict")

        claim = ledger.claim_next()
        self.assertIsNone(ledger.claim_next())
        ledger.advance(claim, "running")
        log = LogLine(type="log", stream="system", text="one")
        first = ledger.log(claim, "log-1", log)
        self.assertEqual(ledger.log(claim, "log-1", log), first)
        with self.assertRaises(JobError) as changed:
            ledger.log(claim, "log-1", log.model_copy(update={"text": "different"}))
        self.assertEqual(changed.exception.code, "idempotency_conflict")
        history = ledger.events(run_id, 0, 50).events
        self.assertEqual([event.sequence for event in history], [1, 2, 3, 4])
        self.assertEqual(validate_run_events(history), "running")

    def test_stale_attempt_and_wrong_fence_cannot_publish_after_recovery(self):
        run = self.ledger.submit(REQUEST, "recover")
        old = self.finalizing()
        old_ref = self.artifact(old)
        ledger = JobLedger(self.store)
        ledger.interrupt_active()
        self.assertEqual(ledger.get(run.run_id).state, "interrupted")
        retried = ledger.retry(run.run_id)
        self.assertNotEqual(retried.attempt_id, old.attempt_id)
        current = self.finalizing(ledger)
        ref = self.artifact(current)

        for stale in (old, replace(current, fence=old.fence)):
            with self.subTest(attempt=stale), self.assertRaises(JobError) as rejected:
                ledger.finalize(stale, ref)
            self.assertEqual(rejected.exception.code, "stale_attempt")
        self.assertIsNone(ledger.get(run.run_id).artifact)
        with self.assertRaises(JobError) as invalid:
            ledger.finalize(current, old_ref)
        self.assertEqual(invalid.exception.code, "artifact_invalid")

        succeeded = ledger.finalize(current, ref)
        history = ledger.events(run.run_id, 0, 100).events
        self.assertEqual(validate_run_events(history), "succeeded")
        self.assertEqual(succeeded.artifact, ref)
        self.assertEqual(history[-2].payload.manifest, ref)
        self.assertEqual(history[-2].attempt_id, current.attempt_id)

    def test_failure_after_artifact_event_rolls_back_every_success_write(self):
        run = self.ledger.submit(REQUEST, "fault")
        attempt = self.finalizing()
        ref = self.artifact(attempt)
        before = self.ledger.events(run.run_id, 0, 100)
        with closing(sqlite3.connect(self.ledger.database_path)) as db, db:
            db.execute("""
                CREATE TRIGGER fail_success AFTER UPDATE OF state ON runs
                WHEN NEW.state = 'succeeded'
                BEGIN SELECT RAISE(FAIL, 'injected success failure'); END
            """)
        with self.assertRaisesRegex(sqlite3.IntegrityError, "injected success failure"):
            self.ledger.finalize(attempt, ref)
        reopened = JobLedger(self.store)
        self.assertIsNone(reopened.get(run.run_id).artifact)
        self.assertEqual(reopened.get(run.run_id).state, "finalizing")
        self.assertEqual(reopened.events(run.run_id, 0, 100), before)
        with closing(sqlite3.connect(self.ledger.database_path)) as db, db:
            db.execute("DROP TRIGGER fail_success")
        self.assertEqual(reopened.finalize(attempt, ref).state, "succeeded")

    def test_cancellation_wins_against_finalization_and_is_repeatable(self):
        run = self.ledger.submit(REQUEST, "cancel")
        attempt = self.finalizing()
        ref = self.artifact(attempt)
        cancelled = self.ledger.cancel(run.run_id)
        self.assertEqual(cancelled.state, "cancelled")
        self.assertEqual(self.ledger.cancel(run.run_id), cancelled)
        with self.assertRaises(JobError) as rejected:
            self.ledger.finalize(attempt, ref)
        self.assertEqual(rejected.exception.code, "stale_attempt")
        self.assertIsNone(self.ledger.get(run.run_id).artifact)
        self.assertEqual(validate_run_events(self.ledger.events(run.run_id, 0, 50).events), "cancelled")

    def test_repeated_worker_writes_have_no_further_effect(self):
        run = self.ledger.submit(REQUEST, "repeat")
        attempt = self.ledger.claim_next()
        with self.assertRaises(JobError) as skipped:
            self.ledger.advance(attempt, "finalizing")
        self.assertEqual(skipped.exception.code, "invalid_transition")
        for state in ("running", "finalizing"):
            self.ledger.advance(attempt, state)
            before = self.ledger.get(run.run_id)
            self.ledger.advance(attempt, state)
            self.assertEqual(self.ledger.get(run.run_id), before)
        with self.assertRaises(JobError) as backwards:
            self.ledger.advance(attempt, "running")
        self.assertEqual(backwards.exception.code, "invalid_transition")

        ref = self.artifact(attempt)
        succeeded = self.ledger.finalize(attempt, ref)
        self.assertEqual(self.ledger.finalize(attempt, ref), succeeded)
        other = self.store.put(io.BytesIO(b"other"))
        for stale, output in ((replace(attempt, fence="other"), ref), (attempt, other)):
            with self.subTest(attempt=stale, ref=output), self.assertRaises(JobError) as rejected:
                self.ledger.finalize(stale, output)
            self.assertEqual(rejected.exception.code, "stale_attempt")
        self.assertEqual(validate_run_events(self.ledger.events(run.run_id, 0, 50).events), "succeeded")

    def test_finalize_rejects_bytes_that_are_not_a_cpu_result(self):
        self.ledger.submit(REQUEST, "malformed")
        attempt = self.finalizing()
        with self.assertRaises(JobError) as rejected:
            self.ledger.finalize(attempt, self.store.put(io.BytesIO(b"not json")))
        self.assertEqual(rejected.exception.code, "artifact_invalid")

    def test_unreadable_request_fails_without_blocking_the_queue(self):
        bad = self.ledger.submit(REQUEST, "unreadable")
        good = self.ledger.submit(REQUEST, "readable")
        self.store_request(bad, '{"kind":"future","steps":2}')
        self.assertEqual(self.ledger.claim_next().run_id, good.run_id)
        history = self.ledger.events(bad.run_id, 0, 50).events
        self.assertEqual(validate_run_events(history), "failed")
        self.assertEqual(history[-1].payload.error.code, "config_invalid")

    def test_resubmission_matches_a_request_saved_before_a_default_existed(self):
        run = self.ledger.submit(CpuJobRequest(kind="cpu_test"), "defaults")
        self.store_request(run, '{"kind":"cpu_test"}')
        self.assertEqual(self.ledger.submit(CpuJobRequest(kind="cpu_test"), "defaults").run_id, run.run_id)

    def store_request(self, run, request):
        with closing(sqlite3.connect(self.ledger.database_path)) as db, db:
            db.execute("UPDATE runs SET request_json = ? WHERE run_id = ?", (request, run.run_id))

    @skipIf(os.name == "nt", "flock is POSIX only")
    def test_lock_errors_distinguish_contention_from_unsupported_storage(self):
        for code, message in ((errno.EAGAIN, "Another controller"), (errno.ENOLCK, "supports file locks")):
            with self.subTest(code=code), patch("fcntl.flock", side_effect=OSError(code, "injected")):
                with self.assertRaisesRegex(RuntimeError, message):
                    with coordinator_lock(self.store.root):
                        self.fail("The lock should not be acquired")

    def test_local_coordinator_owns_the_storage_root_exclusively(self):
        with coordinator_lock(self.store.root):
            with self.assertRaisesRegex(RuntimeError, "separate data directory"):
                with coordinator_lock(self.store.root):
                    self.fail("Two coordinators acquired the same root")
        with coordinator_lock(self.store.root):
            pass


class JobApiTests(TestCase):
    def setUp(self):
        self.root = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"MODELFORGE_DATA_DIR": self.root, "MODELFORGE_WEB_DIST": ""}))

    @staticmethod
    def submit(client, key, steps=2):
        return client.post(RUNS, headers={"Idempotency-Key": key}, json={"kind": "cpu_test", "steps": steps})

    def wait_for(self, fetch, state):
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            data = fetch()
            if data["state"] == state:
                return data
            if data["state"] in {"succeeded", "failed", "cancelled"}:
                self.fail(f"Run reached {data['state']} instead of {state}")
            time.sleep(0.02)
        self.fail(f"Run did not reach {state}")

    def test_api_exposes_paged_events_and_verified_cpu_artifact(self):
        with TestClient(local_app()) as client:
            self.assertEqual(client.get(f"{RUNS}/unknown").json()["code"], "run_not_found")
            self.assertEqual(client.post(RUNS, json={"kind": "cpu_test"}).status_code, 422)
            self.assertEqual(self.submit(client, "bad", steps=201).json()["code"], "invalid_request")
            created = self.submit(client, "api")
            self.assertEqual(created.status_code, 201)
            submitted = created.json()
            self.assertEqual(submitted["state"], "queued")
            route = f"{RUNS}/{submitted['run_id']}"
            latest = self.wait_for(lambda: client.get(route).json(), "succeeded")
            self.assertEqual(self.submit(client, "api").json()["run_id"], latest["run_id"])
            self.assertEqual(self.submit(client, "api", 3).status_code, 409)
            self.assertEqual(client.post(f"{route}/retry").status_code, 409)
            first = client.get(f"{route}/events", params={"limit": 2}).json()
            self.assertEqual(first["next_after"], 2)
            self.assertTrue(first["has_more"])
            rest = client.get(f"{route}/events", params={"after": first["next_after"]}).json()
            self.assertFalse(rest["has_more"])
            history = first["events"] + rest["events"]
            self.assertEqual([event["sequence"] for event in history], list(range(1, latest["last_sequence"] + 1)))
            self.assertEqual([event["payload"]["type"] for event in history].count("log"), 2)
            self.assertEqual(history[-2]["payload"]["manifest"], latest["artifact"])
            empty = client.get(f"{route}/events", params={"after": rest["next_after"]}).json()
            self.assertEqual(empty, {"events": [], "next_after": rest["next_after"], "has_more": False})
            artifact = client.get(f"{route}/artifact").json()
            digest = sha256(b"ModelForge CPU test v1").digest()
            for _ in range(2):
                digest = sha256(digest).digest()
            self.assertEqual(artifact["kind"], "cpu_test")
            self.assertEqual(artifact["result_sha256"], digest.hex())
            self.assertEqual(client.get(RUNS).json()["runs"], [latest])

    def test_run_reads_stay_available_when_a_stored_request_cannot_be_read(self):
        app = local_app()
        ledger = app.state.job_coordinator.ledger
        unreadable = ledger.submit(REQUEST, "unreadable")
        healthy = ledger.submit(REQUEST, "healthy")
        stored_request = '{"kind":"future","steps":2}'
        with closing(sqlite3.connect(ledger.database_path)) as db, db:
            db.execute("UPDATE runs SET request_json = ? WHERE run_id = ?", (stored_request, unreadable.run_id))

        with TestClient(app) as client:
            healthy_path = f"{RUNS}/{healthy.run_id}"
            succeeded = self.wait_for(lambda: client.get(healthy_path).json(), "succeeded")
            listed = client.get(RUNS)
            self.assertEqual(listed.status_code, 200, listed.text)
            runs = listed.json()["runs"]
            self.assertEqual([run["run_id"] for run in runs], [healthy.run_id, unreadable.run_id])
            self.assertEqual(runs[0], succeeded)
            self.assertEqual(runs[0]["request"], REQUEST.model_dump())
            self.assertEqual(runs[1]["state"], "failed")
            self.assertIsNone(runs[1]["request"])

            path = f"{RUNS}/{unreadable.run_id}"
            detail = client.get(path)
            self.assertEqual(detail.status_code, 200, detail.text)
            self.assertEqual(detail.json(), runs[1])
            self.assertEqual(self.final_error(client, path)["code"], "config_invalid")

        with closing(sqlite3.connect(ledger.database_path)) as db:
            row = db.execute("SELECT request_json FROM runs WHERE run_id = ?", (unreadable.run_id,)).fetchone()
        self.assertEqual(row, (stored_request,))

    def test_cancel_active_and_queued_runs_via_api(self):
        with TestClient(local_app()) as client:
            first = self.submit(client, "active", 200).json()
            active = f"{RUNS}/{first['run_id']}"
            self.wait_for(lambda: client.get(active).json(), "running")
            second = self.submit(client, "waiting", 200).json()
            queued = f"{RUNS}/{second['run_id']}"
            self.assertEqual(client.get(queued).json()["state"], "queued")
            for route in (queued, active):
                cancelled = client.post(f"{route}/cancel").json()
                self.assertEqual(cancelled["state"], "cancelled")
                self.assertEqual(client.post(f"{route}/cancel").json(), cancelled)
                self.assertEqual(client.get(f"{route}/artifact").status_code, 404)
                events = client.get(f"{route}/events").json()["events"]
                self.assertEqual(events[-1]["payload"]["error"]["code"], "cancelled_by_user")
                self.assertEqual(events[-1]["sequence"], cancelled["last_sequence"])

    def test_committed_submission_runs_even_if_the_submitter_never_wakes_the_queue(self):
        app = local_app()
        ledger = app.state.job_coordinator.ledger
        original_claim = ledger.claim_next
        idle = Event()

        def claim():
            attempt = original_claim()
            if attempt is None:
                idle.set()
            return attempt

        with patch.object(ledger, "claim_next", side_effect=claim), TestClient(app) as client:
            self.assertTrue(idle.wait(timeout=5))
            committed = ledger.submit(REQUEST, "lost-queue-notification")
            route = f"{RUNS}/{committed.run_id}"
            self.wait_for(lambda: client.get(route).json(), "succeeded")

    def run_with_fault(self, target, name, *errors):
        """Raise each error once from the patched method, then let calls through."""
        pending, real = list(errors), getattr(target, name)

        def call(*args):
            if pending:
                raise pending.pop(0)
            return real(*args)

        return patch.object(target, name, side_effect=call)

    def final_error(self, client, route):
        return client.get(f"{route}/events", params={"limit": 100}).json()["events"][-1]["payload"]["error"]

    def test_runner_survives_unexpected_errors(self):
        app = local_app()
        ledger = app.state.job_coordinator.ledger
        with (
            self.run_with_fault(ledger, "claim_next", RuntimeError("claim")),
            self.run_with_fault(ledger, "advance", RuntimeError("execute")),
            self.run_with_fault(ledger, "fail", RuntimeError("record")),
            TestClient(app) as client,
        ):
            first = f"{RUNS}/{self.submit(client, 'first').json()['run_id']}"
            self.wait_for(lambda: client.get(first).json(), "failed")
            self.assertEqual(self.final_error(client, first)["code"], "runtime_error")
            second = f"{RUNS}/{self.submit(client, 'second').json()['run_id']}"
            self.wait_for(lambda: client.get(second).json(), "succeeded")

    def test_run_outlasts_a_held_write_lock(self):
        app = local_app()
        ledger = app.state.job_coordinator.ledger
        busy = Event()
        real_log = ledger.log

        def log(*args):
            try:
                return real_log(*args)
            except sqlite3.OperationalError:
                busy.set()
                raise

        connect = sqlite3.connect
        with (
            patch("modelforge.job_ledger.sqlite3.connect", lambda path: connect(path, timeout=0.05)),
            patch.object(ledger, "log", side_effect=log), TestClient(app) as client,
        ):
            route = f"{RUNS}/{self.submit(client, 'locked', 20).json()['run_id']}"
            self.wait_for(lambda: client.get(route).json(), "running")
            with closing(connect(ledger.database_path, isolation_level=None)) as db:
                db.execute("BEGIN IMMEDIATE")
                self.assertTrue(busy.wait(timeout=5))
                db.execute("ROLLBACK")
            self.wait_for(lambda: client.get(route).json(), "succeeded")
            events = client.get(f"{route}/events", params={"limit": 100}).json()["events"]
            self.assertEqual([event["payload"]["type"] for event in events].count("log"), 20)

    def test_lost_finalize_response_does_not_change_the_committed_success(self):
        app = local_app()
        ledger = app.state.job_coordinator.ledger
        real, calls = ledger.finalize, []

        def finalize(*args):
            run = real(*args)
            calls.append(run)
            if len(calls) == 1:
                error = sqlite3.OperationalError("database is locked")
                error.sqlite_errorcode = sqlite3.SQLITE_BUSY
                raise error
            return run

        with patch.object(ledger, "finalize", side_effect=finalize), TestClient(app) as client:
            route = f"{RUNS}/{self.submit(client, 'lost').json()['run_id']}"
            self.wait_for(lambda: client.get(route).json(), "succeeded")
            deadline = time.monotonic() + 5
            while len(calls) < 2 and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0], calls[1])

    def test_unavailable_storage_leaves_the_run_retryable(self):
        app = local_app()
        ledger = app.state.job_coordinator.ledger
        fault = OSError(errno.ENOSPC, "injected")
        with self.run_with_fault(ledger.artifacts, "put", fault), TestClient(app) as client:
            route = f"{RUNS}/{self.submit(client, 'full').json()['run_id']}"
            self.wait_for(lambda: client.get(route).json(), "interrupted")
            error = self.final_error(client, route)
            self.assertEqual((error["code"], error["retryable"]), ("runtime_error", True))
            self.assertEqual(client.post(f"{route}/retry").status_code, 200)
            self.wait_for(lambda: client.get(route).json(), "succeeded")

    def test_artifact_failures_keep_their_error_code(self):
        for key, fault in (
            ("corrupt", ArtifactIntegrityError("injected")), ("foreign", JobError("artifact_invalid", "injected")),
        ):
            app = local_app()
            ledger = app.state.job_coordinator.ledger
            with self.subTest(fault=key), self.run_with_fault(ledger, "finalize", fault), TestClient(app) as client:
                route = f"{RUNS}/{self.submit(client, key).json()['run_id']}"
                self.wait_for(lambda: client.get(route).json(), "failed")
                self.assertEqual(self.final_error(client, route)["code"], "artifact_invalid")

    def test_same_app_processes_runs_after_its_lifespan_restarts(self):
        app = local_app()
        for key in ("first", "second"):
            with self.subTest(lifespan=key), TestClient(app) as client:
                route = f"{RUNS}/{self.submit(client, key).json()['run_id']}"
                self.wait_for(lambda: client.get(route).json(), "succeeded")

    def test_startup_removes_abandoned_staging_only_while_holding_the_lock(self):
        app = local_app()
        abandoned = Path(self.root) / "staging" / "artifact-abandoned"
        abandoned.mkdir()
        (abandoned / "payload").write_bytes(b"partial")
        with coordinator_lock(Path(self.root)):
            with self.assertRaisesRegex(RuntimeError, "separate data directory"), TestClient(app):
                self.fail("A second controller started")
            self.assertTrue(abandoned.exists())
        with TestClient(app):
            self.assertFalse(abandoned.exists())

    def test_undecodable_body_returns_the_typed_error(self):
        with TestClient(local_app()) as client:
            response = client.post(
                RUNS, content=b'{"kind":"\xff"}',
                headers={"Idempotency-Key": "bytes", "Content-Type": "application/json"},
            )
            self.assertEqual(response.status_code, 400)
            self.assertEqual(response.json()["code"], "invalid_request")
            self.assertIn("400", client.get("/openapi.json").json()["paths"][RUNS]["post"]["responses"])

    @contextmanager
    def controller(self, port):
        worker = subprocess.Popen([
            sys.executable, "-m", "uvicorn", "modelforge.api:local_app", "--factory",
            "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning",
        ], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        try:
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline:
                if worker.poll() is not None:
                    self.fail(f"Controller exited early: {worker.stderr.read().decode()}")
                try:
                    if self.http(port, "GET", "/api/health")[0] == 200:
                        break
                except OSError:
                    time.sleep(0.03)
            else:
                self.fail("Controller did not start")
            yield worker
        finally:
            if worker.poll() is None:
                worker.terminate()
                try:
                    worker.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    worker.kill()
                    worker.wait(timeout=5)
            worker.stderr.close()

    @staticmethod
    def http(port, method, path, body=None, *, key=None):
        conn = HTTPConnection("127.0.0.1", port, timeout=3)
        headers = {"Content-Type": "application/json", "Idempotency-Key": key} if key else {}
        with closing(conn):
            conn.request(method, path, json.dumps(body) if body is not None else None, headers)
            result = conn.getresponse()
            return result.status, json.loads(result.read())

    def test_hard_process_restart_interrupts_active_and_runs_queued_work(self):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        with self.controller(port) as original:
            _, first = self.http(port, "POST", RUNS, {"kind": "cpu_test", "steps": 60}, key="hard-restart")
            active = f"{RUNS}/{first['run_id']}"
            self.wait_for(lambda: self.http(port, "GET", active)[1], "running")
            _, second = self.http(port, "POST", RUNS, {"kind": "cpu_test", "steps": 1}, key="queued-restart")
            waiting = f"{RUNS}/{second['run_id']}"
            self.assertEqual(self.http(port, "GET", waiting)[1]["state"], "queued")
            original.kill()
            original.wait(timeout=5)

        with self.controller(port):
            interrupted = self.http(port, "GET", active)[1]
            self.assertEqual(interrupted["state"], "interrupted")
            self.assertEqual(interrupted["attempt_id"], first["attempt_id"])
            self.assertIsNone(interrupted["artifact"])
            waiting_run = self.wait_for(lambda: self.http(port, "GET", waiting)[1], "succeeded")
            self.assertEqual(waiting_run["attempt_id"], second["attempt_id"])
            status, retried = self.http(port, "POST", f"{active}/retry")
            self.assertEqual(status, 200)
            self.assertNotEqual(retried["attempt_id"], interrupted["attempt_id"])
            final = self.wait_for(lambda: self.http(port, "GET", active)[1], "succeeded")
            self.assertEqual(final["attempt_id"], retried["attempt_id"])
            events = self.http(port, "GET", f"{active}/events?limit=100")[1]["events"]
            self.assertEqual([event["sequence"] for event in events], list(range(1, final["last_sequence"] + 1)))
