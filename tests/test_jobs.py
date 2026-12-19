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
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, local
from unittest import TestCase, skipIf
from unittest.mock import patch

from local_client import TestClient
from run_controls import cancel, confirmed_over_http, retry

from modelforge.api import local_app
from modelforge.artifact_store import ArtifactIntegrityError, ArtifactStore
from modelforge.coordinator_lock import coordinator_lock
from modelforge.job_ledger import CpuJobArtifact, CpuJobRequest, JobError, JobLedger
from modelforge.run_contracts import RUN_ARTIFACT, PreflightReport, RunApiError
from modelforge.training_contracts import (
    MAX_LISTED_ISSUES,
    ConfigIssue,
    LogLine,
    RunError,
    SftConfigError,
    parse_sft_request,
    validate_run_events,
)


RUNS = "/api/runs"
LOG_WAIT = 0.05
TRAINING_FIXTURES = Path(__file__).resolve().parents[1] / "contracts" / "fixtures" / "training"
REQUEST = CpuJobRequest(kind="cpu_test", steps=2)


def seen(client, route):
    return confirmed_over_http(lambda path: client.get(path).json(), route)


class JobLedgerTests(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.store = ArtifactStore(root)
        self.ledger = JobLedger(self.store)
        self.ledger.migrate()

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
        retried = retry(ledger, run.run_id, run.attempt_id)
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
        cancelled = cancel(self.ledger, run.run_id, run.attempt_id)
        self.assertEqual(cancelled.state, "cancelled")
        self.assertEqual(cancel(self.ledger, run.run_id, run.attempt_id), cancelled)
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

    def execute(self, statement, *values):
        with closing(sqlite3.connect(self.ledger.database_path)) as db, db:
            db.execute("PRAGMA foreign_keys = ON")
            db.execute(statement, values)

    def add_checkpoint(self, checkpoint_id, run, step, *, expired=False):
        ref = self.store.put(io.BytesIO(checkpoint_id.encode()))
        self.execute("""
            INSERT INTO run_checkpoints (
                checkpoint_id, run_id, attempt_id, global_step, manifest_json, created_at, expired_at
            ) VALUES (?, ?, ?, ?, ?, '2026-11-29T00:00:00+00:00', ?)
        """, checkpoint_id, run.run_id, run.attempt_id, step, ref.model_dump_json(),
            "2026-11-29T01:00:00+00:00" if expired else None)
        return ref

    def interrupted(self, key):
        self.ledger.submit(REQUEST, key)
        attempt = self.ledger.claim_next()
        self.ledger.interrupt(attempt, RunError(code="worker_disconnected", message="Lost.", retryable=True))
        return self.ledger.get(attempt.run_id)

    def test_runs_report_their_attempt_and_latest_error(self):
        first = self.interrupted("errors")
        self.assertEqual((first.attempt_number, first.error.code), (1, "worker_disconnected"))
        retried = retry(self.ledger, first.run_id, first.attempt_id)
        self.assertEqual((retried.attempt_number, retried.error), (2, None))
        page = self.ledger.attempts(first.run_id, 0, 1)
        self.assertEqual(([a.number for a in page.attempts], page.next_offset), ([2], 1))
        page = self.ledger.attempts(first.run_id, 1, 1)
        self.assertEqual(([a.attempt_id for a in page.attempts], page.next_offset), ([first.attempt_id], None))
        self.assertEqual(cancel(self.ledger, first.run_id, retried.attempt_id).error.code, "cancelled_by_user")

    def test_controller_recovery_and_the_cpu_queue_leave_training_runs_alone(self):
        active = self.ledger.submit(REQUEST, "sft-active")
        self.ledger.claim_next()
        queued = self.ledger.submit(REQUEST, "sft-queued")
        self.execute("UPDATE runs SET kind = 'sft' WHERE run_id IN (?, ?)", active.run_id, queued.run_id)
        cpu = self.ledger.submit(REQUEST, "cpu")
        before = [self.ledger.get(run.run_id) for run in (active, queued)]
        self.assertEqual([run.state for run in before], ["validating", "queued"])

        self.assertEqual(self.ledger.claim_next().run_id, cpu.run_id)
        self.assertIsNone(self.ledger.claim_next())
        self.ledger.interrupt_active()
        self.assertEqual(self.ledger.get(cpu.run_id).state, "interrupted")
        self.assertEqual([self.ledger.get(run.run_id) for run in (active, queued)], before)

    def as_sft(self, run):
        self.execute("UPDATE runs SET kind = 'sft' WHERE run_id = ?", run.run_id)

    def interrupt_again(self, run):
        """Interrupt the queued attempt. Only the state matters, because nothing can run SFT yet."""
        self.execute("UPDATE runs SET state = 'interrupted' WHERE run_id = ?", run.run_id)
        return self.ledger.get(run.run_id)

    def retry_start(self, run, **start):
        retry(self.ledger, run.run_id, run.attempt_id, **start)
        chosen = self.ledger.attempts(run.run_id, 0, 1).attempts[0].start_checkpoint_id
        return chosen, self.interrupt_again(run)

    def test_retry_can_start_from_any_available_checkpoint_in_the_run(self):
        run, other = self.interrupted("resume"), self.interrupted("other")
        for training in (run, other):
            self.as_sft(training)
        ref = self.add_checkpoint("step-40", run, 40)
        self.add_checkpoint("step-20", run, 20)
        self.add_checkpoint("removed", run, 30, expired=True)
        self.add_checkpoint("foreign", other, 10)
        run = self.ledger.get(run.run_id)

        page = self.ledger.checkpoints(run.run_id, 0, 2)
        self.assertEqual([(c.checkpoint_id, c.available) for c in page.checkpoints],
                         [("removed", False), ("step-20", True)])
        last = self.ledger.checkpoints(run.run_id, page.next_offset, 2)
        self.assertEqual((last.checkpoints[0].manifest, last.checkpoints[0].attempt_id, last.next_offset),
                         (ref, run.attempt_id, None))

        for missing in ("removed", "foreign", "unknown"):
            with self.subTest(checkpoint=missing), self.assertRaises(JobError) as rejected:
                retry(self.ledger, run.run_id, start_from="checkpoint", checkpoint_id=missing)
            self.assertEqual(rejected.exception.code, "checkpoint_not_found")
        self.assertEqual(self.ledger.get(run.run_id), run)
        chosen, run = self.retry_start(run, start_from="checkpoint", checkpoint_id="step-40")
        self.assertEqual(chosen, "step-40")
        chosen, run = self.retry_start(run, start_from="beginning")
        self.assertIsNone(chosen)

    def test_latest_follows_the_current_attempt_and_never_a_skipped_checkpoint(self):
        run = self.interrupted("lineage")
        self.as_sft(run)
        self.add_checkpoint("step-40", run, 40)
        self.add_checkpoint("step-20", run, 20)

        # Newest means published last. An attempt without its own checkpoint keeps its start.
        chosen, run = self.retry_start(run)
        self.assertEqual(chosen, "step-20")
        chosen, run = self.retry_start(run)
        self.assertEqual(chosen, "step-20")

        chosen, run = self.retry_start(run, start_from="checkpoint", checkpoint_id="step-40")
        chosen, run = self.retry_start(run)
        self.assertEqual(chosen, "step-40")

        chosen, run = self.retry_start(run, start_from="beginning")
        chosen, run = self.retry_start(run)
        self.assertIsNone(chosen)

        self.add_checkpoint("restart-5", run, 5)
        self.add_checkpoint("restart-10", run, 10, expired=True)
        chosen, run = self.retry_start(run)
        self.assertEqual(chosen, "restart-5")

        self.execute("UPDATE run_checkpoints SET expired_at = '2026-11-29T01:00:00+00:00' WHERE checkpoint_id = 'restart-5'")
        with self.assertRaisesRegex(JobError, "Choose another checkpoint") as rejected:
            retry(self.ledger, run.run_id, run.attempt_id)
        self.assertEqual(rejected.exception.code, "checkpoint_not_found")
        self.assertEqual(self.ledger.get(run.run_id), run)

    def test_cpu_retries_never_claim_to_start_from_a_checkpoint(self):
        run = self.interrupted("cpu-checkpoint")
        self.add_checkpoint("cpu", run, 1)
        with self.assertRaises(JobError) as rejected:
            retry(self.ledger, run.run_id, start_from="checkpoint", checkpoint_id="cpu")
        self.assertEqual(rejected.exception.code, "checkpoint_not_found")
        self.assertEqual(self.ledger.get(run.run_id), run)
        for start in ("latest", "beginning"):
            with self.subTest(start=start):
                chosen, run = self.retry_start(run, start_from=start)
                self.assertIsNone(chosen)

    def test_worker_contact_is_separate_from_run_state(self):
        run = self.ledger.submit(REQUEST, "contact")
        self.assertEqual((run.worker, run.worker_active), (None, False))
        self.ledger.claim_next()
        self.execute("UPDATE run_attempts SET worker_id = 'local', launched_at = '2026-11-29T00:00:00+00:00'")
        self.assertEqual((self.ledger.get(run.run_id).worker, self.ledger.get(run.run_id).worker_active), (None, True))
        for seconds, health in ((0, "connected"), (30, "stale"), (120, "disconnected")):
            contact = datetime.now(UTC) - timedelta(seconds=seconds)
            self.execute("UPDATE run_attempts SET last_contact_at = ?", contact.isoformat())
            with self.subTest(seconds=seconds):
                current = self.ledger.get(run.run_id)
                self.assertEqual((current.state, current.worker.health, current.worker.last_contact_at),
                                 ("validating", health, contact))
                self.assertEqual(self.ledger.attempts(run.run_id, 0, 1).attempts[0].worker, current.worker)

        self.execute("UPDATE run_attempts SET last_contact_at = ?", datetime.now(UTC).isoformat())
        cancelled = cancel(self.ledger, run.run_id, run.attempt_id)
        self.assertEqual((cancelled.state, cancelled.worker.health, cancelled.worker_active),
                         ("cancelled", "connected", True))
        self.execute("UPDATE run_attempts SET released_at = ?", datetime.now(UTC).isoformat())
        released = self.ledger.get(run.run_id)
        self.assertEqual((released.worker.health, released.worker_active), ("disconnected", False))

    def test_an_earlier_attempts_process_still_counts_as_active(self):
        run = self.interrupted("overlap")
        self.execute("UPDATE run_attempts SET launched_at = '2026-11-29T00:00:00+00:00'")
        retried = retry(self.ledger, run.run_id, run.attempt_id)
        self.assertEqual((retried.worker, retried.worker_active), (None, True))

    def test_artifacts_must_match_their_run_attempt_and_kind(self):
        run = self.ledger.submit(REQUEST, "model")
        model = RUN_ARTIFACT.validate_json((TRAINING_FIXTURES / "model-artifact.json").read_bytes())
        owned = model.model_copy(update={"run_id": run.run_id, "attempt_id": run.attempt_id})
        cpu = CpuJobArtifact(
            kind="cpu_test", run_id=run.run_id, attempt_id=run.attempt_id, steps=2, result_sha256="a" * 64)
        for kind, artifact, matches in (
            ("sft", owned, True),
            ("sft", owned.model_copy(update={"run_id": "other"}), False),
            ("sft", owned.model_copy(update={"attempt_id": "other"}), False),
            ("sft", cpu, False),
            ("cpu_test", cpu, True),
            ("cpu_test", cpu.model_copy(update={"run_id": "other"}), False),
            ("cpu_test", cpu.model_copy(update={"attempt_id": "other"}), False),
            ("cpu_test", owned, False),
        ):
            ref = self.store.put(io.BytesIO(artifact.model_dump_json().encode("utf-8")))
            self.execute("UPDATE runs SET kind = ?, artifact_json = ?", kind, ref.model_dump_json())
            with self.subTest(kind=kind, run=artifact.run_id, attempt=artifact.attempt_id, artifact=artifact.kind):
                if matches:
                    self.assertEqual(self.ledger.artifact(run.run_id), artifact)
                else:
                    with self.assertRaises(ArtifactIntegrityError):
                        self.ledger.artifact(run.run_id)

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
            refused = client.post(f"{route}/retry", json=seen(client, route))
            self.assertEqual((refused.status_code, refused.json()["code"]), (409, "run_not_interrupted"))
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

    def sft(self, name):
        data = json.loads((TRAINING_FIXTURES / name).read_text(encoding="utf-8"))
        return {"kind": "sft", "sft": data.get("request", data)}

    def test_valid_training_requests_are_refused_without_queueing(self):
        with TestClient(local_app()) as client:
            for name in ("sft-request-minimal.json", "sft-request-full.json"):
                response = client.post(RUNS, headers={"Idempotency-Key": name}, json=self.sft(name))
                self.assertEqual((response.status_code, response.json()["code"]), (503, "training_unavailable"))
            self.assertEqual(client.get(RUNS).json()["runs"], [])
            # A refused key is unused, but an existing run still owns its key.
            self.assertEqual(self.submit(client, "sft-request-full.json").status_code, 201)
            reused = client.post(
                RUNS, headers={"Idempotency-Key": "sft-request-full.json"}, json=self.sft("sft-request-full.json"))
            self.assertEqual((reused.status_code, reused.json()["code"]), (409, "idempotency_conflict"))
            self.assertEqual(len(client.get(RUNS).json()["runs"]), 1)

    def test_training_schema_errors_match_the_request_parser(self):
        base = self.sft("sft-request-minimal.json")["sft"]
        cases = (
            self.sft("sft-request-unknown-field.json")["sft"],
            {**base, "settings": {"learning_rate": -1, "lora_r": "16", "use_qlora": True}},
            {**base, "validation_dataset": base["train_dataset"]},
            {key: value for key, value in base.items() if key != "recipe"},
        )
        with TestClient(local_app()) as client:
            for request in cases:
                with self.subTest(request=request), self.assertRaises(SftConfigError) as parsed:
                    parse_sft_request(json.dumps(request))
                expected = [issue.model_dump(mode="json") for issue in parsed.exception.issues]
                response = client.post(RUNS, headers={"Idempotency-Key": "bad"}, json={"kind": "sft", "sft": request})
                self.assertEqual(response.status_code, 422)
                self.assertEqual((response.json()["code"], response.json()["issues"], response.json()["total_issues"]),
                                 ("config_invalid", expected, len(expected)))

            unknown = self.sft("sft-request-unknown-field.json")
            for body, headers, issues in (
                (unknown, {}, 2),
                ({**self.sft("sft-request-full.json"), "extra": 1}, {"Idempotency-Key": "bad"}, 0),
                ({"kind": "future"}, {"Idempotency-Key": "bad"}, 0),
                ({"steps": 2}, {"Idempotency-Key": "bad"}, 0),
            ):
                with self.subTest(body=body, headers=headers):
                    response = client.post(RUNS, headers=headers, json=body)
                    self.assertEqual((response.status_code, response.json()["code"], response.json()["total_issues"]),
                                     (422, "invalid_request", issues))
            many = {**base, "settings": {f"unknown_{index}": 1 for index in range(MAX_LISTED_ISSUES + 5)}}
            listed = client.post(
                RUNS, headers={"Idempotency-Key": "bad"}, json={"kind": "sft", "sft": many}).json()
            self.assertEqual((len(listed["issues"]), listed["total_issues"]),
                             (MAX_LISTED_ISSUES, MAX_LISTED_ISSUES + 5))
            self.assertEqual(client.get(RUNS).json()["runs"], [])

    def test_attempt_routes_return_typed_errors_for_missing_data(self):
        with TestClient(local_app()) as client:
            run = self.submit(client, "routes").json()
            route = f"{RUNS}/{run['run_id']}"
            self.wait_for(lambda: client.get(route).json(), "succeeded")
            attempt = f"{route}/attempts/{run['attempt_id']}"
            self.assertEqual(
                [a["attempt_id"] for a in client.get(f"{route}/attempts").json()["attempts"]], [run["attempt_id"]])
            self.assertEqual(client.get(f"{route}/checkpoints").json(), {"checkpoints": [], "next_offset": None})
            other = self.submit(client, "other").json()
            for path, code in (
                (f"{attempt}/output", "output_not_found"),
                (f"{attempt}/preflight", "preflight_not_found"),
                (f"{route}/attempts/{other['attempt_id']}/output", "attempt_not_found"),
                (f"{route}/attempts/unknown/preflight", "attempt_not_found"),
                (f"{RUNS}/unknown/attempts", "run_not_found"),
                (f"{RUNS}/unknown/checkpoints", "run_not_found"),
                (f"{RUNS}/unknown/attempts/{run['attempt_id']}/output", "run_not_found"),
            ):
                with self.subTest(path=path):
                    response = client.get(path)
                    self.assertEqual((response.status_code, response.json()["code"]), (404, code))
            for path in (f"{attempt}/output?offset=-1", f"{route}/attempts?limit=0"):
                with self.subTest(path=path):
                    self.assertEqual(client.get(path).json()["code"], "invalid_request")

    def test_preflight_reports_are_returned_only_for_their_own_attempt(self):
        app = local_app()
        ledger = app.state.job_coordinator.ledger
        example = PreflightReport.model_validate_json(
            (TRAINING_FIXTURES.parent / "runs" / "preflight-report.json").read_bytes())
        with TestClient(app) as client:
            run = self.submit(client, "preflight").json()
            path = f"{RUNS}/{run['run_id']}/attempts/{run['attempt_id']}/preflight"
            owner = {"run_id": run["run_id"], "attempt_id": run["attempt_id"]}
            for changes, status in (({}, 200), ({"run_id": "other"}, 503), ({"attempt_id": "other"}, 503)):
                report = example.model_copy(update={**owner, **changes})
                ref = ledger.artifacts.put(io.BytesIO(report.model_dump_json().encode("utf-8")))
                # Saved references can't be changed, so remove that rule to simulate damaged metadata.
                with closing(sqlite3.connect(ledger.database_path)) as db, db:
                    db.execute("DROP TRIGGER IF EXISTS run_attempts_preflight_json_write_once")
                    db.execute("UPDATE run_attempts SET preflight_json = ?", (ref.model_dump_json(),))
                with self.subTest(changes=changes):
                    response = client.get(path)
                    self.assertEqual(response.status_code, status)
                    if status == 200:
                        self.assertEqual(response.json(), report.model_dump(mode="json"))
                    else:
                        self.assertEqual(response.json()["code"], "run_storage_unavailable")
                        self.assertNotIn("train-12", response.text)

    def test_retry_requires_the_attempt_and_keeps_the_starting_point_rules(self):
        app = local_app()
        ledger = app.state.job_coordinator.ledger
        with TestClient(app) as client:
            for key, body, status, code in (
                ("latest-default", {}, 200, None),
                ("latest", {"start_from": "latest"}, 200, None),
                ("beginning", {"start_from": "beginning"}, 200, None),
                ("missing", {"start_from": "checkpoint", "checkpoint_id": "x"}, 404, "checkpoint_not_found"),
                ("no-id", {"start_from": "checkpoint"}, 422, "invalid_request"),
                ("extra-id", {"start_from": "latest", "checkpoint_id": "x"}, 422, "invalid_request"),
                ("unknown", {"start_from": "newest"}, 422, "invalid_request"),
            ):
                with self.subTest(body=body):
                    with self.run_with_fault(ledger.artifacts, "put", OSError(errno.ENOSPC, "injected")):
                        route = f"{RUNS}/{self.submit(client, key).json()['run_id']}"
                        before = self.wait_for(lambda: client.get(route).json(), "interrupted")
                    response = client.post(f"{route}/retry", json={**body, **seen(client, route)})
                    self.assertEqual((response.status_code, response.json().get("code")), (status, code))
                    if status == 200:
                        self.assertEqual((response.json()["attempt_number"], response.json()["error"]), (2, None))
                        self.wait_for(lambda: client.get(route).json(), "succeeded")
                    else:
                        self.assertEqual(client.get(route).json(), before)

    def test_api_errors_count_every_issue_they_shorten(self):
        issue = ConfigIssue(code="invalid_value", message="Bad.")
        error = RunApiError.from_issues("config_invalid", "Bad.", [issue] * (MAX_LISTED_ISSUES + 1))
        self.assertEqual((len(error.issues), error.total_issues), (MAX_LISTED_ISSUES, MAX_LISTED_ISSUES + 1))
        with self.assertRaises(ValueError):
            RunApiError(code="config_invalid", message="Bad.", issues=(issue,), total_issues=2)

    def test_run_reads_stay_available_when_a_stored_request_cannot_be_read(self):
        app = local_app()
        ledger = app.state.job_coordinator.ledger
        ledger.migrate()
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
            # The run still owns its key, even though its request can't be compared.
            reused = self.submit(client, "unreadable")
            self.assertEqual((reused.status_code, reused.json()["code"]), (409, "idempotency_conflict"))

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
                body = seen(client, route)
                cancelled = client.post(f"{route}/cancel", json=body).json()
                self.assertEqual(cancelled["state"], "cancelled")
                self.assertEqual(client.post(f"{route}/cancel", json=body).json(), cancelled)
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
        # Only log writes use the short wait. Reads can briefly wait too, such as when the last
        # connection closes. With a short wait, status checks would sometimes fail.
        writing_log = local()

        def log(*args):
            writing_log.active = True
            try:
                return real_log(*args)
            except sqlite3.OperationalError:
                busy.set()
                raise
            finally:
                writing_log.active = False

        connect = sqlite3.connect

        def connect_with_wait(path, **kwargs):
            return connect(path, **{**kwargs, "timeout": LOG_WAIT if getattr(writing_log, "active", False) else 5})

        with (
            patch("modelforge.job_ledger.sqlite3.connect", connect_with_wait),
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
            self.assertEqual(client.post(f"{route}/retry", json=seen(client, route)).status_code, 200)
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
        headers = {"Content-Type": "application/json"} if body is not None else {}
        if key:
            headers["Idempotency-Key"] = key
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
            status, retried = self.http(
                port, "POST", f"{active}/retry",
                confirmed_over_http(lambda path: self.http(port, "GET", path)[1], active),
            )
            self.assertEqual(status, 200)
            self.assertNotEqual(retried["attempt_id"], interrupted["attempt_id"])
            final = self.wait_for(lambda: self.http(port, "GET", active)[1], "succeeded")
            self.assertEqual(final["attempt_id"], retried["attempt_id"])
            events = self.http(port, "GET", f"{active}/events?limit=100")[1]["events"]
            self.assertEqual([event["sequence"] for event in events], list(range(1, final["last_sequence"] + 1)))
