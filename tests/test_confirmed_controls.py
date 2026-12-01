"""Cancel and retry only change the attempt and history that the user saw."""

import json
import os
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest import TestCase
from unittest.mock import patch

from local_client import TestClient
from run_controls import cancel, confirmed, retry

from modelforge.api import local_app
from modelforge.artifact_store import ArtifactStore
from modelforge.job_ledger import ATTEMPT_CHANGED, RUN_CHANGED, JobError, JobLedger
from modelforge.run_contracts import CancelRunRequest, CpuJobRequest, RetryRunRequest
from modelforge.training_contracts import LogLine, MetricPoint, RunError


RUNS = "/api/runs"
REQUEST = CpuJobRequest(kind="cpu_test", steps=2)
STATES = ("queued", "validating", "running", "finalizing", "succeeded", "failed", "cancelled", "interrupted")
TERMINAL = frozenset({"succeeded", "failed", "cancelled"})
SEEN = {"expected_attempt_id": "attempt", "expected_event": {"sequence": 1}}
LOST = RunError(code="worker_disconnected", message="Lost.", retryable=True)


class ConfirmedLedgerTests(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.ledger = JobLedger(ArtifactStore(root))
        self.ledger.migrate()

    def execute(self, statement, *values):
        with closing(sqlite3.connect(self.ledger.database_path)) as db, db:
            db.execute(statement, values)

    def submit(self, key, *, kind="cpu_test", state="queued"):
        run = self.ledger.submit(REQUEST, key)
        if kind != "cpu_test":
            self.execute("UPDATE runs SET kind = ? WHERE run_id = ?", kind, run.run_id)
        if state != "queued":
            self.execute("UPDATE runs SET state = ? WHERE run_id = ?", state, run.run_id)
        return self.ledger.get(run.run_id)

    def record(self, run_id):
        """The durable run, its attempts, and its events. A refusal must leave all three alone."""
        with closing(sqlite3.connect(self.ledger.database_path)) as db:
            db.row_factory = sqlite3.Row

            def rows(sql, *args):
                return [tuple(row) for row in db.execute(sql, args)]

            return (
                rows("SELECT * FROM runs WHERE run_id = ?", run_id),
                rows("SELECT * FROM run_attempts WHERE run_id = ? ORDER BY number", run_id),
                rows("SELECT sequence, attempt_id, event_json FROM run_events WHERE run_id = ? ORDER BY sequence", run_id),
            )

    def dump(self):
        with closing(sqlite3.connect(self.ledger.database_path)) as db:
            return list(db.iterdump())

    def assert_unchanged(self, run_id, before, call):
        with self.assertRaises(JobError) as refused:
            call()
        self.assertEqual(self.record(run_id), before)
        return refused.exception

    def test_a_different_attempt_is_refused_before_any_other_rule(self):
        for kind in ("cpu_test", "sft"):
            for state in STATES:
                run = self.submit(f"{kind}-{state}", kind=kind, state=state)
                before = self.record(run.run_id)
                with self.subTest(kind=kind, state=state, action="cancel"):
                    error = self.assert_unchanged(
                        run.run_id, before, lambda: cancel(self.ledger, run.run_id, "other-attempt"),
                    )
                    self.assertEqual((error.code, str(error)), ("attempt_changed", ATTEMPT_CHANGED))
                    self.assertNotIn(run.attempt_id, str(error))
                with self.subTest(kind=kind, state=state, action="retry"):
                    error = self.assert_unchanged(
                        run.run_id, before,
                        lambda: retry(
                            self.ledger, run.run_id, "other-attempt", start_from="checkpoint", checkpoint_id="missing",
                        ),
                    )
                    # The old attempt is refused even when the run has ended, is not interrupted,
                    # or names a checkpoint that does not exist.
                    self.assertEqual(error.code, "attempt_changed")

    def test_the_current_attempt_keeps_the_old_rules(self):
        for kind in ("cpu_test", "sft"):
            for state in STATES:
                run = self.submit(f"current-{kind}-{state}", kind=kind, state=state)
                before = self.record(run.run_id)
                with self.subTest(kind=kind, state=state):
                    if state == "interrupted":
                        retried = retry(self.ledger, run.run_id, run.attempt_id)
                        self.assertEqual((retried.attempt_number, retried.state), (2, "queued"))
                        self.assertNotEqual(retried.attempt_id, run.attempt_id)
                    elif state in TERMINAL:
                        cancelled = cancel(self.ledger, run.run_id, run.attempt_id)
                        self.assertEqual(cancelled, self.ledger.get(run.run_id))
                        self.assertEqual(self.record(run.run_id), before)
                        self.assertEqual(cancel(self.ledger, run.run_id, run.attempt_id), cancelled)
                    else:
                        cancelled = cancel(self.ledger, run.run_id, run.attempt_id)
                        self.assertEqual(cancelled.state, "cancelled")
                        error = self.assert_unchanged(
                            run.run_id, self.record(run.run_id),
                            lambda: retry(self.ledger, run.run_id, run.attempt_id),
                        )
                        self.assertEqual(error.code, "run_not_interrupted")

    def test_an_unknown_run_is_not_an_attempt_change(self):
        before = self.dump()
        for call in (
            lambda: self.ledger.cancel("missing", CancelRunRequest(**SEEN)),
            lambda: self.ledger.retry("missing", RetryRunRequest(**SEEN)),
        ):
            with self.subTest(call=call), self.assertRaises(JobError) as refused:
                call()
            self.assertEqual(refused.exception.code, "run_not_found")
            self.assertEqual(self.dump(), before)

    def test_a_repeated_retry_cannot_start_another_attempt(self):
        run = self.submit("again", state="interrupted")
        first = run.attempt_id
        retried = retry(self.ledger, run.run_id, first)
        self.execute("UPDATE runs SET state = 'interrupted' WHERE run_id = ?", run.run_id)
        before = self.record(run.run_id)
        error = self.assert_unchanged(run.run_id, before, lambda: retry(self.ledger, run.run_id, first))
        self.assertEqual(error.code, "attempt_changed")
        self.assertEqual([attempt[0] for attempt in before[1]], [first, retried.attempt_id])
        # The attempt that is current can still be retried once.
        self.assertEqual(retry(self.ledger, run.run_id, retried.attempt_id).attempt_number, 3)

    def test_an_old_cancel_does_not_stop_the_attempt_a_retry_started(self):
        run = self.submit("late-cancel", state="interrupted")
        first = run.attempt_id
        retried = retry(self.ledger, run.run_id, first)
        before = self.record(run.run_id)
        error = self.assert_unchanged(run.run_id, before, lambda: cancel(self.ledger, run.run_id, first))
        self.assertEqual(error.code, "attempt_changed")
        self.assertEqual(self.ledger.get(run.run_id).attempt_id, retried.attempt_id)
        self.assertNotEqual(self.ledger.get(run.run_id).state, "cancelled")

    def test_each_order_of_cancel_and_retry_is_valid_and_the_new_attempt_survives(self):
        # Sequential orders, so each one is certain rather than whichever lock won.
        run = self.submit("retry-first", state="interrupted")
        old = run.attempt_id
        retried = retry(self.ledger, run.run_id, old)
        before = self.record(run.run_id)
        error = self.assert_unchanged(run.run_id, before, lambda: cancel(self.ledger, run.run_id, old))
        self.assertEqual((error.code, self.ledger.get(run.run_id).attempt_id), ("attempt_changed", retried.attempt_id))

        run = self.submit("cancel-first", state="interrupted")
        cancelled = cancel(self.ledger, run.run_id, run.attempt_id)
        before = self.record(run.run_id)
        error = self.assert_unchanged(
            run.run_id, before, lambda: retry(self.ledger, run.run_id, run.attempt_id),
        )
        self.assertEqual((error.code, cancelled.state, self.ledger.get(run.run_id).attempt_id),
                         ("run_not_interrupted", "cancelled", run.attempt_id))

        # Both calls pass a barrier, then take the real write lock. Exactly one can commit.
        run = self.submit("overlap", state="interrupted")
        attempt_id = run.attempt_id
        seen = confirmed(self.ledger, run.run_id)
        ready = Barrier(2)

        def send(change, body):
            ready.wait(timeout=5)
            try:
                return change(run.run_id, body)
            except JobError as error:
                return error

        with ThreadPoolExecutor(max_workers=2) as pool:
            cancel_done = pool.submit(send, self.ledger.cancel, CancelRunRequest(**seen))
            retry_done = pool.submit(send, self.ledger.retry, RetryRunRequest(**seen))
            cancelled, retried = cancel_done.result(timeout=10), retry_done.result(timeout=10)
        current = self.ledger.get(run.run_id)
        attempts = self.ledger.attempts(run.run_id, 0, 10).attempts
        if isinstance(retried, JobError):
            self.assertEqual((retried.code, cancelled.state, current.attempt_id, len(attempts)),
                             ("run_not_interrupted", "cancelled", attempt_id, 1))
        else:
            self.assertEqual((cancelled.code, retried.state, current.attempt_id, current.state, len(attempts)),
                             ("attempt_changed", "queued", retried.attempt_id, "queued", 2))
            self.assertNotEqual(current.state, "cancelled")

    def test_two_retries_of_one_attempt_start_one_new_attempt(self):
        run = self.submit("once", state="interrupted")
        start = RetryRunRequest(**confirmed(self.ledger, run.run_id))
        ready = Barrier(2)

        def once():
            ready.wait(timeout=5)
            try:
                return self.ledger.retry(run.run_id, start)
            except JobError as error:
                return error

        with ThreadPoolExecutor(max_workers=2) as pool:
            first, second = pool.submit(once), pool.submit(once)
            results = [first.result(timeout=10), second.result(timeout=10)]
        started = [result for result in results if not isinstance(result, JobError)]
        refused = [result for result in results if isinstance(result, JobError)]
        self.assertEqual(len(started), 1)
        self.assertEqual([error.code for error in refused], ["attempt_changed"])
        current = self.ledger.get(run.run_id)
        self.assertEqual((current.attempt_id, current.attempt_number, current.state),
                         (started[0].attempt_id, 2, "queued"))
        self.assertEqual([attempt.number for attempt in self.ledger.attempts(run.run_id, 0, 10).attempts], [2, 1])


    def started(self, key):
        """A CPU run that has started, and what its user last saw."""
        run = self.ledger.submit(REQUEST, key)
        attempt = self.ledger.claim_next()
        self.assertEqual(attempt.run_id, run.run_id)
        return run.run_id, attempt

    def refused(self, run_id, change, seen, code="run_changed"):
        before = self.record(run_id)
        error = self.assert_unchanged(run_id, before, lambda: change(run_id, seen))
        self.assertEqual(error.code, code)
        if code == "run_changed":
            self.assertEqual(str(error), RUN_CHANGED)

    def test_a_restored_backup_with_the_same_attempt_and_event_number_is_refused(self):
        database = self.ledger.database_path

        def finish(run_id, attempt, text):
            self.ledger.log(attempt, "step", LogLine(type="log", stream="system", text=text))
            return confirmed(self.ledger, run_id)

        for action in ("cancel", "retry"):
            with self.subTest(action=action):
                run_id, attempt = self.started(action)
                self.ledger.advance(attempt, "running")
                with closing(sqlite3.connect(database)) as db, closing(sqlite3.connect(":memory:")) as backup:
                    db.backup(backup)
                    seen = finish(run_id, attempt, "before")
                    if action == "retry":
                        self.ledger.interrupt(attempt, LOST)
                        seen = confirmed(self.ledger, run_id)
                    old = self.ledger.get(run_id)
                    backup.backup(db)
                restored = finish(run_id, attempt, "after")
                if action == "retry":
                    self.ledger.interrupt(attempt, LOST)
                    restored = confirmed(self.ledger, run_id)
                run = self.ledger.get(run_id)
                self.assertEqual((run.attempt_id, run.state, run.last_sequence),
                                 (old.attempt_id, old.state, old.last_sequence))
                change, body = (
                    (self.ledger.cancel, CancelRunRequest) if action == "cancel" else (self.ledger.retry, RetryRunRequest))
                self.refused(run_id, change, body(**seen))
                changed = change(run_id, body(**restored))
                self.assertEqual(changed.state, "cancelled" if action == "cancel" else "queued")
                cancel(self.ledger, run_id)

    def test_every_part_of_the_event_must_match(self):
        run = self.submit("parts", state="interrupted")
        seen = confirmed(self.ledger, run.run_id)
        event = seen["expected_event"]
        changes = [
            {"run_id": "other"}, {"attempt_id": "other"}, {"schema_version": 2}, {"at": "2020-01-01T00:00:00Z"},
            {"payload": {**event["payload"], "to_state": "running"}}, {"payload": None}, {"extra": 1},
            *({"sequence": sequence} for sequence in (0, -1, 2, True, 1.0, "1", None, [1], 2**70)),
        ]
        bodies = [{**event, **change} for change in changes]
        bodies += [{key: value for key, value in event.items() if key != name} for name in event] + [{}]
        for body in bodies:
            wrong = {**seen, "expected_event": body}
            with self.subTest(event=body):
                self.refused(run.run_id, self.ledger.cancel, CancelRunRequest(**wrong))
                self.refused(run.run_id, self.ledger.retry, RetryRunRequest(**wrong))
        self.assertEqual(self.ledger.retry(run.run_id, RetryRunRequest(**seen)).state, "queued")

    def test_an_event_from_an_earlier_attempt_or_another_run_is_refused(self):
        run = self.submit("earlier", state="interrupted")
        earlier = confirmed(self.ledger, run.run_id)["expected_event"]
        other = confirmed(self.ledger, self.submit("another").run_id)["expected_event"]
        retried = retry(self.ledger, run.run_id)
        for event in (earlier, other):
            seen = {"expected_attempt_id": retried.attempt_id, "expected_event": event}
            self.refused(run.run_id, self.ledger.cancel, CancelRunRequest(**seen))

    def test_an_earlier_attempt_in_the_same_state_is_refused(self):
        # Both attempts were interrupted, so cancelling either would do the same thing.
        run_id, attempt = self.started("both-interrupted")
        self.ledger.interrupt(attempt, LOST)
        earlier = confirmed(self.ledger, run_id)["expected_event"]
        retried = retry(self.ledger, run_id)
        self.ledger.interrupt(self.ledger.claim_next(), LOST)
        seen = {"expected_attempt_id": retried.attempt_id, "expected_event": earlier}
        self.refused(run_id, self.ledger.cancel, CancelRunRequest(**seen))

    def test_cancel_allows_newer_events_only_while_it_would_do_the_same_thing(self):
        run = self.ledger.submit(REQUEST, "progress")
        queued = CancelRunRequest(**confirmed(self.ledger, run.run_id))
        attempt = self.ledger.claim_next()
        self.refused(run.run_id, self.ledger.cancel, queued)
        validating = CancelRunRequest(**confirmed(self.ledger, run.run_id))
        self.ledger.advance(attempt, "running")
        self.ledger.log(attempt, "step", LogLine(type="log", stream="system", text="Step 1"))
        running = CancelRunRequest(**confirmed(self.ledger, run.run_id))
        # Cancelling a queued attempt would have been different, even though its last change was from validating.
        self.refused(run.run_id, self.ledger.cancel, queued)
        # Most newer events don't change the state.
        self.ledger.log(attempt, "later", LogLine(type="log", stream="system", text="Step 2"))
        with closing(sqlite3.connect(self.ledger.database_path)) as db, closing(sqlite3.connect(":memory:")) as backup:
            db.backup(backup)
            # Each change is from the same point.
            for state in ("validating", "running"):
                self.assertEqual(
                    self.ledger.cancel(run.run_id, validating if state == "validating" else running).state, "cancelled")
                backup.backup(db)
            self.ledger.advance(attempt, "finalizing")
            self.assertEqual(self.ledger.cancel(run.run_id, validating).state, "cancelled")
            backup.backup(db)
            self.ledger.interrupt(attempt, LOST)
            for seen in (queued, validating, running):
                self.refused(run.run_id, self.ledger.cancel, seen)
            backup.backup(db)
        # Once it has ended, there's nothing left to change, so this only returns the result.
        self.ledger.fail(attempt, LOST)
        before = self.record(run.run_id)
        for seen in (queued, validating, running):
            self.assertEqual(self.ledger.cancel(run.run_id, seen).state, "failed")
        self.assertEqual(self.record(run.run_id), before)

    def test_retry_needs_the_latest_event(self):
        run_id, attempt = self.started("latest")
        seen = RetryRunRequest(**confirmed(self.ledger, run_id))
        self.refused(run_id, self.ledger.retry, seen, "run_not_interrupted")
        self.ledger.interrupt(attempt, LOST)
        self.refused(run_id, self.ledger.retry, seen)
        self.assertEqual(retry(self.ledger, run_id).attempt_number, 2)

    def test_an_event_still_matches_after_a_browser_rewrites_its_numbers(self):
        run = self.submit("numbers", state="running")
        point = MetricPoint(type="metric", step=1, epoch=1.0, loss=0.1 + 0.2, learning_rate=1e-7, grad_norm=1e21)
        with self.ledger._write() as db:
            self.ledger._append(db, self.ledger._row(db, run.run_id), point)
        seen = confirmed(self.ledger, run.run_id)
        # JavaScript writes 1.0 as 1, 1e-07 as 1e-7, and 1e21 as 1e+21.
        text = json.dumps(seen)
        for before, after in (('"epoch": 1.0', '"epoch": 1'), ("1e-07", "1e-7")):
            self.assertIn(before, text)
            text = text.replace(before, after)
        self.assertEqual(self.ledger.cancel(run.run_id, CancelRunRequest(**json.loads(text))).state, "cancelled")


    def test_large_numbers_and_types_still_compare_correctly_after_a_browser_rewrites_them(self):
        # JavaScript writes whole numbers below 1e21 with all their digits, but they're rounded.
        for saved, sent in (
            (1.2345678901234567e17, "123456789012345660"), (9.999999843067494e16, "99999998430674940"),
            (1e20, "100000000000000000000"), (-0.0, "0"),
        ):
            with self.subTest(saved=saved):
                run = self.submit(f"large-{saved}", state="running")
                point = MetricPoint(type="metric", step=1, epoch=1.0, loss=saved)
                with self.ledger._write() as db:
                    self.ledger._append(db, self.ledger._row(db, run.run_id), point)
                seen = confirmed(self.ledger, run.run_id)
                payload = seen["expected_event"]["payload"]
                for wrong in (True, "1", None, [], 10**400, float("inf"), saved * 2 + 1):
                    body = {**seen, "expected_event": {**seen["expected_event"], "payload": {**payload, "loss": wrong}}}
                    self.refused(run.run_id, self.ledger.cancel, CancelRunRequest(**body))
                # Only whole numbers that were saved as integers can be compared with integers exactly.
                body = {**seen, "expected_event": {**seen["expected_event"], "payload": {**payload, "step": True}}}
                self.refused(run.run_id, self.ledger.cancel, CancelRunRequest(**body))
                payload["loss"] = json.loads(sent)
                self.assertEqual(self.ledger.cancel(run.run_id, CancelRunRequest(**seen)).state, "cancelled")


class ConfirmedApiTests(TestCase):
    def setUp(self):
        self.root = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"MODELFORGE_DATA_DIR": self.root, "MODELFORGE_WEB_DIST": ""}))

    def record(self, client, run_id):
        route = f"{RUNS}/{run_id}"
        return (
            client.get(route).json(),
            client.get(f"{route}/attempts").json(),
            client.get(f"{route}/events", params={"limit": 100}).json(),
        )

    def wait_until(self, fetch, ready):
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            found = fetch()
            if ready(found):
                return found
            time.sleep(0.02)
        self.fail(f"Run did not reach the expected state: {fetch()}")

    def test_a_missing_or_unusable_attempt_id_changes_nothing(self):
        with TestClient(local_app()) as client:
            created = client.post(RUNS, headers={"Idempotency-Key": "body"}, json={"kind": "cpu_test", "steps": 2})
            run = created.json()
            route = f"{RUNS}/{run['run_id']}"
            self.wait_until(lambda: client.get(route).json(), lambda run: run["state"] == "succeeded")
            before = self.record(client, run["run_id"])
            bodies = (
                None,
                {},
                *({**SEEN, "expected_attempt_id": value} for value in ("", "   ", None, 1, ["attempt"])),
                *({**SEEN, "expected_event": value} for value in (None, 1, "event", ["event"])),
                *({name: value} for name, value in SEEN.items()),
            )
            for path in ("cancel", "retry"):
                for body in bodies:
                    with self.subTest(path=path, body=body):
                        kwargs = {"json": body}
                        if body is None:
                            kwargs = {"headers": {"Content-Type": "application/json"}, "content": b""}
                        response = client.post(f"{route}/{path}", **kwargs)
                        self.assertEqual((response.status_code, response.json()["code"]), (422, "invalid_request"))
                        self.assertEqual(self.record(client, run["run_id"]), before)
            for path in ("cancel", "retry"):
                response = client.post(
                    f"{route}/{path}", headers={"Content-Type": "application/json"}, content=b'{"a": "\xff"}')
                self.assertEqual((response.status_code, response.json()["code"]), (400, "invalid_request"))
            # No body at all is the same as an empty one.
            for path in ("cancel", "retry"):
                response = client.post(f"{route}/{path}")
                self.assertEqual((response.status_code, response.json()["code"]), (422, "invalid_request"))
            self.assertEqual(self.record(client, run["run_id"]), before)

    def test_a_wrong_attempt_is_attempt_changed_and_does_not_wake_anyone(self):
        app = local_app()
        with (
            patch.object(app.state.training, "wake", wraps=app.state.training.wake) as training_wake,
            patch.object(app.state.job_coordinator, "wake", wraps=app.state.job_coordinator.wake) as cpu_wake,
            TestClient(app) as client,
        ):
            training_wake.reset_mock()
            cpu_wake.reset_mock()
            created = client.post(
                RUNS, headers={"Idempotency-Key": "wake"}, json={"kind": "cpu_test", "steps": 80},
            ).json()
            route = f"{RUNS}/{created['run_id']}"
            running = self.wait_until(
                lambda: client.get(route).json(), lambda run: run["state"] not in {"queued"},
            )
            self.assertNotIn(running["state"], {"succeeded", "failed", "cancelled"})
            before = self.record(client, created["run_id"])
            training_wake.reset_mock()
            cpu_wake.reset_mock()
            for path in ("cancel", "retry"):
                response = client.post(f"{route}/{path}", json={**SEEN, "expected_attempt_id": "other-attempt"})
                wrong = client.post(f"{route}/{path}", json={**SEEN, "expected_attempt_id": created["attempt_id"]})
                self.assertEqual((wrong.status_code, wrong.json()["code"], wrong.json()["message"]),
                                 (409, "run_changed", RUN_CHANGED))
                self.assertEqual((response.status_code, response.json()["code"], response.json()["message"]),
                                 (409, "attempt_changed", ATTEMPT_CHANGED))
                self.assertNotIn(created["attempt_id"], response.text)
                self.assertNotIn(created["run_id"], response.text)
            self.assertEqual((training_wake.call_count, cpu_wake.call_count), (0, 0))
            # The executor was not stopped. The same attempt still finishes.
            finished = self.wait_until(
                lambda: client.get(route).json(),
                lambda run: run["state"] in {"succeeded", "failed", "cancelled"},
            )
            self.assertEqual((finished["state"], finished["attempt_id"]), ("succeeded", created["attempt_id"]))
            # The events recorded while it ran are not part of the refusal. The attempt list is.
            self.assertEqual(before[1], self.record(client, created["run_id"])[1])

    def test_training_unavailable_does_not_hide_a_different_attempt(self):
        """Availability is checked first, but only for the attempt the request names.

        A wrong attempt therefore gets attempt_changed even when training is also
        unavailable. A matching attempt still gets training_unavailable, and neither
        request writes. An unknown run is run_not_found before either of those.
        """
        app = local_app()
        ledger = app.state.job_coordinator.ledger
        with TestClient(app) as client, patch.object(ledger, "claim_next", return_value=None):
            run = ledger.submit(REQUEST, "sft-both")
            with closing(sqlite3.connect(ledger.database_path)) as db, db:
                db.execute(
                    "UPDATE runs SET kind = 'sft', state = 'interrupted' WHERE run_id = ?", (run.run_id,),
                )
            route = f"{RUNS}/{run.run_id}"
            before = self.record(client, run.run_id)
            stale = client.post(f"{route}/retry", json={**SEEN, "expected_attempt_id": "other-attempt"})
            self.assertEqual((stale.status_code, stale.json()["code"], stale.json()["message"]),
                             (409, "attempt_changed", ATTEMPT_CHANGED))
            self.assertEqual(self.record(client, run.run_id), before)
            current = client.post(f"{route}/retry", json=confirmed(ledger, run.run_id))
            self.assertEqual((current.status_code, current.json()["code"]), (503, "training_unavailable"))
            self.assertEqual(self.record(client, run.run_id), before)
            missing = client.post(f"{RUNS}/missing/retry", json=confirmed(ledger, run.run_id))
            self.assertEqual((missing.status_code, missing.json()["code"]), (404, "run_not_found"))
            self.assertEqual(self.record(client, run.run_id), before)

    def test_the_wrong_event_is_refused_even_if_training_is_unavailable(self):
        app = local_app()
        ledger = app.state.job_coordinator.ledger
        with TestClient(app) as client, patch.object(ledger, "claim_next", return_value=None):
            run = ledger.submit(REQUEST, "wrong-event")
            with closing(sqlite3.connect(ledger.database_path)) as db, db:
                db.execute("UPDATE runs SET kind = 'sft', state = 'interrupted' WHERE run_id = ?", (run.run_id,))
            before = self.record(client, run.run_id)
            response = client.post(
                f"{RUNS}/{run.run_id}/retry", json={**SEEN, "expected_attempt_id": run.attempt_id})
            self.assertEqual((response.status_code, response.json()["code"]), (409, "run_changed"))
            self.assertEqual(self.record(client, run.run_id), before)

    def test_a_saved_event_that_cannot_be_read_changes_nothing(self):
        app = local_app()
        ledger = app.state.job_coordinator.ledger
        # Pause new runs before the controller starts.
        with patch.object(ledger, "claim_next", return_value=None), TestClient(app) as client:
            run = ledger.submit(REQUEST, "damaged")
            seen = confirmed(ledger, run.run_id)
            with closing(sqlite3.connect(ledger.database_path)) as db, db:
                db.execute("UPDATE run_events SET event_json = '{' WHERE run_id = ?", (run.run_id,))
            before = client.get(f"{RUNS}/{run.run_id}").json()
            for path in ("cancel", "retry"):
                response = client.post(f"{RUNS}/{run.run_id}/{path}", json=seen)
                self.assertEqual((response.status_code, response.json()["code"]), (503, "run_storage_unavailable"))
            self.assertEqual(client.get(f"{RUNS}/{run.run_id}").json(), before)

    def test_openapi_documents_every_refusal_for_both_routes(self):
        with TestClient(local_app()) as client:
            schema = client.get("/openapi.json").json()
        for path, required in (
            ("/api/runs/{run_id}/cancel", "CancelRunRequest"),
            ("/api/runs/{run_id}/retry", "RetryRunRequest"),
        ):
            operation = schema["paths"][path]["post"]
            self.assertLessEqual({"400", "404", "409", "422", "503"}, operation["responses"].keys())
            for code in ("attempt_changed", "run_changed"):
                self.assertIn(code, json.dumps(operation["responses"]["409"]))
            body = operation["requestBody"]
            self.assertTrue(body["required"])
            self.assertIn(required, json.dumps(body))
        codes = schema["components"]["schemas"]["RunApiError"]["properties"]["code"]["enum"]
        self.assertLessEqual({"attempt_changed", "run_changed"}, set(codes))
