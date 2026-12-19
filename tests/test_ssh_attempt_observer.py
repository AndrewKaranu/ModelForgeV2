"""Reconcile a prepared attempt through the real SSH client and an in-process agent."""

import io
import json
import os
from contextlib import ExitStack
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import create_autospec, patch

from run_controls import cancel, retry
from test_experiment_migration import build_version_2
from test_sft_jobs import RECIPE, make_request

from modelforge.attempt_host import AttemptHost, AttemptJournal
from modelforge.dataset_store import DatasetStore
from modelforge.job_ledger import AttemptOwner, JobLedger
from modelforge.local_attempt_host import LocalAttemptHost
from modelforge.process_lock import try_lock
from modelforge.sft_jobs import SftCoordinator
from modelforge.ssh_agent import serve_request
from modelforge.ssh_attempt_observer import SshAttemptObserver
from modelforge.ssh_worker import SshUnavailable, SshWorkerConfig, SshWorkerTransport, _encode
from modelforge.training_contracts import RunError
from modelforge.worker_protocol import ATTEMPT_LOCK, STARTED, STOP, SUPERVISOR_LOCK, WorkerMessage


class SshAttemptObserverTests(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory(dir="/tmp"))).resolve()
        self.scratch = root / "worker"
        self.scratch.mkdir(mode=0o700)
        self.store = DatasetStore(root / "controller")
        self.ledger = JobLedger(self.store.artifacts)
        self.ledger.migrate()
        self.host = create_autospec(AttemptHost, instance=True, spec_set=True)
        self.host.worker_id = "local"
        self.host.supports.side_effect = lambda kind: kind == "sft"
        self.host.attempts_to_clean.return_value = set()
        self.request = make_request(self.store)
        initial = self.coordinator()
        self.run = initial.submit(self.request, "first")
        self.waiting = initial.submit(self.request, "second")
        self.assertTrue(initial.tick())
        (self.attempt,) = self.ledger.training_attempts()
        self.spec = initial._spec(self.attempt)
        LocalAttemptHost(self.scratch).prepare(self.spec, self.ledger.artifacts.open, self.fail)
        self.folder = self.scratch / "attempts" / self.attempt.attempt_id
        self.config = SshWorkerConfig(
            host="worker.example", user="test", host_id="test-agent",
            known_hosts=root / "known_hosts", identity_file=root / "client",
        )
        owner = AttemptOwner(self.attempt.run_id, self.attempt.attempt_id, self.attempt.fence)
        self.observer = SshAttemptObserver(owner, SshWorkerTransport(self.config))
        self.exchange = self.enterContext(patch("modelforge.ssh_worker._exchange", side_effect=self.dispatch))

    def observer_for_host(self, host_id):
        return replace(self.observer, transport=SshWorkerTransport(replace(self.config, host_id=host_id)))

    def coordinator(self, observer=None):
        observers = {self.attempt.attempt_id: observer} if observer is not None else None
        return SftCoordinator(self.ledger, self.store, self.host, {RECIPE.recipe_id: RECIPE}, observers=observers)

    def dispatch(self, argv, packet, timeout):
        response = io.BytesIO()
        with TemporaryFile() as source:
            source.write(packet)
            source.seek(0)
            status = serve_request(source.fileno(), response, host_id=self.config.host_id, scratch_root=self.scratch)
        if status:
            raise SshUnavailable("Simulated nonzero SSH exit")
        return response.getvalue()

    def mark_launched(self):
        self.ledger.mark_launched(self.attempt, self.observer.worker_id)

    def assert_owned(self, state):
        current = self.ledger.get(self.run.run_id)
        self.assertEqual((current.state, current.worker_active), (state, True))
        self.assertIsNone(self.ledger.attempt(self.run.run_id, self.attempt.attempt_id).released_at)
        self.assertEqual(self.ledger.get(self.waiting.run_id).state, "queued")
        for name in ("prepare", "launch", "probe", "request_stop", "kill", "discard_files", "read_messages"):
            getattr(self.host, name).assert_not_called()

    def test_missing_or_mismatched_binding_does_not_contact_either_worker(self):
        self.assertEqual(self.observer.worker_id, self.config.host_id)
        with self.assertRaisesRegex(ValueError, "different worker ID"):
            SftCoordinator(self.ledger, self.store, None, observers={
                self.attempt.attempt_id: self.observer_for_host("local"),
            })
        self.host.worker_id = "launch-worker"
        with self.assertRaisesRegex(ValueError, "different worker ID"):
            self.coordinator(self.observer_for_host("launch-worker"))
        # An injected observer never starts an attempt, even if the spec already exists.
        self.assertFalse(self.coordinator(self.observer).tick())
        self.host.prepare.assert_not_called()
        self.host.launch.assert_not_called()
        self.mark_launched()
        cancel(self.ledger, self.run.run_id)
        for observer in (
            None,
            self.observer_for_host("other-worker"),
            replace(self.observer, owner=replace(self.observer.owner, run_id="other-run")),
            replace(self.observer, owner=replace(self.observer.owner, attempt_id="other-attempt")),
            replace(self.observer, owner=replace(self.observer.owner, fence="wrong-fence")),
        ):
            with self.subTest(observer=observer):
                self.assertFalse(self.coordinator(observer).tick())
                self.assert_owned("cancelled")
        self.exchange.assert_not_called()

    def test_refusal_is_unknown_and_a_probe_without_journal_cannot_finish_an_active_run(self):
        self.mark_launched()
        coordinator = self.coordinator(self.observer)
        self.exchange.side_effect = SshUnavailable("Simulated pin or authentication refusal")
        self.assertEqual(self.observer.probe(), "unknown")
        self.assertFalse(coordinator.tick())
        self.assert_owned("validating")

        self.exchange.side_effect = self.dispatch
        self.assertEqual(self.observer.probe(), "not_started")
        self.assertFalse(coordinator.tick())
        self.assert_owned("validating")
        (self.folder / STARTED).touch()
        self.assertEqual(self.observer.probe(), "exited")
        self.assertFalse(coordinator.tick())
        self.assert_owned("validating")
        self.assertFalse((self.folder / STOP).exists())

    def test_stop_ack_with_not_started_state_retains_ownership(self):
        self.mark_launched()
        cancel(self.ledger, self.run.run_id)
        self.assertFalse(self.coordinator(self.observer).tick())
        self.assertTrue((self.folder / STOP).exists())
        self.assert_owned("cancelled")

    def test_superseded_attempt_is_stopped_with_its_original_fence(self):
        self.mark_launched()
        self.ledger.interrupt(self.attempt, RunError(code="worker_disconnected", message="Test", retryable=True))
        retried = retry(self.ledger, self.run.run_id, start_from="beginning")
        self.assertNotEqual(retried.attempt_id, self.attempt.attempt_id)
        (old,) = self.ledger.training_attempts()
        self.assertEqual((old.attempt_id, old.fence), (self.attempt.attempt_id, ""))

        (self.folder / STARTED).touch()
        stale = replace(self.observer, owner=replace(self.observer.owner, fence="wrong-fence"))
        self.assertEqual(stale.probe(), "unknown")
        self.assertFalse(self.coordinator(stale).tick())
        self.assertIsNone(self.ledger.attempt(self.run.run_id, old.attempt_id).released_at)
        self.assertFalse((self.folder / STOP).exists())
        self.exchange.reset_mock()
        coordinator = self.coordinator(self.observer)
        with ExitStack() as locks:
            locks.callback(os.close, try_lock(self.folder / SUPERVISOR_LOCK))
            self.assertFalse(coordinator.tick())
            self.assertTrue((self.folder / STOP).exists())
        self.assertTrue(coordinator.tick())
        self.assertIsNotNone(self.ledger.attempt(self.run.run_id, old.attempt_id).released_at)
        self.assertEqual(self.ledger.get(self.run.run_id).attempt_id, retried.attempt_id)
        packets = [json.loads(call.args[1][4:]) for call in self.exchange.call_args_list]
        self.assertEqual([packet["operation"] for packet in packets], ["probe", "request_stop", "probe"])
        self.assertEqual({(p["attempt_id"], p["fence"]) for p in packets}, {(old.attempt_id, self.attempt.fence)})

    def test_stop_grace_starts_at_verified_ack_and_release_requires_confirmed_exit(self):
        self.mark_launched()
        now = 10.0
        self.enterContext(patch("modelforge.sft_jobs.time", SimpleNamespace(monotonic=lambda: now)))
        coordinator = self.coordinator(self.observer)
        attempt_id = self.attempt.attempt_id
        marker = self.folder / STOP
        cancel(self.ledger, self.run.run_id)
        self.exchange.side_effect = SshUnavailable("Simulated outage")
        self.assertFalse(coordinator.tick())
        self.assert_owned("cancelled")
        self.assertFalse(marker.exists())

        def lose_stop_ack(argv, packet, timeout):
            response = self.dispatch(argv, packet, timeout)
            if json.loads(packet[4:])["operation"] == "request_stop":
                raise SshUnavailable("Simulated lost stop acknowledgement")
            return response

        def reject_stop_ack(argv, packet, timeout):
            response = json.loads(self.dispatch(argv, packet, timeout)[4:])
            if response["operation"] == "request_stop":
                response["acknowledged"] = False
            return _encode(response)

        (self.folder / STARTED).touch()
        with ExitStack() as locks:
            for name in (ATTEMPT_LOCK, SUPERVISOR_LOCK):
                locks.callback(os.close, try_lock(self.folder / name))
            for now, wire in ((100.0, lose_stop_ack), (200.0, reject_stop_ack)):
                self.exchange.side_effect = wire
                with self.assertLogs("modelforge.sft_jobs", level="WARNING"):
                    self.assertFalse(coordinator.tick())
                self.assert_owned("cancelled")
                self.assertEqual(marker.read_bytes(), b"")
                self.assertNotIn(attempt_id, coordinator._stop_requested)

            first_receipt = marker.stat()
            now = 300.0
            self.exchange.side_effect = self.dispatch
            self.assertFalse(coordinator.tick())
            self.assertEqual(coordinator._stop_requested[attempt_id], now)
            self.assertEqual(marker.stat().st_ino, first_receipt.st_ino)
            now = 400.0
            self.assertFalse(coordinator.tick())
            self.assertEqual(coordinator._stop_requested[attempt_id], 300.0)
            self.assert_owned("cancelled")

        self.exchange.side_effect = SshUnavailable("Simulated lost exit probe after stop acknowledgement")
        self.assertFalse(coordinator.tick())
        self.assert_owned("cancelled")
        self.exchange.side_effect = self.dispatch
        self.assertTrue(coordinator.tick())
        self.assertFalse(self.ledger.get(self.run.run_id).worker_active)
        self.assertIsNotNone(self.ledger.attempt(self.run.run_id, attempt_id).released_at)
        self.assertEqual(self.ledger.get(self.waiting.run_id).state, "validating")
        packets = [json.loads(call.args[1][4:]) for call in self.exchange.call_args_list]
        self.assertTrue(all(p["attempt_id"] == attempt_id and p["fence"] == self.attempt.fence for p in packets))
        stops = [packet for packet in packets if packet["operation"] == "request_stop"]
        self.assertEqual(stops, [stops[0]] * 3)

    def test_reconnect_reads_the_journal_from_the_last_committed_position(self):
        self.mark_launched()
        journal = create_autospec(AttemptJournal, instance=True, spec_set=True)
        observer = replace(self.observer, journal=journal)
        attempt_id = self.attempt.attempt_id
        messages = [WorkerMessage(
            schema_version=1, attempt_id=attempt_id, fence=self.attempt.fence, number=number,
            at=datetime.now(UTC), body={"type": "log", "stream": "stdout", "text": f"line {number}"},
        ) for number in (1, 2)]

        def partial_read(attempt_id, after):
            yield messages[0]
            raise SshUnavailable("Simulated journal disconnection")

        journal.read_messages.side_effect = partial_read
        (self.folder / STARTED).touch()
        self.addCleanup(os.close, try_lock(self.folder / SUPERVISOR_LOCK))
        with self.assertLogs("modelforge.sft_jobs", level="WARNING"):
            self.assertFalse(self.coordinator(observer).tick())
        journal.read_messages.assert_called_once_with(attempt_id, 0)
        self.assert_owned("validating")

        restarted = self.coordinator(observer)
        self.exchange.side_effect = SshUnavailable("Simulated outage after restart")
        self.assertFalse(restarted.tick())
        journal.read_messages.assert_called_once_with(attempt_id, 0)
        self.exchange.side_effect = self.dispatch
        journal.read_messages.side_effect = lambda _, after: iter(messages[after:])
        self.assertFalse(restarted.tick())
        journal.read_messages.assert_called_with(attempt_id, 1)
        self.assertFalse(restarted.tick())
        journal.read_messages.assert_called_with(attempt_id, 2)
        events = self.ledger.events(self.run.run_id, 0, 100).events
        self.assertEqual([event.payload.text for event in events if event.payload.type == "log"], ["line 1", "line 2"])
        self.assert_owned("validating")

    def test_exited_active_attempt_waits_for_journal_before_release(self):
        self.mark_launched()
        journal = create_autospec(AttemptJournal, instance=True, spec_set=True)
        coordinator = self.coordinator(replace(self.observer, journal=journal))
        (self.folder / STARTED).touch()
        journal.read_messages.side_effect = SshUnavailable("Simulated unavailable journal")
        with self.assertLogs("modelforge.sft_jobs", level="WARNING"):
            self.assertFalse(coordinator.tick())
        self.assert_owned("validating")
        self.assertFalse((self.folder / STOP).exists())

        journal.read_messages.side_effect = lambda *_: iter(())
        self.assertTrue(coordinator.tick())
        current = self.ledger.get(self.run.run_id)
        self.assertEqual((current.state, current.error.code, current.worker_active),
                         ("interrupted", "worker_disconnected", False))
        self.assertFalse((self.folder / STOP).exists())

    def test_confirmed_exit_releases_run_cancelled_during_a_journal_outage(self):
        self.mark_launched()
        (self.folder / STARTED).touch()
        journal = create_autospec(AttemptJournal, instance=True, spec_set=True)

        def cancel_during_read(*_):
            cancel(self.ledger, self.run.run_id)
            raise ConnectionError("Simulated journal outage")

        def exit_probe_only(argv, packet, timeout):
            if json.loads(packet[4:])["operation"] == "request_stop":
                raise SshUnavailable("Simulated unavailable stop operation")
            return self.dispatch(argv, packet, timeout)

        journal.read_messages.side_effect = cancel_during_read
        self.exchange.side_effect = exit_probe_only
        coordinator = self.coordinator(replace(self.observer, journal=journal))
        with self.assertLogs("modelforge.sft_jobs", level="WARNING"):
            self.assertTrue(coordinator.tick())
        current = self.ledger.get(self.run.run_id)
        self.assertEqual((current.state, current.worker_active), ("cancelled", False))
        self.assertIsNotNone(self.ledger.attempt(self.run.run_id, self.attempt.attempt_id).released_at)
        self.assertEqual(self.ledger.get(self.waiting.run_id).state, "validating")
        self.exchange.assert_called_once()

    def test_journal_and_stop_outages_do_not_block_a_later_attempt(self):
        self.mark_launched()
        journal = create_autospec(AttemptJournal, instance=True, spec_set=True)
        journal.read_messages.side_effect = SshUnavailable("Simulated journal outage")
        coordinator = self.coordinator(replace(self.observer, journal=journal))
        self.host.probe.return_value = "exited"
        self.host.is_starting.return_value = False
        self.host.last_contact.return_value = None

        def lose_stop(argv, packet, timeout):
            if json.loads(packet[4:])["operation"] == "request_stop":
                raise SshUnavailable("Simulated stop outage")
            return self.dispatch(argv, packet, timeout)

        self.exchange.side_effect = lose_stop
        for operation in ("journal", "stop"):
            with self.subTest(operation=operation):
                if operation == "stop":
                    cancel(self.ledger, self.run.run_id)
                later = coordinator.submit(self.request, operation)
                cancel(self.ledger, later.run_id)
                # Seed an independent leftover attempt to exercise the same tick's next item.
                with self.ledger._write() as db:
                    db.execute("""
                        UPDATE run_attempts SET worker_id = 'local', launched_at = created_at WHERE attempt_id = ?
                    """, (later.attempt_id,))
                with self.assertLogs("modelforge.sft_jobs", level="WARNING"):
                    self.assertFalse(coordinator.tick())
                self.assertTrue(self.ledger.get(self.run.run_id).worker_active)
                self.assertIsNotNone(self.ledger.attempt(later.run_id, later.attempt_id).released_at)

    def test_upgrade_preserves_unlaunched_rows_and_reconciles_a_version_2_local_launch(self):
        root = self.scratch.parent / "legacy"
        store = DatasetStore(root)
        legacy = JobLedger(store.artifacts)
        build_version_2(legacy.database_path)

        # Seed a scoped local run using the version 2 column layout, not the current submit SQL.
        # V2 could record a local launch, but it did not have an immutable requested worker.
        coordinator = SftCoordinator(legacy, store, self.host, {RECIPE.recipe_id: RECIPE})
        request = make_request(store)
        config = coordinator.resolve_training(request)
        run_id, attempt_id = "legacy-local-run", "legacy-local-attempt"
        now = datetime.now(UTC).isoformat()
        with patch("modelforge.job_ledger.LEDGER_VERSION", 2):
            with legacy._write() as db:
                db.execute("""
                    INSERT INTO run_attempts (attempt_id, run_id, number, created_at)
                    VALUES (?, ?, 1, ?)
                """, (attempt_id, run_id, now))
                db.execute("""
                    INSERT INTO runs (run_id, submit_key, request_json, attempt_id, fence, created_at, updated_at,
                                      kind, config_json) VALUES (?, 'legacy-local', ?, ?, 'legacy-fence', ?, ?, 'sft', ?)
                """, (run_id, request.model_dump_json(), attempt_id, now, now, config.model_dump_json()))
                saved = legacy._row(db, run_id)
                legacy._append(db, saved, legacy._transition(saved, "queued"))
            self.assertTrue(legacy.claim_training())
            (attempt,) = legacy.training_attempts()
            legacy.mark_launched(attempt, LocalAttemptHost.worker_id)

        legacy.migrate()
        run = legacy.get(run_id)
        self.assertIsNone(run.requested_worker_id)
        with legacy.reading() as db:
            records = db.execute("""
                SELECT worker_id, launched_at FROM run_attempts WHERE attempt_id != ?
            """, (attempt.attempt_id,)).fetchall()
        self.assertTrue(records)
        self.assertEqual({tuple(row) for row in records}, {(None, None)})
        (launched,) = legacy.training_attempts()
        self.assertEqual((launched.attempt_id, launched.worker_id, launched.launched),
                         (attempt.attempt_id, "local", True))
        cancel(legacy, run.run_id)
        SftCoordinator(legacy, store, LocalAttemptHost(root)).tick()
        self.assertFalse(legacy.get(run.run_id).worker_active)

    def test_launched_row_without_worker_identity_never_falls_back_to_local(self):
        self.mark_launched()
        cancel(self.ledger, self.run.run_id)
        with self.ledger._write() as db:
            db.execute("UPDATE run_attempts SET worker_id = NULL WHERE attempt_id = ?", (self.attempt.attempt_id,))
        for observer in (None, self.observer):
            self.assertFalse(self.coordinator(observer).tick())
            self.assert_owned("cancelled")
        self.exchange.assert_not_called()
