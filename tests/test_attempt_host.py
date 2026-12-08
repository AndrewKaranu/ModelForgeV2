"""Training coordination with a host that can lose contact."""

from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import create_autospec

from run_controls import cancel
from test_sft_jobs import RECIPE, make_request

from modelforge.attempt_host import AttemptHost
from modelforge.dataset_store import DatasetStore
from modelforge.job_ledger import JobLedger
from modelforge.sft_jobs import SftCoordinator
from modelforge.worker_protocol import WorkerMessage


class AttemptHostTests(TestCase):
    def setUp(self):
        store = DatasetStore(Path(self.enterContext(TemporaryDirectory())))
        self.ledger = JobLedger(store.artifacts)
        self.ledger.migrate()
        self.request = make_request(store)
        self.store = store
        self.host = create_autospec(AttemptHost, instance=True, spec_set=True)
        self.host.worker_id = "fake"
        self.host.supports.side_effect = {"sft": True, "eval": False}.__getitem__
        self.host.attempts_to_clean.return_value = set()
        self.host.probe.return_value = "running"
        self.host.has_started.return_value = True
        self.host.is_starting.return_value = False
        self.host.last_contact.return_value = None
        self.host.read_messages.side_effect = lambda *_: iter(())
        self.training = self.coordinator()

    def coordinator(self):
        return SftCoordinator(self.ledger, self.store, self.host, {RECIPE.recipe_id: RECIPE})

    def submit_and_claim(self):
        run = self.training.submit(self.request, "first")
        self.assertTrue(self.training.tick())
        return run

    def test_lost_launch_response_waits_and_reconnect_reads_the_same_attempt(self):
        run = self.submit_and_claim()
        waiting = self.training.submit(self.request, "second")
        self.host.launch.side_effect = ConnectionError
        with self.assertLogs("modelforge.sft_jobs", level="WARNING"):
            self.assertFalse(self.training.tick())
        self.host.launch.side_effect = None
        (attempt,) = self.ledger.training_attempts()
        self.assertTrue(attempt.launched)

        self.host.probe.return_value = "unknown"
        before = self.ledger.get(run.run_id)
        self.assertTrue(before.worker_active)
        self.assertFalse(self.training.tick())
        self.assertFalse(self.training.tick())
        self.assertEqual(self.ledger.get(run.run_id), before)
        self.assertIsNone(self.ledger.attempt(run.run_id, run.attempt_id).released_at)
        self.assertEqual(self.ledger.get(waiting.run_id).state, "queued")
        self.host.launch.assert_called_once()
        self.host.read_messages.assert_not_called()
        self.host.last_contact.assert_not_called()
        self.host.request_stop.assert_not_called()
        self.host.discard_files.assert_not_called()

        message = WorkerMessage(
            schema_version=1, attempt_id=attempt.attempt_id, fence=attempt.fence, number=1,
            at=datetime.now(UTC), body={"type": "log", "stream": "stdout", "text": "Still working"},
        )
        self.host.probe.return_value = "running"
        self.host.read_messages.side_effect = lambda _, after: iter((message,)) if after == 0 else iter(())
        self.assertFalse(self.training.tick())
        self.assertFalse(self.coordinator().tick())
        self.host.read_messages.assert_any_call(run.attempt_id, 0)
        self.host.read_messages.assert_called_with(run.attempt_id, 1)
        current = self.ledger.get(run.run_id)
        self.assertEqual(current.attempt_id, run.attempt_id)
        self.assertTrue(current.worker_active)
        events = self.ledger.events(run.run_id, 0, 100).events
        self.assertEqual([event.payload.text for event in events if event.payload.type == "log"], ["Still working"])
        self.host.launch.assert_called_once()

    def test_lost_exit_confirmation_keeps_attempt_until_exit_is_confirmed(self):
        run = self.submit_and_claim()
        self.training.tick()
        self.host.probe.side_effect = ["exited", "unknown"]
        self.training.tick()
        self.assertEqual(self.ledger.get(run.run_id).state, "validating")
        self.assertIsNone(self.ledger.attempt(run.run_id, run.attempt_id).released_at)

        self.host.probe.side_effect = None
        self.host.probe.return_value = "exited"
        self.training.tick()
        current = self.ledger.get(run.run_id)
        self.assertEqual((current.state, current.error.code, current.worker_active),
                         ("interrupted", "worker_disconnected", False))

    def test_cancelled_attempt_holds_queue_while_unknown(self):
        run = self.submit_and_claim()
        self.training.tick()
        waiting = self.training.submit(self.request, "second")
        cancel(self.ledger, run.run_id)
        self.host.probe.return_value = "unknown"
        self.assertFalse(self.training.tick())
        current = self.ledger.get(run.run_id)
        self.assertEqual((current.state, current.worker_active), ("cancelled", True))
        self.assertEqual(self.ledger.get(waiting.run_id).state, "queued")
        self.host.request_stop.assert_not_called()

        self.host.probe.return_value = "running"
        self.assertFalse(self.training.tick())
        self.host.request_stop.assert_called_once_with(run.attempt_id)
        self.assertTrue(self.ledger.get(run.run_id).worker_active)

        self.host.probe.return_value = "exited"
        self.assertTrue(self.training.tick())
        self.assertFalse(self.ledger.get(run.run_id).worker_active)
        self.assertEqual(self.ledger.get(waiting.run_id).state, "validating")
