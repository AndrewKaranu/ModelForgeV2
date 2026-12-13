"""Route a durably pinned attempt to its injected host, or refuse it. Never fall back."""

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


def fake_host(worker_id):
    host = create_autospec(AttemptHost, instance=True, spec_set=True)
    host.worker_id = worker_id
    host.supports.side_effect = {"sft": True, "eval": False}.__getitem__
    host.attempts_to_clean.return_value = set()
    host.probe.return_value = "running"
    host.has_started.return_value = True
    host.is_starting.return_value = False
    host.last_contact.return_value = None
    host.read_messages.side_effect = lambda *_: iter(())
    return host


class PinnedHostRoutingTests(TestCase):
    def setUp(self):
        self.store = DatasetStore(Path(self.enterContext(TemporaryDirectory())))
        self.ledger = JobLedger(self.store.artifacts)
        self.ledger.migrate()
        self.request = make_request(self.store)
        self.launch_host, self.remote = fake_host("fake"), fake_host("ssh-1")
        self.training = self.coordinator()
        self.run = self.training.submit(self.request, "first")
        self.assertTrue(self.training.tick())
        (self.attempt,) = self.ledger.training_attempts()
        # The ledger can only name a target when it records a launch, so pin the way a launch does.
        self.ledger.mark_launched(self.attempt, "ssh-1")
        self.launch_host.reset_mock()

    def coordinator(self, hosts="default", launch_host="default"):
        return SftCoordinator(
            self.ledger, self.store, self.launch_host if launch_host == "default" else launch_host,
            {RECIPE.recipe_id: RECIPE}, hosts={"ssh-1": self.remote} if hosts == "default" else hosts,
        )

    def assert_launch_host_untouched(self):
        # The coordinator still checks local capabilities and scans for old local files on each cleanup tick.
        housekeeping = {"supports", "attempts_to_clean"}
        self.assertEqual([call for call in self.launch_host.mock_calls if call[0] not in housekeeping], [])

    def message(self, number):
        return WorkerMessage(
            schema_version=1, attempt_id=self.attempt.attempt_id, fence=self.attempt.fence, number=number,
            at=datetime.now(UTC), body={"type": "log", "stream": "stdout", "text": f"Line {number}"},
        )

    def test_a_pinned_attempt_is_probed_and_read_through_its_own_host(self):
        self.remote.read_messages.side_effect = lambda _, after: iter((self.message(1),)) if after == 0 else iter(())
        self.assertFalse(self.training.tick())
        self.remote.probe.assert_called_with(self.attempt.attempt_id)
        self.remote.read_messages.assert_called_with(self.attempt.attempt_id, 0)
        self.assertEqual(self.ledger.training_attempts()[0].journal_position, 1)
        self.remote.launch.assert_not_called()
        self.assert_launch_host_untouched()

    def test_a_restarted_coordinator_resumes_on_the_pinned_host_from_the_saved_cursor(self):
        self.remote.read_messages.side_effect = lambda _, after: iter((self.message(1),)) if after == 0 else iter(())
        self.training.tick()
        restarted = self.coordinator()
        restarted.tick()
        self.remote.read_messages.assert_called_with(self.attempt.attempt_id, 1)
        self.remote.launch.assert_not_called()
        self.assert_launch_host_untouched()

    def test_an_unavailable_pinned_host_leaves_the_attempt_owned_and_never_falls_back(self):
        waiting = self.training.submit(self.request, "second")
        self.remote.probe.return_value = "unknown"
        for _ in range(2):
            self.assertFalse(self.training.tick())
        current = self.ledger.get(self.run.run_id)
        self.assertEqual((current.state, current.worker_active), ("validating", True))
        self.assertIsNone(self.ledger.attempt(self.run.run_id, self.run.attempt_id).released_at)
        self.assertEqual(self.ledger.get(waiting.run_id).state, "queued")
        for name in ("launch", "prepare", "request_stop", "kill", "read_messages", "discard_files"):
            getattr(self.remote, name).assert_not_called()
        self.assert_launch_host_untouched()

    def test_a_pinned_host_that_is_not_injected_is_refused_without_fallback(self):
        waiting = self.training.submit(self.request, "second")
        for training in (self.coordinator(hosts={}), self.coordinator(hosts={}, launch_host=None)):
            with self.assertLogs("modelforge.sft_jobs", level="WARNING"):
                self.assertFalse(training.tick())
        current = self.ledger.get(self.run.run_id)
        self.assertEqual((current.state, current.worker_active), ("validating", True))
        self.assertEqual(self.ledger.get(waiting.run_id).state, "queued")
        self.assert_launch_host_untouched()
        self.assertEqual(self.remote.mock_calls, [])

    def test_a_pinned_attempt_that_never_started_launches_once_and_only_on_its_host(self):
        self.remote.probe.return_value = "not_started"
        self.remote.has_started.return_value = False
        self.training.tick()
        self.remote.launch.assert_called_once()
        self.assertEqual(self.remote.launch.call_args.args[0].attempt_id, self.attempt.attempt_id)
        self.remote.probe.return_value = "running"
        self.remote.has_started.return_value = True
        self.training.tick()
        self.coordinator().tick()
        self.remote.launch.assert_called_once()
        self.assert_launch_host_untouched()

    def test_a_cancelled_pinned_attempt_is_stopped_and_released_through_its_host(self):
        cancel(self.ledger, self.run.run_id)
        self.training.tick()
        self.remote.request_stop.assert_called_once_with(self.attempt.attempt_id)
        self.remote.probe.return_value = "exited"
        self.training.tick()
        self.assertIsNotNone(self.ledger.attempt(self.run.run_id, self.run.attempt_id).released_at)
        self.remote.discard_files.assert_called_once_with(self.attempt.attempt_id)
        self.assert_launch_host_untouched()

    def test_injected_hosts_must_be_unambiguous(self):
        other = fake_host("ssh-2")
        for hosts in (
            {"ssh-2": self.remote}, {"local": fake_host("local")}, {"fake": fake_host("fake")},
            {"ssh-1": self.remote, "SSH-1": fake_host("SSH-1")}, {"ssh-1": other},
        ):
            with self.subTest(hosts=list(hosts)), self.assertRaises(ValueError):
                self.coordinator(hosts=hosts)

    def test_hosts_are_optional_and_the_local_default_is_unchanged(self):
        training = SftCoordinator(self.ledger, self.store, self.launch_host, {RECIPE.recipe_id: RECIPE})
        self.assertEqual(training.hosts, {})
