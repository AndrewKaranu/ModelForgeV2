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
from modelforge.job_ledger import JobError, JobLedger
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
            remote_ready=lambda host: host is self.remote, remote_grant=lambda host, _: host is self.remote,
            remote_verify=lambda host, _: host is self.remote,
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


class AtomicClaimTests(TestCase):
    """Trusted code claims one exact queued attempt for its target. The ordinary tick never gets a window."""

    def setUp(self):
        self.store = DatasetStore(Path(self.enterContext(TemporaryDirectory())))
        self.ledger = JobLedger(self.store.artifacts)
        self.ledger.migrate()
        self.request = make_request(self.store)
        self.launch_host, self.remote = fake_host("fake"), fake_host("ssh-1")
        self.training = self.coordinator()
        self.run = self.training.submit(self.request, "first")

    def coordinator(self, hosts="default", remote_ready=lambda host: True,
                    remote_grant=lambda host, spec: True, remote_verify=lambda host, spec: True):
        return SftCoordinator(
            self.ledger, self.store, self.launch_host, {RECIPE.recipe_id: RECIPE},
            hosts={"ssh-1": self.remote} if hosts == "default" else hosts,
            remote_ready=remote_ready, remote_grant=remote_grant, remote_verify=remote_verify,
        )

    def reserve_remote(self):
        # The public targeted path is reserved at submission, not retroactively.
        cancel(self.ledger, self.run.run_id)
        self.run = self.training.submit(self.request, "remote", worker_id="ssh-1")

    def saved(self):
        return self.ledger.get(self.run.run_id).state, self.ledger._attempt(self.run.run_id, self.run.attempt_id)["worker_id"]

    def assert_refused(self, code, worker_id="ssh-1", training=None):
        with self.assertRaises(JobError) as refused:
            (training or self.training).claim_assigned(self.run.run_id, self.run.attempt_id, worker_id)
        self.assertEqual(refused.exception.code, code)
        self.assertEqual(self.saved(), ("queued", None))

    def test_a_targeted_attempt_is_prepared_and_launched_once_on_its_own_host_and_never_locally(self):
        self.reserve_remote()
        self.training.claim_assigned(self.run.run_id, self.run.attempt_id, "ssh-1")
        self.assertEqual(self.saved(), ("validating", "ssh-1"))
        # A second coordinator with the host, and one without it, see an attempt that is already launched.
        for training in (self.training, self.coordinator(), self.coordinator(hosts={})):
            training.tick()
        self.launch_host.prepare.assert_not_called()
        self.launch_host.launch.assert_not_called()
        self.remote.prepare.assert_called_once()
        self.remote.launch.assert_called_once()
        self.assertEqual(self.saved(), ("validating", "ssh-1"))

    def test_the_launch_host_can_be_the_target(self):
        self.training.claim_assigned(self.run.run_id, self.run.attempt_id, "fake")
        self.training.tick()
        self.launch_host.prepare.assert_called_once()
        self.assertEqual(self.saved(), ("validating", "fake"))

    def test_a_reserved_remote_run_waits_for_positive_readiness_without_falling_back(self):
        self.reserve_remote()
        before = self.ledger.get(self.run.run_id)
        for readiness in (None, lambda host: False):
            training = self.coordinator(remote_ready=readiness)
            with self.assertRaises(JobError) as refused:
                training.claim_assigned(self.run.run_id, self.run.attempt_id, "ssh-1")
            self.assertEqual(refused.exception.code, "training_unavailable")
            self.assertFalse(training.tick())
            self.assertEqual(self.ledger.get(self.run.run_id), before)
            self.assertEqual(self.saved(), ("queued", "ssh-1"))
        self.launch_host.prepare.assert_not_called()
        self.remote.prepare.assert_not_called()
        training = self.coordinator(remote_ready=lambda host: host is self.remote)
        self.assertEqual(training.claim_assigned(self.run.run_id, self.run.attempt_id, "ssh-1").worker_id, "ssh-1")

    def test_an_unknown_or_unsupported_target_is_refused_before_anything_changes(self):
        self.assert_refused("training_unavailable", "ssh-9")
        self.assert_refused("training_unavailable", "SSH-1")
        self.remote.supports.side_effect = {"sft": False, "eval": False}.__getitem__
        self.assert_refused("training_unavailable")
        self.assert_refused("training_unavailable", training=self.coordinator(hosts={}))
        for host in (self.launch_host, self.remote):
            self.assertEqual([call for call in host.mock_calls if call[0] not in {"supports", "attempts_to_clean"}], [])

    def test_a_stale_replayed_or_cancelled_claim_prepares_nothing(self):
        self.reserve_remote()
        self.training.claim_assigned(self.run.run_id, self.run.attempt_id, "ssh-1")
        with self.assertRaises(JobError) as replay:
            self.training.claim_assigned(self.run.run_id, self.run.attempt_id, "ssh-1")
        self.assertEqual(replay.exception.code, "stale_attempt")
        cancel(self.ledger, self.run.run_id)
        self.training.tick()
        self.assertEqual(self.saved(), ("cancelled", "ssh-1"))
        for host in (self.launch_host, self.remote):
            host.prepare.assert_not_called()


class PreUploadAssignmentTests(TestCase):
    """An explicit assignment is saved before any worker is touched. A missing target is refused, never replaced."""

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

    def coordinator(self, hosts="default", launch_host="default"):
        return SftCoordinator(
            self.ledger, self.store, self.launch_host if launch_host == "default" else launch_host,
            {RECIPE.recipe_id: RECIPE}, hosts={"ssh-1": self.remote} if hosts == "default" else hosts,
        )

    def assert_only_housekeeping(self, host):
        housekeeping = {"supports", "attempts_to_clean"}
        self.assertEqual([call for call in host.mock_calls if call[0] not in housekeeping], [])

    def test_an_unassigned_run_still_prepares_and_launches_on_the_launch_host(self):
        self.training.tick()
        self.launch_host.prepare.assert_called_once()
        self.assertEqual(self.ledger.training_attempts()[0].worker_id, "fake")
        self.assertEqual(self.remote.mock_calls, [])

    def test_an_assignment_to_the_launch_host_uses_it(self):
        self.ledger.assign_worker(self.attempt, "fake")
        self.training.tick()
        self.launch_host.prepare.assert_called_once()
        self.assertEqual(self.ledger.training_attempts()[0].worker_id, "fake")
        self.assertEqual(self.remote.mock_calls, [])

    def test_an_assignment_to_another_worker_is_refused_without_preparing_anywhere(self):
        self.ledger.assign_worker(self.attempt, "ssh-1")
        waiting = self.training.submit(self.request, "second")
        for training in (self.training, self.coordinator(), self.coordinator(hosts={}), self.coordinator(launch_host=None)):
            training.tick()
        self.assert_only_housekeeping(self.remote)
        self.assert_only_housekeeping(self.launch_host)
        self.launch_host.prepare.assert_not_called()
        current = self.ledger.get(self.run.run_id)
        self.assertEqual((current.state, current.worker_active), ("validating", False))
        self.assertEqual(self.ledger.training_attempts()[0].worker_id, "ssh-1")
        self.assertIsNone(self.ledger.attempt(self.run.run_id, self.run.attempt_id).launched_at)
        self.assertEqual(self.ledger.get(waiting.run_id).state, "queued")

    def test_a_missing_assigned_launch_host_does_not_fall_back_to_anything(self):
        self.ledger.assign_worker(self.attempt, "fake")
        for training in (self.coordinator(launch_host=None), self.coordinator(launch_host=fake_host("other"))):
            training.tick()
        self.launch_host.prepare.assert_not_called()
        self.assertEqual(self.remote.mock_calls, [])
        self.assertIsNone(self.ledger.attempt(self.run.run_id, self.run.attempt_id).launched_at)

    def test_a_cancel_before_launch_cannot_start_an_assigned_attempt(self):
        self.ledger.assign_worker(self.attempt, "fake")
        cancel(self.ledger, self.run.run_id)
        self.training.tick()
        self.launch_host.prepare.assert_not_called()
        self.launch_host.launch.assert_not_called()
        self.assertEqual(self.ledger.get(self.run.run_id).state, "cancelled")
        self.assertEqual(self.ledger.training_attempts(), ())

    def test_refusing_one_assigned_attempt_never_touches_hosts_for_another(self):
        self.ledger.assign_worker(self.attempt, "ssh-1")
        cancel(self.ledger, self.run.run_id)
        self.training.tick()
        other = self.training.submit(self.request, "second")
        self.assertTrue(self.training.tick())
        (second,) = self.ledger.training_attempts()
        self.assertEqual(second.run_id, other.run_id)
        self.ledger.assign_worker(second, "ssh-1")
        self.training.tick()
        self.assertEqual(self.remote.mock_calls, [])
        self.launch_host.discard_files.assert_not_called()
