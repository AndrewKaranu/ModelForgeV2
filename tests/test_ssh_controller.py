"""One remote SFT attempt through the real coordinator (#71). Offline: no SSH, network or GPU.

The controller half is the real `SftCoordinator`, ledger, artifact store, `SshAttemptHost`,
`SshWorkerTransport`, `SshPreparationClient` and `SshAttemptJournal`. The worker half is the real
agent (`serve_request`), `launch_attempt`, supervisor and the CPU stand-in training stage, in a
private scratch folder. The only fakes are:

* the byte pipe between them, which can lose a reply or go unreachable (replacing `/usr/bin/ssh`);
* the agent's `authorize` seam, which production does not wire yet. Here it vouches for the
  digest the controller saved before sending anything. Separate tests exercise real stored receipts.
"""

import io
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryFile
from threading import Event
from unittest.mock import patch

from run_controls import cancel
from sft_controller import setup
from test_sft_jobs import TrainingTestCase

from modelforge import ssh_worker
from modelforge.attempt_host import SpecChangedError
from modelforge.job_ledger import JobError
from modelforge.local_attempt_host import LocalAttemptHost
from modelforge.process_lock import is_locked
from modelforge.sft_jobs import SftCoordinator
from modelforge.ssh_agent import serve_request
from modelforge.ssh_attempt_host import SshAttemptHost
from modelforge.ssh_worker import SshProtocolError, SshTimedOut, SshUnavailable, SshWorkerConfig
from modelforge.worker_protocol import write_new

WORKER = "ssh-1"


class RemoteControllerTests(TrainingTestCase):
    def setUp(self):
        super().setUp()
        self.scratch = self.temporary / "worker"
        self.scratch.mkdir(mode=0o700)
        self.state = self.temporary / "controller-state"
        self.config = SshWorkerConfig(
            "worker.example", "trainer", Path("/pinned/known_hosts"), Path("/pinned/identity"), WORKER,
        )
        self.command = setup(self.control).command
        self.down = False
        self.lose = Counter()
        self.operations = []
        self.enterContext(patch.object(ssh_worker, "_exchange", self.control_exchange))
        self.addCleanup(self.end_remote)

    def end_remote(self):
        host = LocalAttemptHost(self.scratch)
        for folder in (self.scratch / "attempts").glob("[!.]*"):
            host.request_stop(folder.name)
            host.kill(folder.name)

    # ==================== The pipe between the halves ====================

    def authorize(self, attempt_id, fence):
        """Stands in for the production authorizer: the digest the controller saved before sending."""
        try:
            saved = json.loads((self.state / f"{attempt_id}.json").read_bytes())
        except OSError:
            return None
        return saved["spec_sha256"] if saved["fence"] == fence else None

    def round_trip(self, packet):
        operation = json.loads(packet[4:4 + int.from_bytes(packet[:4], "big")])["operation"]
        if self.down:
            self.operations.append((operation, "down"))
            raise SshUnavailable("unreachable")
        output = io.BytesIO()
        with TemporaryFile() as source:
            source.write(packet)
            source.seek(0)
            status = serve_request(
                source.fileno(), output, host_id=WORKER, scratch_root=self.scratch, authorize=self.authorize,
                launch_command=self.command,
            )
        if self.lose[operation] > 0:
            # The agent did the work. Only the reply is gone.
            self.lose[operation] -= 1
            self.operations.append((operation, "lost"))
            raise SshTimedOut("reply lost")
        self.operations.append((operation, status))
        if status != 0:
            raise SshUnavailable("SSH worker session failed")
        return output.getvalue()

    def control_exchange(self, argv, request, timeout):
        return bytearray(self.round_trip(request))

    def preparation(self, argv, packet, timeout):
        return self.round_trip(packet)

    def reads(self, argv, request, timeout, limit):
        data = self.round_trip(request)
        if len(data) > limit:
            raise SshProtocolError("SSH worker response exceeded its limit")
        return io.BytesIO(data)

    def remote(self, config=None, target_sha256="0" * 64):
        """A controller as after a restart: only the ledger and the saved attempt record carry over."""
        host = SshAttemptHost(
            config or self.config, state_dir=self.state, preparation=self.preparation, reads=self.reads,
            target_sha256=target_sha256,
        )
        # No launch host, so nothing here can fall back to running locally.
        controller = SftCoordinator(
            self.ledger, self.store, None, setup(self.control).recipes, hosts={host.worker_id: host},
            remote_ready=lambda _: True, remote_grant=lambda _host, _spec: True,
            remote_verify=lambda _host, _spec: True,
        )
        return controller, host

    def count(self, operation, outcome):
        return self.operations.count((operation, outcome))

    # ==================== The run ====================

    def test_a_concurrent_conflicting_identity_is_not_overwritten(self):
        run = self.ledger.submit(self.request, "remote", self.training.resolve_training(self.request), worker_id=WORKER)
        controller, host = self.remote()
        attempt = controller.claim_assigned(run.run_id, run.attempt_id, WORKER)
        spec = controller._spec(attempt)
        path = self.state / f"{run.attempt_id}.json"

        def concurrent_write(path, content):
            record = json.loads(content) | {"spec_sha256": "f" * 64}
            write_new(path, json.dumps(record).encode())
            write_new(path, content)

        with patch("modelforge.ssh_attempt_host.write_new", side_effect=concurrent_write):
            with self.assertRaises(SpecChangedError):
                host._remember(spec, spec.encode())
        self.assertEqual(json.loads(path.read_bytes())["spec_sha256"], "f" * 64)
        self.assertEqual(self.operations, [])

    def test_a_lost_launch_reply_and_a_disconnect_reconnect_to_the_same_attempt_and_publish_the_adapter(self):
        # Training waits at the train stage until released, so it is running when the link drops.
        self.plan(train={"wait_for": "go"})
        controller, _ = self.remote()
        run = controller.submit(self.request, "remote", worker_id=WORKER)
        self.assertEqual(run.state, "queued")
        self.assertTrue(controller.tick())
        self.assertEqual(self.ledger.get(run.run_id).state, "validating")

        # Prepare, record the launch, send it. The agent starts the supervisor, but the reply is lost.
        self.lose["launch"] = 1
        controller.tick()
        (attempt,) = self.ledger.training_attempts()
        self.assertEqual((attempt.launched, attempt.worker_id), (True, WORKER))
        self.assertEqual(self.count("launch", "lost"), 1)
        self.assertEqual(self.count("publish", 0), 1)
        self.assertTrue((self.state / f"{run.attempt_id}.json").is_file())

        # The same saved attempt is reconciled. A retried launch is refused or acknowledged, never a second start.
        self.drive((self.control / "train.waiting").exists, training=controller)
        self.assertEqual(len(self.stages("preflight")), 1)
        folder = self.scratch / "attempts" / run.attempt_id
        self.assertTrue((folder / "started.json").is_file())

        # The link drops. Nothing is interrupted, released or launched again, and nothing reaches the agent.
        before = self.ledger.get(run.run_id)
        self.down = True
        mark = len(self.operations)
        for _ in range(3):
            controller.tick()
        # The worker finishes while the controller can't see it.
        self.release("go")
        self.wait(lambda: not is_locked(folder / "attempt.lock") and (folder / "started.json").exists())
        for _ in range(3):
            controller.tick()
        self.assertEqual({outcome for _, outcome in self.operations[mark:]}, {"down"})
        self.assertEqual({operation for operation, _ in self.operations[mark:]}, {"probe"})
        during = self.ledger.get(run.run_id)
        self.assertEqual((during.state, during.worker_active), (before.state, True))
        self.assertIsNone(self.ledger.attempt(run.run_id, run.attempt_id).released_at)

        # A new controller finds the same attempt from its saved record, reads the journal from the
        # saved cursor and collects the adapter through the normal publisher.
        self.down = False
        restarted, host = self.remote()
        done = self.finish(run, training=restarted)
        self.assert_succeeded_once(done)
        self.assertIsNotNone(self.ledger.attempt(run.run_id, run.attempt_id).released_at)
        # The restart prepared nothing, and the one supervisor ran each stage once.
        self.assertEqual(self.count("put_spec", 0), 1)
        self.assertEqual(len(self.stages()), 3)

        artifact = self.ledger.artifact(run.run_id)
        saved = {}
        for file in artifact.files:
            with self.store.artifacts.open(file.artifact) as stream:
                saved[file.path] = stream.read()
        self.assertEqual(saved["adapter_model.safetensors"], run.attempt_id.encode())
        for path, content in saved.items():
            self.assertEqual((folder / "outbox" / "model" / path).read_bytes(), content)

        # Nothing ran locally, and another worker's ID can't use this attempt's saved identity.
        self.assertFalse((self.root / "attempts").exists())
        mark = len(self.operations)
        _, other = self.remote(replace(self.config, host_id="ssh-2"))
        self.assertEqual(other.probe(run.attempt_id), "unknown")
        _, changed_pin = self.remote(target_sha256="f" * 64)
        self.assertEqual(changed_pin.probe(run.attempt_id), "unknown")
        self.assertEqual(len(self.operations), mark)


    def test_queued_invalid_remote_layout_fails_without_claiming_or_staging(self):
        controller, _ = self.remote()
        rejected = controller.submit(self.request, "too-large", worker_id=WORKER)
        later = controller.submit(self.request, "next", worker_id=WORKER)
        with patch("modelforge.attempt_input_receiver._MAX_FILE_BYTES", 1):
            controller.tick()
        failed = self.ledger.get(rejected.run_id)
        self.assertEqual((failed.state, failed.error.code, failed.worker_active), ("failed", "config_invalid", False))
        self.assertEqual(self.operations, [])
        self.assertTrue(controller.tick())
        self.assertEqual(self.ledger.get(later.run_id).state, "validating")

    def test_a_saved_invalid_config_does_not_block_later_reservations(self):
        controller, _ = self.remote()
        rejected = controller.submit(self.request, "broken", worker_id=WORKER)
        later = controller.submit(self.request, "next", worker_id=WORKER)
        with patch.object(self.ledger, "queued_training_inputs",
                          side_effect=JobError("config_invalid", "Unreadable config.")):
            controller.tick()
        self.assertEqual(self.ledger.get(rejected.run_id).state, "failed")
        self.assertEqual(self.operations, [])
        self.assertTrue(controller.tick())
        self.assertEqual(self.ledger.get(later.run_id).state, "validating")

    def test_revoke_after_put_spec_blocks_every_input_and_releases_the_queue(self):
        controller, _ = self.remote()
        run = controller.submit(self.request, "remote", worker_id=WORKER)
        later = controller.submit(self.request, "next", worker_id=WORKER)
        controller._remote_grant = lambda _host, spec: spec.run_id != run.run_id or not self.count("put_spec", 0)
        self.assertTrue(controller.tick())
        controller.tick()
        saved = self.ledger.get(run.run_id)
        self.assertEqual((saved.state, saved.worker_active), ("interrupted", False))
        self.assertEqual(self.operations, [("put_spec", 0)])
        self.assertEqual(self.ledger.get(later.run_id).state, "validating")

    def test_confirmed_spawn_failure_survives_lost_reply_without_duplicate_or_blocked_queue(self):
        controller, _ = self.remote()
        failed = controller.submit(self.request, "remote", worker_id=WORKER)
        later = controller.submit(self.request, "next", worker_id=WORKER)
        self.assertTrue(controller.tick())
        self.lose["launch"] = 1
        with patch("modelforge.local_attempt_host.subprocess.Popen", side_effect=FileNotFoundError) as spawn:
            controller.tick()
            self.assertEqual(self.ledger.get(failed.run_id).state, "validating")
            restarted, _ = self.remote()
            restarted.tick()
            self.assertEqual(spawn.call_count, 1)
        rejected = self.ledger.get(failed.run_id)
        self.assertEqual((rejected.state, rejected.worker_active), ("interrupted", False))
        self.assertEqual(self.ledger.get(later.run_id).state, "validating")

    def test_cancel_sends_stop_while_an_artifact_read_remains_stalled(self):
        controller, host = self.remote()
        run = controller.submit(self.request, "remote", worker_id=WORKER)
        self.assertTrue(controller.tick())
        controller.tick()
        entered, finish = Event(), Event()
        read = host.open_output_file

        def stalled(*args):
            entered.set()
            if not finish.wait(20):
                raise AssertionError("The stalled read was not released")
            return read(*args)

        with ThreadPoolExecutor(max_workers=1) as pool, patch.object(host, "open_output_file", side_effect=stalled):
            controller._read_pool = pool
            try:
                self.drive(entered.is_set, training=controller)
                self.assertFalse(finish.is_set())
                cancel(self.ledger, run.run_id)
                controller.tick()
                self.assertEqual(self.count("request_stop", 0), 1)
            finally:
                finish.set()
        controller._read_pool = None
        outcome = self.ledger.get(run.run_id)
        self.assertEqual((outcome.state, outcome.artifact), ("cancelled", None))
