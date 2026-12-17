"""Browser/API wiring for one reserved remote SFT attempt (#71). Offline: no SSH, network or GPU.

A real `POST /api/runs` with an optional `worker_id` reserves the run for a configured preview target. The
app's own coordinator then runs the existing simulated remote flow: the real `SshAttemptHost` clients, the
agent's `serve_request`, `launch_attempt`, the supervisor and the CPU stand-in stage. The fakes are the same
as in `test_ssh_controller.py`: a byte pipe replacing `/usr/bin/ssh`, and the agent's `authorize` seam, which
production does not wire. The operator's controller-side grant is the real file the preview reads.
"""

import base64
import io
import json
import os
import stat
from pathlib import Path
from tempfile import TemporaryFile
from unittest.mock import patch

from local_client import TestClient
from sft_controller import setup
from test_sft_jobs import TrainingTestCase

from modelforge import ssh_worker
from modelforge.api import build_local_app
from modelforge.local_attempt_host import LocalAttemptHost
from modelforge.ssh_agent import serve_request
from modelforge.ssh_launch_preview import ENV, LAUNCH_DIR, load_ssh_launch_preview, parse_targets
from modelforge.ssh_worker import SshProtocolError, SshUnavailable

WORKER = "ssh-1"


def _pin():
    name = b"ssh-ed25519"
    blob = len(name).to_bytes(4, "big") + name + (32).to_bytes(4, "big") + bytes(range(32))
    return f"secret-host.example ssh-ed25519 {base64.b64encode(blob).decode()}\n"


class PreviewTestCase(TrainingTestCase):
    def setUp(self):
        super().setUp()
        self.root.chmod(0o700)
        self.scratch = self.temporary / "worker"
        self.scratch.mkdir(mode=0o700)
        self.launch = self.root / LAUNCH_DIR
        self.operations = []
        key = self.temporary / "client-key"
        key.write_bytes(b"not a real key")
        key.chmod(0o600)
        profiles = self.root / "ssh-workers"
        profiles.mkdir(mode=0o700)
        self.save_profile(WORKER, key)
        self.enterContext(patch.object(ssh_worker, "_exchange", self.control_exchange))
        self.addCleanup(self.end_remote)

    def save_profile(self, worker_id, key):
        record = {
            "schema_version": 1, "host_id": worker_id, "host": "secret-host.example", "port": 22, "user": "secret-user",
            "host_key_pin": _pin(), "identity_file": str(key), "timeout": 5.0, "protocol_version": 1,
            "agent_version": "0.1.0", "capabilities": ["probe", "request_stop"],
        }
        path = self.root / "ssh-workers" / f"{worker_id.lower()}.json"
        path.write_text(json.dumps(record))
        path.chmod(0o600)

    def end_remote(self):
        host = LocalAttemptHost(self.scratch)
        for folder in (self.scratch / "attempts").glob("[!.]*"):
            host.request_stop(folder.name)
            host.kill(folder.name)

    # ==================== The pipe between the halves ====================

    def authorize(self, attempt_id, fence):
        """Stands in for the worker's own authorization, which production does not wire yet."""
        try:
            saved = json.loads((self.launch / "attempts" / f"{attempt_id}.json").read_bytes())
        except OSError:
            return None
        return saved["spec_sha256"] if saved["fence"] == fence else None

    def round_trip(self, packet):
        operation = json.loads(packet[4:4 + int.from_bytes(packet[:4], "big")])["operation"]
        output = io.BytesIO()
        with TemporaryFile() as source:
            source.write(packet)
            source.seek(0)
            status = serve_request(
                source.fileno(), output, host_id=WORKER, scratch_root=self.scratch, authorize=self.authorize,
                launch_command=setup(self.control).command,
            )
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

    # ==================== The app ====================

    def app(self, preview=json.dumps([WORKER])):
        app = build_local_app(
            setup(self.control), data_dir=self.root, ssh_launch_preview=preview, ssh_preparation=self.preparation,
            ssh_reads=self.reads,
        )
        # The lifespan would run the polling loop. The tests call `tick` themselves.
        return app, TestClient(app)

    def body(self, **changes):
        return self.request.model_dump(mode="json") | changes

    def post(self, client, key, **changes):
        return client.post("/api/runs", json=self.body(**changes), headers={"Idempotency-Key": key})

    def grant(self, run, worker_id=WORKER, mode=0o600):
        path = self.launch / "grants" / f"{worker_id}.json"
        path.write_text(json.dumps({"worker_id": worker_id, "attempt_id": run["attempt_id"]}))
        path.chmod(mode)
        return path


class SshLaunchPreviewApiTests(PreviewTestCase):
    def test_a_posted_targeted_run_waits_for_its_grant_then_runs_only_on_the_remote_adapter_flow(self):
        app, client = self.app()
        training = app.state.training
        options = client.get("/api/training/options").json()
        self.assertEqual(options["workers"], [{"worker_id": WORKER}])
        self.assertTrue(options["available"])

        created = self.post(client, "remote", worker_id=WORKER)
        self.assertEqual(created.status_code, 201)
        run = created.json()
        self.assertEqual(run["state"], "queued")
        # Saved as the requested worker, and not in the stored request.
        self.assertEqual(training.ledger.requested_worker(run["run_id"]), WORKER)
        self.assertIsNone(run["request"]["worker_id"])

        # An idempotent resend returns the same run. A resend naming no worker or another one conflicts.
        again = self.post(client, "remote", worker_id=WORKER)
        self.assertEqual((again.status_code, again.json()["run_id"]), (201, run["run_id"]))
        for changes in ({}, {"worker_id": "other"}):
            conflict = self.post(client, "remote", **changes)
            self.assertEqual((conflict.status_code, conflict.json()["code"]), (409, "idempotency_conflict"), changes)
        self.assertEqual(len(training.ledger.list(0, 100).runs), 1)

        # Without a grant for this exact attempt, the tick runs the reserved path and refuses. Nothing runs locally.
        for _ in range(3):
            self.assertFalse(training.tick())
        self.grant({"attempt_id": "someone-else"})
        self.assertFalse(training.tick())
        self.assertEqual(training.ledger.get(run["run_id"]).state, "queued")
        self.assertEqual((self.operations, self.stages()), ([], []))
        self.assertFalse((self.root / "attempts").exists())

        # The operator grants this one attempt. The actual tick claims it and runs the simulated remote flow.
        self.grant(run)
        self.assertTrue(training.tick())
        self.assertEqual(training.ledger.get(run["run_id"]).state, "validating")
        # Claiming only moves the reservation into validating. Nothing has reached the worker yet.
        self.assertEqual(self.operations, [])
        done = self.finish(training.ledger.get(run["run_id"]), training=training)
        self.assert_succeeded_once(done)
        operations = {name for name, _ in self.operations}
        self.assertTrue({"put_spec", "put_input", "publish", "launch", "probe", "read_journal"} <= operations)
        # An intent can be durable before the supervisor records its start. A replay
        # in that window is intentionally refused rather than spawning again.
        self.assertTrue(all(status == 0 or (name, status) == ("launch", 2)
                            for name, status in self.operations), self.operations)
        self.assertEqual(len(self.stages()), 3)
        self.assertEqual(training.ledger._attempt(run["run_id"], run["attempt_id"])["worker_id"], WORKER)

        artifact = training.ledger.artifact(run["run_id"])
        remote = self.scratch / "attempts" / run["attempt_id"] / "outbox" / "model"
        for file in artifact.files:
            with self.store.artifacts.open(file.artifact) as stream:
                self.assertEqual(stream.read(), (remote / file.path).read_bytes())
        # Nothing ran on this machine.
        self.assertFalse((self.root / "attempts").exists())
        # The grant is for that attempt only: a retry is a new attempt and is not granted.
        self.assertFalse(app.state.training._remote_grant(WORKER, "another-attempt"))

    def test_other_targets_and_request_shapes_are_refused_before_anything_is_saved(self):
        app, client = self.app()
        ledger = app.state.training.ledger
        for index, worker in enumerate(("nope", "local", "SSH-1")):
            response = self.post(client, f"unknown-{index}", worker_id=worker)
            self.assertEqual((response.status_code, response.json()["code"]), (422, "invalid_request"), worker)
        for worker in ("", "a b", "x" * 129, "../etc"):
            self.assertEqual(self.post(client, "bad", worker_id=worker).status_code, 422, worker)
        # Only SFT submissions take a worker.
        cpu = client.post(
            "/api/runs", json={"kind": "cpu_test", "steps": 1, "worker_id": WORKER}, headers={"Idempotency-Key": "cpu"},
        )
        self.assertEqual(cpu.status_code, 422)
        self.assertEqual(len(ledger.list(0, 100).runs), 0)
        self.assertEqual(self.operations, [])

    def test_a_submission_without_a_worker_is_unchanged_and_stays_local(self):
        app, client = self.app()
        response = self.post(client, "local")
        self.assertEqual(response.status_code, 201)
        run = response.json()
        self.assertIsNone(app.state.training.ledger.requested_worker(run["run_id"]))
        # No grant is needed, and a grant for another attempt doesn't matter.
        self.assertTrue(app.state.training.tick())
        self.assert_succeeded_once(self.finish(app.state.training.ledger.get(run["run_id"]), training=app.state.training))
        self.assertEqual(self.operations, [])
        self.assertTrue((self.root / "attempts" / run["attempt_id"]).is_dir())

    def test_the_preview_is_off_by_default_and_a_worker_is_refused_without_it(self):
        previews = (None, "", "[]", "not json", '["local"]', '["a", "A"]', '{"ssh-1": {}}', '[1]', '["a/b"]')
        for index, preview in enumerate(previews):
            with self.subTest(preview=preview), patch.dict(os.environ, {ENV: preview or ""}):
                app, client = self.app(preview)
                self.assertEqual(client.get("/api/training/options").json()["workers"], [])
                response = self.post(client, f"off-{index}", worker_id=WORKER)
                self.assertEqual((response.status_code, response.json()["code"]), (422, "invalid_request"))
                self.assertEqual(app.state.training.hosts, {})
        self.assertEqual(self.operations, [])

    def test_the_environment_enables_the_preview_and_an_unsaved_profile_is_left_out(self):
        with patch.dict(os.environ, {ENV: json.dumps([WORKER, "ssh-2"])}):
            app, client = self.app(None)
            self.assertEqual(client.get("/api/training/options").json()["workers"], [{"worker_id": WORKER}])
            self.assertEqual(self.post(client, "missing", worker_id="ssh-2").status_code, 422)
        self.assertEqual(parse_targets('["a", "b"]'), ("a", "b"))

    def test_options_never_show_a_host_user_key_or_path(self):
        _, client = self.app()
        text = client.get("/api/training/options").text
        for secret in ("secret-host", "secret-user", "client-key", str(self.root), "known_hosts", "ssh-ed25519"):
            self.assertNotIn(secret, text)

    def test_the_grant_must_be_a_private_exact_file_for_this_attempt(self):
        app, client = self.app()
        grant = app.state.training._remote_grant
        run = self.post(client, "grants", worker_id=WORKER).json()
        path = self.grant(run)
        self.assertTrue(grant(WORKER, run["attempt_id"]))
        self.assertFalse(grant(WORKER, "0" * 32))
        self.assertFalse(grant("ssh-2", run["attempt_id"]))
        path.chmod(0o640)
        self.assertFalse(grant(WORKER, run["attempt_id"]))
        path.chmod(0o600)
        path.write_text(json.dumps({"worker_id": WORKER, "attempt_id": run["attempt_id"], "extra": 1}))
        self.assertFalse(grant(WORKER, run["attempt_id"]))
        path.write_text(json.dumps({"worker_id": "ssh-2", "attempt_id": run["attempt_id"]}))
        self.assertFalse(grant(WORKER, run["attempt_id"]))
        path.write_text("{" * 10)
        self.assertFalse(grant(WORKER, run["attempt_id"]))
        path.unlink()
        target = self.temporary / "elsewhere.json"
        target.write_text(json.dumps({"worker_id": WORKER, "attempt_id": run["attempt_id"]}))
        target.chmod(0o600)
        path.symlink_to(target)
        self.assertFalse(grant(WORKER, run["attempt_id"]))
        path.unlink()
        self.grant(run)
        (self.launch / "grants").chmod(0o770)
        self.assertFalse(grant(WORKER, run["attempt_id"]))
        (self.launch / "grants").chmod(0o700)
        self.assertTrue(grant(WORKER, run["attempt_id"]))

    def test_an_unsafe_profile_or_key_leaves_the_target_out(self):
        key = self.temporary / "client-key"
        key.chmod(0o644)
        self.assertIsNone(load_ssh_launch_preview(self.root, json.dumps([WORKER])))
        key.chmod(0o600)
        profile = self.root / "ssh-workers" / f"{WORKER}.json"
        profile.chmod(0o644)
        self.assertIsNone(load_ssh_launch_preview(self.root, json.dumps([WORKER])))
        profile.chmod(0o600)
        preview = load_ssh_launch_preview(self.root, json.dumps([WORKER]))
        self.assertEqual(set(preview.hosts), {WORKER})
        # The saved pin is copied privately, and the launch folders are private.
        for folder in (self.launch, self.launch / "grants", self.launch / "pins", self.launch / "attempts"):
            self.assertEqual(stat.S_IMODE(folder.stat().st_mode), 0o700)
        self.assertEqual(self.operations, [])
