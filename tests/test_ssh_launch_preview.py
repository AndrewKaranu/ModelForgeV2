"""Browser/API wiring for one reserved remote SFT attempt (#71). Offline: no SSH, network or GPU.

A real `POST /api/runs` with an optional `worker_id` reserves the run for a configured preview target. The
app's own coordinator then runs the existing simulated remote flow: the real `SshAttemptHost` clients, the
agent's `serve_request`, `launch_attempt`, the supervisor and the CPU stand-in stage. The fakes are the same
as in `test_ssh_controller.py`: a byte pipe replacing `/usr/bin/ssh`. This test uses the real grant CLI
and worker-side scoped receipts; only the pinned stage command is the CPU stand-in.
"""

import base64
import io
import json
import os
import stat
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryFile
from unittest.mock import patch

from local_client import TestClient
from sft_controller import RECIPE, setup
from run_controls import cancel
from test_sft_jobs import TrainingTestCase

from modelforge import ssh_worker
from modelforge.api import build_local_app
from modelforge.cli import main
from modelforge.job_ledger import JobError
from modelforge.sft_jobs import queued_remote_spec
from modelforge.ssh_grants import worker_authorizer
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
        self.worker_grants = self.temporary / "worker-receipts"
        self.worker_grants.mkdir(mode=0o700)
        self.requests = self.temporary / "approved-requests"
        self.requests.mkdir(mode=0o700)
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

    def round_trip(self, packet):
        operation = json.loads(packet[4:4 + int.from_bytes(packet[:4], "big")])["operation"]
        output = io.BytesIO()
        with TemporaryFile() as source:
            source.write(packet)
            source.seek(0)
            status = serve_request(
                source.fileno(), output, host_id=WORKER, scratch_root=self.scratch,
                authorize=worker_authorizer(self.worker_grants, WORKER, "start"),
                authorize_read=worker_authorizer(self.worker_grants, WORKER, "read"),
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

    def grant(self, run, *, worker=True, controller=True):
        """Drive the actual operator CLI twice, not the controller's transport."""
        request = self.requests / f"{run['attempt_id']}.json"
        out, err = io.StringIO(), io.StringIO()
        def call(parts):
            result = main(["worker", *parts], stdout=out, stderr=err)
            self.assertEqual(result, 0, err.getvalue())
        call([
            "grant-request", "--data-dir", str(self.root), "--run-id", run["run_id"],
            "--attempt-id", run["attempt_id"], "--worker-id", WORKER, "--out", str(request),
        ])
        install = ["grant-install", "--request", str(request), "--worker-id", WORKER]
        if worker:
            call([*install, "--worker-grant-dir", str(self.worker_grants), "--worker-scratch", str(self.scratch)])
        if controller:
            call([*install, "--controller-data-dir", str(self.root)])
        return self.launch / "grants" / f"{run['attempt_id']}.start.json"


class SshLaunchPreviewApiTests(PreviewTestCase):
    def test_local_recipe_evidence_is_not_used_for_ssh_training(self):
        app, client = self.app()
        training = app.state.training
        local = RECIPE.model_copy(update={
            "recipe_id": "local-hf-" + "a" * 24, "status": "verified", "local_worker_sha256": "1" * 64,
        })
        recipes = {local.recipe_id: local}
        training.recipe_catalog = lambda: (recipes, ("one invalid local recipe was skipped",))
        options = client.get("/api/training/options").json()
        self.assertTrue(options["available"])
        self.assertEqual(options.get("workers", []), [])
        self.assertEqual(options["recipe_warnings"], ["one invalid local recipe was skipped"])
        self.assertTrue(options["local_recipe_intake_available"])

        recipes[RECIPE.recipe_id] = RECIPE
        self.assertEqual(client.get("/api/training/options").json()["workers"], [{"worker_id": WORKER}])
        sft = self.body()["sft"] | {"recipe": local.ref.model_dump()}
        denied = self.post(client, "not-portable", sft=sft, worker_id=WORKER)
        self.assertEqual((denied.status_code, denied.json()["code"]), (422, "config_invalid"))
        self.assertIn("choose a built-in recipe for SSH", denied.text)
        self.assertEqual(len(training.ledger.list(0, 100).runs), 0)
        self.assertEqual(self.operations, [])
        self.assertEqual(self.post(client, "tested-locally", sft=sft).status_code, 201)

    def test_persisted_controller_local_recipe_cannot_be_granted_or_sent_to_ssh(self):
        app, client = self.app()
        training = app.state.training
        run = self.post(client, "remote", worker_id=WORKER).json()
        args = run["run_id"], run["attempt_id"], WORKER
        attempt, config, start = training.ledger.queued_training_inputs(*args)
        local = config.recipe.model_copy(update={
            "recipe_id": "local-hf-" + "b" * 24, "local_worker_sha256": "2" * 64, "status": "verified",
        })
        with patch.object(training.ledger, "queued_training_inputs", return_value=(
            attempt, config.model_copy(update={"recipe": local}), start,
        )):
            with self.assertRaises(JobError) as refused:
                queued_remote_spec(training.ledger, *args)
            self.assertEqual(refused.exception.code, "config_invalid")
            training.tick()
        self.assertEqual(self.operations, [])
        self.assertEqual(training.ledger.get(run["run_id"]).state, "failed")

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
        another = self.post(client, "another", worker_id=WORKER).json()
        self.grant(another)
        self.assertFalse(training.tick())
        self.assertEqual(training.ledger.get(run["run_id"]).state, "queued")
        self.assertEqual((self.operations, self.stages()), ([], []))
        self.assertFalse((self.root / "attempts").exists())
        (self.launch / "grants" / f"{another['attempt_id']}.start.json").unlink()

        # The operator grants this one attempt. The actual tick claims it and runs the simulated remote flow.
        self.grant(run)
        self.assertTrue(training.tick())
        self.assertEqual(training.ledger.get(run["run_id"]).state, "validating")
        # Read-only authorization is the only SSH operation before a successful claim.
        self.assertEqual(self.operations, [("authorize_attempt", 0)])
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
        self.assertNotEqual(run["attempt_id"], another["attempt_id"])
        self.assertEqual(training.ledger.get(another["run_id"]).state, "queued")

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
        training = app.state.training
        grant = training._remote_grant
        run = self.post(client, "grants", worker_id=WORKER).json()
        spec = queued_remote_spec(training.ledger, run["run_id"], run["attempt_id"], WORKER)
        host = training.hosts[WORKER]
        path = self.grant(run)
        saved = path.read_bytes()
        self.assertTrue(grant(host, spec))
        self.assertFalse(grant(host, spec.model_copy(update={"fence": "different"})))
        path.chmod(0o640)
        self.assertFalse(grant(host, spec))
        path.chmod(0o600)
        path.write_text(json.dumps(json.loads(saved) | {"extra": 1}))
        self.assertFalse(grant(host, spec))
        path.write_text(json.dumps(json.loads(saved) | {"worker_id": "ssh-2"}))
        self.assertFalse(grant(host, spec))
        path.write_text("{" * 10)
        self.assertFalse(grant(host, spec))
        path.unlink()
        target = self.temporary / "elsewhere.json"
        target.write_bytes(saved)
        target.chmod(0o600)
        path.symlink_to(target)
        self.assertFalse(grant(host, spec))
        path.unlink()
        self.grant(run)
        (self.launch / "grants").chmod(0o770)
        self.assertFalse(grant(host, spec))
        (self.launch / "grants").chmod(0o700)
        self.assertTrue(grant(host, spec))
        self.assertEqual(self.operations, [])

    def test_controller_approval_without_worker_approval_does_not_claim_or_upload(self):
        app, client = self.app()
        training = app.state.training
        run = self.post(client, "two-independent-receipts", worker_id=WORKER).json()
        self.grant(run, worker=False)
        self.assertFalse(training.tick())
        self.assertEqual(self.operations, [("authorize_attempt", 0)])
        self.assertEqual(training.ledger.get(run["run_id"]).state, "queued")
        self.assertFalse((self.scratch / "attempts").exists())
        self.grant(run, controller=False)
        training._next_remote_check.clear()
        self.assertTrue(training.tick())

    def test_revoked_start_while_preparing_leaves_no_claimed_attempt(self):
        app, client = self.app()
        training = app.state.training
        run = self.post(client, "revocable-receipt", worker_id=WORKER).json()
        receipt = self.grant(run)
        self.assertTrue(training.tick())
        host = training.hosts[WORKER]
        prepare = host.prepare

        def prepare_then_revoke(*args, **kwargs):
            prepare(*args, **kwargs)
            receipt.unlink()

        with patch.object(host, "prepare", side_effect=prepare_then_revoke):
            training.tick()
        self.assertIn(("publish", 0), self.operations)
        self.assertNotIn(("launch", 0), self.operations)
        self.assertTrue((self.worker_grants / f"{run['attempt_id']}.read.json").is_file())
        for _ in range(2):
            training.tick()
        self.assertNotIn(("launch", 0), self.operations)
        request = self.requests / f"{run['attempt_id']}.json"
        self.assertEqual(main([
            "worker", "grant-install", "--request", str(request), "--worker-id", WORKER,
            "--controller-data-dir", str(self.root),
        ], stdout=io.StringIO()), 0)
        training.tick()
        self.assertNotIn(("launch", 0), self.operations)
        stopped = training.ledger.get(run["run_id"])
        self.assertEqual((stopped.state, stopped.worker_active), ("interrupted", False))

    def test_restart_with_new_starts_disabled_collects_the_original_attempt_only(self):
        app, client = self.app()
        training = app.state.training
        run = self.post(client, "retained-owner", worker_id=WORKER).json()
        waiting = self.post(client, "unstarted", worker_id=WORKER).json()
        self.grant(run)
        self.grant(waiting)
        self.plan(train={"wait_for": "go"})
        self.drive((self.control / "train.waiting").exists, training=training)
        position = training.ledger.training_attempts()[0].journal_position
        self.assertGreater(position, 0)
        restarted, read_only = self.app(preview="")
        self.assertEqual(read_only.get("/api/training/options").json()["workers"], [])
        self.assertEqual(self.post(read_only, "new-disabled-target", worker_id=WORKER).status_code, 422)
        after_restart = len(self.operations)
        self.release("go")
        done = self.finish(training.ledger.get(run["run_id"]), training=restarted.state.training)
        self.assert_succeeded_once(done)
        self.assertEqual(done.attempt_id, run["attempt_id"])
        self.assertEqual(restarted.state.training.ledger.get(waiting["run_id"]).state, "queued")
        operations = {name for name, _ in self.operations[after_restart:]}
        self.assertTrue({"probe", "read_journal", "read_artifact"} <= operations)
        self.assertTrue(operations <= {"probe", "read_journal", "read_artifact", "request_stop"})
        self.assertEqual(len(self.stages("train")), 1)

    def test_disabled_launch_never_replaces_a_pin_or_retries_a_pending_start(self):
        app, client = self.app()
        training = app.state.training
        run = self.post(client, "retained-pending", worker_id=WORKER).json()
        self.grant(run)
        self.assertTrue(training.tick())
        with patch.object(training.hosts[WORKER], "launch", side_effect=SshUnavailable("simulated lost start")):
            training.tick()
        self.assertTrue(training.ledger.get(run["run_id"]).worker_active)
        profile = self.root / "ssh-workers" / f"{WORKER}.json"
        original = profile.read_bytes()
        mark = len(self.operations)
        profile.write_text(json.dumps(json.loads(original) | {"user": "another-user"}))
        restarted, _ = self.app(preview="")
        restarted.state.training.tick()
        self.assertEqual(len(self.operations), mark)
        self.assertTrue(training.ledger.get(run["run_id"]).worker_active)
        profile.write_bytes(original)
        (pin,) = (self.launch / "pins").glob("*.known_hosts")
        pin_backup = pin.with_suffix(".backup")
        pin.rename(pin_backup)
        restarted.state.training.tick()
        self.assertFalse(pin.exists())  # Recovery cannot recreate its missing pin.
        self.assertEqual(len(self.operations), mark)
        pin_backup.rename(pin)
        restarted.state.training.tick()
        self.assertIn(("probe", 0), self.operations[mark:])
        self.assertFalse(any(name == "launch" for name, _ in self.operations))
        self.assertEqual(self.stages(), [])
        cancel(training.ledger, run["run_id"])
        restarted.state.training.tick()
        self.assertIn(("request_stop", 0), self.operations[mark:])
        self.assertFalse(training.ledger.get(run["run_id"]).worker_active)

    def _complete_after_a_running_journal_snapshot(self, *, omit_terminal=False):
        app, client = self.app()
        training = app.state.training
        run = self.post(client, "journal-snapshot", worker_id=WORKER).json()
        run_id, attempt_id = run["run_id"], run["attempt_id"]
        self.grant(run)
        self.plan(verify={"wait_for": "go"})
        self.drive((self.control / "verify.waiting").exists, training=training)

        host = training.hosts[WORKER]
        worker = LocalAttemptHost(self.scratch)
        self.assertEqual(worker.probe(attempt_id), "running")
        read_messages = host.read_messages

        def journal(*args):
            # Stand-in for a genuine exited attempt with no terminal record.
            return (message for message in read_messages(*args)
                    if not omit_terminal or message.body.type != "model_saved")

        with ThreadPoolExecutor(max_workers=1) as pool, patch.object(host, "read_messages", side_effect=journal):
            training._read_pool = pool
            training.tick()
            # The old snapshot completed while the worker was still at its verify gate.
            # Leave its result queued for the coordinator until the worker has fully exited.
            pool.submit(lambda: None).result(timeout=5)
            self.assertEqual(training.ledger.get(run_id).state, "finalizing")
            self.release("go")
            self.wait(lambda: worker.probe(attempt_id) == "exited")
            mark = len(self.operations)
            training.tick()
            self.assertEqual(training.ledger.get(run_id).state, "finalizing")
            self.assertNotIn(("request_stop", 0), self.operations[mark:])
            done = self.finish(training.ledger.get(run_id), training=training)

        self.assertFalse(done.worker_active)
        self.assertFalse((self.root / "attempts").exists())
        self.assertEqual(len(self.stages("train")), 1)
        return training, done

    def test_remote_exit_drains_the_final_journal_after_a_running_snapshot(self):
        training, done = self._complete_after_a_running_journal_snapshot()
        self.assert_succeeded_once(done)
        self.assertTrue(training.ledger.artifact(done.run_id).files)

    def test_remote_exit_without_a_terminal_message_still_interrupts_after_a_final_read(self):
        _, done = self._complete_after_a_running_journal_snapshot(omit_terminal=True)
        self.assertEqual(done.state, "interrupted")
        self.assertEqual(done.error.code, "worker_disconnected")

    def test_orphaned_remote_attempt_can_still_be_stopped_during_journal_drain(self):
        app, client = self.app()
        training = app.state.training
        run = self.post(client, "orphaned-during-journal-drain", worker_id=WORKER).json()
        self.grant(run)
        self.plan(verify={"wait_for": "go"})
        self.drive((self.control / "verify.waiting").exists, training=training)
        host = training.hosts[WORKER]
        with ThreadPoolExecutor(max_workers=1) as pool:
            training._read_pool = pool
            training.tick()
            pool.submit(lambda: None).result(timeout=5)
            self.assertEqual(training.ledger.get(run["run_id"]).state, "finalizing")
            mark = len(self.operations)
            # Model the unlocked supervisor and a surviving attempt-lock holder.
            with patch.object(host, "probe", return_value="orphaned"):
                training.tick()
            self.assertIn(("request_stop", 0), self.operations[mark:])

    def test_cancel_during_failed_remote_read_stops_the_original_process_that_tick(self):
        app, client = self.app()
        training = app.state.training
        run = self.post(client, "cancel-during-read", worker_id=WORKER).json()
        self.grant(run)
        self.plan(train={"wait_for": "go"})
        self.drive((self.control / "train.waiting").exists, training=training)
        mark = len(self.operations)
        def cancel_during_read(*args):
            cancel(training.ledger, run["run_id"])
            raise SshUnavailable("simulated journal transport loss")
        with patch.object(training.hosts[WORKER], "read_messages", side_effect=cancel_during_read) as read:
            training.tick()
        read.assert_called_once()
        self.assertEqual([pair for pair in self.operations[mark:] if pair[0] == "request_stop"], [("request_stop", 0)])
        self.assertTrue(training.ledger.get(run["run_id"]).worker_active)
        done = self.finish(training.ledger.get(run["run_id"]), training=training)
        self.assertEqual(done.state, "cancelled")
        self.assertEqual([pair for pair in self.operations[mark:] if pair[0] == "request_stop"], [("request_stop", 0)])
        self.assertNotIn(("launch", 0), self.operations[mark:])
        self.assertEqual(len(self.stages("train")), 1)

    def test_worker_read_receipt_removed_after_claim_refuses_preparation_until_restored(self):
        app, client = self.app()
        training = app.state.training
        run = self.post(client, "read-receipt-required-for-preparation", worker_id=WORKER).json()
        self.grant(run)
        self.assertTrue(training.tick())
        (self.worker_grants / f"{run['attempt_id']}.read.json").unlink()
        training.tick()
        self.assertEqual(self.operations, [("authorize_attempt", 0), ("put_spec", 2)])
        status = training.ledger.get(run["run_id"])
        self.assertEqual((status.state, status.requested_worker_id, status.worker_active), ("validating", WORKER, False))
        self.assertFalse((self.scratch / "attempts").exists())
        request = self.requests / f"{run['attempt_id']}.json"
        self.assertEqual(main([
            "worker", "grant-install", "--request", str(request), "--worker-id", WORKER,
            "--worker-grant-dir", str(self.worker_grants), "--worker-scratch", str(self.scratch),
        ], stdout=io.StringIO()), 0)
        self.assert_succeeded_once(self.finish(training.ledger.get(run["run_id"]), training=training))

    def test_revoking_start_on_both_hosts_keeps_fenced_cancel_and_release_available(self):
        app, client = self.app()
        training = app.state.training
        run = self.post(client, "revoke-and-cancel", worker_id=WORKER).json()
        receipt = self.grant(run)
        self.plan(train={"wait_for": "go"})
        self.drive((self.control / "train.waiting").exists, training=training)
        receipt.unlink()
        (self.worker_grants / f"{run['attempt_id']}.start.json").unlink()
        mark = len(self.operations)
        cancel(training.ledger, run["run_id"])
        self.drive(lambda: not training.ledger.get(run["run_id"]).worker_active, training=training)
        current = training.ledger.get(run["run_id"])
        self.assertEqual(current.state, "cancelled")
        self.assertIn(("request_stop", 0), self.operations)
        self.assertTrue((self.worker_grants / f"{run['attempt_id']}.read.json").is_file())
        self.assertNotIn(("launch", 0), self.operations[mark:])
        self.assertEqual(len(self.stages("train")), 1)

    def test_controller_reads_pinned_recipes_without_a_local_runtime(self):
        runtime = Path(__file__).resolve().parents[1] / "runtimes" / "unsloth"
        with patch.dict(os.environ, {"MODELFORGE_SSH_RECIPE_RUNTIME": str(runtime)}):
            app = build_local_app(None, data_dir=self.root, ssh_launch_preview=json.dumps([WORKER]))
        client = TestClient(app)
        options = client.get("/api/training/options").json()
        self.assertTrue(options["available"])
        self.assertIs(options["local_available"], False)
        self.assertEqual(options["workers"], [{"worker_id": WORKER}])
        self.assertEqual([row["recipe_id"] for row in options["recipes"]],
                         ["llama-3.2-1b-instruct-qlora"])
        self.assertEqual(self.operations, [])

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
