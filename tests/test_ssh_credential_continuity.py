"""CPU-only credential rotation checks, using synthetic fixture bytes, not SSH keys."""

from modelforge.ssh_launch_preview import describe_target
from test_ssh_launch_preview import WORKER, PreviewTestCase, cancel


class CredentialContinuityTests(PreviewTestCase):
    def test_rotating_the_credential_at_same_path_cannot_recover_the_original_attempt(self):
        key = self.temporary / "client-key"
        original = key.read_bytes()
        target = describe_target(self.root, WORKER)
        app, client = self.app()
        training = app.state.training
        run = self.post(client, "rotate", worker_id=WORKER).json()
        self.grant(run)
        self.plan(train={"wait_for": "go"})
        self.drive((self.control / "train.waiting").exists, training=training)

        checkpoint = len(self.operations)
        key.write_bytes(b"replacement synthetic credential")
        self.assertNotEqual(describe_target(self.root, WORKER), target)
        training.tick()  # The original controller also refuses subsequent RPCs.
        restarted, _ = self.app(preview="")
        restarted.state.training.tick()  # Recovery won't silently adopt the replacement.
        self.assertEqual(len(self.operations), checkpoint)
        self.assertTrue(training.ledger.get(run["run_id"]).worker_active)

        restored = self.temporary / "same-credential-new-path"
        restored.write_bytes(original)
        restored.chmod(0o600)
        self.save_profile(WORKER, restored)
        self.assertEqual(describe_target(self.root, WORKER), target)
        self.release("go")
        finished = self.finish(training.ledger.get(run["run_id"]), training=restarted.state.training)
        self.assert_succeeded_once(finished)
        self.assertEqual(finished.attempt_id, run["attempt_id"])
        self.assertEqual(self.operations.count(("launch", 0)), 1)

    def test_new_credential_needs_a_new_controller_receipt(self):
        key = self.temporary / "client-key"
        app, client = self.app()
        run = self.post(client, "rotated-unclaimed", worker_id=WORKER).json()
        self.grant(run)
        key.write_bytes(b"new synthetic credential")
        other, rotated = self.app()
        training = other.state.training
        self.assertFalse(training.tick())
        self.assertFalse(self.operations)
        self.assertEqual(training.ledger.get(run["run_id"]).state, "queued")
        cancel(training.ledger, run["run_id"])
        fresh = self.post(rotated, "newly-approved", worker_id=WORKER).json()
        self.grant(fresh)
        self.assert_succeeded_once(self.finish(training.ledger.get(fresh["run_id"]), training=training))
        self.assertEqual(self.operations.count(("launch", 0)), 1)
