"""Normal entry-point configuration and managed-runtime restart tests on disposable fixtures."""

import io
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from unittest import TestCase, skipUnless
from unittest.mock import patch

from local_client import TestClient
from modelforge import cli, runtime_activation
from modelforge.api import local_app
from modelforge.runtime_launch import APPLY_CONFIG_ENV, DESCRIPTOR_PIN_ENV, RuntimeConfigError, read_runtime_config
from runtime_apply_launch_fixture import RELEASE_NAME, make_fixture

BASE = "/api/compute/runtime-apply"


@skipUnless(sys.platform == "linux" and os.uname().machine == "x86_64", "normal Browser Apply requires Linux x86-64")
class NormalEntry(TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.data = self.folder / "data"
        self.web = self.folder / "web"
        self.web.mkdir()
        (self.web / "index.html").write_text("<html>fixture</html>")
        self.fixed = make_fixture(self.folder)
        self.config = {**self.fixed, "MODELFORGE_DATA_DIR": str(self.data), "MODELFORGE_WEB_DIST": str(self.web),
                       "MODELFORGE_SFT_RUNTIME": ""}
        self.enterContext(patch.object(cli, "_port_problem", return_value=None))
        self.enterContext(patch.object(cli, "_data_dir_findings", return_value=[]))
        self.enterContext(patch.object(cli, "check_host", return_value=[]))

    def test_normal_check_is_read_only_and_invalid_pin_does_not_leak_values(self):
        output = io.StringIO()
        self.assertEqual(cli.main(["check"], environ=self.config, stdout=output), 0)
        self.assertIn("operator-pinned", output.getvalue())
        self.assertFalse(self.data.exists())
        wrong = "4" * 64
        output = io.StringIO()
        self.assertEqual(cli.main(["start"], environ={**self.config, DESCRIPTOR_PIN_ENV: wrong}, stdout=output), 1)
        self.assertIn("independently supplied pin", output.getvalue())
        self.assertNotIn(wrong, output.getvalue())
        self.assertFalse(self.data.exists())

    def test_payload_mutated_before_activation_is_refused_without_publishing_or_switching(self):
        with patch.dict(os.environ, self.config):
            app = local_app()
        with TestClient(app) as client:
            proposal = client.get(BASE).json()
            consent = {key: proposal[key] for key in ("confirmation_id", "plan_digest", "bundle_digest", "descriptor_sha256")}
            self.assertEqual(client.post(f"{BASE}/install", json={**consent, "confirmed": True, "operation": "install"}).status_code, 200)
            self.wait_installed(client, proposal)
            payload = self.folder / "inputs" / "payload" / "sft_stage.py"
            payload.write_bytes(payload.read_bytes().replace(b"88", b"89"))
            response = client.post(f"{BASE}/activate", json={**consent, "confirmed": True, "operation": "activate"})
            self.assertEqual(response.json()["activation_reason"], "payload_unavailable")
            root = self.data / "runtime-apply"
            self.assertFalse((root / "releases" / RELEASE_NAME).exists())
            self.assertFalse((root / "active").is_symlink())

    def wait_installed(self, client, proposal):
        end = monotonic() + 8
        while monotonic() < end:
            data = client.get(f"{BASE}/{proposal['confirmation_id']}").json()
            if data.get("install") == "succeeded":
                return
            sleep(0.025)
        self.fail("The isolated uv stand-in did not finish")

    def test_normal_asgi_factory_restarts_on_the_exact_approved_runtime(self):
        with patch.dict(os.environ, self.config):
            before = local_app()
        with TestClient(before) as client:
            initial_options = client.get("/api/training/options").json()
            self.assertEqual(initial_options["recipes"], [])
            proposal = client.get(BASE).json()
            consent = {key: proposal[key] for key in ("confirmation_id", "plan_digest", "bundle_digest", "descriptor_sha256")}
            self.assertEqual(client.post(f"{BASE}/install", json={**consent, "confirmed": True, "operation": "install"}).status_code, 200)
            self.wait_installed(client, proposal)
            self.assertFalse((self.data / "runtime-apply" / "active").exists())
            finished = client.post(f"{BASE}/activate", json={**consent, "confirmed": True, "operation": "activate"}).json()
            self.assertEqual((finished["activation"], finished["gpu_verification"]), ("active", "not_verified"))
            self.assertEqual(client.get("/api/training/options").json(), initial_options)
        with patch.dict(os.environ, self.config):
            after = local_app()
        with TestClient(after) as client:
            self.assertTrue(client.get("/api/training/options").json()["recipes"])
            self.assertEqual(client.get(f"{BASE}/{proposal['confirmation_id']}").json()["gpu_verification"], "not_verified")
        root = self.data / "runtime-apply"
        expected = root / "runtimes" / RELEASE_NAME
        self.assertEqual(read_runtime_config(self.config, self.data).active_runtime().path, expected)
        activation_dir = root / "activation"
        (activation_dir / ".half-a-record.json.tmp").write_text("ignored")
        (activation_dir / "notes.json").write_text("ignored")
        (activation_dir / ("9" * 32 + ".json")).symlink_to("notes.json")
        with patch("modelforge.runtime_apply_config._MAX_ACTIVATIONS", 1):
            self.assertEqual(read_runtime_config(self.config, self.data).active_runtime().path, expected)
        receipt = root / "releases" / RELEASE_NAME / "sft_stage.py"
        receipt.write_bytes(b"damaged")
        with self.assertRaisesRegex(RuntimeConfigError, "could not be verified"):
            read_runtime_config(self.config, self.data).active_runtime()

    def test_failed_release_b_restores_release_a_for_the_normal_launcher(self):
        def install_for(client):
            proposal = client.get(BASE).json()
            consent = {key: proposal[key] for key in ("confirmation_id", "plan_digest", "bundle_digest", "descriptor_sha256")}
            response = client.post(f"{BASE}/install", json={**consent, "confirmed": True, "operation": "install"})
            self.assertEqual(response.status_code, 200, response.text)
            self.wait_installed(client, proposal)
            return {**consent, "confirmed": True, "operation": "activate"}

        with patch.dict(os.environ, self.config), TestClient(local_app()) as client:
            consent = install_for(client)
            self.assertEqual(client.post(f"{BASE}/activate", json=consent).json()["activation"], "active")
        root = self.data / "runtime-apply"
        release_a = root / "runtimes" / RELEASE_NAME
        active = root / "active"
        before = os.readlink(active), active.lstat().st_ino

        folder_b = self.folder / "second"
        folder_b.mkdir()
        release_b = "fixture-linux-release-b"
        config_b = {**self.config, **make_fixture(folder_b, name=release_b, fixture_exit=89)}
        self.assertNotEqual(config_b[DESCRIPTOR_PIN_ENV], self.config[DESCRIPTOR_PIN_ENV])
        # As with an operator rotation, keep A selected explicitly while offering B's independent pin.
        real_loader = runtime_activation.load_training_setup

        def fail_only_b_post_switch(path):
            if path == active and os.readlink(active) == f"runtimes/{release_b}":
                raise RuntimeError("injected post-switch failure")
            return real_loader(path)

        with patch.dict(os.environ, {**config_b, "MODELFORGE_SFT_RUNTIME": str(release_a)}), TestClient(local_app()) as client:
            consent = install_for(client)
            with patch.object(runtime_activation, "load_training_setup", side_effect=fail_only_b_post_switch):
                result = client.post(f"{BASE}/activate", json=consent).json()
            self.assertEqual((result["activation"], result["activation_reason"]), ("failed", "post_switch_rolled_back"))

        self.assertEqual((os.readlink(active), active.lstat().st_ino), before)
        opened = []

        def serve(app, *, host, port, on_ready):
            with TestClient(app) as client:
                opened.append(client.get("/api/training/options").json()["recipes"])
                self.assertTrue(client.get("/api/health").json()["status"] == "ok")
            return 0

        # Use the normal start command with A's original independent pin, without explicitly overriding --runtime.
        self.assertEqual(cli.main(["start"], environ=self.config, stdout=io.StringIO(), serve=serve), 0)
        self.assertTrue(opened[0])
        self.assertEqual(read_runtime_config(self.config, self.data).active_runtime().path, release_a)

    def test_managed_startup_rechecks_an_initially_absent_pointer_under_the_lock(self):
        with patch.dict(os.environ, self.config):
            stale_app = local_app()  # No pointer at initial lookup; controller has not taken the data lock yet.
            first_app = local_app()
        with TestClient(first_app) as client:
            proposal = client.get(BASE).json()
            consent = {key: proposal[key] for key in ("confirmation_id", "plan_digest", "bundle_digest", "descriptor_sha256")}
            response = client.post(f"{BASE}/install", json={**consent, "confirmed": True, "operation": "install"})
            self.assertEqual(response.status_code, 200, response.text)
            self.wait_installed(client, proposal)
            response = client.post(f"{BASE}/activate", json={**consent, "confirmed": True, "operation": "activate"})
            self.assertEqual(response.json()["activation"], "active")
        with self.assertRaisesRegex(RuntimeConfigError, "changed while the controller was starting"):
            with TestClient(stale_app):
                self.fail("A stale CPU-only setup must not start after a managed activation")
        self.assertEqual(read_runtime_config(self.config, self.data).active_runtime().path.name, RELEASE_NAME)

    def test_default_off_even_if_managed_state_exists(self):
        self.data.mkdir()
        (self.data / "runtime-apply").mkdir(mode=0o700)
        with patch.dict(os.environ, {**self.config, APPLY_CONFIG_ENV: "", DESCRIPTOR_PIN_ENV: ""}):
            app = local_app()
        with TestClient(app) as client:
            self.assertEqual(client.get(BASE).status_code, 404)
