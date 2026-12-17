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
from modelforge import cli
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
        receipt = root / "releases" / RELEASE_NAME / "sft_stage.py"
        receipt.write_bytes(b"damaged")
        with self.assertRaisesRegex(RuntimeConfigError, "could not be verified"):
            read_runtime_config(self.config, self.data).active_runtime()

    def test_default_off_even_if_managed_state_exists(self):
        self.data.mkdir()
        (self.data / "runtime-apply").mkdir(mode=0o700)
        with patch.dict(os.environ, {**self.config, APPLY_CONFIG_ENV: "", DESCRIPTOR_PIN_ENV: ""}):
            app = local_app()
        with TestClient(app) as client:
            self.assertEqual(client.get(BASE).status_code, 404)
