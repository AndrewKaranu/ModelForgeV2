"""Browser enrollment with a disposable profile store and a fake SSH exchange."""

import asyncio
import base64
import json
import os
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase, skipUnless
from unittest.mock import patch

from starlette.requests import Request

from local_client import TestClient
from test_ssh_enrollment import public_key

from modelforge import ssh_enrollment, ssh_enrollment_api, ssh_worker
from modelforge.api import create_app
from modelforge.compute_inventory import ComputeInventoryService


URL = "/api/compute/ssh-workers/enrollment"
WORKER_ID = "Test-Worker"
HOST = "worker.example"
USER = "dedicated-test-user"
ORIGIN = "http://127.0.0.1:8000"


def fingerprint(key):
    digest = sha256(base64.b64decode(key.split()[-1])).digest()
    return "SHA256:" + base64.b64encode(digest).decode().rstrip("=")


@skipUnless(os.name == "posix", "SSH enrollment requires POSIX")
class EnrollmentRouteTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.data = self.root / "data"
        self.profile = self.data / "ssh-workers" / "test-worker.json"
        self.identity = self.root / "dedicated-test-key"
        self.identity.write_text("fake-private-key-material")
        self.identity.chmod(0o600)
        self.pin_file = self.root / "test-known-hosts"
        key = public_key(bytes(range(32)))
        self.pin = b"[worker.example]:2222 " + key + b"\n"
        self.pin_file.write_bytes(self.pin)
        self.fingerprint = fingerprint(key)
        self.target = {"host": HOST, "port": 2222, "user": USER,
                       "identity_file": str(self.identity), "known_hosts": str(self.pin_file)}
        self.config = json.dumps({WORKER_ID: self.target})
        self.secrets = (HOST, USER, self.fingerprint, str(self.root), key.decode(), "private transport error")
        self.time = 100.0
        self.enterContext(patch.object(ssh_enrollment_api, "monotonic", lambda: self.time))
        self.exchange = self.enterContext(patch.object(ssh_worker, "_exchange", side_effect=self.handshake))
        self.snapshot = self.enterContext(patch.object(ssh_enrollment, "_pin_snapshot", wraps=ssh_enrollment._pin_snapshot))
        self.enterContext(patch("subprocess.Popen", side_effect=AssertionError("Started a process")))
        self.client = self.enterContext(TestClient(self.app(self.config)))

    def app(self, config):
        compute = ComputeInventoryService(self.data, SimpleNamespace(available=False))
        return create_app(compute=compute, ssh_enrollment_config=config)

    def options(self):
        response = self.client.get(URL)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        self.redacted(response)
        self.assertEqual(response.json()["worker_ids"], [WORKER_ID])
        return response.json()

    def confirmation(self):
        return {"worker_id": WORKER_ID, "fingerprint": self.fingerprint, "confirmed": True,
                "confirmation_token": self.options()["confirmation_token"]}

    def redacted(self, response):
        for secret in self.secrets:
            self.assertNotIn(secret, response.text)
        self.assertLess(len(response.content), 512)

    def handshake(self, argv, frame, timeout):
        self.assertFalse(self.profile.exists())
        self.assertEqual(argv[-2:], [HOST, "modelforge-agent"])
        self.assertIn("-oStrictHostKeyChecking=yes", argv)
        self.assertIn(f'-oIdentityFile="{self.identity}"', argv)
        self.assertEqual(timeout, 5)
        pin_arg = next(arg for arg in argv if arg.startswith('-oUserKnownHostsFile="'))
        snapshot = Path(pin_arg.removeprefix('-oUserKnownHostsFile="').removesuffix('"'))
        self.assertNotEqual(snapshot, self.pin_file)
        self.assertEqual(snapshot.read_bytes(), self.pin)
        # Replacing the source pin after the check cannot change what is verified or saved.
        self.pin_file.write_bytes(b"[worker.example]:2222 " + public_key(b"x" * 32) + b"\n")
        self.assertEqual(snapshot.read_bytes(), self.pin)
        fields = ssh_worker._decode(frame)
        self.assertEqual(fields, {"operation": "handshake", "version": 1, "host_id": WORKER_ID})
        return ssh_worker._encode(fields | {"agent_version": version("modelforge"), "capabilities": ["probe", "request_stop"]})

    def test_explicit_matching_confirmation_publishes_once_with_the_exact_pin(self):
        confirmation = self.confirmation()
        self.exchange.assert_not_called()
        response = self.client.post(URL, json=confirmation, headers={"Origin": ORIGIN, "Sec-Fetch-Site": "same-origin"})
        self.assertEqual((response.status_code, response.json()), (201, {"code": "enrolled"}))
        saved = self.profile.read_bytes()
        self.assertEqual(json.loads(saved)["host_key_pin"], self.pin.decode())
        self.assertEqual(json.loads(saved)["identity_file"], str(self.identity))
        self.assertEqual(self.profile.stat().st_mode & 0o777, 0o600)
        self.redacted(self.client.get("/api/compute/ssh-workers"))

        self.time += 6
        replay = self.client.post(URL, json=confirmation)
        self.assertEqual((replay.status_code, replay.json()["code"]), (409, "confirmation_expired"))
        duplicate = self.client.post(URL, json=self.confirmation())
        self.assertEqual((duplicate.status_code, duplicate.json()["code"]), (409, "profile_exists"))
        self.assertEqual(self.profile.read_bytes(), saved)
        self.exchange.assert_called_once()

    def test_fingerprint_mismatch_refuses_before_snapshot_or_contact_and_consumes_confirmation(self):
        confirmation = self.confirmation() | {"fingerprint": fingerprint(public_key(b"x" * 32))}
        response = self.client.post(URL, json=confirmation)
        self.assertEqual((response.status_code, response.json()["code"]), (422, "fingerprint_mismatch"))
        self.redacted(response)
        self.assertFalse(self.data.exists())
        self.snapshot.assert_not_called()
        self.exchange.assert_not_called()
        self.time += 6
        self.assertEqual(self.client.post(URL, json=confirmation).json()["code"], "confirmation_expired")

    def test_failed_handshakes_are_redacted_and_leave_no_profile_or_reusable_confirmation(self):
        for failure, code in ((ssh_worker.SshUnavailable, "verification_failed"),
                              (ssh_worker.SshIdentityError, "verification_failed"), (ssh_worker.SshTimedOut, "timed_out")):
            with self.subTest(code=code):
                confirmation = self.confirmation()
                self.exchange.side_effect = failure(f"private transport error {self.secrets}")
                response = self.client.post(URL, json=confirmation)
                self.assertEqual(response.json()["code"], code)
                self.redacted(response)
                self.assertFalse(self.data.exists())
                too_soon = self.client.post(URL, json=self.confirmation())
                self.assertEqual((too_soon.status_code, too_soon.headers["Retry-After"]), (429, "5"))
                self.time += 5
                self.assertEqual(self.client.post(URL, json=confirmation).json()["code"], "confirmation_expired")
        self.assertEqual(self.exchange.call_count, 3)

    def test_refuses_invalid_request_shapes_before_any_writes_or_contact(self):
        confirmation = self.confirmation()
        payloads = [confirmation | {field: "/private/spoofed"} for field in
                    ("host", "port", "user", "identity_file", "known_hosts", "options", "command", "secret")]
        payloads.extend(confirmation | {"confirmed": value} for value in (False, 1, "true", None))
        payloads.extend([confirmation | {"worker_id": "Other"}, confirmation | {"fingerprint": "mistyped"}, {}])
        responses = [self.client.post(URL, json=body) for body in payloads]
        responses.extend((
            self.client.post(URL + "?option=private", json=confirmation),
            self.client.post(URL, json=confirmation, headers={"Transfer-Encoding": "chunked"}),
            self.client.post(URL, content=json.dumps(confirmation)),
            self.client.post(URL, content=b" " * 1025, headers={"Content-Type": "application/json"}),
            self.client.post(URL, content=json.dumps(confirmation)[:-1] + ',"confirmed":true}',
                             headers={"Content-Type": "application/json"}),
        ))
        for refused in responses:
            self.assertEqual((refused.status_code, refused.json()["code"]), (422, "invalid_request"))
            self.assertNotIn("/private/spoofed", refused.text)
            self.redacted(refused)
        self.assertFalse(self.data.exists())
        self.snapshot.assert_not_called()
        self.exchange.assert_not_called()
        self.assertEqual(self.options()["confirmation_token"], confirmation["confirmation_token"])

    def test_local_origin_guard_precedes_enrollment(self):
        confirmation = self.confirmation()
        for headers, status in (({"Host": "evil.example"}, 400), ({"Origin": "http://127.0.0.1:8001"}, 403),
                                ({"Origin": "null"}, 403), ({"Sec-Fetch-Site": "cross-site"}, 403)):
            responses = [self.client.post(URL, json=confirmation, headers=headers)]
            # Fetch-site alone gates mutations; Host and Origin gate both methods.
            if "Sec-Fetch-Site" not in headers:
                responses.append(self.client.get(URL, headers=headers))
            for response in responses:
                self.assertEqual(response.status_code, status)
                self.redacted(response)
        self.assertFalse(self.data.exists())
        self.exchange.assert_not_called()
        self.assertEqual(self.options()["confirmation_token"], confirmation["confirmation_token"])

    def test_configuration_is_opt_in_and_fails_closed(self):
        confirmation = self.confirmation()
        for raw, state in ((None, "disabled"), ("{}", "disabled"), ("bad JSON", "unavailable"),
                           (json.dumps({"local": self.target}), "unavailable"),
                           (json.dumps({"invalid/worker": self.target}), "unavailable"),
                           (json.dumps({"x" * 129: self.target}), "unavailable"),
                           (json.dumps({WORKER_ID: self.target, WORKER_ID.lower(): self.target}), "unavailable"),
                           (json.dumps({WORKER_ID: self.target | {"options": "invalid"}}), "unavailable")):
            with self.subTest(state=state, raw=raw), TestClient(self.app(raw)) as client:
                self.assertEqual(client.get(URL).json(), {"state": state, "worker_ids": [], "confirmation_token": None})
                self.assertEqual(client.post(URL, json=confirmation).status_code, 503)
        self.assertFalse(self.data.exists())
        self.exchange.assert_not_called()

    def test_concurrent_post_is_refused_and_never_queued(self):
        entered, release = Event(), Event()

        def blocked(*args):
            entered.set()
            self.assertTrue(release.wait(5))
            return self.handshake(*args)

        confirmation = self.confirmation()
        self.exchange.side_effect = blocked
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(self.client.post, URL, json=confirmation)
            try:
                self.assertTrue(entered.wait(5))
                response = self.client.post(URL, json=self.confirmation())
                self.assertEqual((response.status_code, response.json()["code"]), (409, "enrollment_busy"))
                self.assertFalse(self.data.exists())
            finally:
                release.set()
            self.assertEqual(first.result(timeout=5).status_code, 201)
        self.exchange.assert_called_once()


class EnrollmentBodyTests(IsolatedAsyncioTestCase):
    async def test_stream_checks_actual_size_and_times_out_on_a_stalled_body(self):
        scope = {"type": "http", "query_string": b"", "headers": [
            (b"content-length", b"1"), (b"content-type", b"application/json"),
        ]}

        async def overlong():
            return {"type": "http.request", "body": b"xx", "more_body": True}

        async def stalled():
            await asyncio.Event().wait()

        self.assertIsNone(await ssh_enrollment_api._read_confirmation(Request(scope, overlong)))
        with patch.object(ssh_enrollment_api, "_BODY_SECONDS", 0):
            self.assertIsNone(await ssh_enrollment_api._read_confirmation(Request(scope, stalled)))
