"""The saved-worker Test connection route, with a fake recheck. Nothing here reads a real profile or contacts a host."""

import threading
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from local_client import TestClient

from modelforge import ssh_recheck, ssh_worker
from modelforge.api import create_app
from modelforge.compute_inventory import ComputeInventoryService
from modelforge.compute_workers import SshWorkerSummary
from modelforge.ssh_recheck import RECHECK_NOTICE, SshWorkerRecheck

NOT_CONFIGURED = SimpleNamespace(available=False, recipes={})
URL = "/api/compute/ssh-workers/worker-1/recheck"
SECRETS = ("secret-host.example", "secret-user", "/secret/key", "AAAAC3NzaC1lZDI1NTE5", "ssh-ed25519", "2222")
SUMMARY = SshWorkerSummary(worker_id="worker-1", protocol_version=1, agent_version="0.1.0", capabilities=("probe", "request_stop"))


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


class RecheckRouteTests(TestCase):
    def setUp(self):
        self.clock = Clock()
        self.calls = []
        self.outcome = SshWorkerRecheck("verified", SUMMARY)
        # Any real connection or process fails the test.
        self.enterContext(patch.object(ssh_worker, "_exchange", side_effect=AssertionError("Connected")))
        self.enterContext(patch("subprocess.Popen", side_effect=AssertionError("Started a process")))

    def recheck(self, data_dir, worker_id):
        self.calls.append((data_dir, worker_id))
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome

    def app(self, interval=5.0):
        service = ComputeInventoryService(
            Path("/scratch/data"), NOT_CONFIGURED, probe=lambda **_: (), recheck_interval=interval, clock=self.clock,
        )
        app = create_app(compute=service)
        app.state.ssh_recheck = self.recheck
        return app

    def post(self, client=None, url=URL, **kwargs):
        return (client or TestClient(self.app())).post(url, **kwargs)

    def test_a_verified_worker_returns_only_its_saved_summary_and_the_fixed_notice(self):
        response = self.post()
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["state"], "verified")
        self.assertEqual(body["worker_id"], "worker-1")
        self.assertEqual(body["worker"], {"worker_id": "worker-1", "protocol_version": 1, "agent_version": "0.1.0",
                                          "capabilities": ["probe", "request_stop"]})
        self.assertEqual(body["notice"], RECHECK_NOTICE)
        self.assertEqual(self.calls, [(Path("/scratch/data"), "worker-1")])

    def test_every_other_state_is_a_fixed_message_without_a_worker(self):
        for state in ("profile_unavailable", "verification_failed", "verification_changed", "timed_out"):
            with self.subTest(state=state):
                self.clock.now += 100
                self.outcome = SshWorkerRecheck(state, SUMMARY)  # A worker attached to a bad state is never shown.
                body = self.post().json()
                self.assertEqual(body["state"], state)
                self.assertIsNone(body["worker"])
                self.assertTrue(body["message"])

    def test_the_response_never_holds_profile_secrets_or_the_error_text(self):
        self.outcome = OSError("/secret/key secret-host.example secret-user")
        response = self.post()
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["code"], "inventory_unavailable")
        for secret in SECRETS:
            self.assertNotIn(secret, response.text)
        self.clock.now += 100
        self.outcome = SshWorkerRecheck("verified", SUMMARY)
        for secret in SECRETS:
            self.assertNotIn(secret, self.post().text)

    def test_the_route_is_one_post_with_only_the_id_in_the_path(self):
        client = TestClient(self.app())
        for method in ("get", "put", "patch", "delete"):
            self.assertEqual(getattr(client, method)(URL).status_code, 405, method)
        self.assertEqual(self.calls, [])
        operation = client.get("/openapi.json").json()["paths"]["/api/compute/ssh-workers/{worker_id}/recheck"]
        self.assertEqual(list(operation), ["post"])
        self.assertEqual([p["name"] for p in operation["post"]["parameters"]], ["worker_id"])
        self.assertNotIn("requestBody", operation["post"])

    def test_a_body_a_query_or_a_bad_id_is_refused_before_anything_runs(self):
        client = TestClient(self.app())
        refused = [
            client.post(URL, json={"host": "evil.example"}),
            client.post(URL, content=b"x"),
            client.post(URL + "?host=evil.example"),
            client.post(URL, headers={"Transfer-Encoding": "chunked"}),
            client.post("/api/compute/ssh-workers/bad.id/recheck"),
            client.post("/api/compute/ssh-workers/" + "a" * 129 + "/recheck"),
            client.post("/api/compute/ssh-workers/user@host/recheck"),
        ]
        for response in refused:
            self.assertEqual((response.status_code, response.json()["code"]), (422, "invalid_request"), response.request.url)
        self.assertEqual(self.calls, [])
        # Refusals don't use up the rate limit.
        self.assertEqual(client.post(URL).status_code, 200)

    def test_local_request_checks_apply_before_the_route(self):
        client = TestClient(self.app())
        for headers, status in (
            ({"Host": "rebind.example"}, 400), ({"Origin": "https://evil.example"}, 403), ({"Sec-Fetch-Site": "cross-site"}, 403),
        ):
            self.assertEqual(client.post(URL, headers=headers).status_code, status, headers)
        self.assertEqual(self.calls, [])

    def test_a_second_check_is_limited_after_the_first_with_retry_after_and_no_retry(self):
        client = TestClient(self.app())
        self.assertEqual(client.post(URL).status_code, 200)
        self.clock.now += 2
        early = client.post(URL)
        self.assertEqual(early.status_code, 429)
        self.assertEqual(early.headers["Retry-After"], "3")
        self.assertEqual(early.json(), {
            "code": "ssh_recheck_too_soon", "retry_after_seconds": 3, "message": "A worker was just checked. Try again in 3 seconds.",
        })
        # The limit is for the whole controller, not per worker.
        self.assertEqual(client.post("/api/compute/ssh-workers/worker-2/recheck").status_code, 429)
        self.assertEqual(len(self.calls), 1)
        self.clock.now += 3
        self.assertEqual(client.post(URL).status_code, 200)
        self.assertEqual(len(self.calls), 2)

    def test_a_failed_check_counts_for_the_limit_and_is_never_retried(self):
        client = TestClient(self.app())
        self.outcome = SshWorkerRecheck("verification_failed")
        self.assertEqual(client.post(URL).json()["state"], "verification_failed")
        self.assertEqual(client.post(URL).status_code, 429)
        self.outcome = OSError("boom")
        self.clock.now += 10
        self.assertEqual(client.post(URL).status_code, 503)
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(client.post(URL).status_code, 429)
        self.assertEqual(len(self.calls), 2)

    def test_one_check_at_a_time_and_a_busy_request_is_refused_not_queued(self):
        app = self.app()
        entered, release = threading.Event(), threading.Event()

        def slow(data_dir, worker_id):
            self.calls.append(worker_id)
            entered.set()
            self.assertTrue(release.wait(10))
            return SshWorkerRecheck("verified", SUMMARY)

        app.state.ssh_recheck = slow
        first = {}
        thread = threading.Thread(target=lambda: first.update(response=TestClient(app).post(URL)))
        thread.start()
        try:
            self.assertTrue(entered.wait(10))
            busy = TestClient(app).post("/api/compute/ssh-workers/worker-2/recheck")
            self.assertEqual((busy.status_code, busy.json()["code"]), (409, "ssh_recheck_running"))
            self.assertEqual(self.calls, ["worker-1"])
        finally:
            release.set()
            thread.join(10)
        self.assertEqual(first["response"].status_code, 200)

    def test_nothing_is_started_by_reading_and_the_route_is_not_in_the_list_route(self):
        client = TestClient(self.app())
        self.assertEqual(client.get("/api/compute/ssh-workers").status_code, 200)
        self.assertEqual(self.calls, [])
        source = Path(ssh_recheck.__file__).read_text()
        for name in ("subprocess", "os.system", "write_new", "os.rename", "os.unlink"):
            self.assertNotIn(name, source)
