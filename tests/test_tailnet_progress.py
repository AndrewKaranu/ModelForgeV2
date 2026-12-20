"""Serve boundary tests use a fake local CLI and a real loopback viewer. No tailnet changes."""
import http.client
import io
import unittest
from unittest.mock import patch

from modelforge import tailnet_progress as share
from modelforge.cli import main

STATUS = {"BackendState": "Running", "Self": {"DNSName": "gpu.example.ts.net.", "UserID": 1},
          "User": {"1": {"LoginName": "operator@example.com"}}}
RUN = "1" * 32
ATTEMPT = "2" * 32


def fixture(port, path):
    if path == "/api/runs?limit=8":
        return {"runs": [{"run_id": RUN, "attempt_id": ATTEMPT, "last_sequence": 33, "kind": "sft",
                          "state": "running", "request": "DO-NOT-EXPOSE", "error": "private"}]}
    assert path == f"/api/runs/{RUN}/events?after=13&limit=20"
    return {"events": [{"attempt_id": ATTEMPT, "payload": {"type": "metric", "step": 71, "log": "DO-NOT-EXPOSE"}}]}


class TailnetTests(unittest.TestCase):
    def test_identity_fails_closed(self):
        self.assertEqual(share.identity(STATUS), ("gpu.example.ts.net", "operator@example.com"))
        for bad in [dict(STATUS, BackendState="Stopped"), dict(STATUS, User={}),
                    dict(STATUS, Self=dict(STATUS["Self"], DNSName="unrelated.example")),
                    dict(STATUS, Self=dict(STATUS["Self"], Tags=["tag:gpu"]))]:
            with self.assertRaises(share.Unavailable):
                share.identity(bad)

    def test_foreground_dashboard(self):
        def fake_serve(argv, **kwargs):
            self.assertEqual(argv[:3], ["/test/tailscale", "serve", "--https=8443"])
            target = argv[3].removeprefix("http://127.0.0.1:")
            self.assertTrue(target.isdecimal())
            def visit(method="GET", path="/", host="gpu.example.ts.net:8443", login="operator@example.com", origin=None):
                conn = http.client.HTTPConnection("127.0.0.1", int(target), timeout=3)
                hdr = {"Host": host}
                if login: hdr["Tailscale-User-Login"] = login
                if origin: hdr["Origin"] = origin
                conn.request(method, path, headers=hdr)
                res = conn.getresponse(); body = res.read().decode()
                conn.close()
                return res.status, body
            status, html = visit()
            self.assertEqual(status, 200)
            self.assertIn("running", html)
            self.assertIn(">71<", html)
            self.assertNotIn("DO-NOT-EXPOSE", html)
            self.assertEqual(visit(login=None)[0], 403)
            self.assertEqual(visit(login="stranger")[0], 403)
            self.assertEqual(visit(origin="https://unrelated.example")[0], 403)
            self.assertEqual(visit(host="other.example.ts.net:8443")[0], 403)
            self.assertEqual(visit(path="/api/runs")[0], 404)
            self.assertEqual(visit(method="POST")[0], 501)
            return 0
        with patch.object(share.shutil, "which", return_value="/test/tailscale"), patch.object(
            share, "cli_json", side_effect=[STATUS, {}]
        ), patch.object(share, "read_local", side_effect=fixture), patch.object(share.subprocess, "call", side_effect=fake_serve):
            self.assertEqual(main(["share", "--port", "8990"], stdout=io.StringIO(), stderr=io.StringIO()), 0)

    def test_does_not_touch_existing_shares_or_unfamiliar_status(self):
        for current in [{"TCP": {"443": {}}}, {"AllowFunnel": {"host:443": True}}, []]:
            err = io.StringIO()
            with patch.object(share.shutil, "which", return_value="/test/tailscale"), patch.object(
                share, "cli_json", side_effect=[STATUS, current]
            ), patch.object(share.subprocess, "call") as mutation:
                self.assertEqual(main(["share"], stdout=io.StringIO(), stderr=err), 1)
                mutation.assert_not_called()
                self.assertIn("not changed", err.getvalue())

    def test_disconnected_host_and_unavailable_controller(self):
        for exe, expected in [(None, "No native"), ("/test/tailscale", "controller")]:
            err = io.StringIO()
            with patch.object(share.shutil, "which", return_value=exe), patch.object(
                share, "cli_json", side_effect=[STATUS, {}]
            ), patch.object(share, "read_local", side_effect=ConnectionRefusedError), patch.object(share.subprocess, "call") as mutation:
                self.assertEqual(main(["share"], stdout=io.StringIO(), stderr=err), 1)
                mutation.assert_not_called()
                self.assertIn(expected, err.getvalue())
