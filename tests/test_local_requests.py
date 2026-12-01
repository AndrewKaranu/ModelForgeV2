import asyncio
import json
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from local_client import TestClient
from run_controls import confirmed

from modelforge.api import create_app, local_app
from modelforge.job_ledger import CpuJobRequest
from modelforge.local_requests import LocalRequestMiddleware


HOST = "127.0.0.1:8000"
ORIGIN = f"http://{HOST}"
MIXED = Path(__file__).resolve().parents[1] / "docs/tasks/fixtures/mf-001b-mixed-conversations.jsonl"
ACCEPTED_HOSTS = (
    "127.0.0.1", "localhost", "[::1]", "127.0.0.1:8000", "localhost:8000", "[::1]:8000",
    "localhost:1", "127.0.0.1:65535", "[::1]:9443", "LocalHost:5173",
)
REFUSED_HOSTS = (
    # Names an attacker can point at loopback, including DNS rebinding and lookalikes
    "rebind.example", "rebind.example:8000", "localhost.evil.example", "127.0.0.1.evil.example:8000",
    "evil.localhost:8000", "evil-localhost", "localhostevil", "xn--localhost",
    # Other addresses, and other ways to write loopback
    "0.0.0.0:8000", "192.168.1.20:8000", "127.0.0.2", "127.1", "2130706433", "localhost.", "[::]", "::1",
    "::1:8000", "[0:0:0:0:0:0:0:1]", "[::ffff:127.0.0.1]", "[::1%lo0]",
    # Malformed values
    "", " ", "localhost:", "localhost:0", "localhost:08000", "localhost:65536", "localhost:99999",
    "localhost:+80", "localhost:80:80", "localhost:http", "localhost:8000@evil.example",
    "user@localhost", "http://localhost", "localhost/path", "localhost,evil.example",
    "localhost localhost", " localhost", "localhost\n", "[::1", "::1]", "[::1]8000",
)
FRAME_POLICY = "frame-ancestors 'none'"
DOCS_PATHS = ("/docs", "/docs/oauth2-redirect", "/redoc")
CROSS_SITE = {
    "another site": [("origin", "https://evil.example")],
    "another local port": [("origin", "http://127.0.0.1:3000"), ("sec-fetch-site", "same-site")],
    "the Vite page, without its proxy": [("origin", "http://127.0.0.1:5173")],
    "another loopback name": [("origin", "http://localhost:8000")],
    "another scheme": [("origin", f"https://{HOST}")],
    "a lookalike": [("origin", f"{ORIGIN}.evil.example")],
    "a path": [("origin", f"{ORIGIN}/")],
    "null": [("origin", "null")],
    "null, reported as same-origin": [("origin", "null"), ("sec-fetch-site", "same-origin")],
    "empty": [("origin", "")],
    "two origins": [("origin", ORIGIN), ("origin", "https://evil.example")],
    "a list of origins": [("origin", f"{ORIGIN} https://evil.example")],
    "the same origin, reported as cross-site": [("origin", ORIGIN), ("sec-fetch-site", "cross-site")],
    "no origin, cross-site": [("sec-fetch-site", "cross-site")],
    "no origin, same-site": [("sec-fetch-site", "same-site")],
    "no origin, unknown relationship": [("sec-fetch-site", "future-value")],
    "no origin, two relationships": [("sec-fetch-site", "same-origin"), ("sec-fetch-site", "cross-site")],
}


def send(app, headers, method="GET", path="/api/health", kind="http"):
    """Call the app with exact headers. Fails if the app reads the request body."""
    messages = []

    async def receive():
        raise AssertionError("The request body was read")

    async def collect(message):
        messages.append(message)

    scope = {
        "type": kind, "asgi": {"version": "3.0"}, "http_version": "1.1", "scheme": "http",
        "path": path, "raw_path": path.encode(), "root_path": "", "query_string": b"",
        "headers": [(name.encode(), value.encode("latin-1")) for name, value in headers],
        "client": ("127.0.0.1", 50000), "server": ("127.0.0.1", 8000),
        **({"method": method} if kind == "http" else {"subprotocols": []}),
    }
    asyncio.run(app(scope, receive, collect))
    return messages


class LocalRequestTests(TestCase):
    def assert_refused(self, messages, status, code):
        self.assertEqual(messages[0]["status"], status)
        policies = [value for name, value in messages[0]["headers"] if name == b"content-security-policy"]
        self.assertEqual(policies, [FRAME_POLICY.encode()])
        body = b"".join(message.get("body", b"") for message in messages[1:])
        refusal = json.loads(body)
        self.assertEqual(set(refusal), {"code", "message"})
        self.assertEqual(refusal["code"], code)
        for untrusted in (b"evil", b"rebind", b"3000"):
            self.assertNotIn(untrusted, body)
            self.assertNotIn(untrusted, repr(messages[0]["headers"]).encode())

    def test_only_loopback_hosts_are_accepted_on_any_port(self):
        app = create_app()
        for host in ACCEPTED_HOSTS:
            with self.subTest(accepted=host):
                self.assertEqual(send(app, [("host", host)])[0]["status"], 200)
        with self.assertNoLogs():
            for host in REFUSED_HOSTS:
                # With DNS rebinding, the browser considers the request same-origin.
                headers = [("host", host), ("origin", f"http://{host}"), ("sec-fetch-site", "same-origin")]
                for method in ("GET", "HEAD", "OPTIONS", "POST"):
                    with self.subTest(refused=host, method=method):
                        self.assert_refused(send(app, headers, method), 400, "invalid_host")
            for headers in ([], [("host", HOST)] * 2, [("host", HOST), ("host", "evil.example")]):
                with self.subTest(headers=headers):
                    self.assert_refused(send(app, headers), 400, "invalid_host")
            forwarded = [("host", "evil.example"), ("x-forwarded-host", HOST), ("forwarded", f"host={HOST}")]
            self.assert_refused(send(app, forwarded), 400, "invalid_host")

    def built_frontend(self):
        web_dist = Path(self.enterContext(TemporaryDirectory()))
        (web_dist / "index.html").write_text("<title>ModelForge</title>", encoding="utf-8")
        (web_dist / "assets").mkdir()
        (web_dist / "assets/app.js").write_text("export {};", encoding="utf-8")
        return web_dist

    def test_host_check_and_frame_policy_cover_every_path(self):
        static = {"/": 200, "/index.html": 200, "/assets/app.js": 200}
        common = {
            "/missing": 404, "/openapi.json": 200, "/api/health": 200, "/api/missing": 404,
            **dict.fromkeys(DOCS_PATHS, 404),
        }
        for web_dist, paths in ((None, common), (self.built_frontend(), {**static, **common})):
            app = create_app(web_dist)
            with TestClient(app) as client:
                for path, status in paths.items():
                    with self.subTest(path=path, built=web_dist is not None):
                        allowed = client.get(path, headers={"Sec-Fetch-Site": "none"})
                        self.assertEqual(allowed.status_code, status)
                        self.assertEqual(allowed.headers.get_list("content-security-policy"), [FRAME_POLICY])
                        self.assertNotIn("access-control-allow-origin", allowed.headers)
                        self.assert_refused(send(app, [("host", "rebind.example")], path=path), 400, "invalid_host")
                self.assertIn("/api/health", client.get("/openapi.json").json()["paths"])

    def test_frame_policy_covers_revalidated_pages_and_wrong_methods(self):
        with TestClient(create_app(self.built_frontend())) as client:
            # A browser adds this header to a copy it cached before the policy existed.
            revalidated = client.get("/", headers={"If-None-Match": client.get("/").headers["etag"]})
            for response, status in (
                (revalidated, 304), (client.head("/"), 200), (client.post("/api/health"), 405),
            ):
                with self.subTest(status=status):
                    self.assertEqual(response.status_code, status)
                    self.assertEqual(response.headers.get_list("content-security-policy"), [FRAME_POLICY])

    def test_frame_policy_keeps_streaming_and_other_policies(self):
        app = FastAPI()
        app.add_middleware(LocalRequestMiddleware)

        @app.get("/stream")
        def stream():
            return StreamingResponse(iter([b"first", b"second"]), headers={"Content-Security-Policy": "sandbox"})

        with TestClient(app) as client:
            response = client.get("/stream")
            self.assertEqual(response.content, b"firstsecond")
            self.assertEqual(response.headers.get_list("content-security-policy"), ["sandbox", FRAME_POLICY])

        # Each chunk is sent on its own, not held until the response ends.
        sent = []

        async def streaming(scope, receive, send):
            await send({"type": "http.response.start", "status": 200})
            for chunk in (b"first", b"second"):
                await send({"type": "http.response.body", "body": chunk, "more_body": True})
                self.assertEqual(sent[-1]["body"], chunk)

        async def collect(message):
            sent.append(message)

        scope = {"type": "http", "method": "GET", "headers": [(b"host", HOST.encode())]}
        asyncio.run(LocalRequestMiddleware(streaming)(scope, None, collect))
        self.assertEqual(sent[0]["headers"], [(b"content-security-policy", FRAME_POLICY.encode())])

    def test_reads_refuse_other_origins_but_allow_links(self):
        app = create_app()
        for name, headers in CROSS_SITE.items():
            messages = send(app, [("host", HOST), *headers])
            with self.subTest(name):
                if headers[0][0] == "origin" and headers != CROSS_SITE["the same origin, reported as cross-site"]:
                    self.assert_refused(messages, 403, "cross_origin_request")
                else:
                    self.assertEqual(messages[0]["status"], 200)
        preflight = [("host", HOST), ("origin", "http://localhost:3000"), ("access-control-request-method", "POST")]
        self.assert_refused(send(app, preflight, "OPTIONS"), 403, "cross_origin_request")

    def test_every_write_route_refuses_cross_site_requests_without_changing_storage(self):
        directory = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"MODELFORGE_DATA_DIR": directory, "MODELFORGE_WEB_DIST": ""}))
        app = local_app()
        ledger = app.state.job_coordinator.ledger
        request = CpuJobRequest(kind="cpu_test", steps=2)
        claim_next = ledger.claim_next
        upload = {
            "files": {"file": (MIXED.name, MIXED.read_bytes(), "application/x-ndjson")},
            "data": {"format_hint": "auto"},
        }
        same_origin = {"Host": HOST, "Origin": ORIGIN, "Sec-Fetch-Site": "same-origin"}

        def snapshot():
            """Return the rows in every database, plus all other stored files."""
            rows, files = {}, set()
            for path in Path(directory).rglob("*"):
                if path.suffix == ".sqlite3":
                    with closing(sqlite3.connect(path)) as database:
                        rows[path.name] = list(database.iterdump())
                elif path.is_file() and ".sqlite3-" not in path.name:
                    files.add(path)
            self.assertEqual(set(rows), {"datasets.sqlite3", "runs.sqlite3"})
            return rows, files

        # Keep the queued run from starting while storage is compared.
        with patch.object(ledger, "claim_next", return_value=None), TestClient(app) as client:
            interrupted = ledger.submit(request, "interrupted")
            claim_next()
            ledger.interrupt_active()
            queued = ledger.submit(request, "queued")

            started = client.post("/api/datasets/imports", headers=same_origin, **upload)
            self.assertEqual(started.status_code, 202, started.text)
            self.assertEqual(started.headers.get_list("content-security-policy"), [FRAME_POLICY])
            route = f"/api/datasets/imports/{started.json()['import_id']}"
            deadline = time.monotonic() + 5
            while client.get(route).json()["state"] == "validating" and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(client.get(route).json()["state"], "ready")
            for path, status in (
                (f"{route}/rejections", 200), ("/api/runs/missing", 404), ("/api/runs?limit=invalid", 422),
            ):
                with self.subTest(path=path):
                    response = client.get(path)
                    self.assertEqual(response.status_code, status, response.text)
                    self.assertTrue(response.content)
                    self.assertEqual(response.headers.get_list("content-security-policy"), [FRAME_POLICY])

            requests = {
                "startDatasetImport": ("/api/datasets/imports", upload),
                "publishDatasetImport": (f"{route}/publish", {
                    "json": {"name": "Returns", "allow_excluded_rows": True}, "headers": {"Idempotency-Key": "publish"},
                }),
                "submitRun": ("/api/runs", {"json": request.model_dump(), "headers": {"Idempotency-Key": "submit"}}),
                "cancelRun": (f"/api/runs/{queued.run_id}/cancel", {"json": confirmed(ledger, queued.run_id)}),
                "retryRun": (
                    f"/api/runs/{interrupted.run_id}/retry", {"json": confirmed(ledger, interrupted.run_id)},
                ),
            }
            writes = {
                operation["operationId"]: (method.upper(), path)
                for path, operations in app.openapi()["paths"].items()
                for method, operation in operations.items() if method not in {"get", "head", "options"}
            }
            self.assertLessEqual(set(requests), set(writes))

            before = snapshot()
            for operation, (method, template) in writes.items():
                path, arguments = requests.get(operation, (template, {}))
                built = client.build_request(method, path, **arguments)
                base = [(name.lower(), value) for name, value in built.headers.multi_items() if name.lower() != "host"]
                for name, headers in CROSS_SITE.items():
                    with self.subTest(operation, request=name), self.assertNoLogs():
                        messages = send(app, [("host", HOST), *base, *headers], method, path)
                        self.assert_refused(messages, 403, "cross_origin_request")
                with self.subTest(operation, request="DNS rebinding"):
                    rebound = [("host", "rebind.example"), ("origin", "http://rebind.example"), *base]
                    self.assert_refused(send(app, rebound, method, path), 400, "invalid_host")
            self.assertEqual(snapshot(), before)

            # The same requests change storage when the ModelForge page sends them.
            for operation, (path, arguments) in requests.items():
                with self.subTest(operation, request="same-origin"):
                    headers = {**same_origin, **arguments.get("headers", {})}
                    before = snapshot()
                    response = client.request(writes[operation][0], path, **{**arguments, "headers": headers})
                    self.assertIn(response.status_code, {200, 201, 202}, response.text)
                    self.assertNotEqual(snapshot(), before)

    def test_writes_accept_same_origin_pages_and_command_line_clients(self):
        app = FastAPI()
        app.add_middleware(LocalRequestMiddleware)
        calls = []
        for method in ("POST", "PUT", "PATCH", "DELETE"):
            app.add_api_route("/write", lambda: calls.append("write"), methods=[method])

        for host in ACCEPTED_HOSTS:
            headers = [("host", host), ("origin", f"http://{host.lower()}")]
            for extra in ([], [("sec-fetch-site", "same-origin")]):
                with self.subTest(host=host, extra=extra):
                    self.assertEqual(send(app, [*headers, *extra], "POST", "/write")[0]["status"], 200)
        for method in ("POST", "PUT", "PATCH", "DELETE"):
            with self.subTest(method=method):
                self.assertEqual(send(app, [("host", HOST)], method, "/write")[0]["status"], 200)
                started_by_user = [("host", HOST), ("sec-fetch-site", "none")]
                self.assertEqual(send(app, started_by_user, method, "/write")[0]["status"], 200)
                accepted = len(calls)
                for headers in CROSS_SITE.values():
                    self.assert_refused(
                        send(app, [("host", HOST), *headers], method, "/write"), 403, "cross_origin_request",
                    )
                self.assertEqual(len(calls), accepted)

    def test_websockets_use_the_write_rules(self):
        reached = []

        async def endpoint(scope, receive, send):
            reached.append(scope["type"])

        app = LocalRequestMiddleware(endpoint)
        refused = [[("host", "rebind.example")], *([("host", HOST), *headers] for headers in CROSS_SITE.values())]
        for headers in refused:
            with self.subTest(headers=headers):
                self.assertEqual(send(app, headers, kind="websocket"), [{"type": "websocket.close", "code": 1008}])
        self.assertEqual(reached, [])
        send(app, [("host", HOST), ("origin", ORIGIN)], kind="websocket")
        self.assertEqual(reached, ["websocket"])
