"""Foreground, read-only progress viewer; never proxies the controller or accepts a redirect."""
import http.client
import json
import os
import re
import signal
import shutil
import subprocess
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from typing import get_args

from .training_contracts import RunKind, RunState

_HOST = re.compile(r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.){2,}ts\.net")
_ID = re.compile(r"[0-9a-f]{32}")
_LIMIT = 2 << 20


class Unavailable(Exception):
    pass


def read_local(port, path):
    # HTTPConnection, not urllib: no proxy environment, cookies, redirects or arbitrary destination.
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        conn.request("GET", path)
        res = conn.getresponse()
        if res.status != 200 or res.headers.get_content_type() != "application/json":
            raise Unavailable("ModelForge did not return the expected API response.")
        body = res.read(_LIMIT + 1)
        if len(body) > _LIMIT:
            raise Unavailable("Progress response exceeded the local read limit.")
        return json.loads(body)
    finally:
        conn.close()


def rows(port):
    data = read_local(port, "/api/runs?limit=8")
    if not isinstance(data, dict) or not isinstance(data.get("runs"), list):
        raise Unavailable("ModelForge run listing unavailable.")
    out = []
    for run in data["runs"][:8]:
        rid, attempt = run["run_id"], run["attempt_id"]
        kind, state = run["kind"], run["state"]
        if not _ID.fullmatch(rid) or not _ID.fullmatch(attempt) or kind not in get_args(RunKind) or state not in get_args(RunState):
            continue
        step = "—"
        seq = run["last_sequence"]
        if kind == "sft" and type(seq) is int and seq > 0:
            # Never copy event text, request configuration, names, prompts, paths, artifact links or error detail.
            events = read_local(port, f"/api/runs/{rid}/events?after={max(0, seq-20)}&limit=20")
            for event in events["events"][:20]:
                metric = event["payload"]
                if event["attempt_id"] == attempt and metric["type"] == "metric" and type(metric.get("step")) is int and 0 <= metric["step"] <= 2**53:
                    step = str(metric["step"])
        out.append(f"<tr><td>{rid[:8]}</td><td>{kind}</td><td>{state}</td><td>{step}</td></tr>")
    return "".join(out) or '<tr><td colspan="4">No recent runs.</td></tr>'


def handler(dns, login, port):
    class Viewer(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(3)

        def log_message(self, *args):
            pass  # no access logs or identity-bearing headers

        def reply(self, status, body):
            payload = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            # Serve keeps Host for TCP backends and replaces its identity headers. Funnel has no user identity.
            if (self.headers.get_all("Host") != [dns + ":8443"]
                    or self.headers.get_all("Tailscale-User-Login") != [login]
                    or self.headers.get_all("Origin") not in (None, ["https://" + dns + ":8443"])):
                return self.reply(403, "Private progress view: access denied.")
            if self.path != "/":
                return self.reply(404, "Not found.")
            try:
                content = rows(port)
            except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, Unavailable):
                return self.reply(503, "Progress unavailable. Check the local ModelForge controller and refresh.")
            return self.reply(200, '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><meta http-equiv="refresh" content="10"><title>ModelForge progress</title><h1>ModelForge progress</h1><p>Read only. Latest eight runs; refreshes every 10 seconds. A dash means no recent step was reported.</p><table><thead><tr><th>Run</th><th>Type</th><th>State</th><th>Recent step</th></tr></thead><tbody>' + content + "</tbody></table></html>")
    return Viewer


def cli_json(exe, args):
    r = subprocess.run([exe, *args], check=False, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                       stderr=subprocess.DEVNULL, timeout=6)
    if r.returncode or len(r.stdout) > _LIMIT:
        raise Unavailable("Cannot read Tailscale status. Check that the local daemon is running and you are signed in.")
    return json.loads(r.stdout)


def identity(status):
    if not isinstance(status, dict) or status.get("BackendState") != "Running":
        raise Unavailable("Sign in to Tailscale on this host first.")
    me = status.get("Self") or {}
    dns = str(me.get("DNSName", "")).removesuffix(".").lower()
    user = (status.get("User") or {}).get(str(me.get("UserID"))) or {}
    login = user.get("LoginName")
    if not _HOST.fullmatch(dns) or len(dns) > 253 or me.get("Tags") or not isinstance(login, str) or not re.fullmatch(r"[!-~]{1,254}", login):
        raise Unavailable("A signed-in user-owned Tailscale node with a ts.net DNS name is required; tagged nodes are unsupported.")
    return dns, login


@contextmanager
def termination():
    """On normal shutdown and terminal hangup, unwind the session instead of orphaning Serve."""
    def interrupt(*_):
        raise KeyboardInterrupt
    previous = {}
    try:
        for name in ("SIGTERM", "SIGHUP"):
            sig = getattr(signal, name, None)
            if sig is not None:
                previous[sig] = signal.signal(sig, interrupt)
        yield
    finally:
        for sig, original in previous.items():
            signal.signal(sig, original)


def foreground(exe, viewer):
    # If the helper is abruptly killed, keep the port reserved by the Serve child itself:
    # no other process can acquire its backend address while that forwarding session lives.
    sock = viewer.socket
    options = {}
    if os.name == "nt":
        startup = subprocess.STARTUPINFO()
        startup.lpAttributeList = {"handle_list": [sock.fileno()]}
        options["startupinfo"] = startup
    else:
        options["pass_fds"] = (sock.fileno(),)
    sock.set_inheritable(True)
    try:
        with termination():
            return subprocess.call([exe, "serve", "--https=8443", f"http://127.0.0.1:{viewer.server_port}"],
                                   stdin=subprocess.DEVNULL, **options)
    finally:
        sock.set_inheritable(False)


def run(port, out, err):
    # Do not fall through to Windows interop from WSL: 127.0.0.1 would name a different network context.
    exe = shutil.which("tailscale")
    if not exe or (os.name != "nt" and exe.lower().endswith(".exe")):
        print("No native Tailscale CLI here. Run this command where both the daemon and the controller loopback port are reachable. For Windows-hosted Tailscale and WSL, use Windows Python with ModelForge installed, or use the SSH tunnel in Settings.", file=err)
        return 1
    try:
        dns, login = identity(cli_json(exe, ["status", "--json"]))
        config = cli_json(exe, ["serve", "status", "--json"])
        if config not in (None, {}):
            raise Unavailable("Tailscale already has a Serve/Funnel configuration, or its status is unfamiliar. It was not changed. Use the SSH tunnel in Settings instead.")
        rows(port)  # successful health and shape check before any Serve request
        with HTTPServer(("127.0.0.1", 0), handler(dns, login, port)) as viewer:
            thread = Thread(target=viewer.serve_forever, daemon=True)
            thread.start()
            try:
                print("Starting a read-only viewer for your Tailscale account. Open the HTTPS address printed by Serve once it is ready. Ctrl+C stops this foreground share; the controller keeps running.", file=out, flush=True)
                # Foreground Serve owns its transient session; no --bg, reset, sudo, Funnel or shell.
                code = foreground(exe, viewer)
                if code:
                    raise Unavailable("Serve did not start or stopped with an error. Check Tailscale permissions, HTTPS availability and port 8443. No automatic escalation or reset.")
            finally:
                viewer.shutdown()
                thread.join()
    except KeyboardInterrupt:
        return 0
    except (OSError, http.client.HTTPException, ValueError, TypeError, KeyError, subprocess.TimeoutExpired, Unavailable) as exc:
        print(str(exc) if isinstance(exc, Unavailable) else "Could not read the local controller or Tailscale status. Check the port, runtime and signed-in daemon.", file=err)
        return 1
    return 0
