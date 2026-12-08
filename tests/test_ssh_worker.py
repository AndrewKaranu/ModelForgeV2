"""Exercise the SSH subprocess boundary and OpenSSH's offline config parser."""

import json
import os
import struct
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from modelforge.ssh_worker import (
    SshIdentityError,
    SshProtocolError,
    SshTimedOut,
    SshUnavailable,
    SshWorkerConfig,
    SshWorkerTransport,
    _exchange,
)


FAKE_SSH = """\
import json
import os
from pathlib import Path
import struct
import sys
import time

root = Path(__file__).parent
script = json.loads((root / "script.json").read_text())
(root / "pid").write_text(str(os.getpid()))
if script["read_request"]:
    length, = struct.unpack("!I", sys.stdin.buffer.read(4))
    request = json.loads(sys.stdin.buffer.read(length))
    capture = {"argv": sys.argv[1:], "request": request, "trailing": sys.stdin.buffer.read().hex(),
               "environment": sorted(os.environ)}
    (root / "capture.json").write_text(json.dumps(capture))
sys.stderr.buffer.write(script["stderr"].encode())
sys.stderr.buffer.flush()
response = bytes.fromhex(script["response"])
sys.stdout.buffer.write(response[:2])
sys.stdout.buffer.flush()
sys.stdout.buffer.write(response[2:])
sys.stdout.buffer.flush()
if script["close_stdout"]:
    os.close(1)
if script["stall"]:
    time.sleep(60)
sys.exit(script["exit_code"])
"""


def frame(payload: bytes, *, length: int | None = None) -> bytes:
    return struct.pack("!I", len(payload) if length is None else length) + payload


class OpenSshConfigTests(TestCase):
    def test_openssh_effective_config(self):
        if os.name != "posix":
            self.skipTest("SSH worker transport requires POSIX")
        config = SshWorkerConfig(
            host="192.0.2.1", user="training", port=2222, host_id="paired-host",
            # OpenSSH joins known-hosts entries with single spaces when dumping them.
            known_hosts=Path("/nonexistent/worker  pins"),
            identity_file=Path("/nonexistent/worker identity"),
        )
        argv = SshWorkerTransport(config)._argv()
        if not os.access(argv[0], os.X_OK):
            self.skipTest(f"OpenSSH is unavailable at {argv[0]}")

        # Check this before invoking -G so ambient Match exec rules cannot run.
        self.assertEqual(argv[1:3], ["-F", os.devnull])
        result = subprocess.run(
            [argv[0], "-G", *argv[1:]], stdin=subprocess.DEVNULL, capture_output=True,
            env={"LC_ALL": "C"}, text=True, timeout=5,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

        effective = defaultdict(list)
        for line in result.stdout.splitlines():
            option, _, value = line.partition(" ")
            effective[option].append({"true": "yes", "false": "no"}.get(value, value))
        expected = {
            "hostname": config.host,
            "user": config.user,
            "port": str(config.port),
            "userknownhostsfile": str(config.known_hosts),
            "globalknownhostsfile": "none",
            "stricthostkeychecking": "yes",
            "checkhostip": "no",
            "verifyhostkeydns": "no",
            "updatehostkeys": "no",
            "identityfile": str(config.identity_file),
            "certificatefile": "none",
            "identityagent": "none",
            "identitiesonly": "yes",
            "preferredauthentications": "publickey",
            "batchmode": "yes",
            "requesttty": "no",
            "forwardagent": "no",
            "forwardx11": "no",
            "clearallforwardings": "yes",
            "controlmaster": "no",
            "controlpersist": "no",
        }
        for option, value in expected.items():
            with self.subTest(option=option):
                self.assertEqual(effective.get(option), [value])
        for option in ("controlpath", "proxycommand", "proxyjump"):
            with self.subTest(option=option):
                self.assertIn(effective.get(option), (None, ["none"]))
        for option in ("localforward", "remoteforward", "dynamicforward", "sendenv"):
            self.assertNotIn(option, effective)


class SshWorkerTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        fake = self.root / "ssh"
        fake.write_text(f"#!{sys.executable}\n" + FAKE_SSH, encoding="utf-8")
        fake.chmod(0o700)
        self.enterContext(patch("modelforge.ssh_worker._SSH", str(fake)))
        self.config = SshWorkerConfig(
            host="worker.example", user="training", port=2222, host_id="paired-host",
            known_hosts=self.root / "worker pins", identity_file=self.root / "worker identity",
        )
        self.transport = SshWorkerTransport(self.config)
        self.envelope = {"version": 1, "operation": "probe", "host_id": "paired-host",
                         "attempt_id": "attempt-1", "fence": "fence-1"}
        self.handshake = {"version": 1, "operation": "handshake", "host_id": "paired-host"}

    def script(self, response=b"", **overrides):
        config = {
            "response": response.hex(), "read_request": True, "exit_code": 0,
            "stderr": "", "stall": False, "close_stdout": False,
        }
        (self.root / "script.json").write_text(json.dumps(config | overrides), encoding="utf-8")

    def response(self, **fields):
        return frame(json.dumps((self.envelope | {"state": "running"}) | fields).encode())

    def stop_response(self, ack=True, **fields):
        return frame(json.dumps(self.envelope | {"operation": "request_stop", "acknowledged": ack} | fields).encode())

    def handshake_response(self, **fields):
        response = self.handshake | {"agent_version": version("modelforge"), "capabilities": ["probe", "request_stop"]}
        return frame(json.dumps(response | fields).encode())

    def probe(self):
        return self.transport.probe("attempt-1", fence="fence-1")

    def stop(self):
        return self.transport.request_stop("attempt-1", fence="fence-1")

    def capture(self):
        return json.loads((self.root / "capture.json").read_text(encoding="utf-8"))

    def assert_reaped(self):
        pid = int((self.root / "pid").read_text(encoding="utf-8"))
        with self.assertRaises(ChildProcessError):
            os.waitpid(pid, os.WNOHANG)
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)

    def test_fixed_command_pinned_host_and_explicit_identity(self):
        self.script(self.response())
        with patch.dict(os.environ, {"SSH_AUTH_SOCK": "fake-agent", "SSH_ASKPASS": "fake-askpass",
                                     "OPENROUTER_API_KEY": "fake-token"}):
            self.assertEqual(self.probe(), "running")
        capture = self.capture()
        self.assertEqual(capture["argv"], [
            "-F", os.devnull, "-T",
            "-oBatchMode=yes", "-oStrictHostKeyChecking=yes", "-oGlobalKnownHostsFile=none",
            f'-oUserKnownHostsFile="{self.config.known_hosts}"', "-oCheckHostIP=no", "-oVerifyHostKeyDNS=no",
            "-oUpdateHostKeys=no",
            "-oPreferredAuthentications=publickey", "-oIdentitiesOnly=yes", "-oIdentityAgent=none",
            f'-oIdentityFile="{self.config.identity_file}"', "-oCertificateFile=none",
            "-oForwardAgent=no", "-oForwardX11=no", "-oClearAllForwardings=yes", "-oControlPath=none",
            "-l", "training", "-p", "2222", "--", "worker.example", "modelforge-agent",
        ])
        self.assertEqual(capture["request"], self.envelope)
        self.assertEqual(capture["trailing"], "")
        self.assertTrue({"SSH_AUTH_SOCK", "SSH_ASKPASS", "OPENROUTER_API_KEY"}.isdisjoint(capture["environment"]))
        self.assert_reaped()

        self.script(self.stop_response())
        self.assertIsNone(self.stop())
        self.assertEqual(self.capture()["request"], self.envelope | {"operation": "request_stop"})
        self.assertEqual(self.capture()["argv"], capture["argv"])

    def test_ipv6_is_a_single_destination_argument(self):
        self.transport = SshWorkerTransport(replace(self.config, host="2001:db8::1"))
        self.script(self.response())
        self.assertEqual(self.probe(), "running")
        self.assertEqual(self.capture()["argv"][-3:], ["--", "2001:db8::1", "modelforge-agent"])

    def test_handshake_accepts_one_verified_profile_for_the_configured_worker(self):
        self.script(self.handshake_response())
        with patch("modelforge.ssh_worker._exchange", wraps=_exchange) as exchange:
            profile = self.transport.verify_profile()
        exchange.assert_called_once()
        self.assertIs(profile.config, self.config)
        self.assertEqual(profile.host_id, self.config.host_id)
        self.assertEqual(profile.protocol_version, 1)
        self.assertEqual(profile.agent_version, version("modelforge"))
        self.assertEqual(profile.capabilities, ("probe", "request_stop"))
        self.assertEqual(self.capture()["request"], self.handshake)
        self.assertEqual(self.capture()["trailing"], "")
        self.assertEqual(self.capture()["argv"], self.transport._argv()[1:])
        self.assert_reaped()

    def test_handshake_refuses_incompatible_or_malformed_responses(self):
        good = self.handshake_response()
        cases = {
            "missing fields": frame(json.dumps(self.handshake).encode()),
            "truncated": good[:-1], "extra frame": good * 2,
            "duplicate field": frame(good[4:-1] + b', "capabilities": []}'),
            "boolean protocol": self.handshake_response(version=True),
            "future protocol": self.handshake_response(version=2),
            "wrong operation": self.handshake_response(operation="probe"),
            "incompatible version": self.handshake_response(agent_version="99.0"),
            "invalid version": self.handshake_response(agent_version=1),
            "missing capability": self.handshake_response(capabilities=["probe"]),
            "unknown capability": self.handshake_response(capabilities=["probe", "request_stop", "launch"]),
            "duplicate capability": self.handshake_response(capabilities=["probe", "probe"]),
            "invalid capabilities": self.handshake_response(capabilities="probe"),
            "extra field": self.handshake_response(attempt_id="attempt-1"),
        }
        for case, response in cases.items():
            with self.subTest(case=case):
                self.script(response)
                with self.assertRaises(SshProtocolError):
                    self.transport.verify_profile()
        self.script(self.handshake_response(host_id="different-host"))
        with self.assertRaises(SshIdentityError):
            self.transport.verify_profile()
        self.assert_reaped()

    def test_handshake_refuses_ssh_failure_even_after_a_valid_frame(self):
        for response in (b"", self.handshake_response()):
            with self.subTest(response=response):
                self.script(response, exit_code=1)
                with self.assertRaises(SshUnavailable):
                    self.transport.verify_profile()
                self.assert_reaped()

    def test_handshake_requires_local_package_version_before_connecting(self):
        with patch("modelforge.ssh_worker.version", side_effect=PackageNotFoundError("modelforge")):
            with self.assertRaisesRegex(SshUnavailable, "local ModelForge version"):
                self.transport.verify_profile()
        self.assertFalse((self.root / "pid").exists())

    def test_unsafe_configuration_and_attempt_tokens_are_rejected_before_spawn(self):
        bad_config = (
            {"host": "-oProxyCommand=bad"}, {"host": "user@host"}, {"host": "host; bad"},
            {"user": "-oBatchMode=no"}, {"port": 0}, {"host_id": ""},
            {"timeout": float("inf")}, {"timeout": 0}, {"timeout": 61},
            {"identity_file": Path("relative")}, {"identity_file": Path('/tmp/key" other')},
            {"known_hosts": Path("/tmp/${PINS}")}, {"known_hosts": Path("/tmp/%h")},
            {"known_hosts": Path("/tmp/pin\nother")},
        )
        for fields in bad_config:
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                replace(self.config, **fields)
        with self.assertRaises(ValueError):
            self.transport.probe("../attempt", fence="fence-1")
        with self.assertRaises(ValueError):
            self.transport.request_stop("attempt-1", fence="bad; fence")
        self.assertFalse((self.root / "pid").exists())

    def test_changed_agent_identity_refuses_probe_and_stop(self):
        self.script(self.response(host_id="different-host", state="exited"))
        with self.assertRaisesRegex(SshIdentityError, "did not match the pin"):
            self.probe()
        self.script(self.stop_response(host_id="different-host"))
        with self.assertRaises(SshIdentityError):
            self.stop()

    def test_malformed_or_truncated_frames_never_report_process_state(self):
        good = self.response()
        cases = {
            "empty": b"", "short prefix": good[:3], "short payload": good[:-1],
            "extra bytes": good + b"\n", "second frame": good * 2, "zero length": frame(b""),
            "large declared size": frame(b"{}", length=4097), "bad utf8": frame(b"\xff"),
            "bad JSON": frame(b"{"), "array": frame(b"[]"),
            "duplicate field": frame(good[4:-1] + b', "state": "exited"}'),
            "bad version": self.response(version=True), "future version": self.response(version=2),
            "wrong operation": self.response(operation="request_stop"), "wrong fence": self.response(fence="old"),
            "wrong attempt": self.response(attempt_id="other"), "unknown is unconfirmed": self.response(state="unknown"),
            "extra field": self.response(extra="data"),
        }
        for case, response in cases.items():
            with self.subTest(case=case):
                self.script(response)
                with self.assertRaises(SshProtocolError):
                    self.probe()
        self.script(self.stop_response()[:-1])
        with self.assertRaises(SshProtocolError):
            self.stop()

    def test_stop_requires_an_exact_ack_and_clean_exit(self):
        for ack in (False, 1, "true"):
            with self.subTest(ack=ack):
                self.script(self.stop_response(ack))
                with self.assertRaises(SshProtocolError):
                    self.stop()
        self.script(self.stop_response(), exit_code=255)
        with self.assertRaises(SshUnavailable):
            self.stop()
        self.assert_reaped()

    def test_probe_rejects_an_exited_frame_when_the_ssh_session_fails(self):
        self.script(self.response(state="exited"), exit_code=1)
        with self.assertRaises(SshUnavailable):
            self.probe()
        self.assert_reaped()

    def test_ssh_refusal_or_missing_binary_has_no_result_or_raw_diagnostic(self):
        self.script(exit_code=255, read_request=False, stderr="Host key verification failed. private-details")
        with self.assertRaisesRegex(SshUnavailable, "^SSH worker session failed$"):
            self.probe()
        self.assertFalse((self.root / "capture.json").exists())
        self.assert_reaped()
        with patch("modelforge.ssh_worker._SSH", str(self.root / "missing")):
            with self.assertRaisesRegex(SshUnavailable, "^SSH worker connection could not be opened$"):
                self.probe()

    def test_deadline_covers_stalled_response_and_exit_after_apparent_ack(self):
        self.transport = SshWorkerTransport(replace(self.config, timeout=0.75))
        cases = (
            (self.envelope, self.probe, b"", False),
            (self.envelope | {"operation": "request_stop"}, self.stop, self.stop_response(), True),
            (self.handshake, self.transport.verify_profile, self.handshake_response(), True),
        )
        for request, call, response, close_stdout in cases:
            with self.subTest(operation=request["operation"]):
                self.script(response, stall=True, close_stdout=close_stdout)
                start = time.monotonic()
                with self.assertRaises(SshTimedOut):
                    call()
                self.assertLess(time.monotonic() - start, 3)
                self.assertEqual(self.capture()["request"], request)
                self.assert_reaped()

    def test_oversized_stdout_kills_and_reaps_the_process(self):
        self.script(frame(b"x" * 4097), stall=True)
        with self.assertRaisesRegex(SshProtocolError, "exceeded the frame limit"):
            self.probe()
        self.assert_reaped()
