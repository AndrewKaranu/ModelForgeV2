"""Fixed SSH worker operations in private scratch, with optional real loopback SSH."""

import io
import json
import os
import pwd
import shlex
import shutil
import socket
import subprocess
import sys
import time
from dataclasses import replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from unittest import TestCase, skipUnless
from unittest.mock import patch

from test_ssh_worker import frame

from modelforge import cli
from modelforge.dataset_contracts import ArtifactRef
from modelforge.local_attempt_host import LocalAttemptHost
from modelforge.process_lock import try_lock
from modelforge.ssh_agent import _MAX_SPEC_BYTES, serve_request
from modelforge.ssh_preparation_client import SshPreparationClient
from modelforge.ssh_worker import SshUnavailable, SshWorkerConfig, SshWorkerTransport, _exchange
from modelforge.training_contracts import ArtifactFile, DatasetVersionRef, ModelRecipe, SftRequest, resolve_sft_request
from modelforge.worker_protocol import ATTEMPT_LOCK, SPEC, STARTED, STOP, SUPERVISOR_LOCK, AttemptSpec

HOST_ID = "scratch-agent"
ATTEMPT_ID = "attempt-1"
FENCE = "fence-1"
REQUEST = {"version": 1, "operation": "probe", "host_id": HOST_ID, "attempt_id": ATTEMPT_ID, "fence": FENCE}
STOP_REQUEST = REQUEST | {"operation": "request_stop"}
HANDSHAKE = {"version": 1, "operation": "handshake", "host_id": HOST_ID}
ROOT = Path(__file__).resolve().parents[1]
RECIPE_FILE = ROOT / "runtimes/unsloth/recipes/llama-3.2-1b-instruct-qlora.json"
UPLOAD_ATTEMPT = "attempt-upload"
UPLOAD_FENCE = "fence-upload"
TRAIN_PATH = "inputs/train/0.jsonl"
VALIDATION_PATH = "inputs/validation/0.jsonl"
UPLOAD_INPUTS = {TRAIN_PATH: b'{"messages":[]}\n', VALIDATION_PATH: b""}

# Test-only forced-command body. It authorizes exactly one attempt, fence, and spec digest
# fixed in the wrapper file, never anything the request supplies, and it runs no command.
UPLOAD_AGENT = """\
import os
import sys
from pathlib import Path

from modelforge.ssh_agent import serve_request

host_id, scratch_root, attempt_id, fence, digest = sys.argv[1:6]
if os.environ.get("SSH_ORIGINAL_COMMAND") != "modelforge-agent":
    raise SystemExit(1)

def authorize(candidate_attempt, candidate_fence):
    return digest if (candidate_attempt, candidate_fence) == (attempt_id, fence) else None

raise SystemExit(serve_request(
    sys.stdin.fileno(), sys.stdout.buffer, host_id=host_id,
    scratch_root=Path(scratch_root), authorize=authorize,
))
"""


def encoded(request):
    return frame(json.dumps(request, separators=(",", ":")).encode("utf-8"))


class ScratchCase(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory(dir="/tmp"))).resolve()
        self.scratch = self.root / "scratch"
        self.scratch.mkdir(mode=0o700)
        self.folder = self.scratch / "attempts" / ATTEMPT_ID
        recipe = ModelRecipe.model_validate_json(RECIPE_FILE.read_bytes())
        payload = b"[]\n"
        ref = ArtifactRef.from_bytes(payload)
        request = SftRequest(
            schema_version=1, method="sft_lora", recipe=recipe.ref, acknowledge_unverified_recipe=True,
            train_dataset=DatasetVersionRef(dataset_id="fake", version_id="fake-1", manifest=ref),
        )
        self.spec = AttemptSpec(
            schema_version=1, run_id="run-1", attempt_id=ATTEMPT_ID, fence=FENCE,
            config=resolve_sft_request(request, {recipe.recipe_id: recipe}),
            train=(ArtifactFile(path="inputs/test.rows.jsonl", artifact=ref),),
        )
        LocalAttemptHost(self.scratch).prepare(self.spec, lambda _: io.BytesIO(payload), self.fail)
        self.marker = self.folder / STOP


class SshAgentTests(ScratchCase):
    def serve(self, packet, scratch_root=None):
        output = io.BytesIO()
        with TemporaryFile() as source:
            source.write(packet)
            source.seek(0)
            status = serve_request(
                source.fileno(), output, host_id=HOST_ID, scratch_root=scratch_root or self.scratch,
            )
        return status, output.getvalue()

    def assert_refused(self, packet, scratch_root=None):
        with patch.object(LocalAttemptHost, "probe") as probe, patch("modelforge.ssh_agent._record_stop") as stop:
            self.assertEqual(self.serve(packet, scratch_root), (1, b""))
        probe.assert_not_called()
        stop.assert_not_called()

    def test_handshake_reports_installed_version_and_operations_without_touching_scratch(self):
        absent = self.root / "absent"
        expected = HANDSHAKE | {"agent_version": version("modelforge"), "capabilities": ["probe", "request_stop"]}
        transport = SshWorkerTransport(SshWorkerConfig(
            host="worker.example", user="test", host_id=HOST_ID,
            known_hosts=self.root / "known_hosts", identity_file=self.root / "client",
        ))

        def exchange(argv, packet, timeout):
            self.assertEqual(packet, encoded(HANDSHAKE))
            status, response = self.serve(packet, absent)
            self.assertEqual((status, response), (0, encoded(expected)))
            return response

        with (
            patch("modelforge.ssh_worker._exchange", side_effect=exchange),
            patch("modelforge.ssh_agent._checked_attempt") as lookup,
            patch("modelforge.ssh_agent._record_stop") as stop,
        ):
            profile = transport.verify_profile()
        self.assertEqual(profile.host_id, HOST_ID)
        self.assertEqual(profile.agent_version, expected["agent_version"])
        self.assertEqual(profile.capabilities, ("probe", "request_stop"))
        lookup.assert_not_called()
        stop.assert_not_called()
        self.assertFalse(absent.exists())
        self.assertFalse(self.marker.exists())

    def test_handshake_refuses_wrong_identity_and_extra_fields_before_reading_metadata(self):
        good = encoded(HANDSHAKE)
        malformed = [good[:-1], good + good, frame(good[4:-1] + b', "host_id": "scratch-agent"}')]
        malformed.extend(encoded(HANDSHAKE | fields) for fields in (
            {"host_id": "different"}, {"host_id": None}, {"version": True}, {"version": 2},
            {"fence": FENCE}, {"attempt_id": ATTEMPT_ID}, {"command": "probe"},
        ))
        malformed.append(encoded({"version": 1, "operation": "handshake"}))
        with patch("modelforge.ssh_agent._installed_version") as installed:
            for packet in malformed:
                with self.subTest(packet=packet):
                    self.assert_refused(packet)
        installed.assert_not_called()

    def test_handshake_refuses_when_agent_version_is_unavailable(self):
        with patch("modelforge.ssh_agent._installed_version", side_effect=PackageNotFoundError("modelforge")):
            self.assert_refused(encoded(HANDSHAKE))

    def test_exact_frame_and_envelope_before_dispatch(self):
        good = encoded(STOP_REQUEST)
        max_probe = frame(encoded(REQUEST)[4:].ljust(4096, b" "))
        self.assertEqual(self.serve(max_probe), (0, encoded(REQUEST | {"state": "not_started"})))
        with patch("modelforge.ssh_agent.os.read", wraps=os.read) as read:
            self.assert_refused(frame(b"{}", length=4097))
        self.assertEqual([call.args[1] for call in read.call_args_list], [4])
        malformed = [
            b"", good[:3], good[:-1], good + b"\n", good + good, frame(b""),
            frame(b"\xff"), frame(b"{"), frame(b"[]"),
            frame(good[4:-1] + b', "fence": "different"}'),
            encoded({name: value for name, value in STOP_REQUEST.items() if name != "fence"}),
        ]
        bad_tokens = ("../other", "folder/child", ".", "", "x" * 129, "attempt\n", "é", 1, None)
        for field in ("attempt_id", "host_id", "fence"):
            malformed.extend(encoded(STOP_REQUEST | {field: token}) for token in bad_tokens)
        malformed.extend(encoded(STOP_REQUEST | extra) for extra in (
            {"version": True}, {"version": 1.0}, {"version": 2}, {"command": "probe"},
            {"operation": ["request_stop"]}, {"operation": "launch"}, {"operation": "kill"},
        ))
        for packet in malformed:
            with self.subTest(packet=packet[:150]):
                self.assert_refused(packet)
        # A wrong ID is refused before consulting even the scratch tree.
        with patch("modelforge.ssh_agent._checked_attempt") as lookup:
            self.assert_refused(encoded(STOP_REQUEST | {"host_id": "different"}))
        lookup.assert_not_called()
        self.assertFalse(self.marker.exists())

    def test_stdin_deadline_includes_header_payload_and_eof(self):
        command = [
            sys.executable, "-c",
            "from modelforge import ssh_agent; ssh_agent._STDIN_TIMEOUT = 0.2; raise SystemExit(ssh_agent.main())",
            "--host-id", HOST_ID, "--scratch-root", str(self.scratch),
        ]
        env = {"PYTHONPATH": str(ROOT / "packages"), "LC_ALL": "C", "SSH_ORIGINAL_COMMAND": "modelforge-agent"}
        packet = encoded(STOP_REQUEST)
        for partial in (b"", packet[:3], packet[:-1], packet):
            with self.subTest(bytes_sent=len(partial)), subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
            ) as process:
                try:
                    process.stdin.write(partial)
                    process.stdin.flush()
                    # Keep the writer open while waiting for the server's refusal.
                    self.assertEqual(process.wait(timeout=5), 1)
                    self.assertEqual(process.stdout.read(), b"")
                    self.assertEqual(process.stderr.read(), b"")
                    self.assertFalse(self.marker.exists())
                finally:
                    if process.poll() is None:
                        process.kill()

    def test_stdin_deadline_is_shared_across_frame_parts(self):
        packet = encoded(STOP_REQUEST)
        with patch("modelforge.ssh_agent.time.monotonic", side_effect=[0.0, 0.0, 2.0, 6.0]):
            self.assert_refused(packet)
        self.assertFalse(self.marker.exists())

    def test_published_spec_must_match_both_attempt_and_fence(self):
        for request in (REQUEST, STOP_REQUEST):
            with self.subTest(operation=request["operation"]):
                self.assert_refused(encoded(request | {"fence": "old-fence"}))
                self.assert_refused(encoded(request | {"attempt_id": "missing"}))
        path = self.folder / SPEC
        path.write_bytes(self.spec.model_copy(update={"attempt_id": "different"}).encode())
        self.assert_refused(encoded(STOP_REQUEST))
        path.write_bytes(b'{"attempt_id":"attempt-1","fence":"fence-1"}')
        self.assert_refused(encoded(STOP_REQUEST))
        path.write_bytes(self.spec.encode()[:-1] + b',"fence":"fence-1"}')
        self.assert_refused(encoded(STOP_REQUEST))
        path.unlink()
        self.assert_refused(encoded(STOP_REQUEST))
        self.assertFalse(self.marker.exists())

    def test_spec_read_is_bounded(self):
        content = self.spec.encode().ljust(_MAX_SPEC_BYTES, b" ")
        path = self.folder / SPEC
        path.write_bytes(content)
        self.assertEqual(self.serve(encoded(REQUEST)), (0, encoded(REQUEST | {"state": "not_started"})))
        before_growth = path.stat()
        path.write_bytes(content + b" ")
        with patch("modelforge.ssh_agent.ATTEMPT_SPEC.validate_json") as parse:
            self.assert_refused(encoded(STOP_REQUEST))
            with patch("modelforge.ssh_agent.os.fstat", return_value=before_growth):
                self.assert_refused(encoded(STOP_REQUEST))
        parse.assert_not_called()
        self.assertFalse(self.marker.exists())

    def test_scratch_scope_refuses_links_and_shared_directories(self):
        self.assert_refused(encoded(STOP_REQUEST), Path("relative"))
        self.assert_refused(encoded(STOP_REQUEST), self.scratch / ".." / self.scratch.name)
        for directory in (self.scratch, self.folder.parent, self.folder):
            with self.subTest(directory=directory):
                directory.chmod(0o755)
                self.assert_refused(encoded(STOP_REQUEST))
                directory.chmod(0o700)
                other = directory.with_name(directory.name + "-other")
                directory.rename(other)
                directory.symlink_to(other, target_is_directory=True)
                self.assert_refused(encoded(STOP_REQUEST))
                self.assertFalse(self.marker.exists())
                directory.unlink()
                other.rename(directory)
        spec_path = self.folder / SPEC
        other = self.root / SPEC
        spec_path.rename(other)
        spec_path.symlink_to(other)
        self.assert_refused(encoded(STOP_REQUEST))
        spec_path.unlink()
        os.link(other, spec_path)
        self.assert_refused(encoded(STOP_REQUEST))
        spec_path.unlink()
        os.mkfifo(spec_path)
        self.assert_refused(encoded(STOP_REQUEST))
        self.assertFalse(self.marker.exists())

    def test_probe_refuses_unsafe_control_files(self):
        (self.folder / STARTED).symlink_to(self.root / "outside")
        self.assert_refused(encoded(REQUEST))
        (self.folder / STARTED).unlink()
        os.mkfifo(self.folder / ATTEMPT_LOCK)
        self.assert_refused(encoded(REQUEST))

    def test_probe_uses_existing_lock_states(self):
        packet = encoded(REQUEST)
        self.assertEqual(self.serve(packet), (0, encoded(REQUEST | {"state": "not_started"})))
        self.assertFalse(self.marker.exists())
        (self.folder / STARTED).write_bytes(b'{"pid":123}')
        self.assertEqual(self.serve(packet), (0, encoded(REQUEST | {"state": "exited"})))
        attempt = try_lock(self.folder / ATTEMPT_LOCK)
        self.addCleanup(os.close, attempt)
        self.assertEqual(self.serve(packet), (0, encoded(REQUEST | {"state": "orphaned"})))
        supervisor = try_lock(self.folder / SUPERVISOR_LOCK)
        self.addCleanup(os.close, supervisor)
        self.assertEqual(self.serve(packet), (0, encoded(REQUEST | {"state": "running"})))

    def test_stop_acks_only_a_recorded_marker(self):
        packet = encoded(STOP_REQUEST)
        self.marker.symlink_to(self.root / "outside")
        self.assertEqual(self.serve(packet), (1, b""))
        self.assertFalse((self.root / "outside").exists())
        self.marker.unlink()
        os.mkfifo(self.marker, 0o600)
        self.assertEqual(self.serve(packet), (1, b""))
        self.marker.unlink()
        self.marker.write_bytes(b"unexpected")
        self.assertEqual(self.serve(packet), (1, b""))
        self.assertEqual(self.marker.read_bytes(), b"unexpected")
        self.marker.unlink()
        self.marker.touch(mode=0o600)
        self.marker.chmod(0o644)
        self.assertEqual(self.serve(packet), (1, b""))
        self.marker.chmod(0o600)
        alias = self.root / "alias"
        os.link(self.marker, alias)
        self.assertEqual(self.serve(packet), (1, b""))
        self.marker.unlink()
        with patch("modelforge.ssh_agent.os.fsync", side_effect=OSError):
            self.assertEqual(self.serve(packet), (1, b""))
        self.assertEqual(self.marker.read_bytes(), b"")
        self.assertEqual(self.marker.stat().st_mode & 0o777, 0o600)
        first = self.marker.stat()
        with patch("modelforge.ssh_agent.sync_directory", side_effect=OSError):
            self.assertEqual(self.serve(packet), (1, b""))
        self.assertEqual(self.serve(packet), (0, encoded(STOP_REQUEST | {"acknowledged": True})))
        self.assertEqual(self.marker.stat().st_ino, first.st_ino)

    def test_retry_with_fresh_attempt_id_and_fence_has_its_own_stop_receipt(self):
        self.assertEqual(self.serve(encoded(STOP_REQUEST)), (0, encoded(STOP_REQUEST | {"acknowledged": True})))
        new_spec = self.spec.model_copy(update={"attempt_id": "attempt-2", "fence": "fence-2"})
        LocalAttemptHost(self.scratch).prepare(new_spec, lambda _: io.BytesIO(b"[]\n"), self.fail)
        new_stop = STOP_REQUEST | {"attempt_id": new_spec.attempt_id, "fence": new_spec.fence}
        new_marker = self.folder.parent / new_spec.attempt_id / STOP
        self.assert_refused(encoded(new_stop | {"fence": FENCE}))
        self.assert_refused(encoded(new_stop | {"attempt_id": ATTEMPT_ID}))
        self.assertFalse(new_marker.exists())
        self.assertEqual(self.serve(encoded(new_stop)), (0, encoded(new_stop | {"acknowledged": True})))
        self.assertNotEqual(new_marker.stat().st_ino, self.marker.stat().st_ino)

    def test_lost_response_then_duplicate_stop_through_transport(self):
        for name in (ATTEMPT_LOCK, SUPERVISOR_LOCK):
            self.addCleanup(os.close, try_lock(self.folder / name))
        config = SshWorkerConfig(
            host="worker.example", user="test", host_id=HOST_ID,
            known_hosts=self.root / "known_hosts", identity_file=self.root / "client",
        )
        transport = SshWorkerTransport(config)
        packets = []

        def exchange(argv, packet, timeout):
            packets.append(packet)
            status, response = self.serve(packet)
            self.assertEqual(status, 0)
            if len(packets) == 1:
                raise SshUnavailable("Fake lost response")
            return response

        with patch("modelforge.ssh_worker._exchange", side_effect=exchange):
            with self.assertRaises(SshUnavailable):
                transport.request_stop(ATTEMPT_ID, fence=FENCE)
            first = self.marker.stat()
            self.assertIsNone(transport.request_stop(ATTEMPT_ID, fence=FENCE))
        self.assertEqual(packets, [packets[0]] * 2)
        self.assertEqual(self.marker.stat().st_ino, first.st_ino)
        self.assertEqual(self.marker.stat().st_mtime_ns, first.st_mtime_ns)
        self.assertEqual(self.marker.read_bytes(), b"")
        self.assertEqual(self.serve(encoded(REQUEST)), (0, encoded(REQUEST | {"state": "running"})))

    def test_entry_point_requires_the_fixed_ssh_command(self):
        command = [sys.executable, "-m", "modelforge.ssh_agent",
                   "--host-id", HOST_ID, "--scratch-root", str(self.scratch)]
        env = {"PYTHONPATH": str(ROOT / "packages"), "LC_ALL": "C"}
        for original, status in ((None, 1), ("printf unexpected-shell", 1), ("modelforge-agent", 0)):
            with self.subTest(original=original):
                result = subprocess.run(
                    command, input=encoded(STOP_REQUEST), capture_output=True, timeout=5,
                    env=env if original is None else env | {"SSH_ORIGINAL_COMMAND": original},
                )
                self.assertEqual(result.returncode, status, result.stderr)
                self.assertEqual(result.stdout, encoded(STOP_REQUEST | {"acknowledged": True}) if status == 0 else b"")
                self.assertEqual(self.marker.exists(), status == 0)


@skipUnless(os.environ.get("MODELFORGE_TEST_LOOPBACK_SSH") == "1", "temporary loopback sshd is opt-in")
class LoopbackSshCase(ScratchCase):
    """Disposable unprivileged sshd on 127.0.0.1 with fixture-only keys, pins, and config."""

    def agent_command(self):
        return [sys.executable, "-I", "-m", "modelforge.ssh_agent",
                "--host-id", HOST_ID, "--scratch-root", str(self.scratch)]

    def setUp(self):
        if os.geteuid() == 0:
            self.skipTest("run the disposable sshd as an unprivileged user")
        sshd = shutil.which("sshd", path="/usr/sbin:/usr/bin:/usr/local/sbin:/opt/homebrew/sbin")
        keygen = shutil.which("ssh-keygen", path="/usr/bin")
        if not sshd or not keygen or not Path("/usr/bin/ssh").is_file():
            self.skipTest("OpenSSH server and client tools are required")
        super().setUp()
        self.env = {"LC_ALL": "C", "PATH": os.defpath}
        user = pwd.getpwuid(os.geteuid()).pw_name
        host_key = self.make_key(keygen, "host")
        client = self.make_key(keygen, "client")
        self.calls = self.root / "calls"
        wrapper = self.root / "forced-command"
        command = self.agent_command()
        wrapper.write_text(f"#!/bin/sh\nprintf 'called\\n' >> {shlex.quote(str(self.calls))}\n"
                           f"exec {shlex.join(command)}\n", encoding="utf-8")
        wrapper.chmod(0o700)
        authorized = self.root / "authorized_keys"
        authorized.write_text(f'command="{wrapper}",restrict {self.public_key(client)}\n', encoding="utf-8")
        authorized.chmod(0o600)
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            port = reservation.getsockname()[1]
        pins = self.root / "known_hosts"
        wrong_pins = self.root / "wrong_known_hosts"
        for path, key in ((pins, host_key), (wrong_pins, client)):
            path.write_text(f"[127.0.0.1]:{port} {self.public_key(key)}\n", encoding="utf-8")
        self.config = SshWorkerConfig(
            host="127.0.0.1", port=port, user=user, host_id=HOST_ID, known_hosts=pins, identity_file=client,
        )
        self.wrong_pins = wrong_pins
        daemon_config = self.root / "sshd_config"
        daemon_config.write_text(
            f"AddressFamily inet\nListenAddress 127.0.0.1\nPort {port}\nHostKey {host_key}\n"
            f"PidFile {self.root / 'sshd.pid'}\nAuthorizedKeysFile {authorized}\nAllowUsers {user}\n"
            "StrictModes no\nUsePAM no\nAuthenticationMethods publickey\n"
            "PasswordAuthentication no\nKbdInteractiveAuthentication no\nPermitUserEnvironment no\n"
            "PrintMotd no\nPrintLastLog no\n",
            encoding="utf-8",
        )
        log_path = self.root / "sshd.log"
        with log_path.open("wb") as log:
            daemon = subprocess.Popen(
                [sshd, "-D", "-e", "-f", str(daemon_config)], env=self.env,
                stdin=subprocess.DEVNULL, stdout=log, stderr=log,
            )
        self.addCleanup(self.stop_daemon, daemon)
        deadline = time.monotonic() + 5
        while daemon.poll() is None and time.monotonic() < deadline:
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2) as conn:
                    if conn.recv(255).startswith(b"SSH-"):
                        return
            except OSError:
                time.sleep(0.05)
        self.fail(f"Temporary sshd did not start: {log_path.read_text(errors='replace')}")

    def stop_daemon(self, daemon):
        daemon.terminate()
        try:
            daemon.wait(timeout=5)
        except subprocess.TimeoutExpired:
            daemon.kill()
            daemon.wait(timeout=5)

    def make_key(self, keygen, name):
        path = self.root / name
        subprocess.run([keygen, "-q", "-t", "ed25519", "-N", "", "-f", str(path)],
                       env=self.env, check=True, stdin=subprocess.DEVNULL, timeout=5)
        return path

    @staticmethod
    def public_key(path):
        return " ".join(path.with_suffix(".pub").read_text(encoding="utf-8").split()[:2])

    def raw_ssh(self, argv):
        return subprocess.run(argv, input=encoded(STOP_REQUEST), env=self.env, capture_output=True, timeout=8)


@skipUnless(os.environ.get("MODELFORGE_TEST_LOOPBACK_SSH") == "1", "temporary loopback sshd is opt-in")
class LoopbackSshAgentTests(LoopbackSshCase):
    def test_handshake_requires_pinned_host_key_and_configured_agent_id(self):
        wrong_pin = SshWorkerTransport(replace(self.config, known_hosts=self.wrong_pins))
        with self.assertRaises(SshUnavailable):
            wrong_pin.verify_profile()
        self.assertFalse(self.calls.exists())

        wrong_identity = SshWorkerTransport(replace(self.config, host_id="different"))
        with self.assertRaises(SshUnavailable):
            wrong_identity.verify_profile()
        self.assertEqual(self.calls.read_text(), "called\n")

        before = self.config.known_hosts.read_bytes()
        profile = SshWorkerTransport(self.config).verify_profile()
        self.assertIs(profile.config, self.config)
        self.assertEqual(profile.host_id, HOST_ID)
        self.assertEqual(profile.protocol_version, 1)
        self.assertEqual(profile.agent_version, version("modelforge"))
        self.assertEqual(profile.capabilities, ("probe", "request_stop"))
        self.assertEqual(self.calls.read_text(), "called\n" * 2)
        self.assertEqual(self.config.known_hosts.read_bytes(), before)
        self.assertFalse(self.marker.exists())

    def test_enrollment_publishes_only_after_pinned_agent_handshake(self):
        data = self.root / "enrollment"

        def enroll(pin, host_id):
            out, error = io.StringIO(), io.StringIO()
            code = cli.main([
                "worker", "enroll", "--host", self.config.host, "--port", str(self.config.port),
                "--user", self.config.user, "--host-id", host_id, "--known-hosts", str(pin),
                "--identity-file", str(self.config.identity_file), "--data-dir", str(data),
            ], environ={}, stdout=out, stderr=error)
            return code, error.getvalue()

        self.assertEqual(enroll(self.wrong_pins, HOST_ID)[0], 1)
        self.assertFalse(self.calls.exists())
        self.assertEqual(enroll(self.config.known_hosts, "different")[0], 1)
        self.assertEqual(self.calls.read_text(), "called\n")
        self.assertFalse(data.exists())

        self.assertEqual(enroll(self.config.known_hosts, HOST_ID), (0, ""))
        profile = data / "ssh-workers" / f"{HOST_ID}.json"
        self.assertEqual(json.loads(profile.read_bytes())["host_key_pin"], self.config.known_hosts.read_text())
        self.assertEqual(enroll(self.config.known_hosts, HOST_ID)[0], 1)
        self.assertEqual(self.calls.read_text(), "called\n" * 2)
        self.assertFalse(self.marker.exists())

    def test_pin_refusal_forced_command_and_duplicate_stop(self):
        wrong_pin = SshWorkerTransport(replace(self.config, known_hosts=self.wrong_pins))
        denied = self.raw_ssh(wrong_pin._argv())
        self.assertEqual((denied.returncode, denied.stdout), (255, b""))
        self.assertIn(b"Host key verification failed", denied.stderr)
        self.assertFalse(self.calls.exists())
        self.assertFalse(self.marker.exists())

        transport = SshWorkerTransport(self.config)
        denied = subprocess.run(
            transport._argv(), input=encoded(STOP_REQUEST | {"host_id": "different"}),
            env=self.env, capture_output=True, timeout=8,
        )
        self.assertEqual((denied.returncode, denied.stdout), (1, b""), denied.stderr)
        self.assertEqual(self.calls.read_text(), "called\n")
        self.assertFalse(self.marker.exists())

        argv = transport._argv()
        forced = self.raw_ssh([*argv[:-1], "printf unexpected-shell"])
        self.assertEqual((forced.returncode, forced.stdout), (1, b""), forced.stderr)
        self.assertEqual(self.calls.read_text(), "called\n" * 2)
        self.assertFalse(self.marker.exists())
        forwarded = self.raw_ssh([*argv[:-3], "-W", f"127.0.0.1:{self.config.port}", *argv[-3:-1]])
        self.assertEqual((forwarded.returncode, forwarded.stdout), (255, b""))
        self.assertIn(b"administratively prohibited", forwarded.stderr)
        self.assertEqual(self.calls.read_text(), "called\n" * 2)

        self.assertEqual(transport.probe(ATTEMPT_ID, fence=FENCE), "not_started")
        self.assertIsNone(transport.request_stop(ATTEMPT_ID, fence=FENCE))
        first = self.marker.stat()
        self.assertIsNone(transport.request_stop(ATTEMPT_ID, fence=FENCE))
        self.assertEqual(self.marker.stat().st_ino, first.st_ino)
        self.assertEqual(self.marker.stat().st_mtime_ns, first.st_mtime_ns)
        self.assertEqual(self.marker.read_bytes(), b"")


@skipUnless(os.environ.get("MODELFORGE_TEST_LOOPBACK_SSH") == "1", "temporary loopback sshd is opt-in")
class LoopbackSshUploadTests(LoopbackSshCase):
    """The normal pinned client uploads synthetic bytes to a fixture-authorized attempt."""

    def agent_command(self):
        recipe = ModelRecipe.model_validate_json(RECIPE_FILE.read_bytes())
        request = SftRequest(
            schema_version=1, method="sft_lora", recipe=recipe.ref, acknowledge_unverified_recipe=True,
            train_dataset=DatasetVersionRef(dataset_id="fake", version_id="train",
                                            manifest=ArtifactRef.from_bytes(b"train manifest")),
            validation_dataset=DatasetVersionRef(dataset_id="fake", version_id="validation",
                                                 manifest=ArtifactRef.from_bytes(b"validation manifest")),
        )
        self.upload_spec = AttemptSpec(
            schema_version=1, run_id="run-upload", attempt_id=UPLOAD_ATTEMPT, fence=UPLOAD_FENCE,
            config=resolve_sft_request(request, {recipe.recipe_id: recipe}),
            train=(ArtifactFile(path=TRAIN_PATH, artifact=ArtifactRef.from_bytes(UPLOAD_INPUTS[TRAIN_PATH])),),
            validation=(ArtifactFile(
                path=VALIDATION_PATH, artifact=ArtifactRef.from_bytes(UPLOAD_INPUTS[VALIDATION_PATH]),
            ),),
        )
        self.spec_bytes = self.upload_spec.encode()
        digest = ArtifactRef.from_bytes(self.spec_bytes).sha256
        self.published = self.scratch / "attempts" / UPLOAD_ATTEMPT
        self.draft = self.scratch / "attempts" / f".{UPLOAD_ATTEMPT}.receive"
        return [sys.executable, "-I", "-c", UPLOAD_AGENT,
                HOST_ID, str(self.scratch), UPLOAD_ATTEMPT, UPLOAD_FENCE, digest]

    def client(self, config=None):
        return SshPreparationClient(config or self.config, transport=_exchange)

    def sessions(self):
        return self.calls.read_text().count("called\n") if self.calls.exists() else 0

    def upload(self, client):
        client.put_spec(attempt_id=UPLOAD_ATTEMPT, fence=UPLOAD_FENCE, spec=self.spec_bytes)
        for path, content in UPLOAD_INPUTS.items():
            client.put_input(attempt_id=UPLOAD_ATTEMPT, fence=UPLOAD_FENCE, path=path, content=content)
        client.publish(attempt_id=UPLOAD_ATTEMPT, fence=UPLOAD_FENCE)

    def published_files(self):
        return {
            path.relative_to(self.published).as_posix(): path.read_bytes()
            for path in self.published.rglob("*") if path.is_file()
        }

    def assert_nothing_received(self):
        self.assertEqual({path.name for path in (self.scratch / "attempts").iterdir()}, {ATTEMPT_ID})

    def test_pinned_client_uploads_publishes_and_replays_one_authorized_attempt(self):
        self.upload(self.client())
        self.assertEqual(self.sessions(), 4)
        self.assertFalse(self.draft.exists())
        self.assertEqual(self.published_files(), {SPEC: self.spec_bytes, **UPLOAD_INPUTS})
        for entry in (self.published, *self.published.rglob("*")):
            self.assertEqual(entry.stat().st_mode & 0o777, 0o700 if entry.is_dir() else 0o600)
        # The normal verification path accepts the published attempt only with its fence.
        verifier = SshWorkerTransport(self.config)
        self.assertEqual(verifier.probe(UPLOAD_ATTEMPT, fence=UPLOAD_FENCE), "not_started")
        with self.assertRaises(SshUnavailable):
            verifier.probe(UPLOAD_ATTEMPT, fence="other-fence")
        self.assertFalse((self.published / STOP).exists())

        # Every request can be repeated in a fresh session without changing published files.
        before = {path: path.stat().st_mtime_ns for path in self.published.rglob("*")}
        self.upload(self.client())
        self.assertEqual(self.sessions(), 4 + 2 + 4)
        self.assertEqual(self.published_files(), {SPEC: self.spec_bytes, **UPLOAD_INPUTS})
        self.assertEqual({path: path.stat().st_mtime_ns for path in self.published.rglob("*")}, before)
        self.assertFalse(self.draft.exists())
        # The unrelated fixture attempt is untouched.
        self.assertFalse(self.marker.exists())

    def test_only_the_exact_attempt_fence_and_spec_digest_are_authorized(self):
        client = self.client()
        denied = (
            lambda: client.put_spec(attempt_id="attempt-other", fence=UPLOAD_FENCE, spec=self.spec_bytes),
            lambda: client.put_spec(attempt_id=UPLOAD_ATTEMPT, fence="fence-other", spec=self.spec_bytes),
            lambda: client.put_spec(
                attempt_id=UPLOAD_ATTEMPT, fence=UPLOAD_FENCE,
                spec=self.upload_spec.model_copy(update={"run_id": "other-run"}).encode(),
            ),
            lambda: client.put_input(
                attempt_id="attempt-other", fence=UPLOAD_FENCE, path=TRAIN_PATH, content=UPLOAD_INPUTS[TRAIN_PATH],
            ),
            lambda: client.publish(attempt_id=UPLOAD_ATTEMPT, fence="fence-other"),
        )
        for call in denied:
            with self.subTest(call=call), self.assertRaises(SshUnavailable):
                call()
        self.assertEqual(self.sessions(), len(denied))
        self.assert_nothing_received()
        self.assertFalse(self.draft.exists())

        # Authorization alone is not enough: undeclared bytes and early publication fail.
        with self.assertRaises(SshUnavailable):
            client.publish(attempt_id=UPLOAD_ATTEMPT, fence=UPLOAD_FENCE)
        client.put_spec(attempt_id=UPLOAD_ATTEMPT, fence=UPLOAD_FENCE, spec=self.spec_bytes)
        with self.assertRaises(SshUnavailable):
            client.put_input(attempt_id=UPLOAD_ATTEMPT, fence=UPLOAD_FENCE, path=TRAIN_PATH, content=b"other\n")
        with self.assertRaises(SshUnavailable):
            client.put_input(attempt_id=UPLOAD_ATTEMPT, fence=UPLOAD_FENCE, path="inputs/extra", content=b"x")
        with self.assertRaises(SshUnavailable):
            client.publish(attempt_id=UPLOAD_ATTEMPT, fence=UPLOAD_FENCE)
        self.assertFalse(self.published.exists())

    def test_upload_requires_the_host_key_pin_and_the_fixed_forced_command(self):
        wrong_pin = self.client(replace(self.config, known_hosts=self.wrong_pins))
        with self.assertRaises(SshUnavailable):
            wrong_pin.put_spec(attempt_id=UPLOAD_ATTEMPT, fence=UPLOAD_FENCE, spec=self.spec_bytes)
        self.assertFalse(self.calls.exists())

        wrong_identity = self.client(replace(self.config, host_id="different"))
        with self.assertRaises(SshUnavailable):
            wrong_identity.put_spec(attempt_id=UPLOAD_ATTEMPT, fence=UPLOAD_FENCE, spec=self.spec_bytes)
        self.assertEqual(self.sessions(), 1)

        # A command supplied with the request is never run: the wrapper only execs its fixed agent,
        # which refuses anything but the fixed original command.
        argv = SshWorkerTransport(self.config)._argv()
        forced = self.raw_ssh([*argv[:-1], "printf unexpected-shell"])
        self.assertEqual((forced.returncode, forced.stdout), (1, b""), forced.stderr)
        self.assertEqual(self.sessions(), 2)
        self.assert_nothing_received()
        self.assertFalse(self.draft.exists())
