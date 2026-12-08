"""Operator enrollment with the real handshake parser and a fake SSH exchange."""

import base64
import io
import json
import os
import stat
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest import TestCase, skipUnless
from unittest.mock import patch

from modelforge import cli, ssh_worker


def public_key(body: bytes) -> bytes:
    wire = b"\0\0\0\x0bssh-ed25519\0\0\0\x20" + body
    return b"ssh-ed25519 " + base64.b64encode(wire)


@skipUnless(os.name == "posix", "SSH enrollment requires POSIX")
class SshEnrollmentTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory(dir="/tmp"))).resolve()
        self.data = self.root / "data"
        self.store = self.data / "ssh-workers"
        self.profile = self.store / "worker-1.json"
        self.key = self.root / "private identity"
        self.key.write_text("controller-private-key-material")
        self.key.chmod(0o600)
        self.pins = self.root / "pin input"
        self.pin = b"[worker.example]:2222 " + public_key(bytes(range(32))) + b"\n"
        self.pins.write_bytes(self.pin.rstrip(b"\n") + b" preverified comment\n")
        self.local_version = version("modelforge")
        self.request = {"version": 1, "operation": "handshake", "host_id": "Worker-1"}
        self.reply = self.request | {"agent_version": self.local_version, "capabilities": ["probe", "request_stop"]}
        self.exchange = self.enterContext(patch.object(ssh_worker, "_exchange", side_effect=self.handshake))
        self.enterContext(patch.object(cli, "diagnose", side_effect=AssertionError("Controller checks ran")))

    def run_cli(self, *, environ=None, **overrides):
        options = {"host": "worker.example", "port": "2222", "user": "trainer", "host-id": "Worker-1",
                   "identity-file": str(self.key), "known-hosts": str(self.pins), "data-dir": str(self.data)}
        options.update(overrides)
        argv = ["worker", "enroll"]
        for name, value in options.items():
            if value is not None:
                argv.append(f"--{name}={value}")
        out, err = io.StringIO(), io.StringIO()
        code = cli.main(argv, environ=environ or {}, stdout=out, stderr=err)
        return code, out.getvalue(), err.getvalue()

    def handshake(self, argv, frame, timeout):
        self.assertEqual(ssh_worker._decode(frame), self.request)
        self.assertEqual(argv[-2:], ["worker.example", "modelforge-agent"])
        self.assertIn("-oStrictHostKeyChecking=yes", argv)
        self.assertIn(f'-oIdentityFile="{self.key}"', argv)
        self.assertEqual(timeout, 5.0)
        return ssh_worker._encode(self.reply)

    def test_saves_the_exact_verified_pin_and_credential_reference(self):
        snapshot = None

        def exchange(argv, frame, timeout):
            nonlocal snapshot
            option = next(arg for arg in argv if arg.startswith('-oUserKnownHostsFile="'))
            snapshot = Path(option.removeprefix('-oUserKnownHostsFile="').removesuffix('"'))
            self.assertNotEqual(snapshot, self.pins)
            self.assertEqual(snapshot.read_bytes(), self.pin)
            self.assertEqual(stat.S_IMODE(snapshot.parent.stat().st_mode), 0o700)
            self.assertFalse(self.data.exists())
            self.pins.write_bytes(b"[worker.example]:2222 " + public_key(b"x" * 32) + b"\n")
            self.assertEqual(snapshot.read_bytes(), self.pin)
            return self.handshake(argv, frame, timeout)

        self.exchange.side_effect = exchange
        result = self.run_cli()
        self.assertEqual(result, (0, "SSH worker verified and enrolled.\n", ""))
        self.assertFalse(snapshot.parent.exists())
        self.assertEqual(stat.S_IMODE(self.store.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(self.profile.stat().st_mode), 0o600)
        self.assertEqual(self.profile.stat().st_nlink, 1)
        self.assertEqual(list(self.store.iterdir()), [self.profile])
        contents = self.profile.read_text()
        self.assertNotIn("controller-private-key-material", contents)
        self.assertEqual(json.loads(contents), {
            "schema_version": 1, "host_id": "Worker-1", "host": "worker.example", "port": 2222,
            "user": "trainer", "host_key_pin": self.pin.decode("ascii"), "identity_file": str(self.key),
            "timeout": 5.0, "protocol_version": 1, "agent_version": self.local_version,
            "capabilities": ["probe", "request_stop"],
        })

    def test_uses_data_dir_from_environment_and_default_ssh_port(self):
        self.pins.write_bytes(b"worker.example " + public_key(b"x" * 32) + b"\n")
        code, _, error = self.run_cli(port=None, environ={"MODELFORGE_DATA_DIR": str(self.data)}, **{"data-dir": None})
        self.assertEqual((code, error), (0, ""))
        self.assertEqual(json.loads(self.profile.read_bytes())["port"], 22)

    def test_bad_handshakes_leave_no_store_and_print_no_remote_details(self):
        for response, message in (
            (ssh_worker.SshUnavailable("private remote stderr"), "verification failed"),
            (ssh_worker.SshTimedOut("private remote stderr"), "verification timed out"),
            (self.reply | {"host_id": "private remote ID"}, "did not match the expected ID"),
            (self.reply | {"agent_version": "private remote version"}, "invalid or incompatible handshake"),
            (self.reply | {"capabilities": ["launch"]}, "invalid or incompatible handshake"),
        ):
            with self.subTest(message=message):
                if isinstance(response, Exception):
                    self.exchange.side_effect = response
                else:
                    self.exchange.side_effect = lambda *args: ssh_worker._encode(response)
                code, out, error = self.run_cli()
                self.assertEqual((code, out), (1, ""))
                self.assertIn(message, error)
                self.assertNotIn("private remote", error)
                self.assertNotIn(str(self.key), error)
                self.assertFalse(self.data.exists())

    def test_refuses_unsafe_pins_before_ssh(self):
        for pin in (
            self.pin * 2, self.pin.replace(b"worker.example", b"other.example"),
            self.pin.replace(b"worker.example", b"worker.example,other.example"),
            self.pin.replace(b"worker.example", b"*.example"), b"@cert-authority " + self.pin,
            self.pin.replace(b"ssh-ed25519", b"ssh-rsa"), b"[worker.example]:2222 ssh-ed25519 AAAA\n",
            self.pin + b" " * 8192,
        ):
            with self.subTest(pin=pin[:70]):
                self.pins.write_bytes(pin)
                self.assertEqual(self.run_cli()[0], 1)
        self.exchange.assert_not_called()
        self.assertFalse(self.data.exists())

    def test_refuses_unsafe_config_and_input_files(self):
        link = self.root / "link"
        link.symlink_to(self.key)
        hard_link = self.root / "hard link"
        os.link(self.pins, hard_link)
        fifo = self.root / "fifo"
        os.mkfifo(fifo)
        for options in (
            {"host-id": "../escape"}, {"host-id": "LOCAL"}, {"host": "-oProxyCommand=fake"},
            {"user": "trainer@elsewhere"}, {"port": "sensitive invalid input"},
            {"identity-file": str(link)}, {"identity-file": str(self.root / "%h")},
            {"known-hosts": str(fifo)}, {"known-hosts": str(hard_link)},
        ):
            with self.subTest(options=options):
                code, _, error = self.run_cli(**options)
                self.assertEqual(code, 1)
                self.assertNotIn("sensitive invalid input", error)
        self.key.chmod(0o644)
        self.assertEqual(self.run_cli()[0], 1)
        self.exchange.assert_not_called()
        self.assertFalse(self.data.exists())

    def test_refuses_store_links_and_unsafe_modes_before_ssh(self):
        other = self.root / "other"
        other.mkdir(mode=0o700)
        alias = self.root / "alias"
        alias.symlink_to(other, target_is_directory=True)
        self.assertEqual(self.run_cli(**{"data-dir": str(alias / "data")})[0], 1)
        self.assertEqual(self.run_cli(**{"data-dir": str(self.root / ".." / "data")})[0], 1)
        self.data.symlink_to(other, target_is_directory=True)
        self.assertEqual(self.run_cli()[0], 1)
        self.data.unlink()
        self.data.mkdir(mode=0o700)
        self.data.chmod(0o777)
        self.assertEqual(self.run_cli()[0], 1)
        self.data.chmod(0o700)
        self.store.symlink_to(other, target_is_directory=True)
        self.assertEqual(self.run_cli()[0], 1)
        self.store.unlink()
        self.store.mkdir(mode=0o755)
        self.assertEqual(self.run_cli()[0], 1)
        self.store.chmod(0o700)
        self.profile.symlink_to(other / "target")
        self.assertIn("already exists", self.run_cli()[2])
        self.assertEqual(list(other.iterdir()), [])
        self.exchange.assert_not_called()

    def test_declines_symlink_placed_during_handshake(self):
        other = self.root / "other"
        other.mkdir(mode=0o700)
        self.data.mkdir(mode=0o700)

        def exchange(*args):
            self.store.symlink_to(other, target_is_directory=True)
            return self.handshake(*args)

        self.exchange.side_effect = exchange
        self.assertEqual(self.run_cli()[0], 1)
        self.assertEqual(list(other.iterdir()), [])

    def test_concurrent_and_replayed_enrollments_do_not_replace_profile(self):
        ready = Barrier(2, timeout=5)

        def exchange(*args):
            ready.wait()
            return self.handshake(*args)

        self.exchange.side_effect = exchange
        with ThreadPoolExecutor(2) as workers:
            outcomes = list(workers.map(lambda _: self.run_cli(), range(2)))
        self.assertEqual(sorted(result[0] for result in outcomes), [0, 1], outcomes)
        self.assertIn("already exists", next(result[2] for result in outcomes if result[0] == 1))
        before = self.profile.stat()
        saved = self.profile.read_bytes()
        self.assertIn("already exists", self.run_cli(**{"host-id": "worker-1"})[2])
        self.assertEqual((self.profile.stat().st_ino, self.profile.stat().st_mtime_ns), (before.st_ino, before.st_mtime_ns))
        self.assertEqual(self.profile.read_bytes(), saved)
        self.assertEqual(list(self.store.iterdir()), [self.profile])
        self.assertEqual(self.exchange.call_count, 2)

    def test_failed_publication_removes_the_draft_and_can_be_retried(self):
        link = os.link

        def refuse_profile(src, dst, **kwargs):
            if dst == Path(self.profile.name):
                raise OSError("private storage detail")
            return link(src, dst, **kwargs)

        with patch.object(os, "link", side_effect=refuse_profile):
            code, _, error = self.run_cli()
        self.assertEqual(code, 1)
        self.assertNotIn("private storage detail", error)
        self.assertEqual(list(self.store.iterdir()), [])
        self.assertEqual(self.run_cli()[0], 0)

    def test_uncertain_sync_after_publication_leaves_a_complete_record(self):
        sync = os.fsync

        def lose_sync(descriptor):
            if self.profile.exists():
                raise OSError("private storage detail")
            sync(descriptor)

        with patch.object(os, "fsync", side_effect=lose_sync):
            self.assertEqual(self.run_cli()[0], 1)
        self.assertEqual(list(self.store.iterdir()), [self.profile])
        self.assertEqual(json.loads(self.profile.read_bytes())["host_key_pin"], self.pin.decode("ascii"))
        self.assertIn("already exists", self.run_cli()[2])
        self.exchange.assert_called_once()
