"""Saved SSH rechecks using the real handshake parser and a fake exchange."""

import base64
import json
import os
import stat
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from modelforge import compute_workers, ssh_enrollment, ssh_recheck, ssh_worker
from modelforge.compute_workers import MAX_PROFILE_BYTES
from modelforge.ssh_recheck import SshWorkerRecheck, recheck_ssh_worker


@skipUnless(os.name == "posix", "SSH worker profiles are POSIX only")
class SshRecheckTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory(dir="/tmp"))).resolve()
        self.data = self.root / "data"
        self.store = self.data / "ssh-workers"
        self.store.mkdir(parents=True, mode=0o700)
        self.data.chmod(0o700)
        self.profile = self.store / "worker-1.json"
        self.identity = self.root / "private key"
        self.identity.write_bytes(b"synthetic identity contents")
        self.identity.chmod(0o600)
        blob = base64.b64encode(b"\0\0\0\x0bssh-ed25519\0\0\0\x20" + bytes(range(32))).decode("ascii")
        self.pin = f"[saved-worker.example]:2222 ssh-ed25519 {blob}\n"
        self.record = {
            "schema_version": 1, "host_id": "Worker-1", "host": "saved-worker.example", "port": 2222,
            "user": "saved-user", "host_key_pin": self.pin, "identity_file": str(self.identity), "timeout": 3.5,
            "protocol_version": 1, "agent_version": "0.1.0", "capabilities": ["probe", "request_stop"],
        }
        self.save()
        self.request = {"version": 1, "operation": "handshake", "host_id": "Worker-1"}
        self.reply = self.request | {"agent_version": "0.1.0", "capabilities": ["probe", "request_stop"]}
        self.exchange_error = None
        self.snapshots = []
        self.exchange = self.enterContext(patch.object(ssh_worker, "_exchange", side_effect=self.handshake))
        self.installed_version = self.enterContext(patch.object(ssh_worker, "_installed_version", return_value="0.1.0"))
        self.enterContext(patch.object(ssh_enrollment, "gettempdir", return_value=str(self.root)))
        self.enterContext(patch("subprocess.Popen", side_effect=AssertionError("Started a process")))

    def save(self, **changes):
        self.profile.write_text(json.dumps(self.record | changes))
        self.profile.chmod(0o600)

    def handshake(self, argv, frame, timeout):
        self.assertEqual(ssh_worker._decode(frame), self.request)
        self.assertEqual(argv[-7:], ["-l", "saved-user", "-p", "2222", "--", "saved-worker.example", "modelforge-agent"])
        self.assertEqual(timeout, 3.5)
        self.assertIn(f'-oIdentityFile="{self.identity}"', argv)
        for option in ("-oStrictHostKeyChecking=yes", "-oGlobalKnownHostsFile=none", "-oUpdateHostKeys=no"):
            self.assertIn(option, argv)
        prefix = '-oUserKnownHostsFile="'
        option, = (arg for arg in argv if arg.startswith(prefix))
        snapshot = Path(option.removeprefix(prefix).removesuffix('"'))
        self.snapshots.append(snapshot)
        self.assertEqual(snapshot.read_bytes(), self.pin.encode("ascii"))
        self.assertEqual(stat.S_IMODE(snapshot.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(snapshot.parent.stat().st_mode), 0o700)
        if self.exchange_error is not None:
            raise self.exchange_error
        return ssh_worker._encode(self.reply)

    def saved_state(self):
        return (self.profile.read_bytes(), self.profile.stat().st_mtime_ns, self.profile.stat().st_ino,
                self.store.stat().st_mtime_ns, self.data.stat().st_mtime_ns, self.identity.stat().st_mtime_ns)

    def test_one_exact_profile_and_one_pinned_handshake_leave_only_redacted_evidence(self):
        original_pin_file = self.root / "known_hosts"
        original_pin_file.write_text("a different pin")
        (self.store / "unrelated.json").write_text("unrelated")
        before = self.saved_state()
        with (patch.object(ssh_recheck, "_read_profile", wraps=ssh_recheck._read_profile) as read,
              patch.object(compute_workers, "_entries", side_effect=AssertionError("Listed profiles"))):
            result = recheck_ssh_worker(self.data, "Worker-1")
        self.assertEqual(read.call_count, 1)
        self.assertEqual(read.call_args.args[1], self.profile.name)
        self.exchange.assert_called_once()
        self.assertEqual(result.state, "verified")
        self.assertEqual(result.worker.model_dump(), {
            "worker_id": "Worker-1", "protocol_version": 1, "agent_version": "0.1.0",
            "capabilities": ("probe", "request_stop"),
        })
        self.assertEqual(self.saved_state(), before)
        self.assertEqual(original_pin_file.read_text(), "a different pin")
        self.assertFalse(self.snapshots[0].parent.exists())

    def test_rejects_missing_and_nonexact_ids_and_creates_no_store(self):
        unavailable = SshWorkerRecheck("profile_unavailable")
        with patch.object(ssh_recheck, "_read_profile", wraps=ssh_recheck._read_profile) as read:
            for worker_id in ("../Worker-1", "Worker-1.json", "local", "A" * 129):
                self.assertEqual(recheck_ssh_worker(self.data, worker_id), unavailable)
            read.assert_not_called()
        for worker_id in ("worker-1", "WORKER-1", "Worker-2"):
            self.assertEqual(recheck_ssh_worker(self.data, worker_id), unavailable)
        missing = self.root / "missing"
        self.assertEqual(recheck_ssh_worker(missing, "Worker-1"), unavailable)
        self.assertFalse(missing.exists())
        self.exchange.assert_not_called()

    def test_refuses_malformed_profiles_before_checking_the_identity_or_handshaking(self):
        cases = (
            b"{not-json", b"x" * (MAX_PROFILE_BYTES + 1),
            (json.dumps(self.record)[:-1] + ', "port": 2222}').encode(),
            *(json.dumps(self.record | changes).encode() for changes in (
                {"host_id": "Worker-2"}, {"timeout": 61}, {"capabilities": ["probe"]},
                {"host_key_pin": self.pin.replace("2222", "2223")}, {"known_hosts": str(self.root / "other-pin")},
            )),
        )
        with patch.object(ssh_recheck, "_check_identity", side_effect=AssertionError("Checked identity")):
            for raw in cases:
                self.profile.write_bytes(raw)
                self.assertEqual(recheck_ssh_worker(self.data, "Worker-1"), SshWorkerRecheck("profile_unavailable"))
        self.exchange.assert_not_called()

    def test_refuses_untrusted_store_paths_and_profile_files(self):
        unavailable = SshWorkerRecheck("profile_unavailable")
        alias = self.root / "linked-data"
        alias.symlink_to(self.data, target_is_directory=True)
        self.assertEqual(recheck_ssh_worker(alias, "Worker-1"), unavailable)
        for directory, mode in ((self.root, 0o777), (self.data, 0o770), (self.store, 0o755)):
            directory.chmod(mode)
            self.assertEqual(recheck_ssh_worker(self.data, "Worker-1"), unavailable)
            directory.chmod(0o700)
        self.profile.chmod(0o640)
        self.assertEqual(recheck_ssh_worker(self.data, "Worker-1"), unavailable)
        self.profile.chmod(0o600)
        target = self.root / "profile"
        os.link(self.profile, target)
        self.assertEqual(recheck_ssh_worker(self.data, "Worker-1"), unavailable)
        self.profile.unlink()
        self.profile.symlink_to(target)
        self.assertEqual(recheck_ssh_worker(self.data, "Worker-1"), unavailable)
        self.profile.unlink()
        os.mkfifo(self.profile, 0o600)
        self.assertEqual(recheck_ssh_worker(self.data, "Worker-1"), unavailable)
        self.exchange.assert_not_called()

    def test_refuses_untrusted_identity_paths_before_creating_the_pin_snapshot(self):
        key_link = self.root / "key-link"
        key_link.symlink_to(self.identity)
        parent_link = self.root / "parent-link"
        parent_link.symlink_to(self.root, target_is_directory=True)
        with patch.object(ssh_recheck, "_pin_snapshot", side_effect=AssertionError("Created snapshot")):
            for path in (key_link, parent_link / self.identity.name, self.root / ".." / self.root.name / self.identity.name):
                self.save(identity_file=str(path))
                self.assertEqual(recheck_ssh_worker(self.data, "Worker-1"), SshWorkerRecheck("profile_unavailable"))
            self.save()
            self.identity.chmod(0o644)
            self.assertEqual(recheck_ssh_worker(self.data, "Worker-1"), SshWorkerRecheck("profile_unavailable"))
        self.exchange.assert_not_called()

    def test_live_verification_failures_are_redacted_and_do_not_retry_or_change_saved_state(self):
        before = self.saved_state()
        original_reply = self.reply
        for error, changes, state in (
            (ssh_worker.SshUnavailable("private host key error"), {}, "verification_failed"),
            (ssh_worker.SshTimedOut("private SSH timeout details"), {}, "timed_out"),
            (None, {"host_id": "private remote ID"}, "verification_failed"),
            (None, {"version": 2}, "verification_failed"),
            (None, {"agent_version": "private remote version"}, "verification_failed"),
            (None, {"capabilities": ["private remote capability"]}, "verification_failed"),
        ):
            with self.subTest(state=state, changes=changes):
                self.exchange.reset_mock()
                self.exchange_error, self.reply = error, original_reply | changes
                self.assertEqual(recheck_ssh_worker(self.data, "Worker-1"), SshWorkerRecheck(state))
                self.exchange.assert_called_once()
                self.assertFalse(self.snapshots[-1].parent.exists())
                self.assertEqual(self.saved_state(), before)

    def test_a_compatible_live_upgrade_still_refuses_changed_enrollment_evidence(self):
        self.reply["agent_version"] = self.installed_version.return_value = "0.2.0"
        before = self.saved_state()
        self.assertEqual(recheck_ssh_worker(self.data, "Worker-1"), SshWorkerRecheck("verification_changed"))
        self.exchange.assert_called_once()
        self.assertEqual(self.saved_state(), before)
        self.assertFalse(self.snapshots[0].parent.exists())
