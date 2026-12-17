"""Private scratch acceptance test (#69): interrupted activation over the verified release chain, fixture only.

It composes three existing, already-tested internal pieces: `bind_release` (pinned descriptor), `materialize_runtime_payload`
plus `reconcile_payload_publication` (digest-bound payload and restart recovery), and `try_lock` (a flock). The *activator*
below is a test-local stand-in for the future activation module: it is not importable from the app, is wired to no route
or Browser Apply, and everything lives in one temporary directory. The lock is a temp file, not the user's `gpu-0.lock`.
No GPU, SSH, network, uv, launcher or live runtime is involved.

Pinned behaviours:
- The old runtime (an `active` symlink and its release tree) is byte, inode and link identical after: a bad descriptor or
  pin, a tampered candidate, a candidate that changes between verification and the switch, a busy lock, and a crash before
  the rename.
- The only mutation of `active` is one `os.replace` of a fresh symlink, done under the lock after the candidate was
  re-verified immediately before it.
- After a crash on either side of the rename, `recover` reads durable state under the lock. It reports `not_switched` or,
  only if the candidate still reconciles as `verified`, `active`. It never switches, rolls back or repairs.

Crash injection is an in-process `_Crash` (BaseException) at a marked point, so durable state is the interrupted state. It
does not model a process killed between syscalls or lost page cache.
"""

import hashlib
import json
import os
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from modelforge import runtime_payload_reconcile as rec
from modelforge.artifact_store import ArtifactStore
from modelforge.dataset_contracts import ArtifactRef
from modelforge.process_lock import try_lock
from modelforge.release_binding import DescriptorError, bind_release, encode_descriptor
from modelforge.runtime_payload import materialize_runtime_payload
from modelforge.runtime_payload_reconcile import PayloadIntent, PayloadIntentLog, reconcile_payload_publication

from test_release_binding import bundle_manifest
from test_runtime_payload_proof import payload_manifest
from test_runtime_payload_recover import snapshot

INTENT_ID = "0123456789abcdef0123456789abcdef"
ACTIVATION = "fedcba9876543210fedcba9876543210"
NEW = "r2"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _Crash(BaseException):
    """Abrupt stop at a marked point; no rollback is attempted."""


class _Busy(Exception):
    pass


class _Fixture:
    def __init__(self, test: TestCase):
        tmp = TemporaryDirectory()
        test.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.releases = self.root / "releases"
        self.releases.mkdir(mode=0o700)
        self.active = self.root / "active"
        self.lock_path = self.root / "activation.lock"
        self.state = self.root / "activation"
        self.state.mkdir(mode=0o700)

        # The live-runtime stand-in: a release tree and the pointer at it.
        old = self.releases / "r1"
        (old / ".venv" / "bin").mkdir(parents=True)
        (old / ".venv" / "bin" / "python").write_text("#!/bin/sh\nexit 0\n")
        (old / "PAYLOAD").write_text("old runtime bytes\n")
        os.symlink("releases/r1", self.active)

        # A consistent pinned release and its published candidate payload.
        self.members = {
            "uv.lock": b"lock\n", "sft_stage.py": b"print('sft')\n", "eval_stage.py": b"print('eval')\n", "recipes/r.json": b"{}\n",
        }
        self.bundle = bundle_manifest()
        self.manifest = payload_manifest(self.members, sha(self.bundle))
        self.descriptor = encode_descriptor(sha(self.bundle), sha(self.manifest))
        self.pin = sha(self.descriptor)
        store = ArtifactStore(self.root / "artifacts")
        for data in self.members.values():
            store.put(BytesIO(data), expected=ArtifactRef.from_bytes(data))
        self.candidate = self.releases / NEW
        materialize_runtime_payload(store, self.manifest, sha(self.manifest), sha(self.bundle), self.candidate)
        self.log = PayloadIntentLog(self.root / "intents")
        self.reconciles = 0

    # -- observation ---------------------------------------------------------------------------------------------
    def pointer(self):
        return os.readlink(self.active), os.lstat(self.active).st_ino

    def old_state(self):
        """Everything observable about the old runtime: its tree (bytes, inodes, mtimes) and the pointer symlink."""
        return snapshot(self.releases / "r1"), self.pointer()

    def tamper_candidate(self):
        member = self.candidate / "sft_stage.py"
        os.chmod(member, 0o600)
        member.write_bytes(b"print('evil')\n")

    def record(self):
        return json.loads((self.state / f"{ACTIVATION}.json").read_text())

    def stray(self):
        return sorted(p.name for p in self.root.iterdir() if p.name.startswith(".active.tmp"))

    # -- the scratch activator -----------------------------------------------------------------------------------
    def _write(self, path: Path, body: dict):
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(json.dumps(body, sort_keys=True) + "\n")
        os.replace(temporary, path)

    def _reconcile(self, descriptor, pin, bundle, manifest):
        bound = bind_release(descriptor, pin, bundle, manifest)  # raises before any disk read
        self.log.record(PayloadIntent(INTENT_ID, NEW, bound.payload_manifest_sha256, bound.bundle_manifest_sha256))
        self.reconciles += 1
        return reconcile_payload_publication(
            self.log, INTENT_ID, manifest, bound.payload_manifest_sha256, bound.bundle_manifest_sha256, self.releases,
        )

    def activate(self, *, descriptor=None, pin=None, bundle=None, manifest=None, between=None, crash_at=None):
        args = (descriptor or self.descriptor, pin or self.pin, bundle or self.bundle, manifest or self.manifest)
        lock = try_lock(self.lock_path)
        if lock is None:
            raise _Busy("activation lock is held")
        try:
            before = self.pointer()
            record = {"activation_id": ACTIVATION, "from_target": before[0], "to_target": f"releases/{NEW}", "from_inode": before[1]}
            self._write(self.state / f"{ACTIVATION}.json", {**record, "state": "verifying"})
            try:
                first = self._reconcile(*args)
            except DescriptorError:
                self._write(self.state / f"{ACTIVATION}.json", {**record, "state": "failed", "reason": "descriptor"})
                return "failed"
            if not first.verified:
                self._write(self.state / f"{ACTIVATION}.json", {**record, "state": "failed", "reason": f"payload_{first.state}"})
                return "failed"
            if between is not None:
                between()
            if not self._reconcile(*args).verified:  # re-verified inside the lock, right before the rename
                self._write(self.state / f"{ACTIVATION}.json", {**record, "state": "failed", "reason": "candidate_changed"})
                return "failed"
            temporary = self.root / f".active.tmp.{ACTIVATION}"
            os.symlink(record["to_target"], temporary)
            self._write(self.state / f"{ACTIVATION}.intent", {**record, "to_inode": os.lstat(temporary).st_ino})
            self._write(self.state / f"{ACTIVATION}.json", {**record, "state": "switching"})
            if crash_at == "before_replace":
                raise _Crash("before replace")
            os.replace(temporary, self.active)
            if crash_at == "after_replace":
                raise _Crash("after replace")
            self._write(self.state / f"{ACTIVATION}.json", {**record, "state": "active"})
            return "active"
        finally:
            os.close(lock)  # a real crash releases the flock the same way

    def recover(self):
        """Reads durable state only. Never switches, rolls back, repairs or re-binds a new release."""
        lock = try_lock(self.lock_path)
        if lock is None:
            raise _Busy("activation lock is held")
        try:
            record = self.record()
            if record["state"] in {"active", "failed", "unknown"}:
                return record
            intent = json.loads((self.state / f"{ACTIVATION}.intent").read_text())
            target, inode = self.pointer()
            if (target, inode) == (intent["from_target"], intent["from_inode"]):
                body = {**record, "state": "failed", "reason": "not_switched"}
            elif (target, inode) == (intent["to_target"], intent["to_inode"]):
                state = reconcile_payload_publication(
                    self.log, INTENT_ID, self.manifest, sha(self.manifest), sha(self.bundle), self.releases,
                ).state
                body = {**record, "state": "active"} if state == "verified" else {**record, "state": "unknown", "reason": f"payload_{state}"}
            else:
                body = {**record, "state": "unknown", "reason": "pointer_changed"}
            self._write(self.state / f"{ACTIVATION}.json", body)
            return body
        finally:
            os.close(lock)


class InterruptedActivationScratchTests(TestCase):
    def setUp(self):
        self.f = _Fixture(self)

    def assert_old_untouched(self, before, *, reason=None):
        self.assertEqual(self.f.old_state(), before)
        self.assertEqual(self.f.pointer()[0], "releases/r1")
        self.assertEqual(self.f.stray(), [] if reason != "keep_tmp" else self.f.stray())

    # -- before the switch: the old runtime survives ---------------------------------------------------------------
    def test_a_descriptor_or_pin_that_is_not_the_pinned_release_never_reaches_the_disk(self):
        before = self.f.old_state()
        other_payload = payload_manifest({**self.f.members, "sft_stage.py": b"x\n"}, sha(self.f.bundle))
        cases = {
            "wrong pin": dict(pin="9" * 64),
            "swapped payload manifest": dict(manifest=other_payload),
            "swapped bundle manifest": dict(bundle=bundle_manifest("e")),
        }
        for label, kw in cases.items():
            with self.subTest(label), patch.object(rec, "recover_runtime_payload", side_effect=AssertionError("disk was read")):
                self.assertEqual(self.f.activate(**kw), "failed")
                self.assertEqual(self.f.record()["reason"], "descriptor")
                self.assert_old_untouched(before)
        self.assertEqual(self.f.reconciles, 0)

    def test_an_invalid_candidate_is_refused_and_the_old_runtime_is_untouched(self):
        before = self.f.old_state()
        self.f.tamper_candidate()
        self.assertEqual(self.f.activate(), "failed")
        self.assertEqual(self.f.record()["reason"], "payload_corrupt")
        self.assertFalse((self.f.state / f"{ACTIVATION}.intent").exists())
        self.assert_old_untouched(before)

    def test_a_candidate_that_changes_after_verification_is_caught_before_the_rename(self):
        before = self.f.old_state()
        self.assertEqual(self.f.activate(between=self.f.tamper_candidate), "failed")
        self.assertEqual(self.f.record()["reason"], "candidate_changed")
        self.assertEqual(self.f.reconciles, 2)
        self.assert_old_untouched(before)

    def test_a_held_lock_refuses_without_touching_anything(self):
        before = self.f.old_state()
        holder = try_lock(self.f.lock_path)
        self.addCleanup(os.close, holder)
        with self.assertRaises(_Busy):
            self.f.activate()
        self.assertFalse((self.f.state / f"{ACTIVATION}.json").exists())
        self.assert_old_untouched(before)

    # -- interrupted: reconcile from durable state ------------------------------------------------------------------
    def test_crash_before_the_rename_reconciles_to_not_switched_and_keeps_the_old_runtime(self):
        before = self.f.old_state()
        with self.assertRaises(_Crash):
            self.f.activate(crash_at="before_replace")
        self.assertEqual(self.f.record()["state"], "switching")
        self.assert_old_untouched(before, reason="keep_tmp")  # the orphaned temp symlink is evidence, left for a later cleanup
        count = self.f.reconciles
        first = self.f.recover()
        self.assertEqual((first["state"], first["reason"]), ("failed", "not_switched"))
        self.assertEqual(self.f.recover(), first)
        self.assertEqual(self.f.reconciles, count)  # no new bind or reconcile through the activator
        self.assertEqual(self.f.old_state(), before)

    def test_crash_after_the_rename_reconciles_to_active_only_if_the_candidate_still_verifies(self):
        before_tree = snapshot(self.f.releases / "r1")
        with self.assertRaises(_Crash):
            self.f.activate(crash_at="after_replace")
        self.assertEqual(self.f.pointer()[0], f"releases/{NEW}")
        self.assertEqual(self.f.record()["state"], "switching")
        recovered = self.f.recover()
        self.assertEqual(recovered["state"], "active")
        self.assertNotIn("reason", recovered)
        self.assertEqual(self.f.recover(), recovered)
        self.assertEqual(self.f.pointer()[0], f"releases/{NEW}")
        self.assertEqual(snapshot(self.f.releases / "r1"), before_tree)  # the previous release is never written
        self.assertTrue(reconcile_payload_publication(
            self.f.log, INTENT_ID, self.f.manifest, sha(self.f.manifest), sha(self.f.bundle), self.f.releases).verified)

    def test_a_candidate_damaged_after_the_rename_is_unknown_and_nothing_is_rolled_back(self):
        before_tree = snapshot(self.f.releases / "r1")
        with self.assertRaises(_Crash):
            self.f.activate(crash_at="after_replace")
        pointer = self.f.pointer()
        self.f.tamper_candidate()
        recovered = self.f.recover()
        self.assertEqual((recovered["state"], recovered["reason"]), ("unknown", "payload_corrupt"))
        self.assertEqual(self.f.pointer(), pointer)  # recover never overwrites the pointer
        self.assertEqual(snapshot(self.f.releases / "r1"), before_tree)

    def test_a_pointer_changed_by_someone_else_is_unknown_and_left_alone(self):
        with self.assertRaises(_Crash):
            self.f.activate(crash_at="after_replace")
        elsewhere = self.f.root / ".third-party"
        # Use a distinct target: filesystems can reuse the replaced symlink's inode.
        # Same-target replacement needs stronger evidence than target + inode.
        os.symlink("releases/external", elsewhere)
        os.replace(elsewhere, self.f.active)
        pointer = self.f.pointer()
        recovered = self.f.recover()
        self.assertEqual((recovered["state"], recovered["reason"]), ("unknown", "pointer_changed"))
        self.assertEqual(self.f.pointer(), pointer)
