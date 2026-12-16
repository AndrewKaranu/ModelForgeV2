"""#69: restart reconciliation of a persisted, intended runtime payload publication (`modelforge.runtime_payload_reconcile`).

Internal lifecycle slice. It reads a saved intent, re-derives the destination from a caller-supplied releases folder,
re-verifies the exact payload and bundle digests through `recover_runtime_payload`, and reports one of four states. It
never writes, repairs, publishes, switches a pointer or activates anything. Temporary folders only; no network, GPU, SSH.
"""

import ast
import hashlib
import inspect
import json
import os
import shutil
import stat
import textwrap
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from modelforge import runtime_payload, runtime_payload_reconcile as rec
from modelforge.runtime_payload_reconcile import (
    CorruptIntent, IntentMismatch, PayloadIntent, PayloadIntentLog, UnknownIntent, reconcile_payload_publication,
)

from test_runtime_payload_materialize import BUNDLE, Fixture
from test_runtime_payload_recover import snapshot

ID = "0123456789abcdef0123456789abcdef"


class ReconcileFixture(Fixture):
    def __init__(self, test: TestCase, members=None):
        super().__init__(test, members)
        self.log = PayloadIntentLog(self.dir / "intents")
        self.intent = PayloadIntent(ID, "r1", self.digest, BUNDLE)
        self.log.record(self.intent)

    def reconcile(self, **kw):
        args = dict(raw=self.manifest, trusted_payload_sha256=self.digest, trusted_bundle_sha256=BUNDLE, releases_root=self.parent)
        args.update(kw)
        return reconcile_payload_publication(self.log, ID, **args)


class IntentLogTests(TestCase):
    def test_shared_or_linked_intent_directory_is_refused(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            public = root / "public"
            public.mkdir(mode=0o755)
            public.chmod(0o755)
            alias = root / "alias"
            alias.symlink_to(public, target_is_directory=True)
            for directory in (public, alias):
                with self.assertRaises(rec.IntentError):
                    PayloadIntentLog(directory)

    def test_record_is_private_replayable_and_binds_the_exact_values(self):
        f = ReconcileFixture(self)
        path = f.dir / "intents" / f"{ID}.json"
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(path.parent.stat().st_mode), 0o700)
        self.assertEqual(f.log.record(f.intent), f.intent)  # replay: same record, nothing rewritten
        self.assertEqual(f.log.get(ID), f.intent)
        for other in (
            PayloadIntent(ID, "r2", f.digest, BUNDLE), PayloadIntent(ID, "r1", "c" * 64, BUNDLE), PayloadIntent(ID, "r1", f.digest, "d" * 64),
        ):
            with self.subTest(other=other), self.assertRaises(IntentMismatch):
                f.log.record(other)
        self.assertEqual(f.log.get(ID), f.intent)

    def test_malformed_values_are_refused_before_anything_is_written(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        log = PayloadIntentLog(Path(tmp.name) / "intents")
        good = dict(intent_id=ID, release_name="r1", payload_sha256="a" * 64, bundle_sha256="b" * 64)
        for field, bad in {
            "intent_id": ["", "ABC", ID.upper(), ID[:-1], None], "release_name": ["", ".hidden", "a/b", "..", "a\0b", "x" * 200, None],
            "payload_sha256": ["", "A" * 64, "a" * 63, None], "bundle_sha256": ["", "B" * 64, "b" * 65, None],
        }.items():
            for value in bad:
                with self.subTest(field=field, value=value), self.assertRaises(rec.IntentError):
                    log.record(PayloadIntent(**{**good, field: value}))
        self.assertEqual(list(log.root.iterdir()), [])

    def test_the_record_holds_no_path_and_a_planted_path_or_extra_field_is_corrupt(self):
        f = ReconcileFixture(self)
        path = f.dir / "intents" / f"{ID}.json"
        text = path.read_text()
        self.assertNotIn(str(f.dir), text)
        self.assertEqual(set(json.loads(text)), {"schema", "intent_id", "release_name", "payload_sha256", "bundle_sha256"})
        for label, edit in {
            "destination field": lambda b: b.update(destination=str(f.out)),
            "traversing name": lambda b: b.update(release_name="../releases/r1"),
            "absolute name": lambda b: b.update(release_name=str(f.out)),
            "other id": lambda b: b.update(intent_id="f" * 32),
            "schema": lambda b: b.update(schema=2),
            "bad digest": lambda b: b.update(payload_sha256="zz"),
        }.items():
            with self.subTest(label):
                changed = json.loads(text)
                edit(changed)
                path.write_text(json.dumps(changed))
                with self.assertRaises(CorruptIntent):
                    f.log.get(ID)
        for label, raw in {"truncated": text[:20], "empty": "", "repeated key": text.replace('"schema"', '"schema": 1, "schema"', 1)}.items():
            with self.subTest(label):
                path.write_text(raw)
                with self.assertRaises(CorruptIntent):
                    f.log.get(ID)
        path.unlink()
        with self.assertRaises(UnknownIntent):
            f.log.get(ID)

    def test_a_linked_record_is_refused(self):
        f = ReconcileFixture(self)
        path = f.dir / "intents" / f"{ID}.json"
        elsewhere = f.dir / "elsewhere"
        elsewhere.write_bytes(path.read_bytes())
        path.unlink()
        path.symlink_to(elsewhere)
        with self.assertRaises(CorruptIntent):
            f.log.get(ID)


class ReconcileTests(TestCase):
    def assert_read_only(self, f: ReconcileFixture, before_releases: dict, before_intents: dict):
        self.assertEqual(snapshot(f.parent), before_releases)
        self.assertEqual(snapshot(f.dir / "intents"), before_intents)

    def run_and_check(self, f: ReconcileFixture, expected: str, **kw):
        releases, intents = snapshot(f.parent), snapshot(f.dir / "intents")
        result = f.reconcile(**kw)
        self.assertEqual(result.state, expected)
        self.assertEqual((result.intent_id, result.release_name, result.payload_sha256, result.bundle_sha256), (ID, "r1", f.digest, BUNDLE))
        self.assert_read_only(f, releases, intents)
        self.assertEqual(f.reconcile(**kw), result)  # idempotent, and still changes nothing
        self.assert_read_only(f, releases, intents)
        return result

    def test_a_complete_published_payload_is_verified_again_after_restart_without_any_write(self):
        f = ReconcileFixture(self)
        f.run()
        result = self.run_and_check(f, "verified")
        self.assertTrue(result.verified)

    def test_a_publication_interrupted_before_the_parent_sync_is_unconfirmed_then_verifiable(self):
        f = ReconcileFixture(self)
        f.run()
        real = os.fsync

        def fsync(fd):
            if stat.S_ISDIR(os.fstat(fd).st_mode):
                raise OSError("sync failed")
            return real(fd)

        with patch.object(runtime_payload.os, "fsync", fsync):
            result = self.run_and_check(f, "durability_unconfirmed")
        self.assertFalse(result.verified)
        self.assertTrue(f.reconcile().verified)

    def test_nothing_published_is_absent_and_leaves_an_abandoned_draft_alone(self):
        f = ReconcileFixture(self)
        self.assertFalse(self.run_and_check(f, "absent").verified)
        draft = f.parent / ".r1.draft"
        draft.mkdir(mode=0o700)
        (draft / "uv.lock").write_bytes(f.members["uv.lock"])
        self.assertFalse(self.run_and_check(f, "absent").verified)
        self.assertTrue((draft / "uv.lock").exists())
        missing_parent = f.reconcile(releases_root=f.dir / "no-such-folder")
        self.assertEqual(missing_parent.state, "absent")

    def test_member_disappearing_during_verification_is_not_an_absent_release(self):
        f = ReconcileFixture(self)
        f.run()
        for error in (runtime_payload.PayloadMissingError("pinned member missing"), FileNotFoundError()):
            with patch.object(rec, "recover_runtime_payload", side_effect=error):
                self.assertEqual(f.reconcile().state, "corrupt")

    def test_damage_is_corrupt_never_verified_and_never_repaired(self):
        edits = {
            "changed member": lambda f: (f.out / "sft_stage.py").write_bytes(b"evil"),
            "missing member": lambda f: (f.out / "eval_stage.py").unlink(),
            "extra entry": lambda f: (f.out / "extra.py").write_bytes(b"x"),
            "wrong mode": lambda f: (f.out / "uv.lock").chmod(0o644),
            "member link": lambda f: (f.out / "uv.lock").unlink() or (f.out / "uv.lock").symlink_to(f.dir / "nowhere"),
            "hard link": lambda f: os.link(f.out / "uv.lock", f.dir / "alias"),
            "destination is a link": lambda f: (f.out.rename(f.dir / "moved"), f.out.symlink_to(f.dir / "moved")),
            "destination is a file": lambda f: (shutil.rmtree(f.out), f.out.write_bytes(b"x")),
            "open destination": lambda f: f.out.chmod(0o755),
        }
        for label, edit in edits.items():
            with self.subTest(label):
                f = ReconcileFixture(self)
                f.run()
                edit(f)
                result = self.run_and_check(f, "corrupt")
                self.assertFalse(result.verified)

    def test_a_payload_under_another_name_than_the_intent_names_is_not_accepted(self):
        f = ReconcileFixture(self)
        f.run(out=f.parent / "r2")
        self.assertEqual(f.reconcile().state, "absent")

    def test_the_destination_comes_from_the_caller_not_from_the_record(self):
        f = ReconcileFixture(self)
        f.run()
        other = f.dir / "other-releases"
        other.mkdir(mode=0o700)
        self.assertEqual(f.reconcile(releases_root=other).state, "absent")
        with self.assertRaises(runtime_payload.PayloadError):
            f.reconcile(releases_root=Path("relative"))

    def test_trust_comes_from_the_caller_and_a_mismatch_stops_before_the_disk_is_read(self):
        f = ReconcileFixture(self)
        f.run()
        evil = f.forged(lambda r: r["files"].__setitem__("sft_stage.py", runtime_payload.ArtifactRef.from_bytes(b"evil").model_dump()))
        with patch.object(rec, "recover_runtime_payload", side_effect=AssertionError("disk was read")):
            with self.assertRaises(IntentMismatch):  # the saved digests are not the caller's digests
                f.reconcile(trusted_payload_sha256=hashlib.sha256(evil).hexdigest(), raw=evil)
            with self.assertRaises(IntentMismatch):
                f.reconcile(trusted_bundle_sha256="e" * 64)
            with self.assertRaises(runtime_payload.PayloadError):  # bytes that don't hash to the digests
                f.reconcile(raw=evil)
            with self.assertRaises(UnknownIntent):
                reconcile_payload_publication(f.log, "f" * 32, raw=f.manifest, trusted_payload_sha256=f.digest,
                                              trusted_bundle_sha256=BUNDLE, releases_root=f.parent)
        # a forged record that names the forger's digests is still refused by the caller's trusted values
        path = f.dir / "intents" / f"{ID}.json"
        body = json.loads(path.read_text())
        body["payload_sha256"] = hashlib.sha256(evil).hexdigest()
        path.write_text(json.dumps(body))
        with self.assertRaises(IntentMismatch):
            f.reconcile()

    def test_a_corrupt_or_missing_intent_gives_no_state_at_all(self):
        f = ReconcileFixture(self)
        f.run()
        (f.dir / "intents" / f"{ID}.json").write_text("{")
        with self.assertRaises(CorruptIntent):
            f.reconcile()

    def test_the_previous_active_runtime_is_untouched_in_every_state(self):
        for label, prepare in {
            "verified": lambda f: f.run(), "absent": lambda f: None,
            "corrupt": lambda f: (f.run(), (f.out / "sft_stage.py").write_bytes(b"evil")),
        }.items():
            with self.subTest(label):
                f = ReconcileFixture(self)
                old = f.parent / "old"
                old.mkdir(mode=0o700)
                (old / "uv.lock").write_bytes(b"old lock")
                active = f.dir / "active"
                active.symlink_to("releases/old")
                prepare(f)
                links, tree, inode = os.readlink(active), snapshot(old), os.lstat(active).st_ino
                f.reconcile()
                self.assertEqual((os.readlink(active), snapshot(old), os.lstat(active).st_ino), (links, tree, inode))
                self.assertEqual(sorted(p.name for p in f.dir.iterdir() if p.name.startswith("active")), ["active"])

    def test_no_active_pointer_is_created_when_there_was_none(self):
        f = ReconcileFixture(self)
        f.run()
        before = {p.name for p in f.dir.iterdir()}
        f.reconcile()
        self.assertEqual({p.name for p in f.dir.iterdir()}, before)


class BoundaryTests(TestCase):
    def test_reconcile_has_no_write_switch_or_activation_primitive(self):
        names = set()
        for func in (reconcile_payload_publication, rec._outcome):
            tree = ast.parse(textwrap.dedent(inspect.getsource(func)))
            names |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        banned = {
            "write", "write_new", "write_text", "write_bytes", "mkdir", "rename", "replace", "unlink", "rmdir", "symlink", "link",
            "chmod", "fchmod", "open", "materialize_runtime_payload", "_remove_tree", "ArtifactStore", "load_training_setup",
            "try_lock", "wait_for_lock", "InstallJobJournal", "InstallOrchestrator", "activate", "active", "switch",
        }
        self.assertFalse(names & banned, names & banned)
        self.assertEqual(
            list(inspect.signature(reconcile_payload_publication).parameters),
            ["log", "intent_id", "raw", "trusted_payload_sha256", "trusted_bundle_sha256", "releases_root"],
        )

    def test_the_result_names_no_activation_and_the_module_imports_none(self):
        fields = set(rec.PayloadReconciliation.__dataclass_fields__)
        self.assertEqual(fields, {"intent_id", "release_name", "payload_sha256", "bundle_sha256", "state"})
        self.assertEqual(rec.STATES, ("verified", "durability_unconfirmed", "absent", "corrupt"))
        source = inspect.getsource(rec)
        for banned in ("sft_jobs", "install_runner", "install_job_journal", "release_bundle", "subprocess", "socket"):
            self.assertNotIn(f"import {banned}", source)
            self.assertNotIn(f"modelforge.{banned}", source)
