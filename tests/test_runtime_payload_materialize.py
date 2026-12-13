"""#69: digest-bound runtime payload assembly (`modelforge.runtime_payload`), not wired and not an activation.

Everything runs in temporary folders against a local `ArtifactStore`. Nothing here installs, runs uv, a GPU, SSH or the
network. The payload manifest format is the one test_runtime_payload_proof.py already proved; the release-bundle schema is
untouched and is re-verified at the end.
"""

import ast
import hashlib
import inspect
import json
import os
import stat
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from modelforge import release_bundle, runtime_payload
from modelforge.artifact_store import ArtifactIntegrityError, ArtifactStore
from modelforge.dataset_contracts import ArtifactRef
from modelforge.process_lock import try_lock
from modelforge.release_bundle import RECORD_KEYS, build_bundle, verify_bundle
from modelforge.runtime_payload import PayloadBusyError, PayloadError, materialize_runtime_payload, publish_lock_path
from modelforge.sft_jobs import load_training_setup

from test_release_bundle import ROOT, ROOT_PYPROJECT, RUNTIME, make_wheel
from test_runtime_payload_proof import checkout_members, payload_manifest

BUNDLE = "a" * 64
CHUNK = 1024 * 1024


class SpyStore(ArtifactStore):
    """Records opens and lets a test swap the stream returned after the store's own verification."""

    def __init__(self, root: Path):
        super().__init__(root)
        self.opened: list[str] = []
        self.reads: list[int | None] = []
        self.replace = None  # callable(rel_ref, data) -> bytes

    def open(self, ref):
        stream = super().open(ref)
        self.opened.append(ref.sha256)
        data = stream.read()
        stream.close()
        if self.replace is not None:
            data = self.replace(ref, data)
        reads = self.reads

        class Spy(BytesIO):
            def read(self, size=-1):
                reads.append(size)
                return super().read(size)

        return Spy(data)


class Fixture:
    def __init__(self, test: TestCase, members: dict[str, bytes] | None = None):
        tmp = TemporaryDirectory()
        test.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name).resolve()
        self.members = members if members is not None else {
            "uv.lock": b"lock\n", "sft_stage.py": b"print('sft')\n", "eval_stage.py": b"print('eval')\n",
            "recipes/r.json": b"{}\n",
        }
        self.manifest = payload_manifest(self.members, BUNDLE)
        self.digest = hashlib.sha256(self.manifest).hexdigest()
        self.store = SpyStore(self.dir / "artifacts")
        for data in self.members.values():
            self.store.put(BytesIO(data), expected=ArtifactRef.from_bytes(data))
        self.parent = self.dir / "releases"
        self.parent.mkdir(mode=0o700)
        self.out = self.parent / "r1"

    def object(self, rel: str) -> Path:
        return self.store.objects / ArtifactRef.from_bytes(self.members[rel]).sha256

    def run(self, raw=None, digest=None, bundle=BUNDLE, out=None):
        return materialize_runtime_payload(
            self.store, self.manifest if raw is None else raw, digest or self.digest, bundle, out or self.out,
        )

    def forged(self, edit) -> bytes:
        record = json.loads(self.manifest)
        edit(record)
        return (json.dumps(record, sort_keys=True) + "\n").encode()

    def assert_nothing_left(self, test: TestCase):
        test.assertFalse(os.path.lexists(self.out))
        test.assertEqual([p.name for p in self.parent.iterdir() if p.name != publish_lock_path(self.out).name], [])


class MaterializeTests(TestCase):
    def test_exact_members_are_published_privately_and_load_as_a_training_runtime(self):
        f = Fixture(self, checkout_members())
        self.assertEqual(f.run(), f.out)
        for rel, data in f.members.items():
            self.assertEqual((f.out / rel).read_bytes(), data, rel)
            self.assertEqual(stat.S_IMODE((f.out / rel).stat().st_mode), 0o600, rel)
        self.assertEqual(stat.S_IMODE(f.out.stat().st_mode), 0o700)
        found = {p.relative_to(f.out).as_posix() for p in f.out.rglob("*") if p.is_file()}
        self.assertEqual(found, set(f.members))
        self.assertEqual({p.name for p in f.parent.iterdir()}, {"r1", publish_lock_path(f.out).name})
        (f.out / ".venv" / "bin").mkdir(parents=True)
        (f.out / ".venv" / "bin" / "python").write_bytes(b"")  # load_training_setup only checks that it exists
        setup = load_training_setup(f.out)
        self.assertTrue(setup.recipes)

    def test_copy_streams_in_bounded_chunks_from_the_store_and_never_reads_it_whole(self):
        big = b"".join(hashlib.sha256(bytes([i])).digest() * 4096 for i in range(20))  # 2.5 MiB
        f = Fixture(self, {"uv.lock": b"l", "sft_stage.py": big, "eval_stage.py": b"e", "recipes/r.json": b"{}"})
        f.store.reads.clear()
        f.run()
        self.assertGreater(len(big), 2 * CHUNK)
        self.assertTrue(f.store.reads)
        self.assertTrue(all(isinstance(n, int) and 0 < n <= CHUNK for n in f.store.reads), f.store.reads)
        self.assertEqual((f.out / "sft_stage.py").read_bytes(), big)

    def test_size_limits_apply_before_any_store_read(self):
        f = Fixture(self)
        cases = {
            "manifest": {"MAX_MANIFEST_BYTES": len(f.manifest) - 1},
            "member": {"MAX_MEMBER_BYTES": len(f.members["sft_stage.py"]) - 1},
            "total": {"MAX_TOTAL_BYTES": sum(map(len, f.members.values())) - 1},
            "count": {"MAX_MEMBERS": len(f.members) - 1},
        }
        for label, limits in cases.items():
            with self.subTest(label), patch.multiple(runtime_payload, **limits):
                with self.assertRaises(PayloadError):
                    f.run()
                self.assertEqual(f.store.opened, [])
                f.assert_nothing_left(self)

    def test_bytes_that_change_after_the_stores_check_are_refused_and_nothing_is_published(self):
        for label, change in {
            "same size": lambda d: bytes([d[0] ^ 1]) + d[1:],
            "longer": lambda d: d + b"x",
            "shorter": lambda d: d[:-1],
            "empty": lambda d: b"",
        }.items():
            with self.subTest(label):
                f = Fixture(self)
                f.store.replace = lambda ref, data: change(data) if ref == ArtifactRef.from_bytes(f.members["sft_stage.py"]) else data
                with self.assertRaises(ArtifactIntegrityError):
                    f.run()
                f.assert_nothing_left(self)

    def test_a_member_that_fails_part_way_leaves_no_destination_and_no_staging(self):
        for rel in Fixture(self).members:
            with self.subTest(rel):
                f = Fixture(self)
                f.object(rel).write_bytes(f.object(rel).read_bytes() + b"x")
                with self.assertRaises(ArtifactIntegrityError):
                    f.run()
                f.assert_nothing_left(self)

    def test_missing_stored_bytes_never_fall_back_to_the_checkout(self):
        f = Fixture(self, checkout_members())
        f.object("sft_stage.py").unlink()
        before = Path.cwd()
        os.chdir(RUNTIME)  # the original files are right here and must not be used
        self.addCleanup(os.chdir, before)
        with self.assertRaises(FileNotFoundError):
            f.run()
        os.chdir(before)
        f.assert_nothing_left(self)

    def test_the_manifest_is_trusted_only_through_the_separately_supplied_digest(self):
        f = Fixture(self)
        evil = f.forged(lambda r: r["files"].__setitem__("sft_stage.py", ArtifactRef.from_bytes(b"evil").model_dump()))
        for digest in (hashlib.sha256(b"other").hexdigest(), f.digest.upper(), "", None, 5, f.digest[:-1], hashlib.sha256(f.manifest).digest()):
            with self.subTest(digest=digest), self.assertRaises(PayloadError):
                materialize_runtime_payload(f.store, evil, digest, BUNDLE, f.out)
        with self.assertRaises(PayloadError):
            f.run(raw=evil)  # the right digest for a different manifest
        self.assertEqual(f.store.opened, [])
        f.assert_nothing_left(self)

    def test_the_trusted_bundle_digest_must_match_and_be_well_formed(self):
        f = Fixture(self)
        for bundle in ("b" * 64, "", None, BUNDLE.upper()):
            with self.subTest(bundle=bundle), self.assertRaises(PayloadError):
                materialize_runtime_payload(f.store, f.manifest, f.digest, bundle, f.out)
        self.assertEqual(f.store.opened, [])
        f.assert_nothing_left(self)

    def test_untrusted_manifest_shapes_are_refused_even_with_a_matching_digest(self):
        f = Fixture(self)
        extra = ArtifactRef.from_bytes(b"x").model_dump()

        def duplicate_key(raw: bytes) -> bytes:
            return raw.replace(b'"schema": 1', b'"schema": 1, "schema": 1', 1) if b'"schema": 1' in raw else raw

        cases = {
            "unknown member": lambda r: r["files"].__setitem__("extra.py", extra),
            "escape": lambda r: r["files"].__setitem__("recipes/../../evil.json", extra),
            "absolute": lambda r: r["files"].__setitem__("/etc/evil.json", extra),
            "nested recipe": lambda r: r["files"].__setitem__("recipes/a/b.json", extra),
            "hidden recipe": lambda r: r["files"].__setitem__("recipes/.json", extra),
            "no lock": lambda r: r["files"].pop("uv.lock"),
            "no eval": lambda r: r["files"].pop("eval_stage.py"),
            "no recipes": lambda r: r["files"].pop("recipes/r.json"),
            "bad ref": lambda r: r["files"].__setitem__("uv.lock", {"sha256": "zz", "size_bytes": 1}),
            "negative size": lambda r: r["files"].__setitem__("uv.lock", {"sha256": "0" * 64, "size_bytes": -1}),
            "extra ref key": lambda r: r["files"]["uv.lock"].__setitem__("mode", 0o777),
            "extra top key": lambda r: r.__setitem__("active", "x"),
            "schema 2": lambda r: r.__setitem__("schema", 2),
            "schema true": lambda r: r.__setitem__("schema", True),
            "files list": lambda r: r.__setitem__("files", []),
            "files null": lambda r: r.__setitem__("files", None),
        }
        for label, edit in cases.items():
            with self.subTest(label):
                raw = f.forged(edit)
                with self.assertRaises(PayloadError):
                    f.run(raw=raw, digest=hashlib.sha256(raw).hexdigest())
        for label, raw in {
            "duplicate key": duplicate_key(f.manifest), "not json": b"{", "list": b"[]", "nan": b'{"schema": NaN}', "binary": b"\xff\xfe",
        }.items():
            with self.subTest(label), self.assertRaises(PayloadError):
                f.run(raw=raw, digest=hashlib.sha256(raw).hexdigest())
        self.assertEqual(f.store.opened, [])
        f.assert_nothing_left(self)

    def test_an_existing_destination_of_any_kind_is_left_exactly_as_it_was(self):
        for label, make in {
            "empty dir": lambda p: p.mkdir(),
            "dir with file": lambda p: (p.mkdir(), (p / "keep").write_bytes(b"k")),
            "file": lambda p: p.write_bytes(b"k"),
            "dangling link": lambda p: p.symlink_to(p.parent / "nowhere"),
            "link to dir": lambda p: p.symlink_to(p.parent),
        }.items():
            with self.subTest(label):
                f = Fixture(self)
                make(f.out)
                before = (os.lstat(f.out).st_ino, sorted(p.name for p in f.out.iterdir()) if f.out.is_dir() and not f.out.is_symlink() else None)
                with self.assertRaises(FileExistsError):
                    f.run()
                after = (os.lstat(f.out).st_ino, sorted(p.name for p in f.out.iterdir()) if f.out.is_dir() and not f.out.is_symlink() else None)
                self.assertEqual(before, after)
                self.assertEqual(f.store.opened, [])
                self.assertEqual([p.name for p in f.parent.iterdir() if p.name.startswith(".") and not p.name.endswith(".lock")], [])

    def test_destination_must_be_a_new_name_in_a_real_existing_folder(self):
        f = Fixture(self)
        link = f.dir / "link"
        link.symlink_to(f.parent)
        for label, out in {
            "relative": Path("rel-out"),
            "missing parent": f.dir / "nope" / "r",
            "parent is a link": link / "r",
            "hidden name": f.parent / ".r",
            "dot": f.parent / ".",
        }.items():
            with self.subTest(label), self.assertRaises((PayloadError, FileNotFoundError, ValueError)):
                f.run(out=out)
        self.assertEqual(f.store.opened, [])
        self.assertEqual(list(f.parent.iterdir()), [])
        self.assertFalse(Path("rel-out").exists())

    def test_publication_is_one_rename_of_a_complete_verified_draft_and_then_the_parent_is_synced(self):
        f = Fixture(self)
        events = []
        real_rename, real_sync = runtime_payload._no_replace_rename(), runtime_payload.sync_directory

        def rename(parent_fd, src, dst):
            draft = f.parent / src
            events.append(("rename", os.fstat(parent_fd).st_ino == f.parent.stat().st_ino, {p.relative_to(draft).as_posix() for p in draft.rglob("*") if p.is_file()}, os.path.lexists(f.parent / dst)))
            return real_rename(parent_fd, src, dst)

        def sync(path):
            events.append(("sync", Path(path)))
            return real_sync(path)

        real_fsync = os.fsync

        def fsync(fd):
            events.append(("fsync", stat.S_ISDIR(os.fstat(fd).st_mode)))
            return real_fsync(fd)

        with patch.object(runtime_payload, "_no_replace_rename", return_value=rename), patch.object(runtime_payload, "sync_directory", sync):
            with patch.object(runtime_payload.os, "fsync", fsync):
                f.run()
        renames = [e for e in events if e[0] == "rename"]
        self.assertEqual(len(renames), 1)
        self.assertEqual(renames[0][1:], (True, set(f.members), False))  # same folder, complete, destination absent
        rename_index = events.index(renames[0])
        self.assertEqual(events[rename_index + 1:], [("sync", f.parent), ("fsync", True)])
        self.assertIn(("fsync", True), events[:rename_index])

    def test_a_failed_rename_leaves_no_destination_and_no_draft(self):
        f = Fixture(self)
        def refused(*args):
            raise OSError("no space")

        with patch.object(runtime_payload, "_no_replace_rename", return_value=refused):
            with self.assertRaises(OSError):
                f.run()
        f.assert_nothing_left(self)
        f.run()  # a later attempt is unaffected
        self.assertEqual((f.out / "uv.lock").read_bytes(), f.members["uv.lock"])

    def test_a_writer_holding_the_publish_lock_is_never_waited_for_or_disturbed(self):
        f = Fixture(self)
        held = try_lock(publish_lock_path(f.out))
        self.assertIsNotNone(held)
        self.addCleanup(os.close, held)
        with self.assertRaises(PayloadBusyError):
            f.run()
        self.assertEqual(f.store.opened, [])
        f.assert_nothing_left(self)

    def test_sync_failure_after_rename_reports_unknown_durability_without_replacement(self):
        f = Fixture(self)
        with patch.object(runtime_payload, "sync_directory", side_effect=OSError("sync failed")):
            with self.assertRaisesRegex(OSError, "published.*durability unconfirmed"):
                f.run()
        inode = f.out.stat().st_ino
        with self.assertRaises(FileExistsError):
            f.run()
        self.assertEqual(f.out.stat().st_ino, inode)
        for rel, data in f.members.items():
            self.assertEqual((f.out / rel).read_bytes(), data)

    def test_an_abandoned_draft_is_discarded_and_never_reused(self):
        f = Fixture(self)
        stale = f.parent / ".r1.draft"
        (stale / "recipes").mkdir(parents=True)
        (stale / "uv.lock").write_bytes(b"stale")
        (stale / "extra").write_bytes(b"stale")
        f.run()
        self.assertFalse(stale.exists())
        self.assertEqual({p.relative_to(f.out).as_posix() for p in f.out.rglob("*") if p.is_file()}, set(f.members))
        self.assertEqual((f.out / "uv.lock").read_bytes(), f.members["uv.lock"])

    def test_a_published_payload_is_never_rewritten_by_a_second_call(self):
        f = Fixture(self)
        f.run()
        inode = os.lstat(f.out / "uv.lock").st_ino
        with self.assertRaises(FileExistsError):
            f.run()
        self.assertEqual(os.lstat(f.out / "uv.lock").st_ino, inode)


class BoundaryTests(TestCase):
    def test_no_checkout_path_in_the_signature_or_body(self):
        self.assertEqual(
            list(inspect.signature(materialize_runtime_payload).parameters),
            ["store", "raw", "trusted_sha256", "trusted_bundle_sha256", "destination"],
        )
        tree = ast.parse(inspect.getsource(runtime_payload))
        imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        imported |= {(n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        self.assertFalse(imported & {"subprocess", "socket", "urllib", "http", "requests", "httpx", "ssl", "asyncio", "shutil"}, imported)
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        self.assertFalse(names & {"symlink", "chdir", "ROOT", "RUNTIME", "load_training_setup", "build_bundle", "verify_bundle", "Popen", "system"}, names)

    def test_only_the_internal_binding_and_reconciler_use_the_payload_helpers(self):
        users = {
            p.name for p in (ROOT / "packages" / "modelforge").glob("*.py")
            if p.name != "runtime_payload.py" and "runtime_payload" in p.read_text()
        }
        self.assertEqual(users, {"runtime_payload_reconcile.py", "release_binding.py"})
        for p in (ROOT / "packages" / "modelforge").glob("*.py"):
            if p.name != "runtime_payload_reconcile.py":
                self.assertNotIn("runtime_payload_reconcile", p.read_text(), str(p))
        for folder in ("apps", "src"):
            for p in (ROOT / folder).rglob("*.py"):
                self.assertNotIn("runtime_payload", p.read_text(), str(p))

    def test_bundle_schema_is_untouched_and_a_real_bundle_still_verifies(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp).resolve()
            result = build_bundle(make_wheel(tmp), ROOT_PYPROJECT, RUNTIME, tmp / "bundle")
            self.assertEqual(result.findings, [])
            self.assertEqual(verify_bundle(tmp / "bundle", result.manifest_sha256), [])
            record = json.loads((tmp / "bundle" / "release-bundle.json").read_text())
            self.assertEqual(set(record), RECORD_KEYS)
            self.assertEqual(release_bundle.BUNDLE_FILES, ("pyproject.toml", "uv.lock", ".python-version"))
            f = Fixture(self, checkout_members())
            manifest = payload_manifest(f.members, result.manifest_sha256)
            out = materialize_runtime_payload(f.store, manifest, hashlib.sha256(manifest).hexdigest(), result.manifest_sha256, f.out)
            self.assertEqual((out / "uv.lock").read_bytes(), (RUNTIME / "uv.lock").read_bytes())
            self.assertNotEqual((out / "uv.lock").read_bytes(), (tmp / "bundle" / "uv.lock").read_bytes())
