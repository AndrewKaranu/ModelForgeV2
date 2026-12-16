"""#69: recovery verifier for a runtime payload published by a rename whose parent sync was interrupted.

It is a separate API from fresh materialization: it takes no store, never writes, repairs, replaces or activates, and
treats an absent or damaged destination as a refusal. Everything runs in temporary folders; no network, GPU or SSH.
"""

import ast
import hashlib
import inspect
import os
import stat
import textwrap
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from modelforge import runtime_payload
from modelforge.dataset_contracts import ArtifactRef
from modelforge.runtime_payload import PayloadDurabilityUnconfirmed, PayloadError, recover_runtime_payload

from test_runtime_payload_materialize import BUNDLE, CHUNK, Fixture


def snapshot(root: Path) -> dict:
    """Everything observable about a tree without following links."""
    found = {}
    for path in [root, *sorted(root.rglob("*"))]:
        info = os.lstat(path)
        data = path.read_bytes() if stat.S_ISREG(info.st_mode) else None
        found[path.relative_to(root.parent).as_posix()] = (info.st_ino, info.st_mode, info.st_nlink, info.st_mtime_ns, data)
    return found


def recover(f: Fixture, raw=None, digest=None, bundle=BUNDLE, out=None):
    return recover_runtime_payload(f.manifest if raw is None else raw, digest or f.digest, bundle, out or f.out)


class RecoverTests(TestCase):
    def published(self, members=None) -> Fixture:
        f = Fixture(self, members)
        f.run()
        return f

    def refused(self, f: Fixture, **kw):
        """Recovery must refuse with PayloadError, leave every byte and inode alone and sync no directory."""
        before = snapshot(f.parent)
        synced = []
        real = os.fsync

        def fsync(fd):
            synced.append(stat.S_ISDIR(os.fstat(fd).st_mode))
            return real(fd)

        with patch.object(runtime_payload.os, "fsync", fsync):
            with self.assertRaises(PayloadError):
                recover(f, **kw)
        self.assertNotIn(True, synced)
        self.assertEqual(snapshot(f.parent), before)

    def test_a_complete_private_payload_is_verified_unchanged_and_synced_through_pinned_descriptors(self):
        f = self.published()
        before = snapshot(f.parent)
        synced = []
        real = os.fsync

        def fsync(fd):
            if stat.S_ISDIR(os.fstat(fd).st_mode):
                synced.append(os.fstat(fd).st_ino)
            return real(fd)

        with patch.object(runtime_payload.os, "fsync", fsync), patch.object(runtime_payload, "sync_directory", side_effect=AssertionError("path based sync")):
            self.assertEqual(recover(f), f.out)
        self.assertEqual(snapshot(f.parent), before)
        self.assertEqual(set(synced), {f.parent.stat().st_ino, f.out.stat().st_ino, (f.out / "recipes").stat().st_ino})
        self.assertEqual(synced[-1], f.parent.stat().st_ino)  # the parent entry is made durable last

    def test_recipe_directory_replaced_during_verification_is_refused(self):
        f = self.published()
        recipes = f.out / "recipes"
        real_verify = runtime_payload._verify_file

        def replace_after_read(fd, name, ref, rel):
            real_verify(fd, name, ref, rel)
            if rel.startswith("recipes/"):
                recipes.rename(f.parent / "old-recipes")
                recipes.mkdir(mode=0o700)
                (recipes / name).write_bytes(b"wrong bytes")

        with patch.object(runtime_payload, "_verify_file", side_effect=replace_after_read), \
                patch.object(runtime_payload.os, "fsync") as sync:
            with self.assertRaises(PayloadError):
                recover(f)
        sync.assert_not_called()
        self.assertEqual((recipes / "r.json").read_bytes(), b"wrong bytes")

    def test_several_recipes_verify(self):
        members = {
            "uv.lock": b"l", "sft_stage.py": b"s", "eval_stage.py": b"e",
            "recipes/a.json": b"{}", "recipes/b.json": b'{"x": 1}',
        }
        f = self.published(members)
        self.assertEqual(recover(f), f.out)

    def test_a_member_that_differs_in_any_way_from_its_pin_is_refused(self):
        for rel in Fixture(self).members:
            for label, change in {
                "same size": lambda d: bytes([d[0] ^ 1]) + d[1:],
                "longer": lambda d: d + b"x",
                "shorter": lambda d: d[:-1],
                "empty": lambda d: b"",
            }.items():
                with self.subTest(rel=rel, change=label):
                    f = self.published()
                    (f.out / rel).write_bytes(change(f.members[rel]))
                    self.refused(f)

    def test_a_missing_destination_or_member_is_never_success(self):
        f = Fixture(self)
        self.refused(f)  # nothing was ever published
        self.assertEqual(list(f.parent.iterdir()), [])
        for rel in Fixture(self).members:
            with self.subTest(rel=rel):
                f = self.published()
                (f.out / rel).unlink()
                self.refused(f)
        f = self.published()
        (f.out / "recipes" / "r.json").unlink()
        (f.out / "recipes").rmdir()
        self.refused(f)

    def test_any_extra_entry_is_refused(self):
        def top_file(p): (p / "extra.py").write_bytes(b"x")
        def hidden(p): (p / ".venv").write_bytes(b"x")
        def in_recipes(p): (p / "recipes" / "other.json").write_bytes(b"{}")
        def empty_dir(p): (p / "cache").mkdir()
        def nested_dir(p): (p / "recipes" / "deep").mkdir()
        def fifo(p): os.mkfifo(p / "pipe")

        for edit in (top_file, hidden, in_recipes, empty_dir, nested_dir, fifo):
            with self.subTest(edit=edit.__name__):
                f = self.published()
                edit(f.out)
                self.refused(f)

    def test_links_are_refused_wherever_they_appear(self):
        def member_link(f):
            outside = f.dir / "outside"
            outside.write_bytes(f.members["uv.lock"])
            (f.out / "uv.lock").unlink()
            (f.out / "uv.lock").symlink_to(outside)

        def recipe_link(f):
            outside = f.dir / "outside.json"
            outside.write_bytes(f.members["recipes/r.json"])
            (f.out / "recipes" / "r.json").unlink()
            (f.out / "recipes" / "r.json").symlink_to(outside)

        def folder_link(f):
            moved = f.dir / "moved"
            (f.out / "recipes").rename(moved)
            (f.out / "recipes").symlink_to(moved)

        def destination_link(f):
            moved = f.dir / "moved-release"
            f.out.rename(moved)
            f.out.symlink_to(moved)

        def dangling(f):
            (f.out / "eval_stage.py").unlink()
            (f.out / "eval_stage.py").symlink_to(f.dir / "nowhere")

        for edit in (member_link, recipe_link, folder_link, destination_link, dangling):
            with self.subTest(edit=edit.__name__):
                f = self.published()
                edit(f)
                self.refused(f)

    def test_a_hard_link_to_a_member_is_refused_from_either_side(self):
        f = self.published()
        os.link(f.out / "uv.lock", f.dir / "alias")
        self.refused(f)
        f = self.published()
        os.link(f.out / "recipes" / "r.json", f.parent / "alias")
        self.refused(f)

    def test_ownership_and_modes_must_be_exactly_private(self):
        for label, edit in {
            "file group readable": lambda f: (f.out / "uv.lock").chmod(0o640),
            "file executable": lambda f: (f.out / "sft_stage.py").chmod(0o700),
            "file read only": lambda f: (f.out / "uv.lock").chmod(0o400),
            "recipe open": lambda f: (f.out / "recipes" / "r.json").chmod(0o644),
            "destination open": lambda f: f.out.chmod(0o755),
            "recipes open": lambda f: (f.out / "recipes").chmod(0o755),
            "parent open": lambda f: f.parent.chmod(0o755),
        }.items():
            with self.subTest(label):
                f = self.published()
                edit(f)
                self.refused(f)

    def test_the_manifest_and_bundle_are_trusted_only_through_the_separately_supplied_digests(self):
        f = self.published()
        evil = f.forged(lambda r: r["files"].__setitem__("sft_stage.py", ArtifactRef.from_bytes(b"evil").model_dump()))
        for digest in (hashlib.sha256(b"other").hexdigest(), f.digest.upper(), "", None, 5, f.digest[:-1]):
            with self.subTest(digest=digest):
                self.refused(f, raw=evil, digest=digest)
        self.refused(f, raw=evil, digest=hashlib.sha256(evil).hexdigest())  # trusted, but not what is on disk
        for bundle in ("b" * 64, "", None, BUNDLE.upper()):
            with self.subTest(bundle=bundle):
                self.refused(f, bundle=bundle)
        extra = f.forged(lambda r: r["files"].__setitem__("extra.py", ArtifactRef.from_bytes(b"x").model_dump()))
        self.refused(f, raw=extra, digest=hashlib.sha256(extra).hexdigest())

    def test_destination_must_be_an_absolute_visible_name_in_a_real_folder(self):
        f = self.published()
        link = f.dir / "link"
        link.symlink_to(f.parent)
        for label, out in {"relative": Path("r1"), "parent is a link": link / "r1", "hidden": f.parent / ".r1"}.items():
            with self.subTest(label), self.assertRaises(PayloadError):
                recover(f, out=out)

    def test_digests_are_streamed_in_bounded_reads_and_a_grown_file_is_not_read_whole(self):
        big = b"".join(hashlib.sha256(bytes([i])).digest() * 4096 for i in range(20))  # 2.5 MiB
        f = self.published({"uv.lock": b"l", "sft_stage.py": big, "eval_stage.py": b"e", "recipes/r.json": b"{}"})
        sizes = []
        real = os.read

        def read(fd, n):
            sizes.append(n)
            return real(fd, n)

        with patch.object(runtime_payload.os, "read", read):
            recover(f)
        self.assertGreater(len(big), 2 * CHUNK)
        self.assertTrue(sizes and all(0 < n <= CHUNK for n in sizes), sizes)
        with (f.out / "sft_stage.py").open("ab") as grown:
            grown.write(b"x" * (3 * CHUNK))
        sizes.clear()
        with patch.object(runtime_payload.os, "read", read):
            with self.assertRaises(PayloadError):
                recover(f)
        self.assertLessEqual(sum(sizes), len(big) + 16)

    def test_a_directory_sync_failure_after_verification_is_unconfirmed_not_refused_or_repaired(self):
        f = self.published()
        before = snapshot(f.parent)
        real = os.fsync

        def fsync(fd):
            if stat.S_ISDIR(os.fstat(fd).st_mode):
                raise OSError("sync failed")
            return real(fd)

        with patch.object(runtime_payload.os, "fsync", fsync):
            with self.assertRaises(PayloadDurabilityUnconfirmed):
                recover(f)
        self.assertEqual(snapshot(f.parent), before)
        self.assertEqual(recover(f), f.out)  # a later attempt can still confirm it

    def test_an_entry_added_during_verification_is_caught_by_the_final_listing(self):
        f = self.published()
        real = runtime_payload._same_names
        calls = []

        def swap(fd, expected):
            calls.append(1)
            if len(calls) == 3:  # destination, recipes, then the destination again after every member was read
                (f.out / "late.py").write_bytes(b"x")
            return real(fd, expected)

        with patch.object(runtime_payload, "_same_names", swap):
            with self.assertRaises(PayloadError):
                recover(f)


class RecoverBoundaryTests(TestCase):
    def test_separate_api_with_no_store_and_no_write_primitives(self):
        self.assertEqual(
            list(inspect.signature(recover_runtime_payload).parameters),
            ["raw", "trusted_sha256", "trusted_bundle_sha256", "destination"],
        )
        names = set()
        for func in (recover_runtime_payload, runtime_payload._verify_file, runtime_payload._same_names, runtime_payload._open_private_dir):
            tree = ast.parse(textwrap.dedent(inspect.getsource(func)))
            names |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        banned = {
            "O_CREAT", "O_WRONLY", "O_RDWR", "O_TRUNC", "O_APPEND", "write", "mkdir", "rename", "replace", "unlink", "rmdir",
            "chmod", "fchmod", "_remove_tree", "_write_member", "_no_replace_rename", "materialize_runtime_payload",
            "ArtifactStore", "sync_directory", "try_lock", "load_training_setup",
        }
        self.assertFalse(names & banned, names & banned)

    def test_fresh_materialization_still_refuses_an_existing_destination(self):
        f = Fixture(self)
        f.run()
        with self.assertRaises(FileExistsError):
            f.run()
