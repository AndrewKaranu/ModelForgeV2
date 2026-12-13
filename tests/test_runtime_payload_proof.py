"""Test-only proof (#69, B1) that a release payload can carry the exact original runtime lock, the fixed trainer and
eval stages and the reviewed recipes, each bound to a digest that arrives separately from the payload.

The release-bundle schema is not touched: `release-bundle.json` still lists exactly the manifest, lock, python version
and one wheel (asserted below). The extra members live in a second, test-defined payload manifest and in the existing
`ArtifactStore`, whose `put(expected=...)` and `open(ref)` already verify sha256 and size. Nothing here installs, runs
uv, a GPU, SSH or the network, and nothing is wired into production code. The materializer below is a test double for the
future activation step; it can only read from the store, never from a checkout path.
"""

import ast
import hashlib
import inspect
import json
import os
import re
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from unittest import TestCase

from pydantic import ValidationError

from modelforge import release_bundle
from modelforge.artifact_store import ArtifactIntegrityError, ArtifactStore
from modelforge.dataset_contracts import ArtifactRef
from modelforge.release_bundle import RECORD_KEYS, build_bundle, verify_bundle
from modelforge.sft_jobs import load_training_setup
from modelforge.worker_preflight import _runtime_id

from test_release_bundle import ROOT, ROOT_PYPROJECT, RUNTIME, make_wheel

REQUIRED = ("uv.lock", "sft_stage.py", "eval_stage.py")
RECIPE_PATH = re.compile(r"^recipes/[A-Za-z0-9][A-Za-z0-9._-]*\.json$")
PAYLOAD_SCHEMA = 1


class PayloadError(Exception):
    """The payload manifest or a member is not acceptable. Nothing was written."""


def checkout_members() -> dict[str, bytes]:
    """The original files of the checkout. Only fixtures use this; `materialize` never does."""
    members = {name: (RUNTIME / name).read_bytes() for name in REQUIRED}
    for recipe in sorted((RUNTIME / "recipes").glob("*.json")):
        members[f"recipes/{recipe.name}"] = recipe.read_bytes()
    return members


def payload_manifest(members: dict[str, bytes], bundle_manifest_sha256: str) -> bytes:
    files = {rel: ArtifactRef.from_bytes(data).model_dump() for rel, data in sorted(members.items())}
    record = {"schema": PAYLOAD_SCHEMA, "bundle_manifest_sha256": bundle_manifest_sha256, "files": files}
    return (json.dumps(record, indent=2, sort_keys=True) + "\n").encode()


def parse_manifest(raw: bytes, trusted_sha256: str, trusted_bundle_sha256: str) -> dict[str, ArtifactRef]:
    """Check the separately supplied digest first, then every key of the untrusted JSON."""
    if not isinstance(trusted_sha256, str) or hashlib.sha256(raw).hexdigest() != trusted_sha256:
        raise PayloadError("payload manifest does not match the trusted sha256")
    try:
        record = json.loads(raw)
        if set(record) != {"schema", "bundle_manifest_sha256", "files"} or record["schema"] != PAYLOAD_SCHEMA:
            raise PayloadError("payload manifest has an unknown shape")
        if record["bundle_manifest_sha256"] != trusted_bundle_sha256:
            raise PayloadError("payload manifest names a different bundle")
        refs = {rel: ArtifactRef(**entry) for rel, entry in record["files"].items()}
    except (ValueError, TypeError, AttributeError, ValidationError) as error:
        raise PayloadError("payload manifest is not valid") from error
    for rel in refs:
        parts = PurePosixPath(rel).parts
        if rel not in REQUIRED and not RECIPE_PATH.fullmatch(rel) or ".." in parts:
            raise PayloadError(f"payload member {rel!r} is not allowed")
    if not set(REQUIRED) <= set(refs) or not any(RECIPE_PATH.fullmatch(rel) for rel in refs):
        raise PayloadError("payload manifest lacks the lock, a stage file or a recipe")
    return refs


def materialize(store: ArtifactStore, raw: bytes, trusted_sha256: str, trusted_bundle_sha256: str, destination: Path) -> None:
    """Read every member through the store (which verifies bytes), and only then write a new folder.

    The only inputs are the store, the manifest and the two digests. There is no checkout path to fall back to.
    """
    refs = parse_manifest(raw, trusted_sha256, trusted_bundle_sha256)
    verified: dict[str, bytes] = {}
    for rel, ref in refs.items():
        with store.open(ref) as stream:  # ArtifactIntegrityError or FileNotFoundError: nothing has been written yet
            verified[rel] = stream.read()
    destination.mkdir(parents=True, exist_ok=False)
    for rel, data in verified.items():
        target = destination / rel
        target.parent.mkdir(exist_ok=True)
        with target.open("xb") as handle:
            handle.write(data)


class Fixture:
    def __init__(self, test: TestCase):
        tmp = TemporaryDirectory()
        test.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name).resolve()
        self.members = checkout_members()
        wheel = make_wheel(self.dir)
        result = build_bundle(wheel, ROOT_PYPROJECT, RUNTIME, self.dir / "bundle")
        assert not result.findings, result.findings
        self.bundle, self.bundle_digest = self.dir / "bundle", result.manifest_sha256
        self.manifest = payload_manifest(self.members, self.bundle_digest)
        self.manifest_digest = hashlib.sha256(self.manifest).hexdigest()  # travels separately in real use
        self.store = ArtifactStore(self.dir / "artifacts")
        for rel, data in self.members.items():
            from io import BytesIO
            self.store.put(BytesIO(data), expected=ArtifactRef.from_bytes(data))
        self.out = self.dir / "release"

    def materialize(self, raw=None, digest=None, bundle_digest=None):
        materialize(
            self.store, self.manifest if raw is None else raw, digest or self.manifest_digest,
            bundle_digest or self.bundle_digest, self.out,
        )

    def object(self, rel: str) -> Path:
        return self.store.objects / ArtifactRef.from_bytes(self.members[rel]).sha256


class PayloadProofTests(TestCase):
    def test_exact_original_members_load_as_a_training_runtime_with_the_recipes_pinned_id(self):
        f = Fixture(self)
        f.materialize()
        for rel, data in f.members.items():
            self.assertEqual((f.out / rel).read_bytes(), data, rel)
        (f.out / ".venv" / "bin").mkdir(parents=True)
        (f.out / ".venv" / "bin" / "python").write_bytes(b"")  # never executed; load_training_setup only checks it exists
        setup = load_training_setup(f.out)
        self.assertTrue(setup.recipes)
        self.assertEqual(setup.command[-1], str(f.out / "sft_stage.py"))
        self.assertEqual(setup.evaluation_command[-1], str(f.out / "eval_stage.py"))
        lock = (f.out / "uv.lock").read_bytes()
        unsloth = next(p["version"] for p in __import__("tomllib").loads(lock.decode())["package"] if p["name"] == "unsloth")
        for recipe in setup.recipes.values():
            self.assertEqual(recipe.runtime_id, _runtime_id(lock, unsloth), recipe.recipe_id)

    def test_the_bundles_rewritten_lock_is_not_the_original_so_it_cannot_stand_in(self):
        f = Fixture(self)
        bundle_lock = (f.bundle / "uv.lock").read_bytes()
        self.assertNotEqual(bundle_lock, f.members["uv.lock"])
        self.assertNotEqual(_runtime_id(bundle_lock, "2026.11.12"), _runtime_id(f.members["uv.lock"], "2026.11.12"))

    def test_the_bundle_schema_is_unchanged_and_still_verifies(self):
        f = Fixture(self)
        self.assertEqual(verify_bundle(f.bundle, f.bundle_digest), [])
        record = json.loads((f.bundle / "release-bundle.json").read_text())
        self.assertEqual(set(record), RECORD_KEYS)
        self.assertEqual(
            sorted(record["files"]), [".python-version", "pyproject.toml", "uv.lock", f"wheels/{next(f.bundle.glob('wheels/*')).name}"],
        )
        self.assertEqual(release_bundle.BUNDLE_FILES, ("pyproject.toml", "uv.lock", ".python-version"))

    def test_changed_bytes_are_refused_when_stored(self):
        f = Fixture(self)
        from io import BytesIO
        for rel, data in f.members.items():
            with self.assertRaises(ArtifactIntegrityError, msg=rel):
                ArtifactStore(f.dir / f"other-{len(rel)}-{rel.replace('/', '_')}").put(
                    BytesIO(data + b"\n"), expected=ArtifactRef.from_bytes(data),
                )

    def test_changed_stored_bytes_are_refused_and_nothing_is_written(self):
        for rel in checkout_members():
            with self.subTest(member=rel):
                f = Fixture(self)
                path = f.object(rel)
                path.write_bytes(path.read_bytes() + b"x")
                with self.assertRaises(ArtifactIntegrityError):
                    f.materialize()
                self.assertFalse(f.out.exists())

    def test_same_size_substitution_is_refused(self):
        f = Fixture(self)
        path = f.object("sft_stage.py")
        data = path.read_bytes()
        path.write_bytes(bytes([data[0] ^ 1]) + data[1:])
        with self.assertRaises(ArtifactIntegrityError):
            f.materialize()
        self.assertFalse(f.out.exists())

    def test_missing_stored_bytes_are_refused_even_though_the_checkout_has_them(self):
        for rel in checkout_members():
            with self.subTest(member=rel):
                f = Fixture(self)
                f.object(rel).unlink()
                self.assertTrue((RUNTIME / REQUIRED[1]).is_file())  # the decoy is intact and must not be used
                before = Path.cwd()
                os.chdir(RUNTIME)
                self.addCleanup(os.chdir, before)
                with self.assertRaises(FileNotFoundError):
                    f.materialize()
                os.chdir(before)
                self.assertFalse(f.out.exists())

    def test_checkout_edits_do_not_reach_the_release(self):
        f = Fixture(self)
        f.materialize()
        self.assertEqual((f.out / "uv.lock").read_bytes(), f.members["uv.lock"])
        self.assertEqual(set(p.relative_to(f.out).as_posix() for p in f.out.rglob("*") if p.is_file()), set(f.members))

    def test_materialize_has_no_path_to_a_checkout(self):
        self.assertEqual(
            list(inspect.signature(materialize).parameters), ["store", "raw", "trusted_sha256", "trusted_bundle_sha256", "destination"],
        )
        names = {n.id for fn in (materialize, parse_manifest) for n in ast.walk(ast.parse(inspect.getsource(fn))) if isinstance(n, ast.Name)}
        self.assertFalse(names & {"ROOT", "RUNTIME", "ROOT_PYPROJECT", "checkout_members", "load_training_setup"}, names)

    def test_a_manifest_without_the_trusted_digest_is_refused(self):
        f = Fixture(self)
        forged = json.loads(f.manifest)
        forged["files"]["sft_stage.py"] = ArtifactRef.from_bytes(b"print('evil')\n").model_dump()
        raw = (json.dumps(forged, indent=2, sort_keys=True) + "\n").encode()
        for digest in (hashlib.sha256(b"other").hexdigest(), "", None, f.manifest_digest.upper()):
            with self.assertRaises(PayloadError, msg=digest):
                f.materialize(raw=raw, digest=digest if digest else "0" * 64)
        with self.assertRaises(PayloadError):
            f.materialize(raw=raw)
        self.assertFalse(f.out.exists())

    def test_a_manifest_for_another_bundle_is_refused(self):
        f = Fixture(self)
        with self.assertRaises(PayloadError):
            f.materialize(bundle_digest="1" * 64)
        self.assertFalse(f.out.exists())

    def test_unknown_missing_and_escaping_members_are_refused_even_when_trusted(self):
        f = Fixture(self)
        base = json.loads(f.manifest)
        extra = ArtifactRef.from_bytes(b"x").model_dump()
        cases = {
            "unknown": lambda files: files.__setitem__("extra.py", extra),
            "escape": lambda files: files.__setitem__("recipes/../../evil.json", extra),
            "absolute": lambda files: files.__setitem__("/etc/evil.json", extra),
            "no lock": lambda files: files.pop("uv.lock"),
            "no eval": lambda files: files.pop("eval_stage.py"),
            "no recipes": lambda files: [files.pop(k) for k in [k for k in files if k.startswith("recipes/")]],
            "bad ref": lambda files: files.__setitem__("uv.lock", {"sha256": "zz", "size_bytes": 1}),
        }
        for label, edit in cases.items():
            record = json.loads(json.dumps(base))
            edit(record["files"])
            raw = (json.dumps(record, sort_keys=True) + "\n").encode()
            with self.assertRaises(PayloadError, msg=label):
                f.materialize(raw=raw, digest=hashlib.sha256(raw).hexdigest())
            self.assertFalse(f.out.exists(), label)

    def test_an_existing_destination_is_never_reused(self):
        f = Fixture(self)
        f.out.mkdir()
        with self.assertRaises(FileExistsError):
            f.materialize()
        self.assertEqual(list(f.out.iterdir()), [])
