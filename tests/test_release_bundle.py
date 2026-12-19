"""The release-bundle prototype: synthetic wheels only. No uv, no network, no install, no process is started."""

import ast
import contextlib
import hashlib
import io
import json
import os
import platform
import re
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from modelforge import release_bundle
from modelforge.release_bundle import (
    BundleError, build_bundle, derive_release_lock, derive_release_manifest, inspect_wheel, installer_plan,
    lock_findings, main, manifest_findings, stage_bundle, verify_bundle,
)

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtimes" / "unsloth"
ROOT_PYPROJECT = ROOT / "pyproject.toml"


def codes(findings):
    return {finding.code for finding in findings}


def make_wheel(directory: Path, *, version="0.1.0", requires=None, tamper=None, extra=None, tag="py3-none-any", compression=zipfile.ZIP_STORED) -> Path:
    """A tiny pure-Python 'modelforge' wheel. Its dependencies default to the checkout's, so the real lock fits it."""
    if requires is None:
        project = tomllib.loads(ROOT_PYPROJECT.read_text())["project"]
        requires = project["dependencies"]
    dist = f"modelforge-{version}.dist-info"
    files = {
        "modelforge/__init__.py": b"VALUE = 1\n",
        f"{dist}/METADATA": (
            "Metadata-Version: 2.1\nName: modelforge\nVersion: " + version + "\nRequires-Python: >=3.12,<3.13\n"
            + "".join(f"Requires-Dist: {r}\n" for r in requires)
        ).encode(),
        f"{dist}/WHEEL": b"Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    files.update(extra or {})
    record = "".join(f"{n},{release_bundle._record_hash(d)},{len(d)}\n" for n, d in files.items())
    record += f"{dist}/RECORD,,\n"
    path = directory / f"modelforge-{version}-{tag}.whl"
    with zipfile.ZipFile(path, "w", compression=compression) as archive:
        for name, data in files.items():
            archive.writestr(name, tamper.get(name, data) if tamper else data)
        archive.writestr(f"{dist}/RECORD", record)
    return path


class Workspace:
    """A throwaway folder, kept apart from the repository."""

    def __enter__(self):
        self._tmp = TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        return self

    def __exit__(self, *exc):
        self._tmp.cleanup()

    def bundle(self, **wheel_options) -> Path:
        wheel = make_wheel(self.dir, **wheel_options)
        out = self.dir / "bundle"
        result = build_bundle(wheel, ROOT_PYPROJECT, RUNTIME, out)
        assert not result.findings, result.findings
        self.digest = result.manifest_sha256  # in real use this travels by a separate trusted channel
        return out

    def verify(self, path: Path) -> list:
        return verify_bundle(path, self.digest)


class WheelTests(TestCase):
    def test_a_synthetic_wheel_is_read_as_data(self):
        with Workspace() as w:
            facts, findings = inspect_wheel(make_wheel(w.dir))
        self.assertEqual(findings, [])
        self.assertEqual((facts.name, facts.version), ("modelforge", "0.1.0"))
        self.assertEqual(len(facts.sha256), 64)
        self.assertIn("fastapi", facts.requires)

    def test_extras_are_not_dependencies(self):
        with Workspace() as w:
            facts, _ = inspect_wheel(make_wheel(w.dir, requires=["fastapi>=0.165", 'httpx2>=2; extra == "dev"']))
        self.assertEqual(facts.requires, ("fastapi",))

    def test_a_changed_member_fails_its_record_hash(self):
        with Workspace() as w:
            _, findings = inspect_wheel(make_wheel(w.dir, tamper={"modelforge/__init__.py": b"VALUE = 2\n"}))
        self.assertIn("wheel_record_mismatch", codes(findings))

    def test_an_unrecorded_member_is_found(self):
        with Workspace() as w:
            path = make_wheel(w.dir)
            with zipfile.ZipFile(path, "a") as archive:
                archive.writestr("modelforge/extra.py", b"")
            _, findings = inspect_wheel(path)
        self.assertIn("wheel_unrecorded_file", codes(findings))

    def test_unsafe_member_paths_are_found(self):
        with Workspace() as w:
            _, findings = inspect_wheel(make_wheel(w.dir, extra={"../escape.py": b""}))
        self.assertIn("wheel_unsafe_path", codes(findings))

    def test_a_platform_wheel_is_not_pure(self):
        with Workspace() as w:
            _, findings = inspect_wheel(make_wheel(w.dir, tag="cp312-cp312-linux_x86_64"))
        self.assertIn("wheel_not_pure", codes(findings))

    def test_a_non_wheel_is_unreadable(self):
        with Workspace() as w:
            bad = w.dir / "modelforge-0.1.0-py3-none-any.whl"
            bad.write_bytes(b"not a zip")
            with self.assertRaises(BundleError):
                inspect_wheel(bad)


class BuildTests(TestCase):
    def test_the_real_runtime_files_yield_a_consistent_bundle(self):
        with Workspace() as w:
            out = w.bundle()
            self.assertEqual(w.verify(out), [])
            manifest =tomllib.loads((out / "pyproject.toml").read_text())
            lock = (out / "uv.lock").read_text()
            names = sorted(p.name for p in out.rglob("*") if p.is_file())
        self.assertEqual(manifest["tool"]["uv"]["sources"]["modelforge"], {"path": "wheels/modelforge-0.1.0-py3-none-any.whl"})
        self.assertNotIn("editable", lock)
        self.assertNotIn("../../", lock)
        self.assertEqual(names, [".python-version", "modelforge-0.1.0-py3-none-any.whl", "pyproject.toml", "release-bundle.json", "uv.lock"])

    def test_every_other_locked_package_is_unchanged(self):
        with Workspace() as w:
            wheel, _ = inspect_wheel(make_wheel(w.dir))
        dev = (RUNTIME / "uv.lock").read_text()
        release = derive_release_lock(dev, wheel)
        before = [p for p in tomllib.loads(dev)["package"] if p["name"] != "modelforge"]
        after = [p for p in tomllib.loads(release)["package"] if p["name"] != "modelforge"]
        strip = lambda ps: [{k: v for k, v in p.items() if k != "metadata"} for p in ps]  # noqa: E731
        self.assertEqual(strip(before), strip(after))

    def test_the_release_lock_keeps_production_requires_dist_and_drops_requires_dev(self):
        with Workspace() as w:
            wheel, _ = inspect_wheel(make_wheel(w.dir))
        release = derive_release_lock((RUNTIME / "uv.lock").read_text(), wheel)
        self.assertNotIn("requires-dev", release)
        self.assertNotIn("httpx2", release)
        ours = next(p for p in tomllib.loads(release)["package"] if p["name"] == "modelforge")
        self.assertEqual(set(ours["metadata"]), {"requires-dist"})
        self.assertEqual(sorted(e["name"] for e in ours["metadata"]["requires-dist"]), sorted(wheel.requires))
        self.assertEqual(lock_findings(release, wheel), [])

    def test_modelforge_metadata_must_match_the_wheel_by_name(self):
        with Workspace() as w:
            wheel, _ = inspect_wheel(make_wheel(w.dir))
        good = derive_release_lock((RUNTIME / "uv.lock").read_text(), wheel)
        dropped = good.replace('    { name = "uvicorn", specifier = ">=0.34,<1" },\n', "", 1)
        extra = good.replace("[package.metadata]\n", '[package.metadata.requires-dev]\ndev = [{ name = "httpx2", specifier = ">=2,<3" }]\n\n[package.metadata]\n', 1)
        for label, text in (("dropped", dropped), ("group", extra)):
            self.assertNotEqual(text, good, label)
            self.assertIn("lock_modelforge_metadata", codes(lock_findings(text, wheel)), label)
        absent = re.sub(r"\[package\.metadata\]\nrequires-dist = \[\n(?:    .*\n)*?\]\n\n(?=\[\[package\]\]\nname = \"modelforge-unsloth)", "", good, count=1)
        self.assertIn("lock_modelforge_metadata", codes(lock_findings(absent, wheel)))

    def test_developer_files_are_left_alone(self):
        before = {p: p.read_bytes() for p in (RUNTIME / "pyproject.toml", RUNTIME / "uv.lock", ROOT / "uv.lock", ROOT_PYPROJECT)}
        with Workspace() as w:
            w.bundle()
        self.assertEqual(before, {p: p.read_bytes() for p in before})
        self.assertIn("editable", (RUNTIME / "uv.lock").read_text())
        self.assertIn("editable = true", (RUNTIME / "pyproject.toml").read_text())

    def test_the_developer_files_are_not_a_valid_release(self):
        with Workspace() as w:
            wheel, _ = inspect_wheel(make_wheel(w.dir))
        self.assertIn("lock_modelforge_source", codes(lock_findings((RUNTIME / "uv.lock").read_text(), wheel)))
        self.assertIn("manifest_source", codes(manifest_findings((RUNTIME / "pyproject.toml").read_text(), wheel)))

    def test_a_stale_wheel_is_refused(self):
        with Workspace() as w:
            for options in ({"version": "0.0.9"}, {"requires": ["fastapi>=0.165,<1"]}):
                with self.assertRaises(BundleError, msg=options):
                    build_bundle(make_wheel(w.dir, **options), ROOT_PYPROJECT, RUNTIME, w.dir / f"out-{len(options)}")

    def test_requires_python_compares_as_a_set_of_clauses(self):
        from modelforge.release_bundle import _specifier_set
        self.assertEqual(_specifier_set(">=3.12,<3.13"), _specifier_set("<3.13, >=3.12"))
        self.assertEqual(_specifier_set(">=3.12,<3.13"), _specifier_set(" >= 3.12 , < 3.13 ,>=3.12"))
        for different in (">=3.12", ">=3.12,<3.14", ">=3.11,<3.13", ">3.12,<3.13", "", ">=3.12,<3.13,!=3.12.1"):
            self.assertNotEqual(_specifier_set(">=3.12,<3.13"), _specifier_set(different), different)

    def test_a_reordered_requires_python_is_accepted_and_a_changed_one_is_refused(self):
        with Workspace() as w:
            real = make_wheel(w.dir)
            wheel, _ = inspect_wheel(real)
            pyproject = ROOT_PYPROJECT.read_text()
            checks = release_bundle._check_against_checkout
            self.assertEqual(checks(pyproject, wheel), [])
            from dataclasses import replace
            self.assertEqual(checks(pyproject, replace(wheel, requires_python="<3.13, >=3.12")), [])
            self.assertIn("wheel_python", codes(checks(pyproject, replace(wheel, requires_python=">=3.12,<3.14"))))
            self.assertIn("wheel_python", codes(checks(pyproject, replace(wheel, requires_python=""))))

    def test_an_existing_output_folder_is_never_reused(self):
        with Workspace() as w:
            wheel = make_wheel(w.dir)
            (w.dir / "taken").mkdir()
            with self.assertRaises(FileExistsError):
                build_bundle(wheel, ROOT_PYPROJECT, RUNTIME, w.dir / "taken")

    def test_an_unexpected_dev_runtime_shape_is_refused_not_guessed(self):
        with Workspace() as w:
            wheel, _ = inspect_wheel(make_wheel(w.dir))
        with self.assertRaises(BundleError):
            derive_release_manifest("[project]\nname = 'x'\n", wheel)
        with self.assertRaises(BundleError):
            derive_release_lock("version = 1\n", wheel)


class VerifyTests(TestCase):
    def test_a_changed_wheel_byte_is_caught_by_the_bundle_hash(self):
        with Workspace() as w:
            out = w.bundle()
            wheel = next(out.glob("wheels/*.whl"))
            wheel.write_bytes(wheel.read_bytes() + b"x")
            self.assertIn("bundle_hash", codes(w.verify(out)))

    def test_an_edited_lock_is_caught_even_if_nothing_else_changed(self):
        with Workspace() as w:
            out = w.bundle()
            lock = out / "uv.lock"
            lock.write_text(lock.read_text().replace("sha256:", "sha256:0", 1))
            self.assertIn("bundle_hash", codes(w.verify(out)))

    def test_an_unlisted_file_and_a_link_are_found(self):
        with Workspace() as w:
            out = w.bundle()
            (out / "extra.sh").write_text("echo")
            os.symlink(out / "uv.lock", out / "link")
            found = codes(w.verify(out))
        self.assertTrue({"bundle_unlisted", "bundle_symlink"} <= found)

    def test_a_missing_listed_file_is_found(self):
        with Workspace() as w:
            out = w.bundle()
            (out / ".python-version").unlink()
            self.assertIn("bundle_missing_file", codes(w.verify(out)))

    def test_missing_and_malformed_manifests_are_findings_not_crashes(self):
        with Workspace() as w:
            anything = "0" * 64
            self.assertEqual(codes(verify_bundle(w.dir / "nothing", anything)), {"bundle_missing"})
            self.assertEqual(codes(verify_bundle(w.dir, anything)), {"bundle_manifest"})
            for text in ("{}", "[]", "not json", '{"schema": 1}'):
                (w.dir / "release-bundle.json").write_text(text)
                digest = hashlib.sha256(text.encode()).hexdigest()  # trusted, but still malformed
                self.assertEqual(codes(verify_bundle(w.dir, digest)), {"bundle_manifest"}, text)

    def test_lock_rules(self):
        with Workspace() as w:
            wheel, _ = inspect_wheel(make_wheel(w.dir))
        good = derive_release_lock((RUNTIME / "uv.lock").read_text(), wheel)
        self.assertEqual(lock_findings(good, wheel), [])
        cases = {
            "lock_modelforge_hash": good.replace(wheel.sha256, "0" * 64),
            "lock_modelforge_size": good.replace(f"size = {wheel.size} }}", "size = 1 }"),
            "lock_modelforge_version": good.replace('name = "modelforge"\nversion = "0.1.0"', 'name = "modelforge"\nversion = "0.2.0"'),
            "lock_modelforge_source": good.replace('source = { path = "wheels/', 'source = { editable = "wheels/'),
            "lock_modelforge_deps": good.replace('    { name = "uvicorn" },\n]\nwheels', "]\nwheels", 1),
            "lock_unhashed": good.replace('hash = "sha256:', 'hash = "md5:', 1),
            "lock_python": good.replace('requires-python = "==3.12.*"', 'requires-python = ">=3.10"'),
            "lock_environment": good.replace("supported-markers", "unsupported-markers"),
        }
        for code, text in cases.items():
            self.assertIn(code, codes(lock_findings(text, wheel)), code)

    def test_a_git_or_directory_package_is_refused(self):
        with Workspace() as w:
            wheel, _ = inspect_wheel(make_wheel(w.dir))
        good = derive_release_lock((RUNTIME / "uv.lock").read_text(), wheel)
        evil = good.replace('name = "mpmath"\nversion = "1.3.0"\nsource = { registry = "https://pypi.org/simple" }',
                            'name = "mpmath"\nversion = "1.3.0"\nsource = { git = "https://example.invalid/x" }')
        self.assertNotEqual(evil, good)
        self.assertIn("lock_source", codes(lock_findings(evil, wheel)))

    def test_manifest_rules(self):
        with Workspace() as w:
            wheel, _ = inspect_wheel(make_wheel(w.dir))
        good = derive_release_manifest((RUNTIME / "pyproject.toml").read_text(), wheel)
        self.assertEqual(manifest_findings(good, wheel), [])
        cases = {
            "manifest_source": good.replace("wheels/modelforge", "../../modelforge"),
            "manifest_unpinned": good.replace('"unsloth==2026.11.12"', '"unsloth"'),
            "manifest_environment": good.replace("environments", "other"),
            "manifest_package": good.replace("package = false", "package = true"),
        }
        for code, text in cases.items():
            self.assertIn(code, codes(manifest_findings(text, wheel)), code)


class StageAndInstallerTests(TestCase):
    def test_staging_copies_only_listed_files_and_reverifies(self):
        with Workspace() as w:
            out = w.bundle()
            self.assertEqual(stage_bundle(out, w.dir / "staged", w.digest), [])
            self.assertEqual(w.verify(w.dir / "staged"), [])
            with self.assertRaises(FileExistsError):
                stage_bundle(out, w.dir / "staged", w.digest)
            self.assertEqual(sorted(p.name for p in w.dir.iterdir() if p.name.startswith(".stage-")), [])

    def test_a_bad_bundle_is_not_staged(self):
        with Workspace() as w:
            out = w.bundle()
            (out / "uv.lock").write_text("tampered")
            self.assertTrue(stage_bundle(out, w.dir / "staged", w.digest))
            self.assertFalse((w.dir / "staged").exists())

    def test_installer_plan_isolates_the_venv_and_uv_state(self):
        root = Path("/opt/modelforge-release")
        plan = installer_plan(Path("/usr/local/bin/uv"), root)
        for value in (plan.venv, plan.uv_cache, plan.python_dir, plan.staged_bundle, *plan.env.values()):
            if value.startswith("/opt"):
                self.assertTrue(Path(value).is_relative_to(root), value)
        self.assertEqual(plan.env["UV_PROJECT_ENVIRONMENT"], plan.venv)
        self.assertEqual(plan.env["UV_LINK_MODE"], "copy")
        self.assertEqual(plan.env["UV_NO_CONFIG"], "1")
        for flag in ("--locked", "--no-editable", "--no-config", "--no-dev", "--no-build"):
            self.assertIn(flag, plan.argv)
        self.assertNotIn("--frozen", plan.argv)
        self.assertNotIn("--extra-index-url", plan.argv)
        self.assertFalse(Path(plan.venv).is_relative_to(plan.staged_bundle))

    def test_installer_plan_ignores_the_callers_environment(self):
        before = installer_plan(Path("/usr/bin/uv"), Path("/opt/x"))
        os.environ["UV_INDEX_URL"] = "https://example.invalid/simple"
        os.environ["UV_PROJECT_ENVIRONMENT"] = "/somewhere/else"
        try:
            after = installer_plan(Path("/usr/bin/uv"), Path("/opt/x"))
        finally:
            del os.environ["UV_INDEX_URL"], os.environ["UV_PROJECT_ENVIRONMENT"]
        self.assertEqual(before, after)
        self.assertNotIn("UV_INDEX_URL", after.env)

    def test_installer_plan_needs_absolute_paths(self):
        with self.assertRaises(BundleError):
            installer_plan(Path("uv"), Path("/opt/x"))
        with self.assertRaises(BundleError):
            installer_plan(Path("/usr/bin/uv"), Path("relative"))


class BoundaryTests(TestCase):
    def test_the_module_starts_nothing_and_reaches_no_network(self):
        tree = ast.parse(Path(release_bundle.__file__).read_text())
        imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        imported |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
        self.assertFalse(imported & {"subprocess", "socket", "urllib", "http", "requests", "httpx", "shutil", "asyncio"}, imported)
        os_calls = {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                    and isinstance(n.func.value, ast.Name) and n.func.value.id == "os"}
        self.assertLessEqual(os_calls, {"open", "fdopen", "fstat", "scandir"})

    def test_only_internal_installer_modules_use_release_helpers(self):
        modules = list((ROOT / "packages" / "modelforge").glob("*.py"))

        def users(name):
            return {p.name for p in modules if any(
                isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[-1] == name
                for node in ast.walk(ast.parse(p.read_text()))
            )}

        self.assertEqual(users("release_bundle"),
                         {"install_runner.py", "uv_install_process.py", "release_binding.py",
                          "runtime_apply_config.py", "runtime_apply_api.py"})
        self.assertEqual(users("uv_install_process"), {"runtime_apply_config.py"})
        self.assertEqual(users("release_binding"), {"runtime_activation.py", "runtime_apply_api.py", "runtime_apply_config.py"})

    def test_cli_exit_codes(self):
        with Workspace() as w, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            wheel = make_wheel(w.dir)
            out = w.dir / "bundle"
            args = ["build", "--wheel", str(wheel), "--pyproject", str(ROOT_PYPROJECT), "--runtime", str(RUNTIME), "--out", str(out)]
            self.assertEqual(main(args), 0)
            digest = hashlib.sha256((out / "release-bundle.json").read_bytes()).hexdigest()
            self.assertEqual(main(["verify", str(out), "--trusted-sha256", digest]), 0)
            self.assertEqual(main(["verify", str(out), "--trusted-sha256", "0" * 64]), 1)  # not the trusted manifest
            self.assertEqual(main(["verify", str(out), "--trusted-sha256", "nope"]), 1)
            self.assertEqual(main(args), 2)  # the folder exists now
            (out / "uv.lock").write_text("x")
            self.assertEqual(main(["verify", str(out), "--trusted-sha256", digest]), 1)

    def test_the_bundle_record_is_plain_json(self):
        with Workspace() as w:
            record = json.loads((w.bundle() / "release-bundle.json").read_text())
        self.assertEqual(record["platform"], "linux-x86_64")
        self.assertEqual(sorted(record["files"]), [".python-version", "pyproject.toml", "uv.lock", "wheels/modelforge-0.1.0-py3-none-any.whl"])


class FailClosedRegressionTests(TestCase):
    """Gaps found in the audit: each of these once passed or crashed instead of giving a finding."""

    def _good(self):
        with Workspace() as w:
            wheel, _ = inspect_wheel(make_wheel(w.dir))
        return wheel, derive_release_lock((RUNTIME / "uv.lock").read_text(), wheel)

    def test_manifest_uv_settings_that_change_the_package_source_are_refused(self):
        with Workspace() as w:
            wheel, _ = inspect_wheel(make_wheel(w.dir))
        good = derive_release_manifest((RUNTIME / "pyproject.toml").read_text(), wheel)
        for extra in ('index-url = "https://example.invalid/simple"', 'find-links = ["https://example.invalid"]', "no-build = false"):
            text = good.replace("[tool.uv.sources]", extra + "\n\n[tool.uv.sources]")
            self.assertIn("manifest_uv_setting", codes(manifest_findings(text, wheel)), extra)

    def test_a_lock_without_the_runtime_root_is_refused(self):
        wheel, good = self._good()
        text = good.replace('source = { virtual = "." }', 'source = { registry = "https://pypi.org/simple" }')
        self.assertNotEqual(text, good)
        self.assertIn("lock_root", codes(lock_findings(text, wheel)))

    def test_the_root_requirement_must_be_exactly_the_wheel_path(self):
        wheel, good = self._good()
        requirement = f'{{ name = "modelforge", path = "wheels/{wheel.filename}" }}'
        self.assertIn(requirement, good)
        editable = good.replace(requirement, requirement.replace(" }", ", editable = true }"), 1)
        self.assertIn("lock_root_modelforge", codes(lock_findings(editable, wheel)))
        removed = "".join(line for line in good.splitlines(keepends=True) if requirement not in line)
        self.assertIn("lock_root_modelforge", codes(lock_findings(removed, wheel)))

    def test_extra_keys_on_the_locked_wheel_entry_are_refused(self):
        wheel, good = self._good()
        text = good.replace(f"size = {wheel.size} }}", f'size = {wheel.size}, url = "https://example.invalid/x.whl" }}')
        self.assertNotEqual(text, good)
        self.assertIn("lock_modelforge_wheel", codes(lock_findings(text, wheel)))

    def test_a_malformed_file_entry_in_the_record_is_a_finding_not_a_crash(self):
        with Workspace() as w:
            out = w.bundle()
            for entry in ("oops", {"sha256": "0" * 64}, {"sha256": "0" * 64, "size": True}, {"sha256": "AB", "size": 1}):
                digest = reseal(out, record_edit=lambda r: r["files"].__setitem__("uv.lock", entry))
                self.assertIn("bundle_hash", codes(verify_bundle(out, digest)), entry)

    def test_a_clean_result_is_not_a_claim_that_uv_accepts_it(self):
        with Workspace() as w, contextlib.redirect_stdout(io.StringIO()) as stdout:
            out = w.bundle()
            main(["verify", str(out), "--trusted-sha256", w.digest])
        self.assertIn("uv has not been asked", stdout.getvalue())
        self.assertIn("not pinned", stdout.getvalue())


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def reseal(out: Path, files=None, record_edit=None) -> str:
    """Rewrite files and the manifest the way an attacker who controls the bundle folder can. Returns the new digest."""
    record = json.loads((out / "release-bundle.json").read_text())
    for rel, data in (files or {}).items():
        (out / rel).write_bytes(data)
        record["files"][rel] = {"sha256": sha(data), "size": len(data)}
    if record_edit:
        record_edit(record)
    raw = json.dumps(record).encode()
    (out / "release-bundle.json").write_bytes(raw)
    return sha(raw)


class TrustAnchorTests(TestCase):
    def test_a_self_consistent_forgery_fails_the_trusted_digest(self):
        with Workspace() as w:
            out = w.bundle()
            forged = reseal(out, {".python-version": b"3.12"})  # every hash agrees with every file, as an attacker can arrange
            self.assertEqual(verify_bundle(out, forged), [])  # self-consistency alone proves nothing about who made it
            self.assertEqual(codes(w.verify(out)), {"bundle_untrusted"})  # the separately trusted digest does
            self.assertTrue(stage_bundle(out, w.dir / "staged", w.digest))
            self.assertFalse((w.dir / "staged").exists())

    def test_a_missing_or_malformed_trusted_digest_stops_everything(self):
        with Workspace() as w:
            out = w.bundle()
            for bad in ("", "abc", w.digest.upper(), w.digest + "0", None, 7):
                self.assertEqual(codes(verify_bundle(out, bad)), {"trust_digest"}, bad)
                self.assertEqual(codes(stage_bundle(out, w.dir / "staged", bad)), {"trust_digest"}, bad)
            self.assertFalse((w.dir / "staged").exists())

    def test_the_manifests_own_paths_are_validated_before_use(self):
        with Workspace() as w:
            out = w.bundle()
            wheel_rel = json.loads((out / "release-bundle.json").read_text())["wheel"]
            for bad in ("wheels/../escape.whl", "/etc/passwd", "wheels/sub/x.whl", "wheels\\x.whl", "../uv.lock", "wheels/x.txt"):
                def edit(record, bad=bad):
                    record["files"][bad] = record["files"].pop(wheel_rel)
                    record["wheel"] = bad
                digest = reseal(out, record_edit=edit)
                self.assertEqual(codes(verify_bundle(out, digest)), {"bundle_manifest"}, bad)
                digest = reseal(out, record_edit=lambda r: (r["files"].__setitem__(wheel_rel, r["files"].pop(bad)), r.__setitem__("wheel", wheel_rel)))
            extra = reseal(out, record_edit=lambda r: r["files"].__setitem__("../outside", r["files"]["uv.lock"]))
            self.assertEqual(codes(verify_bundle(out, extra)), {"bundle_manifest"})
            unknown = reseal(out, record_edit=lambda r: (r["files"].pop("../outside"), r.__setitem__("note", "x")))
            self.assertEqual(codes(verify_bundle(out, unknown)), {"bundle_manifest"})

    def test_the_record_must_agree_with_the_wheel(self):
        with Workspace() as w:
            out = w.bundle()
            digest = reseal(out, record_edit=lambda r: r.__setitem__("version", "9.9.9"))
            self.assertIn("bundle_version", codes(verify_bundle(out, digest)))


class StagingRaceTests(TestCase):
    def _originals(self, out: Path) -> dict[str, bytes]:
        return {p.relative_to(out).as_posix(): p.read_bytes() for p in out.rglob("*") if p.is_file()}

    def test_changing_the_source_after_it_was_checked_cannot_change_what_is_staged(self):
        with Workspace() as w:
            out = w.bundle()
            before = self._originals(out)
            real = release_bundle._check_snapshot

            def check_then_mutate(snapshot):
                findings = real(snapshot)
                (out / "uv.lock").write_text("attacker lock")
                next(out.glob("wheels/*.whl")).write_bytes(b"attacker wheel")
                (out / "release-bundle.json").write_text("{}")
                return findings

            with patch.object(release_bundle, "_check_snapshot", check_then_mutate):
                self.assertEqual(stage_bundle(out, w.dir / "staged", w.digest), [])
            self.assertEqual(self._originals(w.dir / "staged"), before)
            self.assertEqual(w.verify(w.dir / "staged"), [])

    def test_changing_the_source_while_files_are_written_cannot_change_what_is_staged(self):
        with Workspace() as w:
            out = w.bundle()
            before = self._originals(out)
            real = release_bundle._write_file

            def write_then_mutate(path, data):
                real(path, data)
                (out / "uv.lock").write_text("attacker lock")

            with patch.object(release_bundle, "_write_file", write_then_mutate):
                self.assertEqual(stage_bundle(out, w.dir / "staged", w.digest), [])
            self.assertEqual(self._originals(w.dir / "staged"), before)

    def test_a_copy_that_differs_from_the_checked_bytes_is_discarded_not_promoted(self):
        with Workspace() as w:
            out = w.bundle()
            real = release_bundle._write_file

            def corrupt(path, data):
                real(path, data + b"x" if path.name == "uv.lock" else data)

            with patch.object(release_bundle, "_write_file", corrupt):
                findings = stage_bundle(out, w.dir / "staged", w.digest)
            self.assertIn("bundle_hash", codes(findings))
            self.assertFalse((w.dir / "staged").exists())
            self.assertEqual([p.name for p in w.dir.iterdir() if p.name.startswith(".stage-")], [])

    def test_a_write_error_leaves_no_staging_folder_and_no_destination(self):
        with Workspace() as w:
            out = w.bundle()
            with patch.object(release_bundle, "_write_file", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    stage_bundle(out, w.dir / "staged", w.digest)
            self.assertFalse((w.dir / "staged").exists())
            self.assertEqual([p.name for p in w.dir.iterdir() if p.name.startswith(".stage-")], [])


class MalformedInputTests(TestCase):
    def _facts(self):
        with Workspace() as w:
            return inspect_wheel(make_wheel(w.dir))[0]

    def test_malformed_manifest_table_shapes_are_findings(self):
        wheel = self._facts()
        for text in (
            'project = "x"', 'tool = 1\n[project]\nname = "x"', '[project]\ndependencies = "x"', "[project]\ndependencies = [1]",
            "[tool]\nuv = 1", "[tool.uv]\nsources = []", '[project]\noptional-dependencies = "x"', 'dependency-groups = "x"',
        ):
            self.assertEqual(codes(manifest_findings(text, wheel)), {"manifest_shape"}, text)

    def test_malformed_lock_table_shapes_are_findings(self):
        wheel = self._facts()
        for text in (
            'package = "x"', "package = [1]", "[[package]]\nname = 1", '[[package]]\nname = "a"\nsource = "x"',
            '[[package]]\nname = "a"\nwheels = "x"', '[[package]]\nname = "a"\nwheels = ["x"]',
            '[[package]]\nname = "a"\ndependencies = ["x"]', '[[package]]\nname = "a"\nsdist = "x"',
            '[[package]]\nname = "a"\nmetadata = "x"', '[[package]]\nname = "a"\n[package.metadata]\nrequires-dist = ["x"]',
            "version = 1",
        ):
            self.assertEqual(codes(lock_findings(text, wheel)), {"lock_shape"}, text)

    def test_invalid_toml_is_a_bundle_error(self):
        wheel = self._facts()
        for check in (manifest_findings, lock_findings):
            with self.assertRaises(BundleError):
                check("not = [valid", wheel)

    def test_wildcards_ranges_and_urls_are_not_pins(self):
        wheel = self._facts()
        good = derive_release_manifest((RUNTIME / "pyproject.toml").read_text(), wheel)
        for pin in ("unsloth==2026.*", "unsloth==2026.11.*", "unsloth>=2026", "unsloth~=2026.11", "unsloth===2026.11.12*",
                    "unsloth!=1", "unsloth", "unsloth @ https://example.invalid/u.whl", "unsloth==2026.11.12,<3", "unsloth==*"):
            text = good.replace('"unsloth==2026.11.12"', f'"{pin}"')
            self.assertIn("manifest_unpinned", codes(manifest_findings(text, wheel)), pin)
        pinned_ours = good.replace('"modelforge"', '"modelforge==0.1.0"')
        self.assertIn("manifest_no_modelforge", codes(manifest_findings(pinned_ours, wheel)))

    def test_locked_files_must_come_from_the_pinned_origin(self):
        wheel = self._facts()
        good = derive_release_lock((RUNTIME / "uv.lock").read_text(), wheel)
        evil = good.replace("https://files.pythonhosted.org/packages/", "https://example.invalid/packages/", 1)
        self.assertNotEqual(evil, good)
        self.assertIn("lock_unhashed", codes(lock_findings(evil, wheel)))

    def test_corrupt_archives_are_bundle_errors_not_crashes(self):
        with Workspace() as w:
            stored = make_wheel(w.dir).read_bytes()
            deflated = make_wheel(w.dir, compression=zipfile.ZIP_DEFLATED).read_bytes()
            central = [i for i in range(len(stored)) if stored.startswith(b"PK\x01\x02", i)]
            bad_method, encrypted = bytearray(stored), bytearray(stored)
            for offset in central:
                bad_method[offset + 10:offset + 12] = (99).to_bytes(2, "little")
                encrypted[offset + 8] |= 1
            garbled = bytearray(deflated)
            start = 30 + len("modelforge/__init__.py")
            garbled[start:start + 4] = b"\xff\xff\xff\xff"
            cases = {
                "bad crc": stored.replace(b"VALUE = 1", b"VALUE = 2"), "truncated": stored[:-30], "not a zip": b"junk" * 50,
                "empty": b"", "unsupported method": bytes(bad_method), "encrypted": bytes(encrypted), "bad deflate": bytes(garbled),
            }
            for label, data in cases.items():
                with self.assertRaises(BundleError, msg=label):
                    release_bundle.inspect_wheel_bytes(data, "modelforge-0.1.0-py3-none-any.whl")
            dist = "modelforge-0.1.0.dist-info"
            for member in ("METADATA", "WHEEL", "RECORD"):
                bad = make_wheel(w.dir, tamper={f"{dist}/{member}": b"\xff\xfe\x00"}) if member != "RECORD" else None
                if bad is not None:
                    with self.assertRaises(BundleError, msg=member):
                        inspect_wheel(bad)

    def test_a_trusted_but_corrupt_wheel_is_a_finding_in_verify_and_stage(self):
        with Workspace() as w:
            out = w.bundle()
            wheel_rel = json.loads((out / "release-bundle.json").read_text())["wheel"]
            digest = reseal(out, {wheel_rel: (out / wheel_rel).read_bytes()[:-30]})
            self.assertEqual(codes(verify_bundle(out, digest)), {"bundle_unreadable"})
            self.assertEqual(codes(stage_bundle(out, w.dir / "staged", digest)), {"bundle_unreadable"})
            self.assertFalse((w.dir / "staged").exists())

    def test_non_utf8_text_files_are_findings(self):
        with Workspace() as w:
            out = w.bundle()
            for rel in ("pyproject.toml", "uv.lock", ".python-version"):
                digest = reseal(out, {rel: b"\xff\xfe\x00"})
                self.assertIn("bundle_unreadable", codes(verify_bundle(out, digest)), rel)


# The synthetic uv proof. Opt in with MODELFORGE_TEST_UV=/abs/uv and MODELFORGE_TEST_PYTHON312=/abs/python3.12. uv gets
# UV_OFFLINE=1, no downloads and an empty scratch cache, so any fetch fails the run. Nothing real is installed.

SYNTHETIC_PYPROJECT = """[project]
name = "modelforge-synthetic-runtime"
version = "0.0.0"
requires-python = ">=3.12,<3.13"
dependencies = ["modelforge"]

[tool.uv]
package = false
python-preference = "only-managed"
environments = ["sys_platform == 'linux' and platform_machine == 'x86_64'"]

[tool.uv.sources]
modelforge = { path = "wheels/WHEEL" }
"""

SYNTHETIC_LOCK = """version = 1
revision = 3
requires-python = "==3.12.*"
resolution-markers = [
    "platform_machine == 'x86_64' and sys_platform == 'linux'",
]
supported-markers = [
    "platform_machine == 'x86_64' and sys_platform == 'linux'",
]

[[package]]
name = "modelforge"
version = "VERSION"
source = { path = "wheels/WHEEL" }
wheels = [
    { filename = "WHEEL", hash = "sha256:SHA", size = SIZE },
]

[[package]]
name = "modelforge-synthetic-runtime"
version = "0.0.0"
source = { virtual = "." }
dependencies = [
    { name = "modelforge" },
]

[package.metadata]
requires-dist = [{ name = "modelforge", path = "wheels/WHEEL" }]
"""


def render_synthetic_project(wheel):
    fill = {"WHEEL": wheel.filename, "VERSION": wheel.version, "SHA": wheel.sha256, "SIZE": str(wheel.size)}
    rendered = []
    for template in (SYNTHETIC_PYPROJECT, SYNTHETIC_LOCK):
        for key, value in fill.items():
            template = template.replace(key, value)
        rendered.append(template)
    return tuple(rendered)


class PrepareVerifiedBundleTests(TestCase):
    def setUp(self):
        workspace = self.enterContext(TemporaryDirectory())
        self.root = Path(workspace).resolve()
        self.scratch = self.root / "scratch"
        self.scratch.mkdir()
        self.uv = self.root / "tools" / "uv"
        self.source = self.root / "source"
        wheels = self.source / "wheels"
        wheels.mkdir(parents=True)
        wheel = make_wheel(wheels, requires=[])
        facts, findings = inspect_wheel(wheel)
        self.assertEqual(findings, [])
        manifest, lock = render_synthetic_project(facts)
        (self.source / "pyproject.toml").write_text(manifest)
        (self.source / "uv.lock").write_text(lock)
        (self.source / ".python-version").write_text("3.12\n")
        wheel_rel = wheel.relative_to(self.source).as_posix()
        record = {
            "schema": 1, "project": "modelforge", "version": facts.version, "python": "3.12",
            "platform": "linux-x86_64", "wheel": wheel_rel, "files": {},
        }
        for rel in ("pyproject.toml", "uv.lock", ".python-version", wheel_rel):
            data = (self.source / rel).read_bytes()
            record["files"][rel] = {"sha256": sha(data), "size": len(data)}
        raw = json.dumps(record).encode()
        (self.source / "release-bundle.json").write_bytes(raw)
        self.digest = sha(raw)

    def prepare(self, digest, scratch=None):
        return release_bundle._prepare_verified_bundle(
            self.source, scratch_root=self.scratch if scratch is None else scratch,
            trusted_manifest_sha256=digest, uv=self.uv,
        )

    def test_prepares_a_verified_identity_and_confined_plan(self):
        prepared = self.prepare(self.digest)
        self.assertEqual(prepared.manifest_sha256, self.digest)
        self.assertEqual(prepared.staged_bundle, self.scratch / "bundle")
        self.assertEqual(verify_bundle(prepared.staged_bundle, prepared.manifest_sha256), [])
        self.assertEqual(verify_bundle(self.source, self.digest), [])
        plan = prepared.plan
        self.assertEqual(plan, installer_plan(self.uv, self.scratch))
        self.assertEqual(plan.argv[plan.argv.index("--project") + 1], str(prepared.staged_bundle))
        self.assertEqual(plan.env["UV_PROJECT_ENVIRONMENT"], plan.venv)
        self.assertEqual(plan.env["UV_CACHE_DIR"], plan.uv_cache)
        self.assertEqual(plan.env["UV_PYTHON_INSTALL_DIR"], plan.python_dir)
        for path in (plan.staged_bundle, plan.venv, plan.uv_cache, plan.python_dir, plan.env["HOME"]):
            self.assertIn(self.scratch, Path(path).parents)
        self.assertEqual(list(self.scratch.iterdir()), [prepared.staged_bundle])

    def test_wrong_digest_reads_only_the_bundle_manifest_and_stages_nothing(self):
        with patch.object(release_bundle, "_read_bytes", wraps=release_bundle._read_bytes) as read:
            with self.assertRaisesRegex(BundleError, "bundle_untrusted"):
                self.prepare("0" * 64)
        read.assert_called_once_with(self.source / "release-bundle.json", release_bundle.MAX_TEXT)
        with self.assertRaisesRegex(BundleError, "trust_digest"):
            self.prepare("")
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_write_error_cleans_up_the_partial_copy(self):
        write_file = release_bundle._write_file

        def interrupted_write(path, data):
            write_file(path, data)
            raise OSError("disk full")

        with patch.object(release_bundle, "_write_file", interrupted_write):
            with self.assertRaisesRegex(OSError, "disk full"):
                self.prepare(self.digest)
        self.assertEqual(list(self.scratch.iterdir()), [])
        self.assertEqual(verify_bundle(self.prepare(self.digest).staged_bundle, self.digest), [])

    def test_failed_verification_of_the_copy_cleans_up(self):
        write_file = release_bundle._write_file

        def corrupt_lock(path, data):
            write_file(path, data + b"\n" if path.name == "uv.lock" else data)

        with patch.object(release_bundle, "_write_file", corrupt_lock):
            with self.assertRaisesRegex(BundleError, "bundle_hash"):
                self.prepare(self.digest)
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_occupied_root_is_rejected_without_touching_its_contents(self):
        collision = self.scratch / "bundle"
        collision.symlink_to(self.root / "missing", target_is_directory=True)
        with self.assertRaises(FileExistsError):
            self.prepare(self.digest)
        self.assertEqual(collision.readlink(), self.root / "missing")
        self.assertEqual(list(self.scratch.iterdir()), [collision])

    def test_scratch_root_must_be_resolved_and_outside_the_source(self):
        alias = self.root / "alias"
        alias.symlink_to(self.root, target_is_directory=True)
        nested = self.source / "scratch"
        nested.mkdir()
        for root in (Path("scratch"), self.root / "missing", alias, alias / "scratch", self.scratch / ".." / "scratch", nested):
            with self.subTest(root=root), self.assertRaises(BundleError):
                self.prepare(self.digest, root)
        self.assertEqual(list(self.scratch.iterdir()), [])
        self.assertEqual(list(nested.iterdir()), [])

    def test_trusted_manifest_cannot_name_a_file_outside_the_bundle(self):
        def escape(record):
            record["files"]["../outside.whl"] = record["files"].pop(record["wheel"])
            record["wheel"] = "../outside.whl"

        digest = reseal(self.source, record_edit=escape)
        with patch.object(release_bundle, "_read_bytes", wraps=release_bundle._read_bytes) as read:
            with self.assertRaisesRegex(BundleError, "bundle_manifest"):
                self.prepare(digest)
        read.assert_called_once_with(self.source / "release-bundle.json", release_bundle.MAX_TEXT)
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_linked_wheel_directory_is_rejected_without_reading_through_it(self):
        wheels = self.source / "wheels"
        outside = self.root / "outside"
        wheels.rename(outside)
        wheels.symlink_to(outside, target_is_directory=True)
        with patch.object(release_bundle, "_read_bytes", wraps=release_bundle._read_bytes) as read:
            with self.assertRaisesRegex(BundleError, "bundle_symlink"):
                self.prepare(self.digest)
        read.assert_called_once_with(self.source / "release-bundle.json", release_bundle.MAX_TEXT)
        self.assertEqual(list(self.scratch.iterdir()), [])


@skipUnless(
    os.environ.get("MODELFORGE_TEST_UV") and os.environ.get("MODELFORGE_TEST_PYTHON312"),
    "set MODELFORGE_TEST_UV and MODELFORGE_TEST_PYTHON312 to run the offline uv proof",
)
class SyntheticUvProof(TestCase):
    """Whether uv itself accepts a locked relative local wheel. Synthetic: no real dependency, not a Linux release proof."""

    def setUp(self):
        self.uv, self.python = os.environ["MODELFORGE_TEST_UV"], os.environ["MODELFORGE_TEST_PYTHON312"]
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        scratch = Path(self._tmp.name)
        self.project, self.venv = scratch / "project", scratch / "venv"
        (self.project / "wheels").mkdir(parents=True)
        wheel = make_wheel(self.project / "wheels", requires=[])
        self.facts, findings = inspect_wheel(wheel)
        self.assertEqual(findings, [])
        manifest, lock = render_synthetic_project(self.facts)
        self.release_shape = sys.platform == "linux" and platform.machine() == "x86_64"
        if not self.release_shape:
            # uv refuses to sync a Linux-only lock on another host. Drop the platform restriction so the path-wheel and
            # hash behaviour can still be exercised here; this host cannot say anything about the Linux-only shape.
            manifest = "".join(line for line in manifest.splitlines(True) if not line.startswith("environments"))
            head, _, rest = lock.partition("[[package]]")
            lock = head.split("resolution-markers")[0] + "[[package]]" + rest
        (self.project / "pyproject.toml").write_text(manifest)
        self.lock_text = lock
        (self.project / "uv.lock").write_text(self.lock_text)
        (self.project / ".python-version").write_text("3.12\n")
        for name in ("home", "cache", "pythons"):
            (scratch / name).mkdir()
        self.env = {
            "PATH": "/usr/bin:/bin", "HOME": str(scratch / "home"), "UV_CACHE_DIR": str(scratch / "cache"),
            "UV_PYTHON_INSTALL_DIR": str(scratch / "pythons"), "UV_PYTHON_DOWNLOADS": "never", "UV_OFFLINE": "1",
            "UV_NO_CONFIG": "1", "UV_PROJECT_ENVIRONMENT": str(self.venv), "UV_LINK_MODE": "copy", "UV_NO_PROGRESS": "1",
        }

    def uv_run(self, *args):
        return subprocess.run(
            [self.uv, *args, "--offline", "--no-config", "--project", str(self.project), "--python", self.python],
            env=self.env, capture_output=True, text=True, timeout=120, check=False,
        )

    def test_the_verifier_agrees_with_the_fixture(self):
        if not self.release_shape:
            self.skipTest("the platform-restricted release shape can only be checked on Linux x86_64")
        self.assertEqual(manifest_findings((self.project / "pyproject.toml").read_text(), self.facts), [])
        self.assertEqual(lock_findings(self.lock_text, self.facts), [])

    def test_uv_accepts_the_locked_relative_wheel_and_the_package_imports(self):
        check = self.uv_run("lock", "--check")
        self.assertEqual(check.returncode, 0, check.stdout + check.stderr)
        sync = self.uv_run("sync", "--locked", "--no-editable", "--no-dev", "--no-build")
        self.assertEqual(sync.returncode, 0, sync.stdout + sync.stderr)
        self.assertEqual((self.project / "uv.lock").read_text(), self.lock_text, "uv must not rewrite the lock")
        self.assertFalse((self.project / ".venv").exists(), "the venv must live outside the source")
        shown = subprocess.run(
            [str(self.venv / "bin" / "python"), "-I", "-c", "import modelforge; print(modelforge.__file__, modelforge.VALUE)"],
            env={"PATH": "/usr/bin:/bin"}, capture_output=True, text=True, timeout=60, check=False,
        )
        self.assertEqual(shown.returncode, 0, shown.stderr)
        location, value = shown.stdout.split()
        self.assertTrue(Path(location).resolve().is_relative_to(self.venv.resolve()), location)
        self.assertEqual(value, "1")

    def test_uv_refuses_a_lock_whose_wheel_hash_is_wrong(self):
        (self.project / "uv.lock").write_text(self.lock_text.replace(self.facts.sha256, "0" * 64))
        sync = self.uv_run("sync", "--locked", "--no-editable", "--no-dev", "--no-build")
        self.assertNotEqual(sync.returncode, 0, "uv installed a wheel whose hash does not match the lock")
        self.assertEqual(list(self.venv.rglob("modelforge/__init__.py")) if self.venv.exists() else [], [])
