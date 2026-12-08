"""Opt-in acceptance harness for #69 on a disposable Linux x86_64 host. Skipped unless explicitly enabled.

Nothing here runs by default. When enabled it works only inside one fresh temporary folder: its own HOME, uv cache,
uv-managed Python folder, bundle, staged copy and venv. It never reads the real home or `~/.modelforge`, starts no
controller, calls no API route and has no path to browser Apply. It needs a prebuilt wheel of THIS checkout; it does not
build one (building needs hatchling from PyPI).

Variables (all absolute paths, none inferred from the environment):
  MODELFORGE_LINUX_PROOF=1             opt in at all. Without it every class here is skipped.
  MODELFORGE_LINUX_PROOF_WHEEL=...     the real `uv build --wheel` output of this checkout.
  MODELFORGE_LINUX_PROOF_UV=...        the uv binary, needed only for the install step.
  MODELFORGE_LINUX_PROOF_DOWNLOAD=1    allow the install step to fetch locked packages and uv's Python. Without it the
                                       install step is skipped, so no network is used and nothing multi-GB is installed.

The manifest digest comes from the build step inside this harness (a fixture), so a pass shows the pipeline is
self-consistent, not that any digest is genuine. See docs/tasks/compute-release-bundle.md for the gates this does not close.
"""

import os
import platform
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from modelforge.release_bundle import build_bundle, inspect_wheel, installer_plan, stage_bundle, verify_bundle

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "packages" / "modelforge"
ENABLED = os.environ.get("MODELFORGE_LINUX_PROOF") == "1"
LINUX_X86_64 = sys.platform == "linux" and platform.machine() == "x86_64"
WHEEL = os.environ.get("MODELFORGE_LINUX_PROOF_WHEEL", "")
UV = os.environ.get("MODELFORGE_LINUX_PROOF_UV", "")
DOWNLOAD = os.environ.get("MODELFORGE_LINUX_PROOF_DOWNLOAD") == "1"
STEP_TIMEOUT = 3600


def child_env(plan_env: dict[str, str], download: bool) -> dict[str, str]:
    """The whole child environment: the installer plan's, plus no-network defaults unless download was opted into."""
    env = dict(plan_env)
    if not download:
        env.update({"UV_OFFLINE": "1", "UV_PYTHON_DOWNLOADS": "never"})
    return env


@skipUnless(ENABLED, "set MODELFORGE_LINUX_PROOF=1 to run the disposable Linux bundle proof")
@skipUnless(LINUX_X86_64, "the release bundle targets Linux x86_64 only; this host is " + sys.platform + "/" + platform.machine())
@skipUnless(WHEEL and Path(WHEEL).is_absolute() and Path(WHEEL).is_file(), "set MODELFORGE_LINUX_PROOF_WHEEL to an absolute wheel path")
class LinuxBundleProof(TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = TemporaryDirectory(prefix="modelforge-linux-proof-")
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.root = Path(cls._tmp.name)
        cls.out = cls.root / "built"
        cls.result = build_bundle(Path(WHEEL), ROOT / "pyproject.toml", ROOT / "runtimes" / "unsloth", cls.out)
        cls.digest = cls.result.manifest_sha256  # fixture: in a release this must come from a separate trusted channel
        cls.install_root = cls.root / "install"
        cls.plan = installer_plan(Path(UV or "/nonexistent/uv"), cls.install_root)

    def test_build_is_self_consistent_and_verify_agrees(self):
        self.assertEqual(self.result.findings, [])
        self.assertEqual(verify_bundle(self.out, self.digest), [])
        self.assertTrue(verify_bundle(self.out, "0" * 64), "a wrong digest must not verify")

    def test_the_wheel_is_this_checkouts_source(self):
        import zipfile

        facts, findings = inspect_wheel(Path(WHEEL))
        self.assertEqual(findings, [])
        with zipfile.ZipFile(WHEEL) as archive:
            packaged = {n for n in archive.namelist() if n.startswith("modelforge/") and not n.endswith("/")}
            expected = {"modelforge/" + p.relative_to(SOURCE).as_posix() for p in SOURCE.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
            self.assertEqual(sorted(packaged - expected), [], "the wheel holds files this checkout does not")
            self.assertEqual(sorted(n for n in expected - packaged if n.endswith(".py")), [], "the wheel lacks checkout modules")
            stale = [n for n in packaged & expected if archive.read(n) != (SOURCE / n.removeprefix("modelforge/")).read_bytes()]
            self.assertEqual(stale, [], "the wheel differs from the checkout's source")
        self.assertEqual(facts.name, "modelforge")

    def test_stage_copies_only_verified_bytes_and_refuses_a_wrong_digest(self):
        staged = self.root / "staged"
        self.assertTrue(stage_bundle(self.out, self.root / "refused", "f" * 64))
        self.assertFalse((self.root / "refused").exists())
        self.assertEqual(stage_bundle(self.out, staged, self.digest), [])
        self.assertEqual(verify_bundle(staged, self.digest), [])

    def test_the_install_plan_is_isolated_and_offline_by_default(self):
        under = Path(self.plan.venv).parent
        for value in (self.plan.venv, self.plan.uv_cache, self.plan.python_dir, self.plan.staged_bundle, self.plan.env["HOME"]):
            self.assertTrue(Path(value).is_relative_to(under), value)
        self.assertNotEqual(Path(self.plan.env["HOME"]).resolve(), Path.home().resolve())
        self.assertIn("--locked", self.plan.argv)
        self.assertIn("--no-build", self.plan.argv)
        self.assertNotIn("--frozen", self.plan.argv)
        offline = child_env(self.plan.env, download=False)
        self.assertEqual((offline["UV_OFFLINE"], offline["UV_PYTHON_DOWNLOADS"]), ("1", "never"))
        self.assertNotIn("UV_OFFLINE", child_env(self.plan.env, download=True))
        self.assertEqual(set(offline) - set(self.plan.env), {"UV_OFFLINE", "UV_PYTHON_DOWNLOADS"})


@skipUnless(ENABLED, "set MODELFORGE_LINUX_PROOF=1 to run the disposable Linux bundle proof")
@skipUnless(LINUX_X86_64, "the release bundle targets Linux x86_64 only")
@skipUnless(WHEEL and Path(WHEEL).is_absolute() and Path(WHEEL).is_file(), "set MODELFORGE_LINUX_PROOF_WHEEL to an absolute wheel path")
@skipUnless(UV and Path(UV).is_absolute() and Path(UV).is_file(), "set MODELFORGE_LINUX_PROOF_UV to an absolute uv path")
@skipUnless(DOWNLOAD, "set MODELFORGE_LINUX_PROOF_DOWNLOAD=1 to allow fetching ~110 locked packages and uv's Python (multi-GB)")
class LinuxBundleInstallProof(TestCase):
    """Install into a throwaway root, then check the lock, the installed set and an isolated import. No GPU, no training."""

    def run_child(self, argv, env, cwd):
        return subprocess.run(list(argv), env=env, cwd=cwd, capture_output=True, text=True, timeout=STEP_TIMEOUT, check=False)

    def test_staged_bundle_syncs_with_the_exact_lock_and_imports_from_the_venv(self):
        with TemporaryDirectory(prefix="modelforge-linux-install-") as tmp:
            root = Path(tmp)
            built = build_bundle(Path(WHEEL), ROOT / "pyproject.toml", ROOT / "runtimes" / "unsloth", root / "built")
            self.assertEqual(built.findings, [])
            install = root / "install"
            plan = installer_plan(Path(UV), install)
            self.assertEqual(stage_bundle(root / "built", Path(plan.staged_bundle), built.manifest_sha256), [])
            Path(plan.env["HOME"]).mkdir(parents=True)
            cwd = root / "cwd"  # empty: nothing for an interpreter or uv to pick up from the current directory
            cwd.mkdir()
            env = child_env(plan.env, download=True)
            lock_before = (Path(plan.staged_bundle) / "uv.lock").read_bytes()
            check = self.run_child([UV, "lock", "--check", "--no-config", "--project", plan.staged_bundle, "--python", "3.12"], env, cwd)
            self.assertEqual(check.returncode, 0, "uv does not accept the derived lock:\n" + check.stdout + check.stderr)
            sync = self.run_child(plan.argv, env, cwd)
            self.assertEqual(sync.returncode, 0, "uv sync --locked --no-build failed:\n" + sync.stdout + sync.stderr)
            self.assertEqual((Path(plan.staged_bundle) / "uv.lock").read_bytes(), lock_before, "uv rewrote the lock")
            self.assertEqual(verify_bundle(Path(plan.staged_bundle), built.manifest_sha256), [], "the staged bundle changed")
            self.assertFalse(list(Path(plan.staged_bundle).glob(".venv")), "the venv must not live in the bundle")
            venv_python = Path(plan.venv) / "bin" / "python"
            frozen = self.run_child([UV, "export", "--frozen", "--no-config", "--no-dev", "--no-hashes", "--no-emit-project",
                                     "--project", plan.staged_bundle], env, cwd)
            self.assertEqual(frozen.returncode, 0, frozen.stderr)
            locked = {line.split(";")[0].strip() for line in frozen.stdout.splitlines() if "==" in line}
            # uv represents the local wheel as a path, not a name==version pin.
            # Verify its identity through installed metadata, not freeze's rendering.
            wheel, wheel_findings = inspect_wheel(Path(WHEEL))
            self.assertEqual(wheel_findings, [])
            locked.add(f"{wheel.name}=={wheel.version}")
            listed = self.run_child(
                [str(venv_python), "-I", "-c",
                 "import importlib.metadata as m,re; "
                 "print('\\n'.join(re.sub(r'[-_.]+', '-', d.metadata['Name']).lower() + '==' + d.version "
                 "for d in m.distributions()))"],
                {"PATH": "/usr/bin:/bin"}, cwd,
            )
            self.assertEqual(listed.returncode, 0, listed.stderr)
            installed = set(listed.stdout.splitlines())
            self.assertEqual(sorted(locked - installed), [], "locked but not installed")
            self.assertEqual(sorted(installed - locked), [], "installed but not locked")
            probe = self.run_child(
                [str(venv_python), "-I", "-c", "import modelforge,sys; print(modelforge.__file__); print(sys.prefix)"],
                {"PATH": "/usr/bin:/bin"}, cwd,
            )
            self.assertEqual(probe.returncode, 0, probe.stderr)
            location, prefix = probe.stdout.split("\n")[:2]
            self.assertTrue(Path(location).resolve().is_relative_to(Path(plan.venv).resolve()), location)
            self.assertFalse(Path(location).resolve().is_relative_to(ROOT.resolve()), "imported from the checkout")
            self.assertEqual(Path(prefix).resolve(), Path(plan.venv).resolve())
