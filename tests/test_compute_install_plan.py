"""The read-only install preview and the unwired installer foundation. Nothing here installs, downloads or runs uv."""

import ast
import inspect
import json
import tomllib
from collections import namedtuple
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from local_client import TestClient

from modelforge import compute_install_plan
from modelforge.api import create_app
from modelforge.compute_install_plan import (
    ENV_PATH, LOCKED_SYNC, REQUIRED_PYTHON, RUNTIME_DIR, AppCommand, InstallPlan, RecordingRunner, RuntimeFacts,
    apply_plan, build_install_plan, commands_for, locked_package_estimate, read_runtime_facts,
)
from modelforge.compute_inventory import GIB, INSTALL_RUNTIME_COMMAND, ComputeInventoryService
from modelforge.training_contracts import WorkerIssue

ROOT = Path(__file__).resolve().parents[1]
Usage = namedtuple("Usage", "total used free")
NOT_CONFIGURED = SimpleNamespace(available=False, recipes={})

UNSUPPORTED = WorkerIssue(code="unsupported_platform", message="scripted")
NO_DRIVER = WorkerIssue(code="driver_unavailable", message="scripted")
NO_COMPILER = WorkerIssue(code="compiler_missing", message="scripted")
NO_HEADERS = WorkerIssue(code="python_headers_missing", message="scripted")

BASE = RuntimeFacts(
    definition_present=True, package_estimate=5 * GIB, env_python_present=False, env_python_version=None, uv_found=True,
)
INSTALLED = replace(BASE, env_python_present=True, env_python_version="3.12.8")


def lock(*packages: str) -> bytes:
    return ('version = 1\n' + "".join(packages)).encode()


def registry(name: str, wheels: tuple[tuple[str, int], ...] = (), sdist: int | None = None) -> str:
    text = f'[[package]]\nname = "{name}"\nversion = "1.0"\nsource = {{ registry = "https://pypi.org/simple" }}\n'
    if sdist is not None:
        text += f'sdist = {{ url = "https://files.example/{name}-1.0.tar.gz", hash = "sha256:00", size = {sdist} }}\n'
    if wheels:
        text += "wheels = [\n" + "".join(
            f'    {{ url = "https://files.example/{filename}", hash = "sha256:00", size = {size} }},\n' for filename, size in wheels
        ) + "]\n"
    return text + "\n"


class Case(TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.data_dir = self.directory / "private-data-folder"
        self.free = 100 * GIB
        self.enterContext(patch("modelforge.compute_inventory.shutil.disk_usage", lambda _: Usage(0, 0, self.free)))

    def service(self, *issues: WorkerIssue, facts=None) -> ComputeInventoryService:
        return ComputeInventoryService(
            self.data_dir, NOT_CONFIGURED, probe=lambda **_: issues, runtime_facts=(lambda: facts) if facts is not None else None,
        )

    def plan(self, *issues: WorkerIssue, facts: RuntimeFacts = BASE) -> InstallPlan:
        return build_install_plan(self.service(*issues).inventory(), facts)

    def states(self, plan: InstallPlan) -> dict[str, str]:
        return {step.id: step.state for step in plan.steps}


class LockEstimate(TestCase):
    def test_takes_the_largest_wheel_that_fits_python_312_on_linux_x86_64(self):
        text = lock(registry("a", wheels=(
            ("a-1.0-cp312-cp312-manylinux_2_28_x86_64.whl", 100),
            ("a-1.0-cp311-cp311-manylinux_2_28_x86_64.whl", 900),  # Another Python.
            ("a-1.0-cp312-cp312-manylinux_2_28_aarch64.whl", 800),  # Another CPU.
            ("a-1.0-cp310-abi3-manylinux2014_x86_64.whl", 150),
            ("a-1.0-py3-none-any.whl", 20),
        )))
        self.assertEqual(locked_package_estimate(text), 150)

    def test_wheels_that_are_not_known_to_fit_make_it_unknown_instead_of_guessing(self):
        other_cpu = registry("a", wheels=(("a-1.0-cp312-cp312-manylinux_2_28_aarch64.whl", 800),))
        other_python = registry("a", wheels=(("a-1.0-cp311-cp311-manylinux_2_28_x86_64.whl", 900),))
        for text in (lock(other_cpu), lock(other_python), lock(registry("ok", sdist=5), other_cpu)):
            with self.subTest(text=text[:60]):
                self.assertIsNone(locked_package_estimate(text))

    def test_sums_packages_and_falls_back_to_the_source_archive(self):
        text = lock(registry("a", wheels=(("a-1.0-py3-none-any.whl", 10),)), registry("b", sdist=7), registry("c", wheels=(("c-1.0-py3-none-any.whl", 3),), sdist=99))
        self.assertEqual(locked_package_estimate(text), 20)

    def test_this_checkout_itself_is_not_downloaded(self):
        editable = '[[package]]\nname = "modelforge"\nversion = "0.1.0"\nsource = { editable = "../../" }\n\n'
        self.assertEqual(locked_package_estimate(lock(registry("a", sdist=5), editable)), 5)

    def test_anything_without_a_recorded_size_makes_the_whole_answer_unknown(self):
        git = '[[package]]\nname = "g"\nversion = "1"\nsource = { git = "https://example.test/g" }\n\n'
        nothing = registry("n")
        for text in (lock(registry("a", sdist=5), git), lock(registry("a", sdist=5), nothing), lock(), b"not toml [", b"\xff\xfe", b""):
            with self.subTest(text=text[:30]):
                self.assertIsNone(locked_package_estimate(text))

    def test_the_real_runtime_lock_gives_a_plausible_estimate_or_unknown(self):
        raw = (RUNTIME_DIR / "uv.lock").read_bytes()
        size = locked_package_estimate(raw)
        # It holds torch and the CUDA libraries, so it is large, and it is bounded by the sum of every file in the lock.
        packages = tomllib.loads(raw.decode())["package"]
        every = sum(
            [entry["size"] for package in packages for entry in package.get("wheels", ())]
            + [package["sdist"]["size"] for package in packages if "sdist" in package]
        )
        self.assertIsNotNone(size)
        self.assertGreater(size, GIB)
        self.assertLessEqual(size, every)

    def test_the_required_python_matches_the_runtimes_own_files(self):
        project = tomllib.loads((RUNTIME_DIR / "pyproject.toml").read_text())
        self.assertEqual(project["project"]["requires-python"], f">={REQUIRED_PYTHON},<3.13")
        self.assertIn(f'requires-python = "=={REQUIRED_PYTHON}.*"', (RUNTIME_DIR / "uv.lock").read_text())
        self.assertEqual((ROOT / ".python-version").read_text().strip(), REQUIRED_PYTHON)
        self.assertEqual(ENV_PATH, "runtimes/unsloth/.venv")


class ReadingFacts(TestCase):
    def setUp(self):
        self.runtime = Path(self.enterContext(TemporaryDirectory()))

    def snapshot(self):
        return sorted((str(path.relative_to(self.runtime)), path.stat().st_mtime_ns) for path in self.runtime.rglob("*"))

    def make(self, lock_text=None, venv=None):
        (self.runtime / "pyproject.toml").write_text("[project]\nname = 'x'\n")
        (self.runtime / "uv.lock").write_bytes(lock_text if lock_text is not None else lock(registry("a", sdist=5)))
        if venv is not None:
            (self.runtime / ".venv" / "bin").mkdir(parents=True)
            (self.runtime / ".venv" / "bin" / "python").write_text("")
            (self.runtime / ".venv" / "pyvenv.cfg").write_text(venv)

    def test_a_complete_runtime_is_read(self):
        self.make(venv="home = /somewhere/private\nversion_info = 3.12.8\n")
        facts = read_runtime_facts(self.runtime, which=lambda name: "/bin/uv" if name == "uv" else None)
        self.assertEqual(facts, RuntimeFacts(True, 5, True, "3.12.8", True))

    def test_missing_pieces_are_reported_as_missing(self):
        self.assertEqual(read_runtime_facts(self.runtime, which=lambda _: None), RuntimeFacts(False, None, False, None, False))
        self.make()
        self.assertEqual(read_runtime_facts(self.runtime, which=lambda _: None), RuntimeFacts(True, 5, False, None, False))

    def test_a_definition_without_its_lock_or_pyproject_is_missing(self):
        (self.runtime / "uv.lock").write_bytes(lock(registry("a", sdist=5)))
        self.assertFalse(read_runtime_facts(self.runtime, which=lambda _: None).definition_present)

    def test_an_unreadable_version_is_none_and_never_copied(self):
        self.make(venv="version_info = banana /private/path\n")
        self.assertIsNone(read_runtime_facts(self.runtime, which=lambda _: None).env_python_version)

    def test_an_oversized_lock_is_treated_as_missing(self):
        self.make(lock_text=b"#" * (8 * 2**20 + 1))
        self.assertFalse(read_runtime_facts(self.runtime, which=lambda _: None).definition_present)

    def test_reading_changes_nothing(self):
        self.make(venv="version_info = 3.12.1\n")
        before = self.snapshot()
        read_runtime_facts(self.runtime, which=lambda _: None)
        self.assertEqual(self.snapshot(), before)
        empty = Path(self.enterContext(TemporaryDirectory()))
        read_runtime_facts(empty, which=lambda _: None)
        self.assertEqual(list(empty.iterdir()), [])


class Planning(Case):
    def test_a_missing_runtime_is_the_apps_pending_work_and_nothing_else_is_in_the_way(self):
        plan = self.plan()
        self.assertEqual(plan.outcome, "app_steps_pending")
        self.assertTrue(plan.read_only)
        self.assertFalse(plan.apply_available)
        self.assertEqual(self.states(plan), {
            "platform": "present", "nvidia_driver": "present", "build_tools": "present", "uv": "present",
            "runtime_files": "present", "storage": "present", "managed_python": "missing", "runtime_env": "missing",
            "download_cache": "unknown",
        })
        self.assertEqual(plan.manual_command, INSTALL_RUNTIME_COMMAND)
        owners = {step.id: step.owner for step in plan.steps}
        self.assertEqual({key for key, owner in owners.items() if owner == "app"}, {"managed_python", "runtime_env", "download_cache"})

    def test_the_download_is_a_labeled_lockfile_estimate_that_excludes_the_rest_and_unknown_stays_unknown(self):
        plan = self.plan()
        self.assertEqual((plan.download.kind, plan.download.size_bytes), ("lock_estimate", 5 * GIB))
        self.assertIn("5.0 GiB", plan.download.detail)
        self.assertIn("Lockfile package estimate", plan.download.detail)
        for left_out in ("Python", "built from source", "base models", "cache"):
            self.assertIn(left_out, plan.download.detail)
        for claim in ("Up to", "ceiling", "most "):
            self.assertNotIn(claim, plan.download.detail)
        by_id = {step.id: step for step in plan.steps}
        self.assertEqual(by_id["managed_python"].download.kind, "unknown")
        self.assertEqual(by_id["download_cache"].download.kind, "unknown")
        self.assertEqual(by_id["runtime_env"].download.size_bytes, 5 * GIB)
        # A lock with no usable sizes is unknown, never zero.
        unknown = self.plan(facts=replace(BASE, package_estimate=None))
        self.assertEqual((unknown.download.kind, unknown.download.size_bytes), ("unknown", None))
        self.assertIn("Python", unknown.download.detail)

    def test_the_scope_names_the_one_folder_the_app_owns_and_what_it_leaves_alone(self):
        scope = self.plan().scope
        self.assertEqual(scope.writes, ("runtimes/unsloth/.venv",))
        self.assertTrue(any("uv's package cache" in item for item in scope.shared_by_uv))
        untouched = " ".join(scope.untouched)
        for expected in ("data folder", "NVIDIA driver", "uv.lock", "Remote machines", "Base models"):
            self.assertIn(expected, untouched)

    def test_an_environment_that_merely_exists_is_never_called_installed_current_or_verified(self):
        for version in ("3.12.8", None):
            with self.subTest(version=version):
                plan = self.plan(facts=replace(INSTALLED, env_python_version=version))
                self.assertEqual(plan.outcome, "environment_unverified")
                self.assertEqual(self.states(plan)["managed_python"], "unknown")
                self.assertEqual(self.states(plan)["runtime_env"], "unknown")
                by_id = {step.id: step for step in plan.steps}
                for step_id in ("managed_python", "runtime_env"):
                    self.assertEqual(by_id[step_id].evidence, "not_checked")
                self.assertNotIn("present", {step.state for step in plan.steps if step.owner == "app"})
                # Nothing says the packages match the lock, so the download isn't "none" either.
                self.assertEqual((plan.download.kind, plan.download.size_bytes), ("unknown", None))
                self.assertIsNone(plan.manual_command)
                text = " ".join([plan.headline, *(step.detail for step in plan.steps)]).lower()
                self.assertIn("weren't compared with the lock", plan.headline)
                self.assertIn("platform", text)
                self.assertNotIn("up to date", text)
                self.assertNotIn("already installed", text)
                self.assertNotIn("nothing needs installing", text)
        known = self.plan(facts=INSTALLED)
        self.assertIn("3.12.8", next(step for step in known.steps if step.id == "managed_python").detail)
        unreadable = self.plan(facts=replace(INSTALLED, env_python_version=None))
        self.assertIn("version couldn't be read", next(step for step in unreadable.steps if step.id == "managed_python").detail)

    def test_an_environment_with_a_different_python_is_blocked_and_never_repaired(self):
        plan = self.plan(facts=replace(INSTALLED, env_python_version="3.11.9"))
        self.assertEqual(plan.outcome, "user_action_needed")
        self.assertEqual(self.states(plan)["managed_python"], "blocked")
        self.assertEqual(self.states(plan)["runtime_env"], "blocked")
        self.assertIn("never deletes or recreates", next(step for step in plan.steps if step.id == "managed_python").detail)
        self.assertEqual(plan.download.kind, "unknown")
        self.assertIsNone(plan.manual_command)
        self.assertEqual(commands_for(plan), ())
        for step in plan.steps:
            self.assertNotIn("rm ", step.command or "")

    def test_an_environment_whose_python_cannot_be_read_is_not_called_wrong(self):
        plan = self.plan(facts=replace(INSTALLED, env_python_version=None))
        self.assertEqual(self.states(plan)["managed_python"], "unknown")
        self.assertEqual(self.states(plan)["runtime_env"], "unknown")
        self.assertEqual(plan.outcome, "environment_unverified")

    def test_os_steps_are_the_users_and_carry_a_command_only_where_one_is_known(self):
        plan = self.plan(NO_COMPILER)
        by_id = {step.id: step for step in plan.steps}
        self.assertEqual(plan.outcome, "user_action_needed")
        self.assertEqual((by_id["build_tools"].owner, by_id["build_tools"].state), ("user", "missing"))
        self.assertEqual(by_id["build_tools"].command, "sudo apt-get install -y build-essential")
        # The command is shown. This module never runs it.
        self.assertEqual(self.states(plan)["runtime_env"], "missing")
        self.assertIn("1 step needs you: C compiler and Python headers.", plan.headline)
        self.assertIn("app-managed runtime install is also pending", plan.headline)

        headers = {step.id: step for step in self.plan(NO_HEADERS).steps}
        self.assertEqual(headers["build_tools"].state, "missing")
        self.assertIsNone(headers["build_tools"].command)

        driver = {step.id: step for step in self.plan(NO_DRIVER).steps}
        self.assertEqual((driver["nvidia_driver"].state, driver["nvidia_driver"].owner), ("missing", "user"))
        self.assertIsNone(driver["nvidia_driver"].command)
        for step in (driver["nvidia_driver"], by_id["build_tools"]):
            self.assertIn("This can block training", step.detail)
            self.assertIn("doesn't necessarily block every package install", step.detail)
            self.assertNotIn("not to install", step.detail)

    def test_missing_uv_and_runtime_files_are_the_users_to_fix_and_nothing_is_installed_for_them(self):
        plan = self.plan(facts=replace(BASE, uv_found=False, definition_present=False, package_estimate=None))
        by_id = {step.id: step for step in plan.steps}
        self.assertEqual((by_id["uv"].state, by_id["uv"].owner, by_id["uv"].command), ("missing", "user", None))
        self.assertIn("https://docs.astral.sh/uv/", by_id["uv"].detail)
        self.assertIn("ModelForge doesn't install it", by_id["uv"].detail)
        self.assertEqual(by_id["runtime_files"].state, "missing")
        self.assertIsNone(by_id["runtime_files"].command)
        # No step offers a command that could overwrite the user's own work.
        self.assertNotIn("git restore", plan.model_dump_json())
        self.assertNotIn("git checkout", plan.model_dump_json())
        self.assertEqual(plan.outcome, "user_action_needed")
        self.assertEqual(plan.download.kind, "unknown")

    def test_an_unsupported_platform_has_nothing_to_install(self):
        plan = self.plan(UNSUPPORTED)
        self.assertEqual(plan.outcome, "unsupported")
        by_id = {step.id: step for step in plan.steps}
        self.assertEqual(by_id["platform"].state, "blocked")
        for step_id in ("managed_python", "runtime_env", "download_cache"):
            self.assertEqual(by_id[step_id].state, "blocked", step_id)
            self.assertEqual(by_id[step_id].download.kind, "none", step_id)
        self.assertEqual((plan.download.kind, plan.manual_command), ("none", None))
        self.assertEqual(commands_for(plan), ())

    def test_free_space_below_the_recommendation_is_a_step_for_the_user(self):
        self.free = 5 * GIB
        plan = self.plan()
        step = next(step for step in plan.steps if step.id == "storage")
        self.assertEqual((step.state, step.owner), ("missing", "user"))
        self.assertIn("5.0 GiB is free", step.detail)
        self.assertEqual(plan.outcome, "user_action_needed")

    def test_free_space_that_cannot_be_measured_is_unknown_and_does_not_block(self):
        def broken(_):
            raise OSError("/private/should-not-be-copied")
        with patch("modelforge.compute_inventory.shutil.disk_usage", broken):
            plan = self.plan()
        step = next(step for step in plan.steps if step.id == "storage")
        self.assertEqual((step.state, step.evidence), ("unknown", "not_checked"))
        self.assertEqual(plan.outcome, "app_steps_pending")
        self.assertNotIn("should-not-be-copied", plan.model_dump_json())

    def test_the_plan_is_deterministic_and_holds_no_paths_or_probe_text(self):
        issues = (NO_COMPILER,)
        first, second = self.plan(*issues), self.plan(*issues)
        self.assertEqual(first, second)
        text = first.model_dump_json()
        for secret in (str(self.directory), str(ROOT), str(RUNTIME_DIR), "private-data-folder", "/Users/", "/home/", "scripted"):
            self.assertNotIn(secret, text)

    def test_real_probe_text_and_local_paths_never_reach_the_plan(self):
        leak = f"{self.directory}/secret-probe /home/someone/.ssh token=hunter2"
        issues = tuple(WorkerIssue(code=code, message=leak) for code in (
            "driver_unavailable", "compiler_missing", "python_headers_missing", "driver_too_old", "runtime_mismatch",
        ))
        facts = replace(INSTALLED, env_python_version="3.11.9")
        for label, plan in (("issues", self.plan(*issues, facts=facts)), ("unsupported", self.plan(
            WorkerIssue(code="unsupported_platform", message=leak), facts=facts,
        ))):
            text = plan.model_dump_json()
            with self.subTest(label):
                for secret in ("secret-probe", "hunter2", ".ssh", "/home/", str(self.directory), "private-data-folder"):
                    self.assertNotIn(secret, text)

    def test_the_notice_says_nothing_runs_and_nothing_can_be_applied(self):
        plan = self.plan()
        self.assertIn("runs no command", plan.notice)
        self.assertIn("can't apply it", plan.notice)


class Route(Case):
    def client(self, *issues, facts=INSTALLED) -> TestClient:
        return TestClient(create_app(compute=self.service(*issues, facts=facts)))

    def test_get_returns_the_plan_and_validates_against_the_contract(self):
        response = self.client().get("/api/compute/install-plan")
        self.assertEqual(response.status_code, 200)
        plan = InstallPlan.model_validate_json(response.text)
        self.assertEqual((plan.read_only, plan.apply_available, plan.outcome), (True, False, "environment_unverified"))

    def test_it_follows_the_machine_and_never_writes_to_it(self):
        response = self.client(NO_DRIVER, facts=BASE).get("/api/compute/install-plan")
        self.assertEqual(response.json()["outcome"], "user_action_needed")
        self.assertFalse(self.data_dir.exists(), "Previewing must not create the data folder")

    def test_the_default_reader_reads_this_checkouts_real_runtime_without_changing_it(self):
        def listing():
            return sorted((str(path), path.stat().st_mtime_ns) for path in RUNTIME_DIR.rglob("*") if ".venv" not in path.parts)
        before = listing()
        service = ComputeInventoryService(self.data_dir, NOT_CONFIGURED, probe=lambda **_: ())
        response = TestClient(create_app(compute=service)).get("/api/compute/install-plan")
        self.assertEqual(response.status_code, 200)
        steps = {step["id"]: step for step in response.json()["steps"]}
        self.assertEqual(steps["runtime_files"]["state"], "present")
        # No environment is installed in a fresh checkout, so the real lock gives an estimate (or unknown). Where an
        # environment exists, its packages aren't compared with the lock, so that is unknown too.
        self.assertIn(response.json()["download"]["kind"], {"lock_estimate", "unknown"})
        self.assertEqual(listing(), before)

    def test_a_failed_read_is_a_503_without_its_message(self):
        def broken():
            raise OSError("/private/should-not-be-copied")
        service = ComputeInventoryService(self.data_dir, NOT_CONFIGURED, probe=lambda **_: (), runtime_facts=broken)
        response = TestClient(create_app(compute=service)).get("/api/compute/install-plan")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["code"], "inventory_unavailable")
        self.assertNotIn("should-not-be-copied", response.text)

    def test_an_unavailable_inventory_is_a_503(self):
        def broken(**_):
            raise RuntimeError("/private/should-not-be-copied")
        service = ComputeInventoryService(self.data_dir, NOT_CONFIGURED, probe=broken, runtime_facts=lambda: INSTALLED)
        response = TestClient(create_app(compute=service)).get("/api/compute/install-plan")
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("should-not-be-copied", response.text)

    def test_the_only_install_route_is_a_get_and_nothing_applies_a_plan(self):
        app = create_app(compute=self.service(facts=BASE))
        # FastAPI nests included routers, so `app.routes` doesn't list them. The generated schema does.
        routes = [(path, sorted(method.upper() for method in methods)) for path, methods in app.openapi()["paths"].items() if "install" in path.lower()]
        self.assertEqual(routes, [("/api/compute/install-plan", ["GET"])])
        client = TestClient(app)
        self.assertEqual(client.get("/api/compute/install-plan").status_code, 200)
        for method, path in (("post", "/api/compute/install-plan"), ("put", "/api/compute/install-plan"),
                             ("delete", "/api/compute/install-plan"), ("post", "/api/compute/install"),
                             ("post", "/api/compute/install-plan/apply")):
            with self.subTest(method=method, path=path):
                response = client.request(method.upper(), path, json={"command": "touch /tmp/should-not-exist"})
                self.assertIn(response.status_code, {403, 404, 405})
        self.assertFalse(Path("/tmp/should-not-exist").exists())

    def test_the_exported_contract_has_one_install_path_and_it_is_a_get(self):
        schema = json.loads((ROOT / "contracts" / "runs.openapi.json").read_text())
        found = {path: sorted(methods) for path, methods in schema["paths"].items() if "install" in path}
        self.assertEqual(found, {"/api/compute/install-plan": ["get"]})
        plan = schema["components"]["schemas"]["InstallPlan"]["properties"]
        self.assertEqual(plan["read_only"]["const"], True)
        self.assertEqual(plan["apply_available"]["const"], False)


class InstallerFoundation(Case):
    def test_a_pending_plan_gets_one_fixed_command_and_nothing_from_a_request(self):
        plan = self.plan()
        self.assertEqual(commands_for(plan), (LOCKED_SYNC,))
        self.assertEqual(LOCKED_SYNC, AppCommand(argv=("uv", "sync", "--locked"), cwd="runtimes/unsloth"))
        self.assertEqual(list(inspect.signature(commands_for).parameters), ["plan"])
        self.assertEqual(list(inspect.signature(apply_plan).parameters), ["plan", "runner"])

    def test_only_a_plan_with_nothing_for_the_user_gets_a_command(self):
        for issues, facts in (((NO_COMPILER,), BASE), ((UNSUPPORTED,), BASE), ((), INSTALLED), ((), replace(BASE, uv_found=False))):
            plan = self.plan(*issues, facts=facts)
            with self.subTest(outcome=plan.outcome):
                self.assertEqual(commands_for(plan), ())

    def test_applying_runs_through_the_given_runner_only(self):
        runner = RecordingRunner()
        self.assertEqual(apply_plan(self.plan(), runner), (0,))
        self.assertEqual(runner.commands, [LOCKED_SYNC])
        idle = RecordingRunner()
        self.assertEqual(apply_plan(self.plan(facts=INSTALLED), idle), ())
        self.assertEqual(idle.commands, [])

    def test_a_failing_command_is_reported_and_stops_the_rest(self):
        runner = RecordingRunner(exit_codes=(2,))
        self.assertEqual(apply_plan(self.plan(), runner), (2,))

    def test_there_is_no_default_runner(self):
        with self.assertRaises(TypeError):
            apply_plan(self.plan())  # type: ignore[call-arg]

    def test_the_module_cannot_start_a_process_and_no_route_or_app_code_applies_a_plan(self):
        source = Path(compute_install_plan.__file__).read_text()
        imported = {
            alias.name.split(".")[0] for node in ast.walk(ast.parse(source)) if isinstance(node, (ast.Import, ast.ImportFrom))
            for alias in (node.names if isinstance(node, ast.Import) else [ast.alias(name=node.module or "")])
        }
        self.assertFalse(imported & {"subprocess", "os", "multiprocessing", "asyncio", "pty"}, imported)
        for forbidden in ("os.system", "Popen", "shell=True", "os.exec"):
            self.assertNotIn(forbidden, source)
        route = inspect.getsource(compute_install_plan.get_compute_install_plan)
        self.assertNotIn("apply_plan", route)
        self.assertNotIn("commands_for", route)
        for module in (ROOT / "packages" / "modelforge").glob("*.py"):
            if module.name != "compute_install_plan.py":
                self.assertNotIn("apply_plan", module.read_text(), module.name)
