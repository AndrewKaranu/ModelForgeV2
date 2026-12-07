"""`modelforge check` and `modelforge start`, using scratch folders, stand-in servers and no GPU."""

import io
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import namedtuple
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from local_client import TestClient

from modelforge import cli
from modelforge.coordinator_lock import coordinator_lock
from modelforge.dataset_store import DatasetStore
from modelforge.training_contracts import WorkerIssue

ROOT = Path(__file__).resolve().parents[1]
REAL_RUNTIME = ROOT / "runtimes" / "unsloth"
Usage = namedtuple("Usage", "total used free")
GIB = 2**30
NO_HOST_ISSUES: tuple[WorkerIssue, ...] = ()
NO_GPU = (
    WorkerIssue(code="driver_unavailable", message="The NVIDIA driver couldn't be loaded. Install or repair it."),
)


def free_port() -> int:
    with closing(socket.socket()) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def install_runtime(directory: Path) -> Path:
    """A runtime folder with the real recipes and lock, and a stand-in for the installed Python."""
    runtime = directory / "runtime"
    (runtime / "recipes").mkdir(parents=True)
    for name in ("uv.lock", "sft_stage.py"):
        shutil.copy(REAL_RUNTIME / name, runtime / name)
    for recipe in (REAL_RUNTIME / "recipes").glob("*.json"):
        shutil.copy(recipe, runtime / "recipes" / recipe.name)
    (runtime / ".venv" / "bin").mkdir(parents=True)
    (runtime / ".venv" / "bin" / "python").write_text("", encoding="utf-8")
    return runtime


class CliCase(TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.data_dir = self.directory / "data"
        self.web_dist = self.directory / "dist"
        self.web_dist.mkdir()
        (self.web_dist / "index.html").write_text("<title>ModelForge</title>", encoding="utf-8")
        self.home = self.directory / "home"
        self.home.mkdir()
        self.enterContext(patch.object(Path, "home", return_value=self.home))
        self.host_issues = NO_HOST_ISSUES
        self.enterContext(patch.object(cli, "check_host", side_effect=lambda: self.host_issues))
        self.usage = Usage(100 * GIB, 10 * GIB, 90 * GIB)
        self.enterContext(patch.object(cli.shutil, "disk_usage", side_effect=lambda path: self.usage))
        self.port = free_port()

    def environ(self, **extra):
        return {"MODELFORGE_WEB_DIST": str(self.web_dist), **extra}

    def run_cli(self, *args, environ=None, serve=None):
        """Returns the exit code, the output, and the calls to the stand-in server."""
        out, calls = io.StringIO(), []
        served = serve if serve is not None else lambda app, **options: calls.append((app, options))
        try:
            code = cli.main(
                list(args), environ=self.environ() if environ is None else environ, stdout=out, serve=served,
            )
        except SystemExit as error:
            code = error.code
        return code, out.getvalue(), calls

    def common(self, *extra):
        return ("--port", str(self.port), "--data-dir", str(self.data_dir), *extra)


class CheckTests(CliCase):
    def test_ready_controller_reports_training_separately(self):
        code, output, _ = self.run_cli("check", *self.common())

        self.assertEqual(code, 0, output)
        self.assertIn("Controller: ready", output)
        self.assertIn("Training: not configured", output)
        self.assertIn("--runtime", output)
        self.assertLess(output.index("Controller"), output.index("Training"))

    def test_check_never_creates_the_data_dir_or_opens_the_default_one(self):
        self.run_cli("check", *self.common())
        self.assertFalse(self.data_dir.exists())

        code, output, _ = self.run_cli("check", "--port", str(self.port))
        self.assertEqual(code, 0, output)
        self.assertIn(str(self.home / ".modelforge"), output)
        self.assertFalse((self.home / ".modelforge").exists())

    def test_data_dir_from_environment_unless_overridden(self):
        other = self.directory / "from-env"
        code, output, _ = self.run_cli(
            "check", "--port", str(self.port), environ=self.environ(MODELFORGE_DATA_DIR=str(other)),
        )
        self.assertEqual(code, 0, output)
        self.assertIn(str(other), output)
        code, output, _ = self.run_cli(
            "check", *self.common(), environ=self.environ(MODELFORGE_DATA_DIR=str(other)),
        )
        self.assertIn(str(self.data_dir), output)
        self.assertNotIn(str(other), output)

    def test_missing_build_says_how_to_build(self):
        shutil.rmtree(self.web_dist)
        code, output, _ = self.run_cli("check", *self.common())

        self.assertEqual(code, 1)
        self.assertIn("Controller: not ready", output)
        self.assertIn("npm --prefix apps/web ci", output)
        self.assertIn("npm --prefix apps/web run build", output)

    def test_default_build_is_the_checkouts_dist(self):
        fake_root = self.directory / "checkout"
        (fake_root / "apps" / "web").mkdir(parents=True)
        (fake_root / "pyproject.toml").write_text("", encoding="utf-8")
        with patch.object(cli, "REPO_ROOT", fake_root):
            code, output, _ = self.run_cli("check", *self.common(), environ={})
            self.assertEqual(code, 1)
            self.assertIn(str(fake_root / "apps" / "web" / "dist"), output)
            (fake_root / "apps" / "web" / "dist").mkdir()
            (fake_root / "apps" / "web" / "dist" / "index.html").write_text("x", encoding="utf-8")
            self.assertEqual(self.run_cli("check", *self.common(), environ={})[0], 0)

    def test_busy_port_names_the_port_and_flag(self):
        with closing(socket.socket()) as holder:
            holder.bind(("127.0.0.1", 0))
            holder.listen()
            busy = holder.getsockname()[1]
            code, output, _ = self.run_cli("check", "--port", str(busy), "--data-dir", str(self.data_dir))

        self.assertEqual(code, 1)
        self.assertIn(f"Port {busy} is already in use", output)
        self.assertIn("--port", output)

    def test_invalid_ports_are_usage_errors(self):
        for port in ("0", "65536", "-1", "http", ""):
            with self.subTest(port=port), patch("sys.stderr", io.StringIO()):
                self.assertEqual(self.run_cli("check", "--port", port, "--data-dir", str(self.data_dir))[0], 2)

    def test_there_is_no_way_to_listen_beyond_loopback(self):
        for flag in (("--host", "0.0.0.0"), ("--host=::",), ("--bind", "0.0.0.0")):
            with self.subTest(flag=flag), patch("sys.stderr", io.StringIO()):
                for command in ("check", "start"):
                    code, _, calls = self.run_cli(command, *self.common(), *flag)
                    self.assertEqual(code, 2)
                    self.assertEqual(calls, [])

    def test_low_free_space_fails_and_moderate_space_warns_for_training(self):
        self.usage = Usage(100 * GIB, 100 * GIB - GIB // 2, GIB // 2)
        code, output, _ = self.run_cli("check", *self.common())
        self.assertEqual(code, 1)
        self.assertIn("free space", output.lower())
        self.assertIn("--data-dir", output)

        runtime = install_runtime(self.directory)
        self.usage = Usage(100 * GIB, 95 * GIB, 5 * GIB)
        code, output, _ = self.run_cli("check", *self.common(), "--runtime", str(runtime))
        self.assertEqual(code, 0, output)
        self.assertIn("warn", output)
        self.assertIn("5.0 GiB", output)

    def test_training_warns_below_20_gib_and_not_at_20_gib(self):
        runtime = install_runtime(self.directory)
        self.usage = Usage(100 * GIB, 100 * GIB - 19 * GIB, 19 * GIB)
        code, output, _ = self.run_cli("check", *self.common(), "--runtime", str(runtime))
        self.assertEqual(code, 0, output)
        self.assertIn("19.0 GiB", output)
        self.assertIn("at least 20.0 GiB", output)

        self.usage = Usage(100 * GIB, 80 * GIB, 20 * GIB)
        code, output, _ = self.run_cli("check", *self.common(), "--runtime", str(runtime))
        self.assertEqual(code, 0, output)
        self.assertNotIn("warn", output)
        self.assertIn("Free space: 20.0 GiB", output)

        # Without a runtime, CPU test runs only need the 1 GiB minimum.
        self.usage = Usage(100 * GIB, 100 * GIB - 5 * GIB, 5 * GIB)
        _, output, _ = self.run_cli("check", *self.common())
        self.assertNotIn("warn", output)

    def test_space_is_measured_on_the_nearest_existing_folder(self):
        measured = []
        self.usage = Usage(100 * GIB, 10 * GIB, 90 * GIB)
        with patch.object(cli.shutil, "disk_usage", side_effect=lambda path: measured.append(Path(path)) or self.usage):
            self.run_cli("check", "--port", str(self.port), "--data-dir", str(self.directory / "a" / "b" / "c"))
        self.assertEqual(measured, [self.directory])

    def test_data_dir_that_is_a_file_fails(self):
        self.data_dir.write_text("", encoding="utf-8")
        code, output, _ = self.run_cli("check", *self.common())
        self.assertEqual(code, 1)
        self.assertIn("isn't a folder", output)

    def test_unwritable_data_dir_fails(self):
        self.data_dir.mkdir()
        with patch.object(cli.os, "access", return_value=False):
            code, output, _ = self.run_cli("check", *self.common())
        self.assertEqual(code, 1)
        self.assertIn("can't write", output)

    def test_wsl_windows_drive_warns_without_failing(self):
        windows_drive = Path("/mnt/c/Users/someone/modelforge-data")
        with patch.object(sys, "platform", "linux"), patch.object(cli.os, "access", return_value=True):
            code, output, _ = self.run_cli("check", "--port", str(self.port), "--data-dir", str(windows_drive))
        self.assertEqual(code, 0, output)
        self.assertIn("Windows drive", output)
        self.assertIn("~/.modelforge", output)

    def test_missing_runtime_folder_names_the_option(self):
        code, output, _ = self.run_cli("check", *self.common("--runtime", str(self.directory / "nope")))
        self.assertEqual(code, 1)
        self.assertIn("isn't a ModelForge training runtime", output)
        self.assertIn("--runtime", output)

    def test_runtime_from_environment(self):
        code, output, _ = self.run_cli(
            "check", *self.common(), environ=self.environ(MODELFORGE_SFT_RUNTIME=str(self.directory / "nope")),
        )
        self.assertEqual(code, 1)
        self.assertIn("MODELFORGE_SFT_RUNTIME", output)

    def test_uninstalled_runtime_says_to_sync(self):
        runtime = install_runtime(self.directory)
        shutil.rmtree(runtime / ".venv")
        with patch.object(sys, "platform", "linux"), patch("platform.machine", return_value="x86_64"):
            code, output, _ = self.run_cli("check", *self.common("--runtime", str(runtime)))
        self.assertEqual(code, 1)
        self.assertIn("isn't installed", output)
        self.assertIn("uv sync --locked", output)

    def test_uninstalled_runtime_on_an_unsupported_platform_does_not_suggest_sync(self):
        runtime = install_runtime(self.directory)
        shutil.rmtree(runtime / ".venv")
        with patch.object(sys, "platform", "darwin"):
            code, output, _ = self.run_cli("check", *self.common("--runtime", str(runtime)))
        self.assertEqual(code, 1)
        self.assertIn("Linux x86_64", output)
        self.assertIn("WSL2", output)
        self.assertNotIn("uv sync", output)

    def test_runtime_without_recipes_or_with_a_bad_recipe_says_how_to_restore(self):
        runtime = install_runtime(self.directory)
        recipe = next((runtime / "recipes").glob("*.json"))
        recipe.write_text("{}", encoding="utf-8")
        code, output, _ = self.run_cli("check", *self.common("--runtime", str(runtime)))
        self.assertEqual(code, 1)
        self.assertIn(f"{recipe.name} can't be read", output)
        self.assertIn("git restore runtimes/unsloth/recipes", output)

        recipe.unlink()
        code, output, _ = self.run_cli("check", *self.common("--runtime", str(runtime)))
        self.assertEqual(code, 1)
        self.assertIn("no training recipes", output)
        self.assertIn("git restore runtimes/unsloth/recipes", output)

    def test_duplicate_recipe_ids_fail(self):
        runtime = install_runtime(self.directory)
        recipe = next((runtime / "recipes").glob("*.json"))
        shutil.copy(recipe, recipe.with_name("copy.json"))
        code, output, _ = self.run_cli("check", *self.common("--runtime", str(runtime)))
        self.assertEqual(code, 1)
        self.assertIn("More than one training recipe", output)

    def test_recipe_for_another_runtime_means_training_is_not_ready(self):
        runtime = install_runtime(self.directory)
        recipe = next((runtime / "recipes").glob("*.json"))
        data = json.loads(recipe.read_text(encoding="utf-8"))
        data["runtime_id"] = "mf-unsloth-2026.11.12-lock-000000000000"
        recipe.write_text(json.dumps(data), encoding="utf-8")

        code, output, _ = self.run_cli("check", *self.common("--runtime", str(runtime)))

        self.assertEqual(code, 0, output)
        self.assertIn("Controller: ready", output)
        self.assertIn("Training: not ready", output)
        self.assertIn("mf-unsloth-2026.11.12-lock-000000000000", output)

    def test_host_problems_make_training_not_ready_but_not_the_controller(self):
        runtime = install_runtime(self.directory)
        self.host_issues = NO_GPU
        code, output, _ = self.run_cli("check", *self.common("--runtime", str(runtime)))

        self.assertEqual(code, 0, output)
        self.assertIn("Controller: ready", output)
        self.assertIn("Training: not ready", output)
        self.assertIn("The NVIDIA driver couldn't be loaded. Install or repair it.", output)
        self.assertIn("CPU test runs", output)

    def test_ready_training_says_what_is_still_unchecked(self):
        runtime = install_runtime(self.directory)
        code, output, _ = self.run_cli("check", *self.common("--runtime", str(runtime)))

        self.assertEqual(code, 0, output)
        self.assertIn("Training: host checks passed", output)
        self.assertIn("GPU", output)
        self.assertIn("llama-3.2-1b-instruct-qlora", output)

    def test_unconfigured_training_still_explains_this_hosts_limits(self):
        self.host_issues = NO_GPU
        code, output, _ = self.run_cli("check", *self.common())
        self.assertEqual(code, 0, output)
        self.assertIn("Training: not configured", output)
        self.assertIn("The NVIDIA driver couldn't be loaded", output)

    def test_every_problem_is_reported_at_once(self):
        shutil.rmtree(self.web_dist)
        self.usage = Usage(100 * GIB, 100 * GIB, 0)
        with closing(socket.socket()) as holder:
            holder.bind(("127.0.0.1", 0))
            holder.listen()
            code, output, _ = self.run_cli(
                "check", "--port", str(holder.getsockname()[1]), "--data-dir", str(self.data_dir),
                "--runtime", str(self.directory / "nope"),
            )
        self.assertEqual(code, 1)
        for text in ("browser build", "already in use", "free space", "training runtime"):
            self.assertIn(text, output.lower())

    def test_check_does_not_import_torch_or_other_ml_packages(self):
        script = (
            "import sys, io\n"
            "from modelforge import cli\n"
            f"code = cli.main(['check', '--port', '{self.port}', '--data-dir', {str(self.data_dir)!r}, "
            f"'--runtime', {str(REAL_RUNTIME)!r}], environ={{'MODELFORGE_WEB_DIST': {str(self.web_dist)!r}}}, "
            "stdout=io.StringIO())\n"
            "loaded = sorted(name for name in ('torch', 'unsloth', 'transformers', 'peft', 'trl', 'datasets') "
            "if name in sys.modules)\n"
            "print(code, loaded)\n"
        )
        # The real runtime isn't installed here, so the check fails. It still must not import torch.
        result = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, timeout=60,
            env={**os.environ, "HOME": str(self.home), "PYTHONPATH": str(ROOT / "tests" / "fake_ml")},
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip().split(" ", 1)[1], "[]")


class StartTests(CliCase):
    def test_serves_on_loopback_with_the_chosen_port_and_data_dir(self):
        code, output, calls = self.run_cli("start", *self.common())

        self.assertEqual(code, 0, output)
        (app, options), = calls
        self.assertEqual(options["host"], "127.0.0.1")
        self.assertEqual(options["port"], self.port)
        self.assertIn(f"http://127.0.0.1:{self.port}", output)
        self.assertIn(str(self.data_dir), output)
        self.assertIn("foreground", output)
        self.assertIn("Ctrl+C", output)
        self.assertTrue(self.data_dir.is_dir())
        with TestClient(app) as client:
            self.assertEqual(client.get("/api/health").json(), {"status": "ok"})
            self.assertIn("ModelForge", client.get("/").text)
        # Nothing else was touched.
        self.assertFalse((self.home / ".modelforge").exists())

    def test_server_options_never_widen_the_listener(self):
        _, _, calls = self.run_cli("start", *self.common())
        (_, options), = calls
        self.assertEqual(set(options), {"host", "port", "on_ready"})

    def test_it_says_starting_and_only_says_ready_when_the_server_does(self):
        seen = {}

        def serve(app, *, host, port, on_ready):
            seen["before"] = out.getvalue()
            on_ready()
            seen["after"] = out.getvalue()

        out = io.StringIO()
        code = cli.main(["start", *self.common()], environ=self.environ(), stdout=out, serve=serve)

        self.assertEqual(code, 0)
        before = seen["before"].lower()
        self.assertIn("starting", before)
        self.assertNotIn("ready", before)
        self.assertNotIn("running", before)
        self.assertNotIn("open the app", before)
        self.assertIn(f"http://127.0.0.1:{self.port}", seen["after"])
        self.assertIn("ModelForge is ready", seen["after"])
        self.assertNotIn("ModelForge is ready", seen["before"])

    def test_a_server_that_never_starts_is_not_reported_ready(self):
        for name, failure in {
            "exit code": lambda app, **options: 3,
            "bind failure": lambda app, **options: (_ for _ in ()).throw(SystemExit(1)),
        }.items():
            with self.subTest(name):
                code, output, _ = self.run_cli("start", *self.common(), serve=failure)
                self.assertNotEqual(code, 0)
                self.assertNotIn("ModelForge is ready", output)
                self.assertIn("did not start", output)

    def test_a_bad_environment_runtime_is_refused_and_unsetting_it_starts_cpu_only(self):
        bad = self.environ(MODELFORGE_SFT_RUNTIME=str(self.directory / "stale-runtime"))
        code, output, calls = self.run_cli("start", *self.common(), environ=bad)
        self.assertEqual((code, calls), (1, []))
        self.assertIn("MODELFORGE_SFT_RUNTIME", output)
        self.assertIn("unset MODELFORGE_SFT_RUNTIME", output)
        self.assertNotIn("ModelForge is ready", output)

        # A runtime named on the command line has no environment variable to unset.
        code, output, calls = self.run_cli("start", *self.common("--runtime", str(self.directory / "nope")))
        self.assertEqual((code, calls), (1, []))
        self.assertNotIn("unset", output)

        with patch.object(cli, "build_local_app", wraps=cli.build_local_app) as build:
            code, output, calls = self.run_cli("start", *self.common(), environ=self.environ())
        self.assertEqual((code, len(calls)), (0, 1), output)
        self.assertIsNone(build.call_args.args[0])

    def test_starts_without_a_gpu_and_reports_training_separately(self):
        self.host_issues = NO_GPU
        code, output, calls = self.run_cli("start", *self.common())

        self.assertEqual(code, 0, output)
        self.assertEqual(len(calls), 1)
        self.assertIn("Training: not configured", output)
        self.assertIn("CPU test runs", output)

    def test_starts_with_a_runtime_on_a_host_that_cannot_train(self):
        runtime = install_runtime(self.directory)
        self.host_issues = NO_GPU
        code, output, calls = self.run_cli("start", *self.common("--runtime", str(runtime)))

        self.assertEqual(code, 0, output)
        self.assertEqual(len(calls), 1)
        self.assertIn("Training: not ready", output)
        self.assertIn("The NVIDIA driver couldn't be loaded", output)

    def test_runtime_reaches_the_controller(self):
        runtime = install_runtime(self.directory)
        with patch.object(cli, "build_local_app", wraps=cli.build_local_app) as build:
            code, output, calls = self.run_cli("start", *self.common("--runtime", str(runtime)))

        self.assertEqual(code, 0, output)
        setup = build.call_args.args[0]
        self.assertEqual(setup.command[0], str(runtime / ".venv" / "bin" / "python"))
        self.assertIn("llama-3.2-1b-instruct-qlora", setup.recipes)
        self.assertEqual(build.call_args.kwargs["data_dir"], self.data_dir)
        self.assertIn("Training: host checks passed", output)

    def test_runtime_from_environment_reaches_the_controller(self):
        runtime = install_runtime(self.directory)
        with patch.object(cli, "build_local_app", wraps=cli.build_local_app) as build:
            self.run_cli("start", *self.common(), environ=self.environ(MODELFORGE_SFT_RUNTIME=str(runtime)))
        self.assertIsNotNone(build.call_args.args[0])

    def test_no_runtime_means_cpu_only_even_if_one_exists_in_the_checkout(self):
        with patch.object(cli, "build_local_app", wraps=cli.build_local_app) as build:
            self.run_cli("start", *self.common())
        self.assertIsNone(build.call_args.args[0])

    def test_refuses_to_start_when_the_controller_cannot_run(self):
        shutil.rmtree(self.web_dist)
        cases = {
            "build": (self.common(), "npm --prefix apps/web run build"),
            "runtime": (self.common("--runtime", str(self.directory / "nope")), "--runtime"),
        }
        for name, (args, text) in cases.items():
            with self.subTest(name):
                code, output, calls = self.run_cli("start", *args)
                self.assertEqual(code, 1)
                self.assertEqual(calls, [])
                self.assertIn(text, output)
                self.assertFalse(self.data_dir.exists())

    def test_refuses_a_busy_port_or_a_full_disk(self):
        with closing(socket.socket()) as holder:
            holder.bind(("127.0.0.1", 0))
            holder.listen()
            code, output, calls = self.run_cli(
                "start", "--port", str(holder.getsockname()[1]), "--data-dir", str(self.data_dir),
            )
        self.assertEqual((code, calls), (1, []))
        self.assertIn("already in use", output)

        self.usage = Usage(100 * GIB, 100 * GIB, 0)
        code, output, calls = self.run_cli("start", *self.common())
        self.assertEqual((code, calls), (1, []))
        self.assertIn("free space", output.lower())

    def test_ctrl_c_is_a_clean_stop(self):
        def interrupted(app, **options):
            raise KeyboardInterrupt

        code, output, _ = self.run_cli("start", *self.common(), serve=interrupted)
        self.assertEqual(code, 0, output)

    def test_default_port_is_8000(self):
        with patch.object(cli, "_port_problem", return_value=None):
            _, _, calls = self.run_cli("start", "--data-dir", str(self.data_dir))
        self.assertEqual(calls[0][1]["port"], 8000)


class RealProcessTests(CliCase):
    def test_start_serves_health_on_loopback_and_stops_on_interrupt(self):
        env = {
            key: value for key, value in os.environ.items()
            if not key.startswith(("MODELFORGE_", "UVICORN_"))
        }
        env.update(HOME=str(self.home), MODELFORGE_WEB_DIST=str(self.web_dist))
        process = subprocess.Popen(
            [sys.executable, "-m", "modelforge", "start", *self.common()],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, cwd=self.directory,
        )
        try:
            body = None
            for _ in range(150):
                if process.poll() is not None:
                    self.fail(process.stdout.read())
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/api/health", timeout=1) as response:
                        body = response.read()
                    break
                except (urllib.error.URLError, OSError):
                    time.sleep(0.2)
            self.assertEqual(json.loads(body or b"null"), {"status": "ok"})
            self.assertTrue(self.data_dir.is_dir())
            process.send_signal(signal.SIGINT)
            output, _ = process.communicate(timeout=30)
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate()
        self.assertEqual(process.returncode, 0, output)
        self.assertIn("Training: not configured", output)
        # It said Starting first, and Ready only after the listener was bound.
        self.assertLess(output.index("Starting ModelForge"), output.index("Uvicorn running on"))
        self.assertLess(output.index("Uvicorn running on"), output.index("ModelForge is ready"))
        self.assertFalse((self.home / ".modelforge").exists())

    def start_process(self, *args, skip_port_check=False):
        env = {key: value for key, value in os.environ.items() if not key.startswith(("MODELFORGE_", "UVICORN_"))}
        env.update(HOME=str(self.home), MODELFORGE_WEB_DIST=str(self.web_dist))
        if skip_port_check:
            # Stand in for a port that is taken after the pre-check passes.
            script = (
                "import sys\nfrom unittest.mock import patch\nfrom modelforge import cli\n"
                "with patch.object(cli, '_port_problem', return_value=None):\n"
                "    sys.exit(cli.main(sys.argv[1:]))\n"
            )
            command = [sys.executable, "-c", script, "start", *args]
        else:
            command = [sys.executable, "-m", "modelforge", "start", *args]
        return subprocess.run(
            command, capture_output=True, text=True, timeout=60, env=env, cwd=self.directory,
        )

    def test_a_port_taken_after_the_precheck_is_never_reported_ready(self):
        with closing(socket.socket()) as holder:
            holder.bind(("127.0.0.1", 0))
            holder.listen()
            result = self.start_process(
                "--port", str(holder.getsockname()[1]), "--data-dir", str(self.data_dir), skip_port_check=True,
            )
        output = result.stdout + result.stderr
        self.assertNotEqual(result.returncode, 0, output)
        self.assertIn("Starting ModelForge", output)
        self.assertNotIn("ModelForge is ready", output)
        self.assertIn("did not start", output)

    def test_a_data_dir_held_by_another_controller_is_never_reported_ready(self):
        with coordinator_lock(DatasetStore(self.data_dir).artifacts.root):
            result = self.start_process(*self.common())
        output = result.stdout + result.stderr
        self.assertNotEqual(result.returncode, 0, output)
        self.assertIn("Starting ModelForge", output)
        self.assertIn("Another controller is using this data directory", output)
        self.assertNotIn("ModelForge is ready", output)
        self.assertNotIn("Uvicorn running on", output)
        self.assertIn("did not start", output)

    def test_check_command_runs_as_a_module(self):
        result = subprocess.run(
            [sys.executable, "-m", "modelforge", "check", *self.common()],
            capture_output=True, text=True, timeout=60, cwd=self.directory,
            env={**os.environ, "HOME": str(self.home), "MODELFORGE_WEB_DIST": str(self.web_dist)},
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Controller: ready", result.stdout)
