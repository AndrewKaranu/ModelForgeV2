"""The compute inventory: what this machine and controller can do for training, without a GPU or torch."""

import asyncio
import json
import os
import subprocess
import sys
import textwrap
import threading
import time
from collections import namedtuple
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase, skipIf
from unittest.mock import patch

import anyio.to_thread
from local_client import TestClient

from modelforge import compute_inventory, worker_preflight
from modelforge.api import create_app
from modelforge.compute_inventory import GIB, ComputeInventory, ComputeInventoryService, InventoryUnavailableError
from modelforge.training_contracts import WorkerIssue

ROOT = Path(__file__).resolve().parents[1]
Usage = namedtuple("Usage", "total used free")
ORIGIN = "http://127.0.0.1:8000"

UNSUPPORTED = WorkerIssue(code="unsupported_platform", message="Training needs Linux on x86_64 with an NVIDIA GPU.")
NO_DRIVER = WorkerIssue(code="driver_unavailable", message="The NVIDIA driver couldn't be loaded.")
NO_COMPILER = WorkerIssue(code="compiler_missing", message="No working C compiler was found.")
NO_HEADERS = WorkerIssue(code="python_headers_missing", message="Python.h is missing or can't be used.")
CONFIGURED = SimpleNamespace(available=True, recipes={"llama-3.2-1b-instruct-qlora": object()})
NOT_CONFIGURED = SimpleNamespace(available=False, recipes={})


def check(inventory: dict, name: str) -> dict:
    return next(item for item in inventory["checks"] if item["id"] == name)


class InventoryCase(TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.data_dir = self.directory / "private-data-folder"
        self.probes = 0
        self.issues: tuple[WorkerIssue, ...] = ()
        self.free = 100 * GIB
        self.enterContext(patch("modelforge.compute_inventory.shutil.disk_usage", lambda _: Usage(0, 0, self.free)))

    def probe(self, **_):
        self.probes += 1
        return self.issues

    def service(self, training=NOT_CONFIGURED, **options) -> ComputeInventoryService:
        return ComputeInventoryService(self.data_dir, training, probe=self.probe, **options)

    def client(self, training=NOT_CONFIGURED, **options) -> TestClient:
        return TestClient(create_app(compute=self.service(training, **options)))

    def get(self, training=NOT_CONFIGURED) -> dict:
        response = self.client(training).get("/api/compute/inventory")
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()


class States(InventoryCase):
    def test_supported_host_without_a_runtime_asks_for_the_runtime(self):
        inventory = self.get()
        self.assertEqual(inventory["training"]["state"], "runtime_missing")
        self.assertEqual(inventory["next_action"]["code"], "install_runtime")
        self.assertIn("uv sync --locked", inventory["next_action"]["command"])
        self.assertIn("--runtime runtimes/unsloth", inventory["next_action"]["command"])
        self.assertEqual(check(inventory, "gpu_driver")["status"], "ok")
        self.assertEqual(check(inventory, "runtime")["status"], "problem")
        self.assertTrue(inventory["cpu"]["available"])

    def test_missing_driver_is_hardware_unavailable_and_cpu_still_works(self):
        self.issues = (NO_DRIVER,)
        inventory = self.get()
        self.assertEqual(inventory["training"]["state"], "hardware_unavailable")
        self.assertEqual(inventory["next_action"]["code"], "install_driver")
        self.assertEqual(check(inventory, "gpu_driver")["status"], "problem")
        self.assertTrue(inventory["cpu"]["available"])
        self.assertIn("CPU", inventory["next_action"]["message"])

    def test_unsupported_platform_skips_the_checks_it_cannot_make(self):
        self.issues = (UNSUPPORTED,)
        inventory = self.get()
        self.assertEqual(inventory["training"]["state"], "unsupported_platform")
        self.assertEqual(inventory["next_action"]["code"], "use_supported_host")
        self.assertEqual(check(inventory, "platform")["status"], "problem")
        for name in ("gpu_driver", "build_tools"):
            self.assertEqual(check(inventory, name)["status"], "unknown")
            self.assertEqual(check(inventory, name)["evidence"], "not_checked")

    def test_missing_compiler_and_headers_have_their_own_next_actions(self):
        self.issues = (NO_COMPILER,)
        inventory = self.get()
        self.assertEqual(inventory["training"]["state"], "host_incomplete")
        self.assertEqual(inventory["next_action"]["code"], "install_compiler")
        self.issues = (NO_HEADERS,)
        inventory = self.get()
        self.assertEqual(inventory["next_action"]["code"], "fix_python_headers")

    def test_configured_runtime_on_a_working_host_is_configured_but_not_demonstrated(self):
        inventory = self.get(CONFIGURED)
        self.assertEqual(inventory["training"]["state"], "configured")
        self.assertEqual(inventory["next_action"]["code"], "start_run")
        runtime = check(inventory, "runtime")
        self.assertEqual((runtime["status"], runtime["evidence"]), ("ok", "configured"))
        self.assertIn("llama-3.2-1b-instruct-qlora", runtime["detail"])
        # Only a worker that has started a run can show the GPU, the CUDA version and the model download.
        worker = check(inventory, "gpu_runtime")
        self.assertEqual((worker["status"], worker["evidence"]), ("unknown", "not_checked"))
        for name in ("platform", "gpu_driver", "build_tools"):
            self.assertEqual(check(inventory, name)["evidence"], "observed")

    def test_configured_runtime_on_a_host_that_fails_reports_the_host_problem(self):
        self.issues = (NO_DRIVER,)
        inventory = self.get(CONFIGURED)
        self.assertEqual(inventory["training"]["state"], "hardware_unavailable")
        self.assertEqual(check(inventory, "runtime")["status"], "ok")

    def test_issue_codes_this_module_does_not_know_block_training_without_blaming_the_compiler(self):
        self.issues = (WorkerIssue(code="driver_too_old", message="A check this module has no wording for."),)
        inventory = self.get(CONFIGURED)
        self.assertEqual(inventory["training"]["state"], "host_incomplete")
        self.assertEqual(inventory["next_action"]["code"], "recheck")
        # The compiler and headers built a file, so build tools are fine and the other problem has its own row.
        self.assertEqual(check(inventory, "build_tools")["status"], "ok")
        other = check(inventory, "host_other")
        self.assertEqual((other["status"], other["evidence"]), ("problem", "observed"))
        said = json.dumps([other, inventory["training"], inventory["next_action"]]).lower()
        self.assertNotIn("compiler", said)
        self.assertNotIn("headers", said)

    def test_the_other_host_row_only_appears_for_an_unexplained_issue(self):
        self.assertNotIn("host_other", [item["id"] for item in self.get()["checks"]])

    def test_build_tools_say_which_python_was_checked_and_which_part_failed(self):
        self.issues = (NO_COMPILER,)
        compiler = check(self.get(), "build_tools")["detail"]
        self.issues = (NO_HEADERS,)
        headers = check(self.get(), "build_tools")["detail"]
        self.assertIn("compiler", compiler.lower())
        self.assertIn("headers", headers.lower())
        self.assertNotEqual(compiler, headers)
        self.issues = ()
        ok = self.get()
        for detail in (compiler, headers, check(ok, "build_tools")["detail"]):
            self.assertIn("controller", detail)
        # Only a worker started with the runtime's Python can show the runtime's own build tools.
        self.assertIn("runtime", check(ok, "build_tools")["detail"])
        self.assertIn("runtime", check(ok, "gpu_runtime")["detail"])

    def test_no_next_action_deletes_anything(self):
        for issues in ((), (NO_DRIVER,), (UNSUPPORTED,), (NO_COMPILER,), (NO_HEADERS,), (NO_COMPILER, NO_HEADERS, NO_DRIVER)):
            self.issues = issues
            action = self.get()["next_action"]
            for text in (action["message"], action["command"] or ""):
                self.assertNotRegex(text, r"\brm\b|delete|--force|-rf", (issues, text))

    def test_missing_headers_blame_the_controllers_python_not_the_runtime_environment(self):
        self.issues = (NO_HEADERS,)
        inventory = self.get(CONFIGURED)
        self.assertEqual(inventory["training"]["state"], "host_incomplete")
        action = inventory["next_action"]
        self.assertEqual(action["code"], "fix_python_headers")
        self.assertIsNone(action["command"])
        self.assertIn("controller", action["message"])


class Storage(InventoryCase):
    def test_free_space_levels(self):
        for free, status in ((100 * GIB, "ok"), (5 * GIB, "ok"), (GIB // 2, "insufficient")):
            self.free = free
            self.assertEqual(self.get()["storage"]["status"], status, free)
        # Without a runtime, low space only matters for the minimum. With one, 20 GiB is recommended.
        self.free = 5 * GIB
        self.assertEqual(self.get(CONFIGURED)["storage"]["status"], "low")

    def test_insufficient_space_comes_first_in_the_next_action(self):
        self.free = GIB // 2
        inventory = self.get(CONFIGURED)
        self.assertEqual(inventory["next_action"]["code"], "free_space")

    def test_insufficient_space_never_hides_a_platform_or_hardware_problem(self):
        self.free = GIB // 2
        for issues, state, action in (
            ((UNSUPPORTED,), "unsupported_platform", "use_supported_host"),
            ((NO_DRIVER,), "hardware_unavailable", "install_driver"),
            ((NO_COMPILER,), "host_incomplete", "install_compiler"),
            ((NO_HEADERS,), "host_incomplete", "fix_python_headers"),
        ):
            self.issues = issues
            for training in (NOT_CONFIGURED, CONFIGURED):
                inventory = self.get(training)
                self.assertEqual((inventory["training"]["state"], inventory["next_action"]["code"]), (state, action), issues)
                # The space problem is still reported, just not as the first thing to fix.
                self.assertEqual(inventory["storage"]["status"], "insufficient")

    def test_unmeasurable_space_is_unknown(self):
        with patch("modelforge.compute_inventory.shutil.disk_usage", side_effect=OSError("denied /secret/place")):
            inventory = self.get()
        self.assertEqual(inventory["storage"]["status"], "unknown")
        self.assertIsNone(inventory["storage"]["free_bytes"])
        self.assertNotIn("/secret/place", json.dumps(inventory))

    def test_reading_the_inventory_creates_nothing(self):
        self.get()
        self.assertFalse(self.data_dir.exists())
        self.assertEqual(list(self.directory.iterdir()), [])


class Probing(InventoryCase):
    def test_reading_reuses_the_last_probe_and_rechecking_probes_again(self):
        client = self.client()
        client.get("/api/compute/inventory")
        client.get("/api/compute/inventory")
        self.assertEqual(self.probes, 1)
        self.issues = (NO_DRIVER,)
        self.assertEqual(client.get("/api/compute/inventory").json()["training"]["state"], "runtime_missing")
        again = client.post("/api/compute/inventory/recheck")
        self.assertEqual(again.status_code, 200)
        self.assertEqual(again.json()["training"]["state"], "hardware_unavailable")
        self.assertEqual(self.probes, 2)

    def test_the_default_probe_is_the_bounded_child_probe(self):
        service = ComputeInventoryService(self.data_dir, NOT_CONFIGURED)
        with patch("modelforge.compute_inventory.probe_host", return_value=()) as host:
            service.inventory(recheck=True)
        self.assertEqual(host.call_args.kwargs, {"compile_timeout": compute_inventory.COMPILE_SECONDS})
        # Two compiler runs and the driver load all have to fit inside the whole-probe limit, which a page waits on.
        self.assertLess(2 * compute_inventory.COMPILE_SECONDS, compute_inventory.PROBE_SECONDS)
        self.assertLessEqual(compute_inventory.PROBE_SECONDS, 30)

    def test_compiler_runs_use_the_given_timeout(self):
        calls = []

        def run(command, **options):
            calls.append(options["timeout"])
            return subprocess.CompletedProcess(command, 1)

        with (
            patch.object(sys, "platform", "linux"),
            patch("platform.machine", return_value="x86_64"),
            patch.object(worker_preflight, "find_compiler", return_value="cc"),
            patch.object(worker_preflight.subprocess, "run", run),
        ):
            issues = worker_preflight.check_host(compile_timeout=3)
        self.assertEqual(calls, [3])
        self.assertIn("compiler_missing", [issue.code for issue in issues])

    def test_a_probe_that_raises_is_reported_as_unavailable_without_its_message(self):
        def broken(**_):
            raise RuntimeError("/Users/someone/secret exploded")

        service = ComputeInventoryService(self.data_dir, NOT_CONFIGURED, probe=broken)
        response = TestClient(create_app(compute=service)).get("/api/compute/inventory")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["code"], "inventory_unavailable")
        self.assertNotIn("secret", response.text)

    def test_no_route_without_the_service(self):
        self.assertEqual(TestClient(create_app()).get("/api/compute/inventory").status_code, 404)


class RateLimit(InventoryCase):
    def setUp(self):
        super().setUp()
        self.now = 100.0

    def limited(self) -> TestClient:
        return self.client(recheck_interval=5.0, clock=lambda: self.now)

    def test_a_second_recheck_too_soon_is_refused_with_when_to_retry_and_probes_nothing(self):
        client = self.limited()
        self.assertEqual(client.post("/api/compute/inventory/recheck").status_code, 200)
        self.assertEqual(self.probes, 1)
        self.now += 2.5
        refused = client.post("/api/compute/inventory/recheck")
        self.assertEqual(refused.status_code, 429)
        self.assertEqual(refused.json()["code"], "recheck_too_soon")
        self.assertEqual(refused.json()["retry_after_seconds"], 3)
        self.assertEqual(refused.headers["Retry-After"], "3")
        self.assertEqual(self.probes, 1)
        # Reading is never limited, and it still returns the last probe.
        self.assertEqual(client.get("/api/compute/inventory").status_code, 200)
        self.now += 2.5
        self.assertEqual(client.post("/api/compute/inventory/recheck").status_code, 200)
        self.assertEqual(self.probes, 2)

    def test_the_first_automatic_probe_does_not_use_up_the_recheck(self):
        client = self.limited()
        self.assertEqual(client.get("/api/compute/inventory").status_code, 200)
        self.assertEqual(client.post("/api/compute/inventory/recheck").status_code, 200)
        self.assertEqual(self.probes, 2)

    def test_a_failed_recheck_counts_so_a_broken_probe_is_not_hammered(self):
        client = self.limited()

        def broken(**_):
            self.probes += 1
            raise RuntimeError("no")

        service = ComputeInventoryService(self.data_dir, NOT_CONFIGURED, probe=broken, recheck_interval=5.0, clock=lambda: self.now)
        client = TestClient(create_app(compute=service))
        self.assertEqual(client.post("/api/compute/inventory/recheck").status_code, 503)
        self.assertEqual(client.post("/api/compute/inventory/recheck").status_code, 429)
        self.assertEqual(self.probes, 1)

    def test_the_limit_is_short(self):
        self.assertLessEqual(compute_inventory.RECHECK_SECONDS, 10)
        self.assertGreaterEqual(compute_inventory.RECHECK_SECONDS, 1)


async def call(app, method: str, path: str, headers: tuple[tuple[str, str], ...] = ()) -> tuple[int, bytes]:
    """One request straight into the ASGI app, without a thread. Host is the loopback one the controller requires."""
    sent: list[dict] = []
    delivered = False
    never = asyncio.Event()

    async def receive():
        nonlocal delivered
        if not delivered:
            delivered = True
            return {"type": "http.request", "body": b"", "more_body": False}
        await never.wait()

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method, "scheme": "http",
        "path": path, "raw_path": path.encode(), "query_string": b"", "root_path": "", "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 8000),
        "headers": [(b"host", b"127.0.0.1:8000"), *((k.lower().encode(), v.encode()) for k, v in headers)],
    }
    await app(scope, receive, send)
    return sent[0]["status"], b"".join(message.get("body", b"") for message in sent[1:])


class Coalescing(IsolatedAsyncioTestCase, InventoryCase):
    """Waiting requests share one probe and don't take threads from the pool every other route uses."""

    async def asyncSetUp(self):
        self.release, self.started = threading.Event(), threading.Event()

        def slow(**_):
            self.probes += 1
            self.started.set()
            self.release.wait(10)
            return self.issues

        self.app = create_app(compute=ComputeInventoryService(self.data_dir, NOT_CONFIGURED, probe=slow, recheck_interval=0))
        self.limiter = anyio.to_thread.current_default_thread_limiter()
        self.tokens = self.limiter.total_tokens
        # Take the only shared thread. If a request needed one, it would wait for it forever.
        self.limiter.total_tokens = 1
        await self.limiter.acquire_on_behalf_of("test")
        self.addAsyncCleanup(self.restore)

    async def restore(self):
        self.limiter.release_on_behalf_of("test")
        self.limiter.total_tokens = self.tokens

    async def started_probe(self):
        while not self.started.is_set():
            await asyncio.sleep(0.01)

    async def test_many_simultaneous_requests_share_one_probe_without_the_shared_threadpool(self):
        paths = (("GET", "/api/compute/inventory"),) * 20 + (("POST", "/api/compute/inventory/recheck"),) * 5
        calls = [asyncio.create_task(call(self.app, method, path)) for method, path in paths]
        await asyncio.wait_for(self.started_probe(), 5)
        await asyncio.sleep(0.1)
        self.assertEqual(self.probes, 1)
        self.release.set()
        results = await asyncio.wait_for(asyncio.gather(*calls), 5)
        self.assertEqual({status for status, _ in results}, {200})
        self.assertEqual(self.probes, 1)
        self.assertEqual(len({body for _, body in results}), 1)

    async def test_simultaneous_rechecks_share_one_new_probe(self):
        self.release.set()
        self.assertEqual((await call(self.app, "GET", "/api/compute/inventory"))[0], 200)
        self.release.clear()
        self.started.clear()
        calls = [asyncio.create_task(call(self.app, "POST", "/api/compute/inventory/recheck")) for _ in range(8)]
        await asyncio.wait_for(self.started_probe(), 5)
        await asyncio.sleep(0.1)
        self.release.set()
        results = await asyncio.wait_for(asyncio.gather(*calls), 5)
        self.assertEqual({status for status, _ in results}, {200})
        self.assertEqual(self.probes, 2)

    async def test_a_client_that_gives_up_does_not_cancel_the_probe_for_the_others(self):
        first = asyncio.create_task(call(self.app, "GET", "/api/compute/inventory"))
        await asyncio.wait_for(self.started_probe(), 5)
        second = asyncio.create_task(call(self.app, "GET", "/api/compute/inventory"))
        await asyncio.sleep(0.05)
        first.cancel()
        self.release.set()
        status, _ = await asyncio.wait_for(second, 5)
        self.assertEqual(status, 200)
        self.assertEqual(self.probes, 1)


@skipIf(os.name != "posix", "The probe's child is put in its own process group, which Windows doesn't have.")
class ChildProbe(TestCase):
    """The default probe runs `check_host` in a fixed child process that the controller can always stop."""

    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(compute_inventory, "_unreaped", None))

    def child(self, body: str):
        path = self.directory / "child.py"
        path.write_text(textwrap.dedent(body), encoding="utf-8")
        return self.enterContext(patch.object(compute_inventory, "_child_command", lambda _: [sys.executable, str(path)]))

    def alive(self, pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        # A killed process that nothing has collected yet is gone for our purposes.
        state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
        return bool(state) and not state.startswith("Z")

    def gone_soon(self, pid: int) -> bool:
        for _ in range(60):
            if not self.alive(pid):
                return True
            time.sleep(0.05)
        return False

    def spawn_descendant(self) -> str:
        pids = self.directory / "descendant.pid"
        return textwrap.dedent(f"""
            import subprocess, sys, time
            grandchild = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
            open({str(pids)!r}, "w").write(str(grandchild.pid))
        """)

    def descendant(self) -> int:
        return int((self.directory / "descendant.pid").read_text())

    def test_the_child_reports_issue_codes_and_nothing_else(self):
        self.child("""
            import json
            print(json.dumps(["driver_unavailable", "compiler_missing"]))
        """)
        issues = compute_inventory.probe_host(total_timeout=10)
        self.assertEqual([issue.code for issue in issues], ["driver_unavailable", "compiler_missing"])

    def test_a_child_that_prints_nonsense_or_fails_is_not_a_result(self):
        for body in ("print('not json')", "print('[\"made_up_code\"]')", "import sys; sys.exit(3)", "print('{}')"):
            self.child(body)
            with self.assertRaises(compute_inventory.ProbeFailedError, msg=body):
                compute_inventory.probe_host(total_timeout=10)

    def test_a_wedged_child_and_what_it_started_are_killed_at_the_limit(self):
        self.child(self.spawn_descendant() + "\ntime.sleep(120)\n")
        started = time.monotonic()
        with self.assertRaises(compute_inventory.ProbeFailedError):
            compute_inventory.probe_host(total_timeout=1.0)
        self.assertLess(time.monotonic() - started, 6)
        self.assertTrue(self.gone_soon(self.descendant()), "a descendant of the probe outlived it")

    def test_what_a_finished_child_left_running_is_killed_too(self):
        # A compiler that timed out can leave its own helper process behind after check_host has returned.
        self.child(self.spawn_descendant() + "\nprint('[]')\n")
        self.assertEqual(compute_inventory.probe_host(total_timeout=10), ())
        self.assertTrue(self.gone_soon(self.descendant()), "a descendant of the probe outlived it")

    @skipIf(os.name != "posix", "process groups")
    def test_the_group_is_signalled_only_while_the_leader_is_not_yet_collected(self):
        real_killpg, real_wait = os.killpg, subprocess.Popen.wait
        events: list[str] = []

        def killpg(pid, sig):
            events.append("kill")
            real_killpg(pid, sig)

        def wait(process, *args, **options):
            result = real_wait(process, *args, **options)
            events.append("reaped")
            return result

        for body, timeout in ((self.spawn_descendant() + "\nprint('[]')\n", 10), ("import time; time.sleep(120)", 0.5)):
            events.clear()
            self.child(body)
            with patch.object(compute_inventory.os, "killpg", killpg), patch.object(subprocess.Popen, "wait", wait):
                try:
                    compute_inventory.probe_host(total_timeout=timeout)
                except compute_inventory.ProbeFailedError:
                    pass
            self.assertEqual(events, ["kill", "reaped"])

    def test_a_collected_child_is_never_signalled(self):
        process = SimpleNamespace(pid=4242, returncode=0)
        with patch.object(compute_inventory.os, "killpg") as kill, patch.object(compute_inventory.os, "kill") as single:
            compute_inventory._kill_group(process)
        kill.assert_not_called()
        single.assert_not_called()

    def test_a_child_that_ignores_sigterm_is_still_killed(self):
        self.child("""
            import signal, time
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            time.sleep(120)
        """)
        with self.assertRaises(compute_inventory.ProbeFailedError):
            compute_inventory.probe_host(total_timeout=0.5)

    def test_a_child_that_cannot_be_reaped_blocks_new_probes_instead_of_piling_up(self):
        class Stuck:
            pid, returncode, spawned = 4242, None, []

            def communicate(self, timeout=None):
                raise subprocess.TimeoutExpired("probe", timeout)

            def wait(self, timeout=None):
                raise subprocess.TimeoutExpired("probe", timeout)

            def poll(self):
                return self.returncode

        stuck = Stuck()
        spawned = []

        def popen(*args, **options):
            spawned.append(args)
            return stuck

        with patch.object(compute_inventory.subprocess, "Popen", popen), patch.object(compute_inventory.os, "killpg") as kill, \
                patch.object(compute_inventory, "_wait_exit", return_value=False):
            with self.assertRaises(compute_inventory.ProbeFailedError):
                compute_inventory.probe_host(total_timeout=0.1)
            kill.assert_called_with(4242, compute_inventory.signal.SIGKILL)
            # Still not reaped, so another child would be one more process the system can't clean up.
            with self.assertRaises(compute_inventory.ProbeFailedError):
                compute_inventory.probe_host(total_timeout=0.1)
            self.assertEqual(len(spawned), 1)
            # Once the system lets go of it, probing works again.
            stuck.returncode = -9
            with self.assertRaises(compute_inventory.ProbeFailedError):
                compute_inventory.probe_host(total_timeout=0.1)
            self.assertEqual(len(spawned), 2)

    def test_the_real_child_runs_check_host_with_the_compile_limit_and_without_importing_torch(self):
        command = compute_inventory._child_command(3.5)
        self.assertEqual(command[0], sys.executable)
        self.assertIn("-I", command)
        self.assertEqual(command[-1], "3.5")
        # It runs the same preflight the worker does, so what it finds on this machine matches `modelforge check`.
        issues = compute_inventory.probe_host(compile_timeout=3, total_timeout=60)
        self.assertEqual([issue.code for issue in issues], [issue.code for issue in worker_preflight.check_host(compile_timeout=3)])


class Privacy(InventoryCase):
    def test_nothing_from_this_machine_or_its_settings_is_shared(self):
        secret = "sk-or-v1-do-not-share"
        environment = {
            "CC": f"/opt/{secret}/cc", "OPENROUTER_API_KEY": secret, "MODELFORGE_SFT_RUNTIME": f"/private/{secret}",
            "MODELFORGE_DATA_DIR": str(self.data_dir),
        }
        self.issues = (NO_COMPILER,)
        with patch.dict(os.environ, environment):
            text = json.dumps(self.get(CONFIGURED))
        for private in (secret, str(self.directory), str(self.data_dir), "private-data-folder", str(Path.home()), sys.executable, "/private/"):
            self.assertNotIn(private, text)
        # The shared view has only what's needed to act: states, fixed text, relative commands and sizes.
        ComputeInventory.model_validate_json(text)

    def test_no_diagnostic_text_is_copied_from_the_probe(self):
        self.issues = (WorkerIssue(code="driver_unavailable", message="Failed at /home/me/.cache with token abc123"),)
        text = json.dumps(self.get())
        self.assertNotIn("abc123", text)
        self.assertNotIn("/home/me", text)

    def test_other_sites_cannot_read_or_trigger_a_probe(self):
        client = self.client()
        foreign = {"Origin": "https://evil.example"}
        for method, path in (("get", "/api/compute/inventory"), ("post", "/api/compute/inventory/recheck")):
            response = getattr(client, method)(path, headers=foreign)
            self.assertEqual(response.status_code, 403, path)
            self.assertEqual(response.json()["code"], "cross_origin_request")
            self.assertNotIn("training", response.text)
        # A page on another local port is another site.
        self.assertEqual(client.get("/api/compute/inventory", headers={"Origin": "http://127.0.0.1:5173"}).status_code, 403)
        # A recheck from another site that sends no Origin is still refused. Only a user's own request is allowed.
        self.assertEqual(client.post("/api/compute/inventory/recheck", headers={"Sec-Fetch-Site": "cross-site"}).status_code, 403)
        self.assertEqual(client.get("/api/compute/inventory", headers={"Host": "rebind.example"}).status_code, 400)
        self.assertEqual(self.probes, 0)
        self.assertEqual(
            client.get("/api/compute/inventory", headers={"Origin": ORIGIN}).status_code, 200,
        )


class LocalRequestChecks(InventoryCase):
    """What the global local-request middleware does to these two routes. It is not specific to POST."""

    def test_the_middleware_wraps_both_routes_for_host_and_origin_but_only_posts_need_sec_fetch_site(self):
        client = self.client()
        client.get("/api/compute/inventory")
        self.assertEqual(self.probes, 1)
        cross_site = {"Sec-Fetch-Site": "cross-site"}
        # Without an Origin, a cross-site read isn't refused, because reads never are. The page can't read the answer, and
        # a cached inventory means it can't start a probe either. Only a first-ever read probes, once.
        self.assertEqual(client.get("/api/compute/inventory", headers=cross_site).status_code, 200)
        self.assertEqual(self.probes, 1)
        # A write is refused whether or not it sends an Origin.
        self.assertEqual(client.post("/api/compute/inventory/recheck", headers=cross_site).status_code, 403)
        self.assertEqual(client.post("/api/compute/inventory/recheck", headers={"Sec-Fetch-Site": "same-site"}).status_code, 403)
        self.assertEqual(client.post("/api/compute/inventory/recheck", headers={"Origin": "null"}).status_code, 403)
        self.assertEqual(self.probes, 1)
        # Host and Origin checks cover reads of the inventory as well.
        self.assertEqual(client.get("/api/compute/inventory", headers={"Origin": "null"}).status_code, 403)
        self.assertEqual(client.get("/api/compute/inventory", headers={"Host": "evil.localhost"}).status_code, 400)
        self.assertEqual(client.get("/api/compute/inventory", headers={"Sec-Fetch-Site": "same-origin"}).status_code, 200)

    def test_a_limited_or_unavailable_answer_still_carries_the_framing_policy(self):
        client = self.client(recheck_interval=60)
        first, limited = (client.post("/api/compute/inventory/recheck") for _ in range(2))
        self.assertEqual((first.status_code, limited.status_code), (200, 429))
        for answer in (first, limited):
            self.assertIn("frame-ancestors 'none'", answer.headers["content-security-policy"])


class Imports(TestCase):
    def test_probing_never_imports_torch(self):
        # A fresh interpreter, so that other tests' stand-in modules can't hide an import.
        code = (
            "import sys, tempfile\n"
            "from pathlib import Path\n"
            "from modelforge.compute_inventory import ComputeInventoryService\n"
            "with tempfile.TemporaryDirectory() as folder:\n"
            "    service = ComputeInventoryService(Path(folder) / 'data', None)\n"
            "    inventory = service.inventory(recheck=True)\n"
            "    print(inventory.training.state)\n"
            "assert 'torch' not in sys.modules, 'torch was imported'\n"
        )
        environment = {**os.environ, "PYTHONPATH": str(ROOT / "packages")}
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, env=environment, timeout=120, cwd=ROOT,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_the_real_probe_works_on_this_machine_without_a_gpu_or_runtime(self):
        inventory = ComputeInventoryService(Path("."), None).inventory(recheck=True)
        self.assertTrue(inventory.cpu.available)
        self.assertNotEqual(inventory.training.state, "configured")
