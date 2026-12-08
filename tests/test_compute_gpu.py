"""GPU detection and the user-started GPU test, with fake `nvidia-smi` and runtime Pythons. No real GPU is used."""

import asyncio
import contextlib
import io
import json
import os
import stat
import sys
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase, skipUnless
from unittest.mock import patch

from local_client import TestClient

from modelforge import compute_inventory
from modelforge.api import create_app
from modelforge.compute_inventory import (
    GpuDevice, GpuTestRunningError, ComputeInventoryService, detect_gpus, run_gpu_test,
)
from modelforge.process_lock import gpu_lock_path, try_lock

POSIX = skipUnless(os.name == "posix", "needs POSIX locks and process groups")
CONFIGURED = SimpleNamespace(available=True, recipes={"llama-3.2-1b-instruct-qlora": object()})
CARD = GpuDevice(name="NVIDIA GeForce RTX 4090", memory_mib=24564)


def script(path: Path, body: str) -> Path:
    path.write_text("#!/bin/sh\n" + body + "\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


class Folder(TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        # The GPU lock lives under XDG_STATE_HOME, so tests never touch the real one.
        self.enterContext(patch.dict(os.environ, {"XDG_STATE_HOME": str(self.directory / "state")}))


@POSIX
class Detection(Folder):
    def detect(self, body: str):
        tool = script(self.directory / "nvidia-smi", body)
        with patch.object(compute_inventory, "_nvidia_smi", lambda: str(tool)):
            return detect_gpus()

    def test_lists_the_model_and_vram(self):
        self.assertEqual(self.detect("echo 'NVIDIA GeForce RTX 4090, 24564'"), ("detected", (CARD,)))

    def test_lists_every_gpu(self):
        status, devices = self.detect("printf 'NVIDIA A, 8192\\nNVIDIA B, 16384\\n'")
        self.assertEqual((status, [d.memory_mib for d in devices]), ("detected", [8192, 16384]))

    def test_asks_nvidia_smi_a_fixed_read_only_question(self):
        record = self.directory / "args"
        self.detect(f"echo \"$@\" > {record}; echo 'NVIDIA X, 1024'")
        self.assertEqual(record.read_text().strip(), "--query-gpu=name,memory.total --format=csv,noheader,nounits")

    def test_a_missing_tool_is_not_found(self):
        with patch.object(compute_inventory, "_nvidia_smi", lambda: None):
            self.assertEqual(detect_gpus(), ("not_found", ()))

    def test_no_devices_listed_is_not_found(self):
        self.assertEqual(self.detect("true"), ("not_found", ()))

    def test_failures_and_nonsense_are_unavailable(self):
        for body in ("exit 9", "echo 'No devices were found'", "echo 'NVIDIA X, lots'", "printf '\\377\\376, 5'"):
            self.assertEqual(self.detect(body), ("unavailable", ()), body)

    def test_a_hostile_name_is_reduced_to_printable_text(self):
        status, devices = self.detect("printf 'Evil \\033[31m<b>card\\007, 4096\\n'")
        self.assertEqual(status, "detected")
        self.assertNotIn("\033", devices[0].name)
        self.assertNotIn("\007", devices[0].name)

    def test_a_hung_tool_is_killed_with_what_it_started(self):
        pids = self.directory / "pid"
        with patch.object(compute_inventory, "GPU_QUERY_SECONDS", 0.5):
            started = time.monotonic()
            result = self.detect(f"sleep 30 &\necho $! > {pids}\nwait")
        self.assertEqual(result, ("unavailable", ()))
        self.assertLess(time.monotonic() - started, 10)
        time.sleep(0.2)
        self.assertFalse(alive(int(pids.read_text())))


FAKE_ANSWERS = {
    "passed": """echo '{"status": "passed", "device_name": "NVIDIA GeForce RTX 4090"}'""",
    "cuda_unavailable": """echo '{"status": "cuda_unavailable"}'""",
    "torch_missing": """echo '{"status": "torch_missing"}'""",
    "compute_failed": """echo '{"status": "compute_failed"}'""",
    "wrong_result": """echo '{"status": "wrong_result", "device_name": "NVIDIA X"}'""",
}


@POSIX
class GpuTest(Folder):
    def python(self, body: str) -> Path:
        return script(self.directory / "python", body)

    def test_every_child_answer_maps_to_its_own_status(self):
        for status, body in FAKE_ANSWERS.items():
            self.assertEqual(run_gpu_test(self.python(body))[0], status)
        self.assertEqual(run_gpu_test(self.python(FAKE_ANSWERS["passed"])), ("passed", "NVIDIA GeForce RTX 4090"))

    def test_a_missing_runtime_is_reported_without_starting_anything(self):
        self.assertEqual(run_gpu_test(None), ("runtime_missing", None))
        self.assertEqual(run_gpu_test(self.directory / "nope"), ("runtime_missing", None))

    def test_a_crash_or_nonsense_is_could_not_run(self):
        for body in ("exit 3", "echo not json", """echo '{"status": "evil"}'""", """echo '{"status": "passed"}'; exit 1""", "echo '[]'"):
            self.assertEqual(run_gpu_test(self.python(body)), ("could_not_run", None), body)

    def test_runs_the_fixed_source_isolated_in_the_runtime_python(self):
        record = self.directory / "args"
        self.python(f"for a in \"$@\"; do echo \"$a\"; done > {record}\n" + FAKE_ANSWERS["passed"])
        run_gpu_test(self.directory / "python")
        args = record.read_text().splitlines()
        self.assertEqual(args[:2], ["-I", "-c"])
        self.assertEqual(args[2], "import json, sys")  # The first line of the fixed source.

    def test_a_hung_test_is_stopped_with_everything_it_started_and_frees_the_lock(self):
        pids = self.directory / "pid"
        python = self.python(f"sleep 30 &\necho $! > {pids}\nwait")
        started = time.monotonic()
        self.assertEqual(run_gpu_test(python, timeout=0.5), ("timed_out", None))
        self.assertLess(time.monotonic() - started, 10)
        time.sleep(0.2)
        self.assertFalse(alive(int(pids.read_text())))
        self._lock_is_free()

    def test_a_held_gpu_lock_refuses_the_test_and_never_starts_the_runtime(self):
        ran = self.directory / "ran"
        python = self.python(f"touch {ran}\n" + FAKE_ANSWERS["passed"])
        held = try_lock(gpu_lock_path())  # For example a training run.
        self.assertIsNotNone(held)
        try:
            self.assertEqual(run_gpu_test(python), ("gpu_busy", None))
            self.assertFalse(ran.exists())
            # The holder is untouched: it still has the lock.
            self.assertIsNone(try_lock(gpu_lock_path()))
        finally:
            os.close(held)
        self.assertEqual(run_gpu_test(python)[0], "passed")

    def test_the_lock_is_held_while_the_test_runs_and_released_after(self):
        seen = self.directory / "seen"
        # While the child runs, a second taker is refused. The child itself reports that by trying the same lock.
        python = self.python(f"echo running > {seen}\nsleep 1\n" + FAKE_ANSWERS["passed"])
        results: list = []
        thread = threading.Thread(target=lambda: results.append(run_gpu_test(python)))
        thread.start()
        deadline = time.monotonic() + 5
        while not seen.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertIsNone(try_lock(gpu_lock_path()))
        thread.join(10)
        self.assertEqual(results[0][0], "passed")
        self._lock_is_free()

    def test_the_child_does_not_inherit_the_lock(self):
        # A helper that outlives the test would keep an inherited lock. The group is killed, and the lock is free.
        python = self.python("(sleep 5 &)\n" + FAKE_ANSWERS["passed"])
        self.assertEqual(run_gpu_test(python)[0], "passed")
        self._lock_is_free()

    def _lock_is_free(self):
        lock = try_lock(gpu_lock_path())
        self.assertIsNotNone(lock)
        os.close(lock)


def run_source(torch: ModuleType | None) -> dict:
    """Run the fixed child source in this process with a stand-in torch."""
    output = io.StringIO()
    with patch.dict(sys.modules, {"torch": torch}), contextlib.redirect_stdout(output):
        with contextlib.suppress(SystemExit):
            exec(compile(compute_inventory._GPU_TEST_SOURCE, "<gpu-test>", "exec"), {"__name__": "child"})
    return json.loads(output.getvalue())


def fake_torch(*, available=True, total=1048576.0, fail=False) -> ModuleType:
    calls = []

    class Tensor:
        def __mul__(self, _):
            return self

        __add__ = __mul__

        def sum(self):
            return self

        def item(self):
            if fail:
                raise RuntimeError("CUDA error: /private/path")
            return total

    torch = ModuleType("torch")
    torch.float32 = "float32"
    torch.cuda = SimpleNamespace(
        is_available=lambda: available, get_device_name=lambda _: "NVIDIA Fake", synchronize=lambda: calls.append("sync"),
    )
    torch.arange = lambda n, **options: (calls.append(("arange", n, options)), Tensor())[1]
    torch.calls = calls
    return torch


class ChildSource(TestCase):
    def test_a_good_gpu_computes_the_sum_on_cuda_and_synchronizes(self):
        torch = fake_torch()
        self.assertEqual(run_source(torch), {"status": "passed", "device_name": "NVIDIA Fake"})
        self.assertEqual(torch.calls[0], ("arange", 1024, {"device": "cuda", "dtype": "float32"}))
        self.assertIn("sync", torch.calls)

    def test_failures_are_named(self):
        self.assertEqual(run_source(None), {"status": "torch_missing"})
        self.assertEqual(run_source(fake_torch(available=False)), {"status": "cuda_unavailable"})
        self.assertEqual(run_source(fake_torch(fail=True)), {"status": "compute_failed"})
        self.assertEqual(run_source(fake_torch(total=3.0))["status"], "wrong_result")

    def test_it_downloads_and_trains_nothing(self):
        source = compute_inventory._GPU_TEST_SOURCE
        for word in ("transformers", "unsloth", "from_pretrained", "hub", "urllib", "socket", "requests"):
            self.assertNotIn(word, source)


class Service(TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.gpus = (CARD,)
        self.tests = 0
        self.outcome = ("passed", "NVIDIA GeForce RTX 4090")

    def detect(self):
        return "detected", self.gpus

    def run_test(self, python):
        self.tests += 1
        self.python = python
        return self.outcome

    def service(self) -> ComputeInventoryService:
        return ComputeInventoryService(
            self.directory / "data", CONFIGURED, probe=lambda **_: (), recheck_interval=0,
            gpu_detect=self.detect, gpu_test=self.run_test, gpu_test_python=self.directory / "runtime-python",
        )

    def client(self, service=None) -> TestClient:
        return TestClient(create_app(compute=service or self.service()))

    def test_recheck_shows_the_detected_model_and_vram_but_not_that_it_works(self):
        inventory = self.client().post("/api/compute/inventory/recheck").json()
        self.assertEqual(inventory["gpus"], [{"name": CARD.name, "memory_mib": 24564}])
        self.assertEqual(inventory["gpu_detection"]["status"], "detected")
        self.assertIsNone(inventory["gpu_test"])
        gpu_runtime = next(c for c in inventory["checks"] if c["id"] == "gpu_runtime")
        self.assertEqual((gpu_runtime["status"], gpu_runtime["evidence"]), ("unknown", "not_checked"))
        self.assertEqual(self.tests, 0, "Detecting must not run the GPU test")

    def test_unsupported_platforms_are_not_asked_for_gpus(self):
        service = ComputeInventoryService(
            self.directory / "data", None, gpu_detect=lambda: (_ for _ in ()).throw(AssertionError("asked")),
            probe=lambda **_: (SimpleNamespace(code="unsupported_platform", message="x"),),
        )
        self.assertEqual(self.client(service).get("/api/compute/inventory").json()["gpu_detection"]["status"], "not_found")

    def test_the_test_runs_only_when_posted_and_records_time_and_result(self):
        client = self.client()
        client.get("/api/compute/inventory")
        self.assertEqual(self.tests, 0)
        answer = client.post("/api/compute/gpu-test")
        self.assertEqual(answer.status_code, 200, answer.text)
        result = answer.json()
        self.assertEqual((result["status"], result["device_name"]), ("passed", "NVIDIA GeForce RTX 4090"))
        self.assertIn("training", result["message"])
        self.assertIn("doesn't show", result["message"])
        self.assertGreaterEqual(result["duration_ms"], 0)
        self.assertIn("session", result["scope"])
        self.assertEqual(self.python, self.directory / "runtime-python")
        # A later read shows the same evidence, without running another test.
        self.assertEqual(client.get("/api/compute/inventory").json()["gpu_test"], result)
        self.assertEqual(self.tests, 1)

    def test_a_failed_test_is_a_clear_result_not_an_error(self):
        client = self.client()
        for status in ("cuda_unavailable", "torch_missing", "gpu_busy", "timed_out", "runtime_missing", "could_not_run"):
            self.outcome = (status, None)
            answer = client.post("/api/compute/gpu-test")
            self.assertEqual((answer.status_code, answer.json()["status"]), (200, status))
            self.assertTrue(answer.json()["message"])
            self.assertEqual(client.get("/api/compute/inventory").json()["gpu_test"]["status"], status)

    def test_evidence_follows_the_gpu_it_was_gathered_on(self):
        client = self.client()
        client.post("/api/compute/gpu-test")
        self.assertIsNotNone(client.get("/api/compute/inventory").json()["gpu_test"])
        # The same GPU after a recheck keeps it.
        self.assertIsNotNone(client.post("/api/compute/inventory/recheck").json()["gpu_test"])
        # A different GPU is a different machine for this purpose, so the old result is not shown.
        self.gpus = (GpuDevice(name="NVIDIA Other", memory_mib=8192),)
        self.assertIsNone(client.post("/api/compute/inventory/recheck").json()["gpu_test"])
        # Back again: it's the same scope as before, but the result was replaced by nothing, so test again to see a new one.
        self.assertEqual(client.post("/api/compute/gpu-test").json()["status"], "passed")
        self.assertIsNotNone(client.get("/api/compute/inventory").json()["gpu_test"])

    def test_a_new_session_has_no_evidence(self):
        self.client().post("/api/compute/gpu-test")
        self.assertIsNone(self.client().get("/api/compute/inventory").json()["gpu_test"])

    def test_other_sites_cannot_start_a_gpu_test(self):
        client = self.client()
        for headers in ({"Origin": "https://evil.example"}, {"Sec-Fetch-Site": "cross-site"}, {"Origin": "null"}, {"Sec-Fetch-Site": "same-site"}):
            self.assertEqual(client.post("/api/compute/gpu-test", headers=headers).status_code, 403, headers)
        self.assertEqual(client.post("/api/compute/gpu-test", headers={"Host": "rebind.example"}).status_code, 400)
        self.assertEqual(self.tests, 0)

    def test_nothing_private_is_in_the_answers(self):
        self.outcome = ("passed", "NVIDIA GeForce RTX 4090")
        client = self.client()
        text = client.post("/api/compute/gpu-test").text + client.get("/api/compute/inventory").text
        for private in (str(self.directory), "runtime-python", sys.executable):
            self.assertNotIn(private, text)


class Overlap(IsolatedAsyncioTestCase):
    async def test_a_second_test_while_one_runs_is_refused_and_does_not_start_another(self):
        entered, release, runs = threading.Event(), threading.Event(), []

        def blocking(python):
            runs.append(python)
            entered.set()
            release.wait(10)
            return "passed", None

        with TemporaryDirectory() as folder:
            service = ComputeInventoryService(
                Path(folder) / "data", CONFIGURED, probe=lambda **_: (), gpu_test=blocking, gpu_test_python=Path(folder) / "py",
            )
            first = asyncio.create_task(service.test_gpu_async())
            while not entered.is_set():
                await asyncio.sleep(0.01)
            with self.assertRaises(GpuTestRunningError):
                await service.test_gpu_async()
            release.set()
            self.assertEqual((await first).status, "passed")
            self.assertEqual(len(runs), 1)
            # Once finished, a new test may start.
            release.set()
            self.assertEqual((await service.test_gpu_async()).status, "passed")
            self.assertEqual(len(runs), 2)

    async def test_the_route_answers_409_while_a_test_runs(self):
        entered, release = threading.Event(), threading.Event()

        def blocking(_):
            entered.set()
            release.wait(10)
            return "passed", None

        with TemporaryDirectory() as folder:
            service = ComputeInventoryService(Path(folder) / "data", CONFIGURED, probe=lambda **_: (), gpu_test=blocking)
            first = asyncio.create_task(service.test_gpu_async())
            while not entered.is_set():
                await asyncio.sleep(0.01)
            response = await compute_inventory.test_compute_gpu(service)
            self.assertEqual(response.status_code, 409)
            self.assertEqual(json.loads(response.body)["code"], "gpu_test_running")
            release.set()
            await first
