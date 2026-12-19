"""Worker checks, using the real compiler where there is one and stand-ins for torch and the driver."""

import os
import stat
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

from modelforge import worker_preflight
from modelforge.training_contracts import ModelRecipe, same_runtime
from modelforge.worker_preflight import (
    RUNTIME_PACKAGES,
    STAGE_FILE,
    TRAINER_SOURCES,
    check_host,
    check_runtime,
    driver_cuda_version,
    find_compiler,
    python_include,
    trainer_sha256,
)

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtimes" / "unsloth"
RECIPE = ModelRecipe.model_validate_json((RUNTIME / "recipes" / "llama-3.2-1b-instruct-qlora.json").read_text())
INSTALLED = {
    "unsloth": "2026.11.12", "unsloth-zoo": "2026.11.12", "torch": "2.14.1+cu130", "transformers": "5.17.0",
    "trl": "1.15.0", "peft": "0.22.0", "bitsandbytes": "0.50.2", "datasets": "4.8.5", "accelerate": "1.16.0",
    "xformers": "0.0.36", "triton": "3.8.0",
}
HAS_COMPILER = os.name == "posix" and find_compiler() is not None and (Path(python_include()) / "Python.h").is_file()


def patch_worker(**replacements):
    return patch.multiple(worker_preflight, **replacements)


class HostTests(TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))

    def on_linux(self, *, driver=13030, **replacements):
        self.enterContext(patch.object(sys, "platform", "linux"))
        self.enterContext(patch("platform.machine", return_value="x86_64"))
        self.enterContext(patch_worker(driver_cuda_version=lambda: driver, **replacements))

    def codes(self):
        issues = check_host()
        self.assertTrue(all(issue.message for issue in issues))
        return [issue.code for issue in issues]

    def test_other_platforms_get_only_the_platform_issue(self):
        for system, machine in (("darwin", "arm64"), ("win32", "AMD64"), ("linux", "aarch64")):
            with self.subTest(system=system, machine=machine), patch.object(sys, "platform", system), \
                    patch("platform.machine", return_value=machine), patch_worker(
                        _compiles=lambda *args: self.fail("Checked the compiler"),
                        driver_cuda_version=lambda: self.fail("Checked the driver")):
                self.assertEqual(self.codes(), ["unsupported_platform"])

    def test_compiler_choice_matches_triton(self):
        for configured, found, expected in (
            ("/opt/cc", {"gcc", "clang"}, "/opt/cc"), ("", {"gcc"}, ""), (None, {"gcc", "clang"}, "/bin/gcc"),
            (None, {"clang"}, "/bin/clang"), (None, set(), None),
        ):
            environment = {} if configured is None else {"CC": configured}
            with self.subTest(configured=configured, found=found), patch.dict(os.environ, environment, clear=True), \
                    patch("shutil.which", lambda name: f"/bin/{name}" if name in found else None):
                self.assertEqual(find_compiler(), expected)

    def test_debian_python_uses_the_same_headers_as_triton(self):
        with patch("sysconfig.get_default_scheme", return_value="posix_local"), \
                patch("sysconfig.get_paths", return_value={"include": "/include"}) as paths:
            self.assertEqual(python_include(), "/include")
        paths.assert_called_once_with(scheme="posix_prefix")

    @skipUnless(HAS_COMPILER, "needs a C compiler and Python headers")
    def test_the_real_compiler_builds_with_and_without_python_headers(self):
        self.on_linux()
        self.assertEqual(self.codes(), [])
        with patch_worker(python_include=lambda: str(self.directory)):
            self.assertEqual(self.codes(), ["python_headers_missing"])

    @skipUnless(os.name == "posix", "needs POSIX permissions")
    def test_a_missing_or_broken_compiler_is_reported(self):
        self.on_linux()
        broken = self.directory / "broken-cc"
        broken.write_text("#!/bin/sh\nexit 1\n")
        # This one reports success but doesn't write a library.
        silent = self.directory / "silent-cc"
        silent.write_text("#!/bin/sh\nexit 0\n")
        for script in (broken, silent):
            script.chmod(script.stat().st_mode | stat.S_IXUSR)
        for compiler in (str(self.directory / "missing"), str(broken), str(silent), "", "bad\0name"):
            with self.subTest(compiler=compiler), patch_worker(find_compiler=lambda: compiler):
                self.assertEqual(self.codes(), ["compiler_missing"])
        with patch_worker(find_compiler=lambda: None):
            self.assertEqual(self.codes(), ["compiler_missing"])
        timeout = subprocess.TimeoutExpired("cc", 1)
        with patch_worker(find_compiler=lambda: "cc"), patch("subprocess.run", side_effect=timeout):
            self.assertEqual(self.codes(), ["compiler_missing"])

    def test_compiler_and_driver_problems_are_reported_together(self):
        self.on_linux(driver=None, find_compiler=lambda: None)
        self.assertEqual(self.codes(), ["compiler_missing", "driver_unavailable"])
        with patch_worker(find_compiler=lambda: "cc", _compiles=lambda compiler, source, include, timeout: "Python.h" not in source):
            self.assertEqual(self.codes(), ["python_headers_missing", "driver_unavailable"])

    def test_driver_version_is_read_from_the_driver(self):
        def driver(status, number):
            def get_version(pointer):
                pointer._obj.value = number
                return status

            return SimpleNamespace(cuDriverGetVersion=get_version)

        for library, expected in (
            (driver(0, 13030), 13030), (driver(1, 13030), None), (driver(0, 0), None), (SimpleNamespace(), None),
        ):
            with self.subTest(expected=expected), patch("ctypes.CDLL", return_value=library) as load:
                self.assertEqual(driver_cuda_version(), expected)
                load.assert_called_once_with("libcuda.so.1")
        with patch("ctypes.CDLL", side_effect=OSError("missing")):
            self.assertIsNone(driver_cuda_version())


class FakeTorch:
    """Only the parts of torch that the runtime check uses."""

    def __init__(self, *, cuda="13.0", available=True, result=4, bf16=True, error=None):
        self.version = SimpleNamespace(cuda=cuda)
        self.result, self.error, self.emulation = result, error, []

        def is_bf16_supported(including_emulation=True):
            self.emulation.append(including_emulation)
            return bf16 or including_emulation

        self.cuda = SimpleNamespace(
            is_available=lambda: available, is_bf16_supported=is_bf16_supported,
            get_device_properties=lambda index: SimpleNamespace(name="RTX", total_memory=8191 * 2**20),
        )

    def ones(self, size, *, device):
        if self.error:
            raise self.error
        assert (size, device) == (2, "cuda")
        total = SimpleNamespace(sum=lambda: SimpleNamespace(item=lambda: self.result))
        return type("Tensor", (), {"__mul__": lambda tensor, factor: total})()


class RuntimeTests(TestCase):
    def check(self, torch=None, *, installed=None, driver=13030, recipe=RECIPE):
        packages = {**INSTALLED, **(installed or {})}

        def version(name):
            if packages.get(name) is None:
                raise worker_preflight.PackageNotFoundError(name)
            return packages[name]

        with patch_worker(version=version, driver_cuda_version=lambda: driver, _driver_version=lambda: "610.88"):
            return check_runtime(torch or FakeTorch(), recipe, RUNTIME)

    def assert_issues(self, result, *codes):
        self.assertEqual([issue.code for issue in result.issues], list(codes))
        self.assertEqual((result.runtime, result.precision), (None, None))

    def test_controller_recipe_evidence_is_checked_again_on_the_executing_machine(self):
        recipe = RECIPE.model_copy(update={"recipe_id": "local-hf-" + "c" * 24, "status": "verified"})
        measured = self.check(recipe=recipe).runtime
        pin = worker_preflight.worker_sha256(measured, machine="controller-fixture")
        recipe = recipe.model_copy(update={"local_worker_sha256": pin})
        with patch.object(worker_preflight, "machine_sha256", return_value="controller-fixture"):
            self.assertEqual(self.check(recipe=recipe).issues, ())
        with patch.object(worker_preflight, "machine_sha256", return_value="remote-fixture"):
            self.assert_issues(self.check(recipe=recipe), "runtime_mismatch")

    def test_a_matching_worker_is_measured(self):
        torch = FakeTorch()
        result = self.check(torch)
        self.assertEqual((result.issues, result.precision, torch.emulation), ((), "bf16", [False]))
        runtime = result.runtime
        self.assertEqual(
            (runtime.runtime_id, runtime.cuda_version, runtime.driver_version, runtime.gpu_name, runtime.gpu_memory_mib),
            (RECIPE.runtime_id, "13.0", "610.88", "RTX", 8191))
        self.assertEqual(set(runtime.packages), {*RUNTIME_PACKAGES, "python", "modelforge_trainer"})
        self.assertEqual(runtime.packages["modelforge_trainer"], trainer_sha256((*TRAINER_SOURCES, RUNTIME / STAGE_FILE)))
        self.assertEqual(runtime.packages["unsloth_zoo"], "2026.11.12")

    def test_emulated_bf16_uses_fp16(self):
        self.assertEqual(self.check(FakeTorch(bf16=False)).precision, "fp16")

    def test_python_or_trainer_changes_block_resume(self):
        saved = self.check().runtime
        self.assertTrue(same_runtime(saved, self.check().runtime))
        with patch("platform.python_version", return_value="3.12.99"):
            self.assertFalse(same_runtime(saved, self.check().runtime))
        with patch_worker(trainer_sha256=lambda sources: "0" * 64):
            self.assertFalse(same_runtime(saved, self.check().runtime))

    def test_another_runtime_id_is_refused(self):
        other = RECIPE.model_copy(update={"runtime_id": "mf-unsloth-other"})
        result = self.check(recipe=other)
        self.assert_issues(result, "runtime_mismatch")
        self.assertIn("mf-unsloth-other", result.issues[0].message)
        self.assertIn(RECIPE.runtime_id, result.issues[0].message)

    def test_every_tracked_package_must_match_the_lockfile(self):
        for name in RUNTIME_PACKAGES:
            for found in (None, "0.0.1", INSTALLED[name.replace("_", "-")].split("+")[0] + ".post1"):
                result = self.check(installed={name.replace("_", "-"): found})
                with self.subTest(package=name, found=found):
                    self.assertIn(f"lockfile: {name}.", result.issues[-1].message)
                    # The runtime ID includes the Unsloth version, so that also changes.
                    self.assert_issues(result, *["runtime_mismatch"] * (2 if name == "unsloth" else 1))
        self.assertEqual(self.check(installed={"torch": "2.14.1"}).issues, ())

    def test_the_driver_must_support_the_cuda_version_torch_was_built_for(self):
        for driver, built_for, accepted in (
            (13030, "13.0", True), (13000, "13.0", True), (12090, "13.0", False),
            (13010, "13.1", True), (13000, "13.1", False), (13020, "13.10", False), (13000, "13", True),
        ):
            with self.subTest(driver=driver, built_for=built_for):
                result = self.check(FakeTorch(cuda=built_for), driver=driver)
                if accepted:
                    self.assertEqual(result.issues, ())
                else:
                    self.assert_issues(result, "driver_too_old")
                    self.assertIn(f"needs {built_for}", result.issues[0].message)

    def test_gpu_failures_are_reported(self):
        for torch in (
            FakeTorch(available=False), FakeTorch(result=3), FakeTorch(error=RuntimeError("CUDA error")),
            FakeTorch(error=OSError("driver")),
        ):
            with self.subTest(available=torch.cuda.is_available(), error=torch.error):
                self.assert_issues(self.check(torch), "gpu_unavailable")

    def test_every_runtime_problem_is_reported_together(self):
        result = self.check(FakeTorch(available=False), installed={"unsloth": None, "trl": "0"}, driver=12000)
        self.assert_issues(result, "runtime_mismatch", "runtime_mismatch", "driver_too_old", "gpu_unavailable")
        self.assertIn("unsloth, trl", result.issues[1].message)
        self.assert_issues(
            self.check(FakeTorch(cuda=None, available=False), driver=None), "runtime_mismatch", "gpu_unavailable")

    def test_the_driver_release_is_optional(self):
        def ran(code, output):
            return subprocess.CompletedProcess([], code, stdout=output)

        for outcome, expected in (
            (ran(0, "610.88\n"), "610.88"), (ran(0, "610.88\n610.88\n"), "610.88"), (ran(0, "\n"), None),
            (ran(9, "No devices were found"), None),
        ):
            with self.subTest(outcome=outcome), patch("subprocess.run", return_value=outcome):
                self.assertEqual(worker_preflight._driver_version(), expected)
        for error in (OSError("missing"), subprocess.TimeoutExpired("nvidia-smi", 1)):
            with self.subTest(error=error), patch("subprocess.run", side_effect=error):
                self.assertIsNone(worker_preflight._driver_version())

    def test_trainer_hash_covers_names_and_content_but_not_line_endings(self):
        self.assertEqual({path.name for path in TRAINER_SOURCES}, {
            "chat_rendering.py", "qwen3_mask_encoder.py", "sft_preflight.py", "unsloth_loading.py"})
        self.assertEqual(STAGE_FILE, "sft_stage.py")
        self.assertTrue(all(path.is_file() for path in (*TRAINER_SOURCES, RUNTIME / STAGE_FILE)))
        directory = Path(self.enterContext(TemporaryDirectory()))
        first, second = directory / "a.py", directory / "b.py"
        first.write_bytes(b"one\ntwo\n")
        second.write_bytes(b"three\n")
        saved = trainer_sha256([first, second])
        self.assertEqual(trainer_sha256([second, first]), saved)
        first.write_bytes(b"one\r\ntwo\r\n")
        self.assertEqual(trainer_sha256([first, second]), saved)
        first.write_bytes(b"one\ntwo\n# A comment also counts\n")
        self.assertNotEqual(trainer_sha256([first, second]), saved)
        first.write_bytes(b"one\ntwo\n")
        renamed = first.rename(directory / "c.py")
        self.assertNotEqual(trainer_sha256([renamed, second]), saved)
