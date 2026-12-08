"""A read-only, redacted view of what this machine and controller can do for training.

The inventory reuses `worker_preflight.check_host`, which runs before torch is imported, so no probe
here imports torch or touches the GPU. It reports four kinds of fact and says which kind each is:

- observed: this check measured it now (the platform, the driver loading, a compiler building a file).
- configured: the controller was started with it, but nothing has shown that it works.
- not_checked: only a worker that has started a run can show it (the GPU, the CUDA version, the model download).

The observed build-tools check uses the Python that runs the controller. A worker repeats it with the training
runtime's own Python when a run starts, and that Python can differ.

The probe runs in a fixed child process in its own process group, so a wedged driver load or compiler can't hang the
controller: the whole group is killed at a fixed limit and the child is reaped. Concurrent requests share one probe and
use no thread from the pool that other routes use. Rechecks are rate limited.

Nothing here installs, changes, or creates anything. The shared fields hold states, fixed text, relative
commands and sizes. They never hold absolute paths, environment values, credentials, or text copied from a
probe, because the page that shows them can be screen-shared or pasted into a bug report. Commands are for
the user to read and run themselves. This module never runs them.
"""

import asyncio
import json
import logging
import math
import os
import platform
import shutil
import signal
import select
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from pydantic import AwareDatetime, Field, ValidationError

from .dataset_contracts import NonBlank, _Contract
from .process_lock import gpu_lock_path, try_lock
from .training_contracts import WorkerIssue


_LOGGER = logging.getLogger(__name__)

GIB = 2**30
# Below this, imports and runs can't be stored. With a runtime, checkpoints and model files need about 20 GiB.
MIN_FREE_BYTES = GIB
COMFORTABLE_TRAINING_BYTES = 20 * GIB
# Each compiler run. The worker's own preflight allows longer, but a page that is waiting shouldn't.
COMPILE_SECONDS = 8.0
# The whole probe: starting Python, two compiler runs and the driver load. At this limit the child's process group is killed.
PROBE_SECONDS = 20.0
# How long to wait for a killed child to be collected before giving up on it.
REAP_SECONDS = 2.0
# Rechecks closer together than this are refused. The first automatic probe doesn't count.
RECHECK_SECONDS = 5.0
# A folder on a hung mount can block a free-space read. The page then says "unknown" instead of waiting.
STORAGE_SECONDS = 3.0
# `nvidia-smi` is fixed, read-only and bounded. It also works in WSL2 and needs no torch.
GPU_QUERY_SECONDS = 8.0
# Importing torch and starting CUDA can take a while on a cold start, so the GPU test gets longer than the probes.
GPU_TEST_SECONDS = 60.0
_WSL_NVIDIA_SMI = "/usr/lib/wsl/lib/nvidia-smi"
INSTALL_RUNTIME_COMMAND = "(cd runtimes/unsloth && uv sync --locked) && uv run --locked modelforge start --runtime runtimes/unsloth"

TrainingState = Literal["unsupported_platform", "hardware_unavailable", "host_incomplete", "runtime_missing", "configured"]
CheckId = Literal["platform", "gpu_driver", "build_tools", "host_other", "runtime", "gpu_runtime"]
Evidence = Literal["observed", "configured", "not_checked"]
ActionCode = Literal[
    "use_supported_host", "install_driver", "install_compiler", "fix_python_headers",
    "install_runtime", "free_space", "start_run", "recheck",
]


class CpuStatus(_Contract):
    available: bool = Field(description="CPU test runs need no GPU, so this is true whenever the controller is running.")
    detail: NonBlank


class HostInfo(_Contract):
    os: Literal["linux", "macos", "windows", "other"]
    architecture: Literal["x86_64", "arm64", "other"]


class TrainingStatus(_Contract):
    state: TrainingState = Field(
        description=(
            "The first thing in the way of training, in this order: platform, driver, build tools or another host "
            "check, runtime. `configured` means the runtime is set up and the host checks passed. It doesn't mean a "
            "GPU run works."
        ),
    )
    headline: NonBlank


class ComputeCheck(_Contract):
    id: CheckId
    label: NonBlank
    status: Literal["ok", "problem", "unknown"]
    evidence: Evidence
    detail: NonBlank


class StorageStatus(_Contract):
    status: Literal["ok", "low", "insufficient", "unknown"] = Field(
        description="`low` means under the recommended space for training, and only appears once a runtime is configured.",
    )
    free_bytes: int | None = Field(ge=0, description="Free space where the data folder is or would be. Null if it can't be measured.")
    required_bytes: int
    recommended_training_bytes: int
    detail: NonBlank


class NextAction(_Contract):
    code: ActionCode
    message: NonBlank
    command: NonBlank | None = Field(
        description="A command for the user to run themselves, relative to the repository root. ModelForge never runs it.",
    )


GpuDetectionStatus = Literal["detected", "not_found", "unavailable"]
GpuTestStatus = Literal[
    "passed", "cuda_unavailable", "torch_missing", "compute_failed", "wrong_result", "timed_out",
    "gpu_busy", "runtime_missing", "unsupported_platform", "could_not_run",
]


class GpuDevice(_Contract):
    name: NonBlank
    memory_mib: int = Field(ge=1, description="Total VRAM in MiB, as the NVIDIA driver reports it.")


class GpuDetection(_Contract):
    status: GpuDetectionStatus
    detail: NonBlank


class GpuTestResult(_Contract):
    status: GpuTestStatus
    message: NonBlank
    device_name: NonBlank | None = Field(description="The GPU the runtime's CUDA used. Null when the test didn't get that far.")
    tested_at: AwareDatetime
    duration_ms: int = Field(ge=0)
    scope: NonBlank = Field(description="What this result covers. It is kept in memory for this controller session only.")


class ComputeInventory(_Contract):
    checked_at: AwareDatetime = Field(description="When the host was last probed. Reading again doesn't probe again.")
    host: HostInfo
    cpu: CpuStatus
    training: TrainingStatus
    checks: tuple[ComputeCheck, ...]
    storage: StorageStatus
    next_action: NextAction
    gpu_detection: GpuDetection
    gpus: tuple[GpuDevice, ...] = Field(description="NVIDIA GPUs the driver lists. Listed, not shown to work.")
    gpu_test: GpuTestResult | None = Field(
        description=(
            "The last Test GPU result for the current runtime and GPUs, in this controller session. "
            "Null if there is none, or the runtime or GPUs changed since."
        ),
    )


class ComputeApiError(_Contract):
    code: Literal["inventory_unavailable"]
    message: NonBlank


class GpuTestRunning(_Contract):
    code: Literal["gpu_test_running"]
    message: NonBlank


class RecheckLimit(_Contract):
    code: Literal["recheck_too_soon"]
    message: NonBlank
    retry_after_seconds: int = Field(ge=1, description="Whole seconds until a recheck is accepted. Also sent as `Retry-After`.")


# ==================== Wording ====================
# Fixed text only. Probe messages aren't copied because they can name paths or settings.

_PLATFORM_OK = "Linux on x86_64, which the training runtime supports."
_PLATFORM_BAD = "Training needs Linux on x86_64 with an NVIDIA GPU. On Windows, run ModelForge in WSL2."
_NOT_CHECKED_PLATFORM = "Not checked, because this platform can't train."
_DRIVER_OK = "The NVIDIA driver loaded. This doesn't show that a GPU works for training."
_DRIVER_BAD = "The NVIDIA driver couldn't be loaded, so there's no usable NVIDIA GPU on this machine."
# The probe runs in the controller's Python. The runtime has its own, which only a worker can check.
_TOOLS_OK = (
    "A C compiler built a test file with the controller's Python headers. "
    "The runtime's own Python is checked by the worker when a run starts."
)
_COMPILER_BAD = "No working C compiler was found for the controller's Python. Training compiles a helper on first use."
_HEADERS_BAD = (
    "A C compiler was found, but the controller's Python has no usable headers (Python.h). "
    "The runtime's own Python is checked by the worker when a run starts."
)
_OTHER_BAD = "A host check failed for a reason this version doesn't explain."
_RUNTIME_MISSING = "No training runtime is configured, so only CPU test runs are available."
_WORKER = (
    "The GPU, CUDA version, model download, and the runtime's own Python and build tools "
    "are checked by the worker when a run starts."
)

_GPU_DETECTION = {
    "detected": "The NVIDIA driver lists these GPUs. Listing a GPU doesn't show that it works for training.",
    "not_found": "No NVIDIA GPU was listed. `nvidia-smi` wasn't found or listed no device.",
    "unavailable": "The GPU list couldn't be read. `nvidia-smi` failed, timed out or gave an unexpected answer.",
}
_GPU_SCOPE = "The configured training runtime and the GPUs listed now, for this controller session only. It isn't a training run."
_NOT_TRAINING = "It doesn't show that training, checkpoints or numerical compatibility work."
_GPU_TEST_TEXT: dict[str, str] = {
    "passed": f"A small CUDA computation ran and synchronized in the configured runtime. {_NOT_TRAINING}",
    "cuda_unavailable": "The runtime's torch started, but CUDA isn't available to it. Check that `nvidia-smi` lists the GPU, then recheck.",
    "torch_missing": "The runtime's Python couldn't import torch. Reinstall the runtime with `uv sync --locked` in `runtimes/unsloth`.",
    "compute_failed": "CUDA was available, but the small computation failed. The GPU or driver may be unhealthy.",
    "wrong_result": "The GPU computed a wrong answer for a small sum. Don't trust this GPU for training until that's explained.",
    "timed_out": f"The test didn't finish within {int(GPU_TEST_SECONDS)} seconds, so it was stopped with everything it started.",
    "gpu_busy": "Another process holds the GPU lock, such as a training run. The test didn't start and nothing was interrupted. Try again when it finishes.",
    "runtime_missing": "No training runtime is configured, or its Python is missing. Start ModelForge with `--runtime` first.",
    "unsupported_platform": "The GPU test needs Linux, or WSL2 on Windows.",
    "could_not_run": "The test couldn't run, or the runtime's Python gave no usable answer. Run `modelforge check`, then try again.",
}

_ACTIONS: dict[str, NextAction] = {
    "use_supported_host": NextAction(
        code="use_supported_host", command=None,
        message=(
            "CPU test runs work here. To train, run ModelForge on Linux x86_64 with an NVIDIA GPU, "
            "or in WSL2 on Windows."
        ),
    ),
    "install_driver": NextAction(
        code="install_driver", command=None,
        message=(
            "CPU test runs still work. To train, install or repair the NVIDIA driver, then recheck. "
            "In WSL2, install the driver in Windows, not in WSL2. Without an NVIDIA GPU, stay on CPU test runs."
        ),
    ),
    "install_compiler": NextAction(
        code="install_compiler", command="sudo apt-get install -y build-essential",
        message=(
            "Install a C compiler, then recheck. The command is for Ubuntu and needs administrator rights, "
            "so ModelForge doesn't run it. CPU test runs still work."
        ),
    ),
    "fix_python_headers": NextAction(
        code="fix_python_headers", command=None,
        message=(
            "The Python that runs the controller has no usable headers (Python.h). Start the controller with a Python "
            "that includes them, such as one that uv manages, then recheck. The runtime's own Python is checked "
            "separately by the worker when a run starts. CPU test runs still work."
        ),
    ),
    "install_runtime": NextAction(
        code="install_runtime", command=INSTALL_RUNTIME_COMMAND,
        message=(
            "This machine passed the host checks. Install the training runtime, then restart ModelForge with it. "
            "CPU test runs work until then."
        ),
    ),
    "free_space": NextAction(
        code="free_space", command=None,
        message="Free up space where the data folder is stored, or restart with `--data-dir` set to a roomier folder.",
    ),
    "start_run": NextAction(
        code="start_run", command=None,
        message="Start a training run. The worker checks the GPU, CUDA version and model download when it starts.",
    ),
    "recheck": NextAction(
        code="recheck", command=None,
        message="A host check failed for a reason this version doesn't explain. Run `uv run --locked modelforge check`, then recheck.",
    ),
}


# ==================== The host probe ====================


class InventoryUnavailableError(Exception):
    """The probe itself failed. The cause isn't kept, because it can name paths."""


class ProbeFailedError(Exception):
    """The child didn't give a usable answer in time. Carries no text from the child."""


class GpuTestRunningError(Exception):
    """A GPU test is already running. Tests never overlap."""


class RecheckTooSoonError(Exception):
    def __init__(self, retry_after: int):
        super().__init__("recheck too soon")
        self.retry_after = retry_after


# The child imports only the preflight, never torch, and prints the codes of the issues it found.
_CHILD_SOURCE = (
    "import json, sys\n"
    "sys.path.insert(0, sys.argv[1])\n"
    "from modelforge.worker_preflight import check_host\n"
    "json.dump([issue.code for issue in check_host(compile_timeout=float(sys.argv[2]))], sys.stdout)\n"
)
_PACKAGE_PARENT = str(Path(__file__).resolve().parents[1])
_MAX_OUTPUT = 4096
_PROBE_MESSAGE = "Reported by the host probe."
_probe_lock = threading.Lock()
# A killed child the system hasn't let go of, for example one stuck inside a driver call. Probing waits for it.
_unreaped: "subprocess.Popen[bytes] | None" = None


def _child_command(compile_timeout: float) -> list[str]:
    """Isolated mode (-I) ignores PYTHON* variables, the user's site folder and the current folder."""
    return [sys.executable, "-I", "-c", _CHILD_SOURCE, _PACKAGE_PARENT, str(compile_timeout)]


def _wait_exit(process: "subprocess.Popen[bytes]", timeout: float) -> bool:
    """Whether the child exited within `timeout`. On POSIX it isn't collected, so its group ID stays reserved."""
    if os.name != "posix":
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return False
        return True
    if hasattr(os, "waitid") and hasattr(os, "WNOWAIT"):  # Linux. macOS has no waitid.
        deadline = time.monotonic() + timeout
        while True:
            try:
                if os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None:
                    return True
            except ChildProcessError:
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.01)
    # macOS and BSD: kqueue reports the exit and leaves the child uncollected.
    queue = select.kqueue()
    try:
        change = select.kevent(
            process.pid, select.KQ_FILTER_PROC, select.KQ_EV_ADD | select.KQ_EV_ONESHOT, select.KQ_NOTE_EXIT,
        )
        try:
            return bool(queue.control([change], 1, timeout))
        except ProcessLookupError:
            return True
    finally:
        queue.close()


def _kill_group(process: "subprocess.Popen[bytes]") -> None:
    """Never signals after the child was collected, because its group ID could then belong to another group."""
    if process.returncode is not None:
        return
    try:
        if os.name == "posix":
            # The child leads its own group, so this reaches compilers and anything else it started.
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
    except (ProcessLookupError, PermissionError):
        pass


def probe_host(compile_timeout: float = COMPILE_SECONDS, *, total_timeout: float = PROBE_SECONDS) -> tuple[WorkerIssue, ...]:
    """`check_host` in a fixed child process, which is killed with everything it started at `total_timeout`.

    The group is killed after a normal exit too, because a compiler that timed out can leave a helper behind. The
    child is collected only after that, so while the signal is sent its group ID can't have been reused.
    """
    global _unreaped
    with _probe_lock:
        if _unreaped is not None:
            if _unreaped.poll() is None:
                raise ProbeFailedError
            _unreaped = None
        options: dict[str, Any] = {"start_new_session": True} if os.name == "posix" else {}
        # The answer goes to an unnamed temporary file, not a pipe. A helper that a compiler left behind can hold a
        # pipe open after the child has exited, and then waiting for the end of the pipe would last until the limit.
        with tempfile.TemporaryFile() as answer:
            try:
                process = subprocess.Popen(
                    _child_command(compile_timeout), stdin=subprocess.DEVNULL, stdout=answer,
                    stderr=subprocess.DEVNULL, close_fds=True, **options,
                )
            except (OSError, ValueError):
                raise ProbeFailedError from None
            try:
                if _wait_exit(process, total_timeout):
                    _kill_group(process)
                    process.wait()
                else:
                    _kill_group(process)
                    try:
                        process.wait(timeout=REAP_SECONDS)
                    except subprocess.TimeoutExpired:
                        _unreaped = process
                    raise ProbeFailedError from None
            except ProbeFailedError:
                raise
            except BaseException:
                # For example the controller is shutting down. Don't leave the child behind.
                _kill_group(process)
                raise
            answer.seek(0)
            output = answer.read(_MAX_OUTPUT + 1)
    if process.returncode != 0 or len(output) > _MAX_OUTPUT:
        raise ProbeFailedError
    try:
        codes = json.loads(output)
        if not isinstance(codes, list) or not all(isinstance(code, str) for code in codes):
            raise ProbeFailedError
        return tuple(WorkerIssue(code=code, message=_PROBE_MESSAGE) for code in codes)  # type: ignore[arg-type]
    except (ValueError, ValidationError):
        raise ProbeFailedError from None


class _Slot:
    """One kind of bounded child at a time. A killed child the system hasn't released blocks the next one."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.unreaped: "subprocess.Popen[bytes] | None" = None
        self.held: int | None = None  # A GPU lock descriptor kept while its child can't be collected.

    def stuck(self) -> bool:
        """Whether a killed child is still not released. Frees what it held once it is. Call with `lock` held."""
        if self.unreaped is None:
            return False
        if self.unreaped.poll() is None:
            return True
        self.unreaped = None
        if self.held is not None:
            os.close(self.held)
            self.held = None
        return False


def run_bounded(
    argv: list[str], timeout: float, slot: _Slot, *, env: dict[str, str] | None = None, hold: int | None = None,
) -> tuple[int, bytes]:
    """Run a fixed command in its own process group and return (exit code, first output bytes).

    The same pattern as `probe_host`: the answer goes to a temporary file, not a pipe, the group is killed after any
    exit and at `timeout`, and the child is collected only afterwards. Raises `TimeoutError` at the limit and
    `ProbeFailedError` if the child can't start or a previous one is still stuck. Call with `slot.lock` held. If a
    killed child can't be collected, `hold` (a descriptor) stays open in the slot until it is.
    """
    if slot.stuck():
        raise ProbeFailedError
    options: dict[str, Any] = {"start_new_session": True} if os.name == "posix" else {}
    with tempfile.TemporaryFile() as answer:
        try:
            process = subprocess.Popen(
                argv, stdin=subprocess.DEVNULL, stdout=answer, stderr=subprocess.DEVNULL, close_fds=True, env=env, **options,
            )
        except (OSError, ValueError):
            raise ProbeFailedError from None
        try:
            if _wait_exit(process, timeout):
                _kill_group(process)
                process.wait()
            else:
                _kill_group(process)
                try:
                    process.wait(timeout=REAP_SECONDS)
                except subprocess.TimeoutExpired:
                    slot.unreaped, slot.held = process, hold
                raise TimeoutError
        except BaseException:
            _kill_group(process)
            raise
        answer.seek(0)
        output = answer.read(_MAX_OUTPUT + 1)
    return process.returncode, output


_gpu_query_slot = _Slot()
_gpu_test_slot = _Slot()


def _nvidia_smi() -> str | None:
    return shutil.which("nvidia-smi") or (_WSL_NVIDIA_SMI if os.path.isfile(_WSL_NVIDIA_SMI) else None)


def _printable(text: str, limit: int = 80) -> str:
    """Printable ASCII only, so a device name can't carry markup, paths or control characters."""
    return "".join(ch for ch in text if " " <= ch <= "~")[:limit].strip()


def detect_gpus() -> tuple[GpuDetectionStatus, tuple[GpuDevice, ...]]:
    """List NVIDIA GPUs with a fixed read-only `nvidia-smi` query. No torch, so it works in WSL2 and beside training."""
    tool = _nvidia_smi()
    if tool is None:
        return "not_found", ()
    argv = [tool, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"]
    env = {"PATH": os.environ.get("PATH", ""), "LC_ALL": "C"}
    try:
        with _gpu_query_slot.lock:
            code, output = run_bounded(argv, GPU_QUERY_SECONDS, _gpu_query_slot, env=env)
    except (TimeoutError, ProbeFailedError):
        return "unavailable", ()
    if code != 0 or len(output) > _MAX_OUTPUT:
        return "unavailable", ()
    devices: list[GpuDevice] = []
    try:
        for line in output.decode("ascii").splitlines():
            if line.strip():
                name, _, memory = line.rpartition(",")
                devices.append(GpuDevice(name=_printable(name), memory_mib=int(memory.strip())))
    except (ValueError, ValidationError):
        return "unavailable", ()
    if len(devices) > 16:
        return "unavailable", ()
    return ("detected", tuple(devices)) if devices else ("not_found", ())


# Runs in the runtime's Python: a tiny CUDA computation and a sync. No model, no download, no training.
_GPU_TEST_SOURCE = """\
import json, sys
def done(status, **extra):
    sys.stdout.write(json.dumps(dict(extra, status=status)))
    sys.stdout.flush()
    raise SystemExit(0)
try:
    import torch
except Exception:
    done('torch_missing')
try:
    if not torch.cuda.is_available():
        done('cuda_unavailable')
    name = str(torch.cuda.get_device_name(0))
    x = torch.arange(1024, device='cuda', dtype=torch.float32)
    total = float((x * 2 + 1).sum().item())
    torch.cuda.synchronize()
except Exception:
    done('compute_failed')
done('passed' if total == 1048576.0 else 'wrong_result', device_name=name)
"""
_CHILD_STATUSES = {"passed", "cuda_unavailable", "torch_missing", "compute_failed", "wrong_result"}


def _parse_test_answer(output: bytes) -> tuple[GpuTestStatus, str | None]:
    try:
        answer = json.loads(output)
        status, name = answer["status"], answer.get("device_name")
    except (ValueError, KeyError, TypeError):
        return "could_not_run", None
    if status not in _CHILD_STATUSES:
        return "could_not_run", None
    return status, (_printable(name) or None) if isinstance(name, str) else None


def run_gpu_test(python: Path | None, *, timeout: float = GPU_TEST_SECONDS) -> tuple[GpuTestStatus, str | None]:
    """Run the tiny CUDA check in the runtime's Python. Never takes the GPU from a process that holds it.

    It takes the GPU lock that training and evaluation use. If another process holds it, the test doesn't start and
    nothing is interrupted. The lock is kept until the child's whole group is gone, so a run can't start under a test.
    """
    if os.name != "posix":
        return "unsupported_platform", None
    if python is None or not python.is_file():
        return "runtime_missing", None
    with _gpu_test_slot.lock:
        if _gpu_test_slot.stuck():
            return "gpu_busy", None
        try:
            lock = try_lock(gpu_lock_path())
        except OSError:
            return "could_not_run", None
        if lock is None:
            return "gpu_busy", None
        # -I keeps the runtime's own packages but ignores PYTHON* variables, the user's site folder and the current folder.
        argv = [str(python), "-I", "-c", _GPU_TEST_SOURCE]
        env = {"PATH": os.environ.get("PATH", ""), "LC_ALL": "C", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        try:
            code, output = run_bounded(argv, timeout, _gpu_test_slot, env=env, hold=lock)
        except TimeoutError:
            return "timed_out", None
        except ProbeFailedError:
            return "could_not_run", None
        finally:
            if _gpu_test_slot.held != lock:  # Kept only if a killed child couldn't be collected yet.
                os.close(lock)
    if code != 0 or len(output) > _MAX_OUTPUT:
        return "could_not_run", None
    return _parse_test_answer(output)


# ==================== The service ====================


class _Flight:
    """Runs blocking `work` in its own short-lived daemon thread, never the shared pool, one run at a time.

    Callers that arrive while it runs wait for the same result, and a caller that is cancelled doesn't stop it.
    `finished` is called on the event loop once per run, before the callers resume. Use this from one event loop.
    """

    def __init__(self, work: Callable[[], Any], finished: Callable[[bool, Any], None] | None = None):
        self._work, self._finished = work, finished
        self._future: "asyncio.Future[tuple[bool, Any]] | None" = None

    @property
    def idle(self) -> bool:
        return self._future is None

    async def run(self) -> tuple[bool, Any]:
        if self._future is None:
            loop = asyncio.get_running_loop()
            future: "asyncio.Future[tuple[bool, Any]]" = loop.create_future()

            def target() -> None:
                try:
                    outcome = (True, self._work())
                except Exception as error:
                    # Keep only the type. The message can contain paths or settings.
                    _LOGGER.warning("A compute check failed (%s)", type(error).__name__)
                    outcome = (False, None)
                try:
                    loop.call_soon_threadsafe(self._finish, future, outcome)
                except RuntimeError:
                    pass  # The loop is gone, so no one is waiting.

            self._future = future
            try:
                threading.Thread(target=target, daemon=True, name="compute-inventory").start()
            except RuntimeError:
                self._future = None
                return False, None
        return await asyncio.shield(self._future)

    def _finish(self, future: "asyncio.Future[tuple[bool, Any]]", outcome: tuple[bool, Any]) -> None:
        self._future = None
        if self._finished is not None:
            self._finished(*outcome)
        if not future.done():
            future.set_result(outcome)


def _host_info() -> HostInfo:
    system = {"linux": "linux", "darwin": "macos", "win32": "windows"}.get(sys.platform, "other")
    machine = platform.machine().lower()
    architecture = "x86_64" if machine in {"x86_64", "amd64"} else "arm64" if machine in {"arm64", "aarch64"} else "other"
    return HostInfo(os=system, architecture=architecture)  # type: ignore[arg-type]


def _existing_ancestor(path: Path) -> Path:
    while not path.exists() and path.parent != path:
        path = path.parent
    return path


class ComputeInventoryService:
    """Builds the inventory. It only reads, so it can run beside training and before any data folder exists.

    `training` is the controller's coordinator, or None. Only `available` and the recipe IDs are read.
    `probe` takes `compile_timeout` and returns the host's issues. The default is `probe_host`, which runs the
    worker's own preflight in a child process. `gpu_detect` lists the GPUs and `gpu_test` runs the CUDA check in
    the runtime's Python (`gpu_test_python`). Their defaults read `nvidia-smi` and run a child, and when `probe` is
    given the default detection finds nothing, so tests never touch a real GPU. `recheck_interval` and `clock`
    exist so tests don't have to wait.
    """

    def __init__(
        self, data_dir: Path, training: Any, *, probe: Callable[..., tuple[WorkerIssue, ...]] | None = None,
        recheck_interval: float = RECHECK_SECONDS, clock: Callable[[], float] = time.monotonic,
        gpu_detect: Callable[[], tuple[GpuDetectionStatus, tuple[GpuDevice, ...]]] | None = None,
        gpu_test: Callable[[Path | None], tuple[GpuTestStatus, str | None]] | None = None,
        gpu_test_python: Path | None = None, runtime_facts: Callable[[], Any] | None = None,
    ):
        # Reads the runtime folder for the install preview. None means the real, read-only reader.
        self.runtime_facts = runtime_facts
        self._data_dir, self._training, self._probe = data_dir, training, probe
        self._gpu_detect = gpu_detect or (detect_gpus if probe is None else (lambda: ("not_found", ())))
        self._gpu_test, self._gpu_test_python = gpu_test or run_gpu_test, gpu_test_python
        self._gpus: tuple[GpuDevice, ...] = ()
        self._gpu_status: GpuDetectionStatus = "not_found"
        # The last test and the runtime and GPUs it covered. It is kept in memory only, so a restart forgets it.
        self._tested: tuple[GpuTestResult, tuple[Any, ...]] | None = None
        self._testing = _Flight(self._run_gpu_test)
        self._recheck_interval, self._clock = recheck_interval, clock
        self._issues: tuple[WorkerIssue, ...] | None = None
        self._checked_at = datetime.now(UTC)
        self._last_recheck: float | None = None
        self._started_by_recheck = False
        self._probing = _Flight(self._run_probe, self._probed)
        self._measuring = _Flight(self._measure_free_bytes)

    @property
    def data_dir(self) -> Path:
        return self._data_dir

    def _run_probe(self) -> tuple[tuple[WorkerIssue, ...], tuple[GpuDetectionStatus, tuple[GpuDevice, ...]]]:
        issues = tuple((self._probe or probe_host)(compile_timeout=COMPILE_SECONDS))
        # A platform that can't train has nothing to list, and nvidia-smi there would only confuse.
        unsupported = any(issue.code == "unsupported_platform" for issue in issues)
        return issues, ("not_found", ()) if unsupported else self._gpu_detect()

    def _probed(self, ok: bool, found: Any) -> None:
        # A failed probe keeps the last good result, so reading can't be used to get around the recheck limit.
        if ok:
            (self._issues, (self._gpu_status, self._gpus)), self._checked_at = found, datetime.now(UTC)
        if self._started_by_recheck:
            self._last_recheck = self._clock()

    def _recheck_wait(self) -> int:
        if self._last_recheck is None:
            return 0
        remaining = self._last_recheck + self._recheck_interval - self._clock()
        return math.ceil(remaining) if remaining > 0 else 0

    async def inventory_async(self, *, recheck: bool = False) -> ComputeInventory:
        """Reuse the last host probe unless `recheck`. Storage is always measured again, because it's cheap.

        A request that arrives while a probe runs waits for it, even a recheck. Raises `RecheckTooSoonError` when
        a recheck would start a probe sooner than the interval allows, and `InventoryUnavailableError` if it fails.
        """
        if recheck and self._probing.idle and (wait := self._recheck_wait()):
            raise RecheckTooSoonError(wait)
        if recheck or self._issues is None:
            if self._probing.idle:
                self._started_by_recheck = recheck
            ok, _ = await self._probing.run()
            if not ok:
                raise InventoryUnavailableError from None
        assert self._issues is not None
        issues, checked_at = self._issues, self._checked_at
        recipes = sorted(getattr(self._training, "recipes", None) or {}) if getattr(self._training, "available", False) else []
        return _build(
            issues, tuple(recipes), await self._storage(bool(recipes)), checked_at,
            self._gpu_status, self._gpus, self._current_test(),
        )

    def _scope(self) -> tuple[Any, ...]:
        return (str(self._gpu_test_python), self._gpus)

    def _current_test(self) -> GpuTestResult | None:
        """Evidence counts only for the runtime and GPUs it was gathered on."""
        return self._tested[0] if self._tested is not None and self._tested[1] == self._scope() else None

    def _run_gpu_test(self) -> tuple[GpuTestResult, tuple[Any, ...]]:
        scope, started = self._scope(), time.monotonic()
        tested_at = datetime.now(UTC)
        status, name = self._gpu_test(self._gpu_test_python)
        result = GpuTestResult(
            status=status, message=_GPU_TEST_TEXT[status], device_name=name, tested_at=tested_at,
            duration_ms=max(0, round((time.monotonic() - started) * 1000)), scope=_GPU_SCOPE,
        )
        return result, scope

    async def test_gpu_async(self) -> GpuTestResult:
        """Run the GPU test once at a time. Raises `GpuTestRunningError` if one is already running.

        The probe runs first if it hasn't, so the result is stored against the GPUs it was run on.
        """
        if not self._testing.idle:
            raise GpuTestRunningError
        if self._issues is None:
            try:
                await self.inventory_async()
            except InventoryUnavailableError:
                pass  # The test doesn't need the host probe. Without it, it just has no GPU list to be scoped to.
        if not self._testing.idle:
            raise GpuTestRunningError
        ok, found = await self._testing.run()
        if not ok:
            return GpuTestResult(
                status="could_not_run", message=_GPU_TEST_TEXT["could_not_run"], device_name=None,
                tested_at=datetime.now(UTC), duration_ms=0, scope=_GPU_SCOPE,
            )
        result, scope = found
        self._tested = (result, scope)
        return result

    def inventory(self, *, recheck: bool = False) -> ComputeInventory:
        """The same, for scripts and tests that have no event loop running."""
        return asyncio.run(self.inventory_async(recheck=recheck))

    def _measure_free_bytes(self) -> int | None:
        try:
            return shutil.disk_usage(_existing_ancestor(self._data_dir)).free
        except OSError as error:
            _LOGGER.warning("Could not measure free space (%s)", type(error).__name__)
            return None

    async def _storage(self, training_requested: bool) -> StorageStatus:
        base = {"required_bytes": MIN_FREE_BYTES, "recommended_training_bytes": COMFORTABLE_TRAINING_BYTES}
        try:
            ok, free = await asyncio.wait_for(self._measuring.run(), STORAGE_SECONDS)
        except TimeoutError:
            ok, free = False, None
        if not ok or free is None:
            return StorageStatus(status="unknown", free_bytes=None, detail="Free space couldn't be measured.", **base)
        gib = f"{free / GIB:.1f} GiB"
        if free < MIN_FREE_BYTES:
            return StorageStatus(
                status="insufficient", free_bytes=free, **base,
                detail=f"Only {gib} is free where the data folder is stored. ModelForge needs at least {MIN_FREE_BYTES // GIB} GiB.",
            )
        if training_requested and free < COMFORTABLE_TRAINING_BYTES:
            return StorageStatus(
                status="low", free_bytes=free, **base,
                detail=f"{gib} is free. Training checkpoints and model files need about {COMFORTABLE_TRAINING_BYTES // GIB} GiB.",
            )
        return StorageStatus(status="ok", free_bytes=free, detail=f"{gib} is free where the data folder is stored.", **base)


def _build(
    issues: tuple[WorkerIssue, ...], recipes: tuple[str, ...], storage: StorageStatus, checked_at: datetime,
    gpu_status: GpuDetectionStatus = "not_found", gpus: tuple[GpuDevice, ...] = (), gpu_test: GpuTestResult | None = None,
) -> ComputeInventory:
    codes = {issue.code for issue in issues}
    known = {"unsupported_platform", "driver_unavailable", "compiler_missing", "python_headers_missing"}
    unsupported = "unsupported_platform" in codes
    no_driver = "driver_unavailable" in codes
    no_compiler = "compiler_missing" in codes
    no_headers = "python_headers_missing" in codes
    unexplained = bool(codes - known)
    tools_bad = no_compiler or no_headers

    skipped = ("unknown", "not_checked", _NOT_CHECKED_PLATFORM)
    checks = [
        ComputeCheck(
            id="platform", label="Platform", status="problem" if unsupported else "ok", evidence="observed",
            detail=_PLATFORM_BAD if unsupported else _PLATFORM_OK,
        ),
    ]
    for check_id, label, bad, ok_text, bad_text in (
        ("gpu_driver", "NVIDIA driver", no_driver, _DRIVER_OK, _DRIVER_BAD),
        ("build_tools", "Build tools (controller's Python)", tools_bad, _TOOLS_OK, _COMPILER_BAD if no_compiler else _HEADERS_BAD),
    ):
        status, evidence, detail = skipped if unsupported else (
            ("problem" if bad else "ok"), "observed", bad_text if bad else ok_text,
        )
        checks.append(ComputeCheck(id=check_id, label=label, status=status, evidence=evidence, detail=detail))  # type: ignore[arg-type]
    if unexplained and not unsupported:
        # A check this version has no words for. It must not be blamed on the compiler or anything else it names.
        checks.append(ComputeCheck(id="host_other", label="Other host checks", status="problem", evidence="observed", detail=_OTHER_BAD))
    configured = bool(recipes)
    checks.append(ComputeCheck(
        id="runtime", label="Training runtime", status="ok" if configured else "problem", evidence="configured",
        detail=(
            f"The controller was started with a runtime and {len(recipes)} recipe{'s' if len(recipes) != 1 else ''}: "
            f"{', '.join(recipes)}. Nothing has shown that it works yet."
        ) if configured else _RUNTIME_MISSING,
    ))
    checks.append(ComputeCheck(id="gpu_runtime", label="GPU, CUDA and model", status="unknown", evidence="not_checked", detail=_WORKER))

    if unsupported:
        state, headline, action = "unsupported_platform", "This platform can't train. CPU test runs work.", "use_supported_host"
    elif no_driver:
        state, headline, action = "hardware_unavailable", "No usable NVIDIA GPU was found. CPU test runs work.", "install_driver"
    elif tools_bad:
        state, headline = "host_incomplete", "The build tools training needs aren't ready. CPU test runs work."
        action = "install_compiler" if no_compiler else "fix_python_headers"
    elif unexplained:
        state, headline, action = (
            "host_incomplete", "A host check failed for a reason this version doesn't explain. CPU test runs work.", "recheck",
        )
    elif not configured:
        state, headline, action = "runtime_missing", "This machine looks able to train, but no training runtime is set up.", "install_runtime"
    else:
        state, headline, action = (
            "configured", "Training is set up. A run's worker still has to show that the GPU works.", "start_run",
        )
    # Space is the next thing to fix only when nothing earlier is in the way. Otherwise freeing it wouldn't help
    # training, and it would hide the problem that does. The storage section still reports it.
    if storage.status == "insufficient" and state in {"runtime_missing", "configured"}:
        action = "free_space"
    return ComputeInventory(
        checked_at=checked_at, host=_host_info(),
        cpu=CpuStatus(available=True, detail="CPU test runs need no GPU or training runtime."),
        training=TrainingStatus(state=state, headline=headline),  # type: ignore[arg-type]
        checks=tuple(checks), storage=storage, next_action=_ACTIONS[action],
        gpu_detection=GpuDetection(status=gpu_status, detail=_GPU_DETECTION[gpu_status]), gpus=gpus, gpu_test=gpu_test,
    )


# ==================== Routes ====================


async def _service(request: Request) -> ComputeInventoryService:
    # `async` matters: FastAPI runs a plain `def` dependency in the shared threadpool, which waiting requests must not use.
    return request.app.state.compute


Service = Annotated[ComputeInventoryService, Depends(_service)]
compute_router = APIRouter(prefix="/api/compute", tags=["compute"])
_UNAVAILABLE = ComputeApiError(
    code="inventory_unavailable", message="The compute check couldn't run. Try again, or run `modelforge check`.",
)
_ERRORS: dict[int | str, dict[str, Any]] = {503: {"model": ComputeApiError}}
_RECHECK_ERRORS: dict[int | str, dict[str, Any]] = {**_ERRORS, 429: {"model": RecheckLimit}}
_TEST_ERRORS: dict[int | str, dict[str, Any]] = {409: {"model": GpuTestRunning}}


async def _respond(service: ComputeInventoryService, recheck: bool) -> Any:
    try:
        return await service.inventory_async(recheck=recheck)
    except InventoryUnavailableError:
        return JSONResponse(_UNAVAILABLE.model_dump(mode="json"), status_code=503)
    except RecheckTooSoonError as early:
        limit = RecheckLimit(
            code="recheck_too_soon", retry_after_seconds=early.retry_after,
            message=f"This machine was just rechecked. Try again in {early.retry_after} second{'s' if early.retry_after != 1 else ''}.",
        )
        return JSONResponse(limit.model_dump(mode="json"), status_code=429, headers={"Retry-After": str(early.retry_after)})


@compute_router.get("/inventory", responses=_ERRORS, operation_id="getComputeInventory")
async def get_compute_inventory(service: Service) -> ComputeInventory:
    """Where training stands on this machine. Reading reuses the last host probe, and probes once if there is none."""
    return await _respond(service, False)


@compute_router.post("/inventory/recheck", responses=_RECHECK_ERRORS, operation_id="recheckComputeInventory")
async def recheck_compute_inventory(service: Service) -> ComputeInventory:
    """Probe the host again. It changes nothing on this machine, and rechecks are limited to one every few seconds.

    Both routes get the controller's local request checks (Host and Origin). This one is a POST because it starts
    work: the checks also refuse a state-changing request that a browser marks as cross-site, even without an Origin.
    """
    return await _respond(service, True)


@compute_router.post("/gpu-test", responses=_TEST_ERRORS, operation_id="testComputeGpu")
async def test_compute_gpu(service: Service) -> GpuTestResult:
    """Run a tiny CUDA computation in the configured runtime's Python, once the user asks.

    It downloads no model and trains nothing. It takes the GPU lock that training uses, so it never preempts a
    run: if the lock is held the result is `gpu_busy`. Failures are results (`200`), not errors, so the page can
    explain them. Only a second test while one is running is refused with `409`.
    """
    try:
        return await service.test_gpu_async()
    except GpuTestRunningError:
        busy = GpuTestRunning(code="gpu_test_running", message="A GPU test is already running. Wait for it to finish.")
        return JSONResponse(busy.model_dump(mode="json"), status_code=409)  # type: ignore[return-value]
