"""Checks that a worker can run a recipe, and a measurement of the runtime it will use.

`check_host` runs before torch is imported, because the MF-003a failures it catches only
appeared at the first training step. `check_runtime` runs in a process that has imported torch.
Both report every problem they can check.
"""

import ctypes
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
import tomllib
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .training_contracts import ModelRecipe, Precision, RuntimeFingerprint, WorkerIssue, _canonical_sha256


# Package names as recorded in MF-003a runtime fingerprints.
RUNTIME_PACKAGES = (
    "unsloth", "unsloth_zoo", "torch", "transformers", "trl", "peft",
    "bitsandbytes", "datasets", "accelerate", "xformers", "triton",
)
# Source that decides how the model is trained, along with the runtime's STAGE_FILE. The runtime ID
# covers only the lockfile, and ModelForge is an editable install, so a change here must block resume.
_PACKAGE = Path(__file__).resolve().parent
TRAINER_SOURCES = tuple(
    _PACKAGE / name
    for name in ("chat_rendering.py", "qwen3_mask_encoder.py", "sft_preflight.py", "unsloth_loading.py")
)
STAGE_FILE = "sft_stage.py"


def machine_sha256() -> str:
    """Identify the local machine without storing its system ID."""
    for path in (Path("/etc/machine-id"), Path("/var/lib/dbus/machine-id")):
        try:
            value = path.read_bytes().strip()
        except OSError:
            continue
        if value:
            return sha256(value).hexdigest()
    raise RuntimeError("This machine does not have a readable system ID.")


def worker_sha256(runtime: RuntimeFingerprint, *, machine: str | None = None) -> str:
    return _canonical_sha256({"machine": machine or machine_sha256(), "runtime": runtime.model_dump(mode="json")})
_COMPILE_SECONDS = 60


# ==================== Before torch is imported ====================


def find_compiler() -> str | None:
    """Choose the same C compiler as Triton 3.8.0. Check this again when the runtime changes."""
    if (configured := os.environ.get("CC")) is not None:
        return configured
    return shutil.which("gcc") or shutil.which("clang")


def python_include() -> str:
    """The folder where Triton 3.8.0 looks for Python.h."""
    scheme = sysconfig.get_default_scheme()
    return sysconfig.get_paths(scheme="posix_prefix" if scheme == "posix_local" else scheme)["include"]


def _compiles(compiler: str, source: str, include: str, timeout: float = _COMPILE_SECONDS) -> bool:
    """Build a small shared library with the flags Triton uses."""
    with TemporaryDirectory(prefix="modelforge-compiler-") as directory:
        path, output = Path(directory) / "check.c", Path(directory) / "check.so"
        path.write_text(source, encoding="utf-8")
        command = [
            compiler, str(path), "-O3", "-shared", "-fPIC", "-Wno-psabi", "-o", str(output), f"-I{include}",
        ]
        try:
            result = subprocess.run(
                command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                timeout=timeout,
            )
        except (OSError, ValueError, subprocess.TimeoutExpired):
            return False
        return result.returncode == 0 and output.is_file()


def _compiler_issue(timeout: float = _COMPILE_SECONDS) -> WorkerIssue | None:
    compiler, include = find_compiler(), python_include()
    if not compiler or not _compiles(compiler, "int modelforge_check(void) { return 0; }\n", include, timeout):
        return WorkerIssue(
            code="compiler_missing",
            message=(
                "No working C compiler was found. On Ubuntu, run `sudo apt-get install -y build-essential`. "
                "If CC is set, make sure it's the path to a working compiler."
            ),
        )
    if not _compiles(compiler, "#include <Python.h>\nint modelforge_check(void) { return PY_VERSION_HEX; }\n", include, timeout):
        return WorkerIssue(
            code="python_headers_missing",
            message=(
                "Python.h is missing or can't be used. In runtimes/unsloth, delete .venv and run "
                "`uv sync --locked` to recreate it with uv's Python, which includes the file."
            ),
        )
    return None


def driver_cuda_version() -> int | None:
    """The newest CUDA version the driver supports, such as 13030 for 13.3. None if it can't be loaded."""
    try:
        driver = ctypes.CDLL("libcuda.so.1")
        found = ctypes.c_int(0)
        status = driver.cuDriverGetVersion(ctypes.byref(found))
    except (OSError, AttributeError):
        return None
    return found.value if status == 0 and found.value > 0 else None


def check_host(compile_timeout: float = _COMPILE_SECONDS) -> tuple[WorkerIssue, ...]:
    """Check the operating system, compiler, Python headers, and NVIDIA driver.

    `compile_timeout` bounds each compiler run. A compiler that takes longer counts as missing.
    """
    if sys.platform != "linux" or platform.machine() != "x86_64":
        # The other checks would be misleading here.
        return (WorkerIssue(
            code="unsupported_platform",
            message="Training needs Linux on x86_64 with an NVIDIA GPU. On Windows, run the worker in WSL2.",
        ),)
    issues = []
    if (compiler := _compiler_issue(compile_timeout)) is not None:
        issues.append(compiler)
    if driver_cuda_version() is None:
        issues.append(WorkerIssue(
            code="driver_unavailable",
            message=(
                "The NVIDIA driver couldn't be loaded. Install or repair it, then restart the worker. "
                "For WSL2, install the driver in Windows, not in WSL2."
            ),
        ))
    return tuple(issues)


# ==================== After torch is imported ====================


@dataclass(frozen=True)
class RuntimeCheck:
    """Use the runtime and precision only if there are no issues."""

    issues: tuple[WorkerIssue, ...]
    runtime: RuntimeFingerprint | None = None
    precision: Precision | None = None


_VERIFIED_STAGE: ContextVar[tuple[Path, bytes] | None] = ContextVar("verified_stage", default=None)


@contextmanager
def verified_stage_source(runtime_dir: Path, content: bytes) -> Iterator[None]:
    token = _VERIFIED_STAGE.set((runtime_dir, content))
    try:
        yield
    finally:
        _VERIFIED_STAGE.reset(token)


def stage_runtime_dir(filename: str) -> Path:
    verification = _VERIFIED_STAGE.get()
    return verification[0] if verification is not None else Path(filename).resolve().parent


def trainer_sha256(sources: Iterable[Path]) -> str:
    """Hash the trainer source by file name and content, ignoring line-ending differences."""
    digest = sha256()
    verification = _VERIFIED_STAGE.get()
    for path in sorted(sources, key=lambda source: source.name):
        content = (verification[1] if verification is not None and path == verification[0] / STAGE_FILE
                   else path.read_bytes()).replace(b"\r\n", b"\n")
        digest.update(f"{path.name}\0{len(content)}\0".encode("utf-8") + content)
    return digest.hexdigest()


def _installed(name: str) -> str | None:
    try:
        return version(name.replace("_", "-"))
    except PackageNotFoundError:
        return None


def _runtime_id(lock: bytes, unsloth: str | None) -> str:
    return f"mf-unsloth-{unsloth or 'missing'}-lock-{sha256(lock).hexdigest()[:12]}"


def _unlocked_packages(lock: bytes, installed: dict[str, str | None]) -> list[str]:
    """The tracked packages that don't match the lockfile. A build suffix such as +cu130 is allowed."""
    locked = {package["name"]: package.get("version") for package in tomllib.loads(lock.decode("utf-8"))["package"]}
    changed = []
    for name, found in installed.items():
        expected = locked.get(name.replace("_", "-"))
        if found is None or expected is None or expected not in (found, found.split("+")[0]):
            changed.append(name)
    return changed


def _driver_version() -> str | None:
    """The driver's release number, for the record only."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=_COMPILE_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    lines = result.stdout.strip().splitlines()
    return lines[0].strip() or None if result.returncode == 0 and lines else None


def _cuda_number(text: str) -> int:
    major, _, minor = text.partition(".")
    return int(major) * 1000 + int(minor or 0) * 10


def _gpu_works(torch: Any) -> bool:
    try:
        return bool(torch.cuda.is_available()) and (torch.ones(2, device="cuda") * 2).sum().item() == 4
    except Exception:
        # Torch raises several error types when the driver or GPU can't be used.
        return False


def check_runtime(torch: Any, recipe: ModelRecipe, runtime_dir: Path) -> RuntimeCheck:
    """Compare this process with the recipe and lockfile, and measure its runtime and precision."""
    issues = []
    lock = (runtime_dir / "uv.lock").read_bytes()
    installed = {name: _installed(name) for name in RUNTIME_PACKAGES}
    runtime_id = _runtime_id(lock, installed["unsloth"])
    if runtime_id != recipe.runtime_id:
        issues.append(WorkerIssue(
            code="runtime_mismatch",
            message=(
                f"This recipe needs runtime {recipe.runtime_id}, but the worker has {runtime_id}. "
                "Use the ModelForge version that includes this recipe."
            ),
        ))
    if changed := _unlocked_packages(lock, installed):
        issues.append(WorkerIssue(
            code="runtime_mismatch",
            message=(
                f"These packages don't match the lockfile: {', '.join(changed)}. "
                "In runtimes/unsloth, run `uv sync --locked`."
            ),
        ))

    built_for, supported = torch.version.cuda, driver_cuda_version()
    if built_for is None:
        issues.append(WorkerIssue(
            code="runtime_mismatch",
            message="PyTorch was installed without CUDA support. In runtimes/unsloth, run `uv sync --locked`.",
        ))
    elif supported is not None and supported < _cuda_number(built_for):
        issues.append(WorkerIssue(
            code="driver_too_old",
            message=(
                f"The NVIDIA driver supports CUDA {supported // 1000}.{supported % 1000 // 10}, but the runtime "
                f"needs {built_for}. Update the driver. For WSL2, update it in Windows."
            ),
        ))
    if not _gpu_works(torch):
        issues.append(WorkerIssue(
            code="gpu_unavailable",
            message="The training runtime can't use the GPU. Check that `nvidia-smi` lists it, then restart the worker.",
        ))
    if issues:
        return RuntimeCheck(issues=tuple(issues))

    gpu = torch.cuda.get_device_properties(0)
    packages = {name: found for name, found in installed.items() if found is not None}
    trainer = trainer_sha256((*TRAINER_SOURCES, runtime_dir / STAGE_FILE))
    if recipe.recipe_id.startswith("local-hf-") and (uuid := getattr(gpu, "uuid", None)) is not None:
        packages["modelforge_gpu"] = sha256(str(uuid).encode()).hexdigest()
    runtime = RuntimeFingerprint(
        runtime_id=runtime_id,
        packages={**packages, "python": platform.python_version(), "modelforge_trainer": trainer},
        cuda_version=built_for,
        driver_version=_driver_version(),
        gpu_name=gpu.name,
        gpu_memory_mib=gpu.total_memory // 2**20,
    )
    if recipe.local_worker_sha256 is not None and worker_sha256(runtime) != recipe.local_worker_sha256:
        return RuntimeCheck(issues=(WorkerIssue(
            code="runtime_mismatch",
            message="This local recipe was tested on a different machine or runtime. Run its smoke test again.",
        ),))
    # Emulated bf16 doesn't count as supported.
    precision: Precision = "bf16" if torch.cuda.is_bf16_supported(including_emulation=False) else "fp16"
    return RuntimeCheck(issues=(), runtime=runtime, precision=precision)
