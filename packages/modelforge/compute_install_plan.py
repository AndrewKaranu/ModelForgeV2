"""A read-only preview of what installing the locked training runtime would do on this machine.

The preview answers, before anything is installed: which steps are already done, which are missing, which need the
user to change their OS, what the app would own, and how much it might download. It reads the compute inventory the
controller already has, a few files in the runtime folder, and whether `uv` is on `PATH`. It installs nothing,
downloads nothing, creates nothing and runs no command.

Everything comes from the repository's own locks: `runtimes/unsloth/uv.lock` fixes the packages and their file sizes,
and the runtime's `pyproject.toml` fixes Python. A browser can't choose a package, a path or a command. Shared fields
hold states, fixed text and relative paths, never absolute paths or text copied from a probe.

The last section is a foundation for a later, separately reviewed apply step. It builds fixed commands and runs them
only through a runner the caller passes in. Nothing here imports `subprocess`, and no route applies a plan.
"""

import re
import shutil
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, Protocol

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from pydantic import Field

from .compute_inventory import (
    GIB, INSTALL_RUNTIME_COMMAND, ComputeApiError, ComputeInventory, ComputeInventoryService, InventoryUnavailableError,
    _Flight, _service,
)
from .dataset_contracts import NonBlank, _Contract

RUNTIME_PATH = "runtimes/unsloth"
RUNTIME_DIR = Path(__file__).resolve().parents[2] / "runtimes" / "unsloth"
# The Python the runtime's lock needs. A test checks it against the runtime's own files, so it can't drift quietly.
REQUIRED_PYTHON = "3.12"
ENV_PATH = f"{RUNTIME_PATH}/.venv"
_MAX_LOCK_BYTES = 8 * 2**20
_MAX_CONFIG_BYTES = 4096

StepId = Literal[
    "platform", "nvidia_driver", "build_tools", "host_other", "uv", "runtime_files", "storage",
    "managed_python", "runtime_env", "download_cache",
]
StepState = Literal["present", "missing", "blocked", "unknown"]
Outcome = Literal["environment_unverified", "app_steps_pending", "user_action_needed", "unsupported"]


class DownloadEstimate(_Contract):
    kind: Literal["none", "lock_estimate", "unknown"]
    size_bytes: int | None = Field(ge=0)
    detail: NonBlank


class InstallStep(_Contract):
    id: StepId
    title: NonBlank
    owner: Literal["app", "user"]
    state: StepState
    evidence: Literal["observed", "not_checked"]
    detail: NonBlank
    location: NonBlank | None
    requires: tuple[NonBlank, ...]
    command: NonBlank | None
    download: DownloadEstimate


class InstallScope(_Contract):
    writes: tuple[NonBlank, ...]
    shared_by_uv: tuple[NonBlank, ...]
    untouched: tuple[NonBlank, ...]


class InstallPlan(_Contract):
    read_only: Literal[True]
    apply_available: Literal[False]
    outcome: Outcome
    headline: NonBlank
    notice: NonBlank
    scope: InstallScope
    download: DownloadEstimate
    steps: tuple[InstallStep, ...]
    manual_command: NonBlank | None


# ==================== What was read ====================


@dataclass(frozen=True)
class RuntimeFacts:
    """What the runtime folder and `PATH` showed. `package_estimate` is None when the lock can't give a usable size."""

    definition_present: bool
    package_estimate: int | None
    env_python_present: bool
    env_python_version: str | None
    uv_found: bool


def _compatible_wheel(filename: str) -> bool:
    """Whether a wheel could be chosen for Python 3.12 on Linux x86_64. The lock is already filtered to that platform."""
    parts = filename.removesuffix(".whl").split("-")
    if len(parts) < 5:
        return False
    python_tags, abi, platforms = parts[-3].split("."), parts[-2], parts[-1].split(".")
    python_ok = any(tag in {"py3", "py312", "cp312"} for tag in python_tags) or (
        abi == "abi3" and any((m := re.fullmatch(r"cp3(\d{1,2})", tag)) and int(m[1]) <= 12 for tag in python_tags)
    )
    return python_ok and any(plat == "any" or plat.endswith("x86_64") for plat in platforms)


def _size(entry: Any) -> int | None:
    size = entry.get("size") if isinstance(entry, dict) else None
    return size if isinstance(size, int) and not isinstance(size, bool) and size >= 0 else None


def locked_package_estimate(lock: bytes) -> int | None:
    """A conservative estimate of the locked packages' file sizes, from what `uv.lock` records.

    For each package it takes the largest wheel that fits Python 3.12 on Linux x86_64, or the source archive when
    the package has no wheels. None (unknown) when anything is uncertain: a package that isn't from a registry, a
    missing size, or wheels where none is known to fit. It is not a ceiling: it leaves out Python, anything built
    from source, base models and caches. Files uv already has cached make the real download smaller.
    """
    try:
        document = tomllib.loads(lock.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError):
        return None
    packages = document.get("package")
    if not isinstance(packages, list) or not packages:
        return None
    total = 0
    for package in packages:
        source = package.get("source") if isinstance(package, dict) else None
        if not isinstance(source, dict):
            return None
        if "editable" in source or "virtual" in source:
            continue  # ModelForge itself, installed from this checkout. Nothing is downloaded for it.
        if "registry" not in source:
            return None
        wheels = [
            (entry.get("url", ""), _size(entry)) for entry in package.get("wheels", ()) if isinstance(entry, dict)
        ]
        if any(size is None for _, size in wheels):
            return None
        fitting = [size for url, size in wheels if _compatible_wheel(str(url).rsplit("/", 1)[-1])]
        if wheels and not fitting:
            return None  # Wheels exist but none is known to fit, so what uv would fetch is uncertain.
        if fitting:
            total += max(size for size in fitting if size is not None)
            continue
        sdist = _size(package.get("sdist"))
        if sdist is None:
            return None
        total += sdist
    return total


def _read_capped(path: Path, limit: int) -> bytes | None:
    """The file's bytes, or None if it is missing or larger than `limit`. Other errors propagate."""
    try:
        with path.open("rb") as handle:
            data = handle.read(limit + 1)
    except (FileNotFoundError, NotADirectoryError):
        return None
    return data if len(data) <= limit else None


def read_runtime_facts(
    runtime_dir: Path = RUNTIME_DIR, *, which: Callable[[str], str | None] = shutil.which,
) -> RuntimeFacts:
    """Read-only. Looks at the lock, the environment's Python and its `pyvenv.cfg`, and whether `uv` is on `PATH`."""
    lock = _read_capped(runtime_dir / "uv.lock", _MAX_LOCK_BYTES)
    definition = lock is not None and (runtime_dir / "pyproject.toml").is_file()
    python = runtime_dir / ".venv" / "bin" / "python"
    version = None
    config = _read_capped(runtime_dir / ".venv" / "pyvenv.cfg", _MAX_CONFIG_BYTES)
    if config is not None:
        found = re.search(r"^version(?:_info)?\s*=\s*(\d+\.\d+(?:\.\d+)?)", config.decode("utf-8", "replace"), re.MULTILINE)
        version = found[1] if found else None
    return RuntimeFacts(
        definition_present=definition,
        package_estimate=locked_package_estimate(lock) if definition and lock is not None else None,
        env_python_present=python.is_file(),
        env_python_version=version,
        uv_found=which("uv") is not None,
    )


# ==================== Wording ====================
# Fixed text only. Nothing from a probe, an environment variable or a path is copied.

_NOTICE = (
    "This preview only reads. It installs nothing, downloads nothing and runs no command, and this version of "
    "ModelForge can't apply it. To install, run the command shown yourself."
)
_NONE = DownloadEstimate(kind="none", size_bytes=None, detail="Nothing is downloaded.")
_UNKNOWN_CACHE = DownloadEstimate(
    kind="unknown", size_bytes=None, detail="Unknown. This preview doesn't read uv's shared folders.",
)
_SCOPE = InstallScope(
    writes=(ENV_PATH,),
    shared_by_uv=(
        f"uv's own managed Python folder, only if it doesn't have Python {REQUIRED_PYTHON} yet",
        "uv's package cache, which reuses files it already has",
    ),
    untouched=(
        "Your ModelForge data folder: datasets, runs and artifacts",
        "System packages, the NVIDIA driver and other OS settings",
        f"`{RUNTIME_PATH}/uv.lock`, which stays as it is (`--locked` never rewrites it)",
        "Remote machines and hosted providers",
        "Base models, which download when a run starts",
    ),
)
_UV_MISSING = (
    "`uv` wasn't found on PATH. Install it from https://docs.astral.sh/uv/getting-started/installation/, "
    "then recheck. ModelForge doesn't install it."
)
_FILES_MISSING = (
    f"The locked runtime definition (`{RUNTIME_PATH}/pyproject.toml` and `uv.lock`) is missing or unreadable. "
    "Check that your ModelForge checkout is complete, for example by comparing it with a fresh copy. "
    "ModelForge doesn't offer a command for this, because any repair could overwrite your own changes."
)
_CAN_BLOCK_TRAINING = (
    " This can block training. It doesn't necessarily block every package install, so don't assume either way."
)
_ESTIMATE_EXCLUDES = (
    "It leaves out Python, anything built from source, base models and uv's cache, and it can't be relied on as a "
    "total or a maximum."
)


def _unit(size: int) -> str:
    return f"{size / GIB:.1f} GiB" if size >= GIB else f"{size / 2**20:.0f} MiB"


def _step(
    id: StepId, title: str, owner: Literal["app", "user"], state: StepState, detail: str, *,
    evidence: Literal["observed", "not_checked"] = "observed", location: str | None = None,
    requires: tuple[str, ...] = (), command: str | None = None, download: DownloadEstimate = _NONE,
) -> InstallStep:
    return InstallStep(
        id=id, title=title, owner=owner, state=state, evidence=evidence, detail=detail, location=location,
        requires=requires, command=command, download=download,
    )


def _user_steps(inventory: ComputeInventory, facts: RuntimeFacts) -> list[InstallStep]:
    checks = {check.id: check for check in inventory.checks}
    platform = checks["platform"]
    steps = [_step(
        "platform", "Linux x86_64 (or WSL2 on Windows)", "user", "blocked" if platform.status == "problem" else "present",
        platform.detail,
    )]
    for check_id, step_id, title in (
        ("gpu_driver", "nvidia_driver", "NVIDIA driver"), ("build_tools", "build_tools", "C compiler and Python headers"),
    ):
        check = checks[check_id]
        state: StepState = {"problem": "missing", "ok": "present"}.get(check.status, "unknown")  # type: ignore[assignment]
        command = inventory.next_action.command if check_id == "build_tools" and inventory.next_action.code == "install_compiler" else None
        steps.append(_step(
            step_id, title, "user", state, f"{check.detail}{_CAN_BLOCK_TRAINING if state != 'present' else ''}",  # type: ignore[arg-type]
            evidence="observed" if check.evidence == "observed" else "not_checked", command=command,
        ))
    if "host_other" in checks and checks["host_other"].status == "problem":
        steps.append(_step("host_other", "Other host checks", "user", "missing", checks["host_other"].detail))
    steps.append(_step(
        "uv", "uv", "user", "present" if facts.uv_found else "missing",
        "`uv` is on PATH. It installs the locked Python and packages." if facts.uv_found else _UV_MISSING,
    ))
    steps.append(_step(
        "runtime_files", "Locked runtime definition", "user", "present" if facts.definition_present else "missing",
        f"`{RUNTIME_PATH}/uv.lock` and `pyproject.toml` fix the Python and every package." if facts.definition_present else _FILES_MISSING,
        location=RUNTIME_PATH,
    ))
    storage = inventory.storage
    if storage.free_bytes is None:
        steps.append(_step("storage", "Free space", "user", "unknown", storage.detail, evidence="not_checked"))
    else:
        enough = storage.free_bytes >= storage.recommended_training_bytes
        steps.append(_step(
            "storage", "Free space", "user", "present" if enough else "missing",
            f"{storage.free_bytes / GIB:.1f} GiB is free where the data folder is stored, and about "
            f"{storage.recommended_training_bytes // GIB} GiB is recommended for the runtime and training. "
            "The runtime folder can be on another disk, which isn't measured.",
        ))
    return steps


def _app_steps(unsupported: bool, facts: RuntimeFacts) -> tuple[list[InstallStep], DownloadEstimate]:
    install_requires = ("platform", "uv", "runtime_files", "storage")
    version = facts.env_python_version
    # An environment whose version couldn't be read isn't called wrong. It is reported as unverified below.
    wrong_python = (
        facts.env_python_present and version is not None
        and version != REQUIRED_PYTHON and not version.startswith(f"{REQUIRED_PYTHON}.")
    )
    if unsupported:
        blocked = "Not possible on this platform."
        return [
            _step("managed_python", f"Locked Python {REQUIRED_PYTHON}", "app", "blocked", blocked, evidence="not_checked", requires=install_requires),
            _step("runtime_env", "Locked runtime environment", "app", "blocked", blocked, evidence="not_checked", location=ENV_PATH, requires=install_requires),
            _step("download_cache", "Package download cache", "app", "blocked", blocked, evidence="not_checked"),
        ], _NONE

    if wrong_python:
        python_step = _step(
            "managed_python", f"Locked Python {REQUIRED_PYTHON}", "app", "blocked",
            f"The existing environment uses Python {version}, but the lock needs {REQUIRED_PYTHON}. This preview never "
            "deletes or recreates an environment, so decide what to do with it yourself.",
            location=ENV_PATH, requires=install_requires,
        )
    elif facts.env_python_present:
        # Only a file in the environment says which Python it has. Nothing ran it, so it is never "present".
        python_step = _step(
            "managed_python", f"Locked Python {REQUIRED_PYTHON}", "app", "unknown",
            (
                f"The environment's config file says Python {version}. Nothing ran it, so this isn't verified, and its "
                "platform is unknown."
            ) if version else
            "The environment has a Python file, but its version couldn't be read and its platform is unknown.",
            evidence="not_checked", location=ENV_PATH,
            download=DownloadEstimate(kind="unknown", size_bytes=None, detail="Unknown. The environment isn't verified."),
        )
    else:
        python_step = _step(
            "managed_python", f"Locked Python {REQUIRED_PYTHON}", "app", "missing",
            f"The runtime has no environment yet. uv installs Python {REQUIRED_PYTHON} only if its own folder doesn't "
            "have it, and this preview doesn't look there, so whether that download is needed is unknown.",
            evidence="not_checked", requires=install_requires,
            download=DownloadEstimate(kind="unknown", size_bytes=None, detail="Unknown. Python isn't part of the lock's sizes."),
        )

    if wrong_python:
        env_download = DownloadEstimate(kind="unknown", size_bytes=None, detail="Unknown until the Python mismatch is resolved.")
        env_step = _step(
            "runtime_env", "Locked runtime environment", "app", "blocked",
            "Blocked by the Python mismatch above.", evidence="not_checked", location=ENV_PATH, requires=install_requires,
        )
    elif facts.env_python_present:
        env_download = DownloadEstimate(
            kind="unknown", size_bytes=None,
            detail="Unknown. This preview doesn't know whether the environment's packages match the lock.",
        )
        env_step = _step(
            "runtime_env", "Locked runtime environment", "app", "unknown",
            "An environment folder was found, but its packages weren't compared with the lock, so it isn't verified "
            "as installed, current or usable. `modelforge check --runtime` and the worker's preflight do check.",
            evidence="not_checked", location=ENV_PATH, download=env_download,
        )
    else:
        env_download = (
            DownloadEstimate(
                kind="lock_estimate", size_bytes=facts.package_estimate,
                detail=(
                    f"Lockfile package estimate: about {_unit(facts.package_estimate)}, counting the largest "
                    f"compatible file for each locked package. {_ESTIMATE_EXCLUDES}"
                ),
            ) if facts.package_estimate is not None else
            DownloadEstimate(
                kind="unknown", size_bytes=None,
                detail="Unknown. The lock doesn't give sizes that are certain to apply to this machine. "
                f"{_ESTIMATE_EXCLUDES}",
            )
        )
        env_step = _step(
            "runtime_env", "Locked runtime environment", "app", "missing",
            "Not installed. `uv sync --locked` would create it from the lock without changing the lock.",
            location=ENV_PATH, requires=install_requires, download=env_download,
        )
    cache = _step(
        "download_cache", "Package download cache", "app", "unknown",
        "uv reuses files it already cached, so the real download can be smaller than the estimate. "
        "This preview doesn't read uv's cache.", evidence="not_checked", download=_UNKNOWN_CACHE,
    )
    return [python_step, env_step, cache], env_download


def build_install_plan(inventory: ComputeInventory, facts: RuntimeFacts) -> InstallPlan:
    """Pure: the same inventory and facts always give the same plan. It touches nothing."""
    unsupported = any(check.id == "platform" and check.status == "problem" for check in inventory.checks)
    user = _user_steps(inventory, facts)
    app, download = _app_steps(unsupported, facts)
    steps = user + app
    needs_user = [step for step in user if step.state in {"missing", "blocked"}]
    blocked_app = [step for step in app if step.state == "blocked"]
    pending_app = [step for step in app if step.state == "missing"]

    if unsupported:
        outcome: Outcome = "unsupported"
        headline = "This platform can't run the training runtime, so there is nothing to install here. CPU test runs work."
    elif needs_user or blocked_app:
        outcome = "user_action_needed"
        asking = needs_user + blocked_app
        names = ", ".join(step.title for step in asking)
        headline = f"{len(asking)} step{' needs' if len(asking) == 1 else 's need'} you: {names}."
        if pending_app:
            headline += " The app-managed runtime install is also pending."
    elif pending_app:
        outcome, headline = "app_steps_pending", "The locked runtime isn't installed yet. Nothing else is in the way."
    else:
        outcome, headline = "environment_unverified", (
            "An environment folder was found, but its packages weren't compared with the lock, and its Python "
            "version and platform aren't verified. This preview can't say it is current or usable."
        )
    return InstallPlan(
        read_only=True, apply_available=False, outcome=outcome, headline=headline, notice=_NOTICE, scope=_SCOPE,
        download=download, steps=tuple(steps),
        manual_command=INSTALL_RUNTIME_COMMAND if pending_app and not unsupported else None,
    )


# ==================== Route ====================

Service = Annotated[ComputeInventoryService, Depends(_service)]
install_plan_router = APIRouter(prefix="/api/compute", tags=["compute"])
_ERRORS: dict[int | str, dict[str, Any]] = {503: {"model": ComputeApiError}}
_UNAVAILABLE = ComputeApiError(
    code="inventory_unavailable", message="The compute check couldn't run. Try again, or run `modelforge check`.",
)


@install_plan_router.get("/install-plan", responses=_ERRORS, operation_id="getComputeInstallPlan")
async def get_compute_install_plan(service: Service) -> InstallPlan:
    """A read-only preview of the runtime install. It changes nothing and there is no route that applies it."""
    try:
        inventory = await service.inventory_async()
    except InventoryUnavailableError:
        return JSONResponse(_UNAVAILABLE.model_dump(mode="json"), status_code=503)  # type: ignore[return-value]
    ok, facts = await _Flight(service.runtime_facts or read_runtime_facts).run()
    if not ok:
        return JSONResponse(_UNAVAILABLE.model_dump(mode="json"), status_code=503)  # type: ignore[return-value]
    return build_install_plan(inventory, facts)


# ==================== Installer foundation (not wired to anything) ====================


@dataclass(frozen=True)
class AppCommand:
    """A command the app owns. Every part is fixed in this file, and `cwd` is relative to the repository root."""

    argv: tuple[str, ...]
    cwd: str


LOCKED_SYNC = AppCommand(argv=("uv", "sync", "--locked"), cwd=RUNTIME_PATH)


class CommandRunner(Protocol):
    """The only way a command ever runs. There is no default, so a plan can't be applied by accident."""

    def run(self, command: AppCommand) -> int: ...


class RecordingRunner:
    """A fake for tests. It records the commands it was given and runs nothing."""

    def __init__(self, exit_codes: tuple[int, ...] = ()):
        self.commands: list[AppCommand] = []
        self._exit_codes = list(exit_codes)

    def run(self, command: AppCommand) -> int:
        self.commands.append(command)
        return self._exit_codes.pop(0) if self._exit_codes else 0


def commands_for(plan: InstallPlan) -> tuple[AppCommand, ...]:
    """The fixed commands for a plan, none when any step needs the user first. Nothing is read from a request."""
    return (LOCKED_SYNC,) if plan.outcome == "app_steps_pending" else ()


def apply_plan(plan: InstallPlan, runner: CommandRunner) -> tuple[int, ...]:
    """Run the plan's commands in order through `runner` and stop at the first failure. Returns the exit codes."""
    codes: list[int] = []
    for command in commands_for(plan):
        codes.append(runner.run(command))
        if codes[-1] != 0:
            break
    return tuple(codes)
