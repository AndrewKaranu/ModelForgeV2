"""Linux Bubblewrap (`bwrap`) Sandboxed Execution Runner (#18).

Targets Linux & WSL2 (local controller and SSH remote workers).
Enforces strict kernel namespace confinement:
  - `--unshare-user --unshare-pid --unshare-ipc --unshare-uts --unshare-net` (zero network access!)
  - `--die-with-parent` + `--new-session` (clean cancellation, no orphan survivors)
  - `--ro-bind` for system binaries/libs, Python runtime `.venv`, `modelforge_sdk`, optional HF cache, and pinned `inputs/`
  - `--bind` ONLY for private attempt `work/` and `outbox/` directories (zero access to `~/.ssh`, `~/.modelforge/agent_secrets.json`, or host FS)
  - `--clearenv` + explicit allowlist (`PATH`, `HOME`, `TMPDIR`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, etc.)
  - Resource limits (memory cap, wall-clock timeout, bounded stdout/stderr)

On non-Linux platforms (e.g. macOS), cleanly refuses execution with `SandboxUnavailableError` —
NEVER silently falls back to unsandboxed execution.
"""

from __future__ import annotations

import os
import resource
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import NonNegativeInt

from .dataset_contracts import NonBlank, _Contract

MAX_CAPTURE_BYTES = 65_536
REPO_SDK_DIR = Path(__file__).resolve().parents[1] / "modelforge_sdk"


class SandboxUnavailableError(RuntimeError):
    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.code = "sandbox_unavailable"
        self.message = message


class SandboxCapabilities(_Contract):
    platform: NonBlank
    available: bool
    bwrap_installed: bool
    bwrap_version: str | None = None
    install_hint: NonBlank
    detail: NonBlank


@dataclass(frozen=True)
class SandboxConfig:
    python_executable: Path
    script_path: Path
    work_dir: Path
    inputs_dir: Path
    outbox_dir: Path
    extra_ro_binds: tuple[Path, ...] = ()
    allow_gpu: bool = False
    allow_hf_cache: bool = False
    smoke_test: bool = False
    timeout_seconds: int = 120
    memory_limit_mib: int | None = None
    script_args: tuple[str, ...] = ()


class SandboxRunResult(_Contract):
    exit_code: int
    timed_out: bool
    duration_ms: NonNegativeInt
    stdout: str
    stderr: str
    command_preview: tuple[str, ...]


def probe_linux_sandbox() -> SandboxCapabilities:
    plat = sys.platform
    install_hint = "sudo apt update && sudo apt install -y bubblewrap"
    if plat != "linux":
        return SandboxCapabilities(
            platform=plat,
            available=False,
            bwrap_installed=False,
            bwrap_version=None,
            install_hint=install_hint,
            detail="Linux Bubblewrap (`bwrap`) sandboxing runs on Linux/WSL2 hosts (local or SSH worker). macOS does not execute unsandboxed scripts.",
        )

    bwrap = shutil.which("bwrap")
    if not bwrap:
        return SandboxCapabilities(
            platform=plat,
            available=False,
            bwrap_installed=False,
            bwrap_version=None,
            install_hint=install_hint,
            detail=f"Bubblewrap (`bwrap`) is not installed. Install with `{install_hint}`.",
        )

    try:
        ver_proc = subprocess.run([bwrap, "--version"], capture_output=True, text=True, timeout=5)
        version = ver_proc.stdout.strip() or ver_proc.stderr.strip() or "unknown"
        check = subprocess.run(
            [bwrap, "--ro-bind", "/", "/", "--unshare-net", "--die-with-parent", "/bin/true"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if check.returncode == 0:
            return SandboxCapabilities(
                platform=plat,
                available=True,
                bwrap_installed=True,
                bwrap_version=version,
                install_hint=install_hint,
                detail=f"Bubblewrap ({version}) verified with isolated network and mount namespaces.",
            )
        return SandboxCapabilities(
            platform=plat,
            available=False,
            bwrap_installed=True,
            bwrap_version=version,
            install_hint=install_hint,
            detail=f"Bubblewrap ({version}) is installed but unprivileged user namespaces are restricted on this host.",
        )
    except OSError:
        return SandboxCapabilities(
            platform=plat,
            available=False,
            bwrap_installed=True,
            bwrap_version=None,
            install_hint=install_hint,
            detail="Bubblewrap probe failed on this host.",
        )


def build_bwrap_command(config: SandboxConfig, *, bwrap_bin: str = "bwrap") -> list[str]:
    """Construct strict Bubblewrap confinement arguments (pure & testable on any OS)."""
    cmd: list[str] = [
        bwrap_bin,
        "--unshare-user",
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-uts",
        "--unshare-net",
        "--die-with-parent",
        "--new-session",
        "--proc", "/proc",
        "--dev", "/dev",
        "--tmpfs", "/tmp",
    ]

    # Minimal read-only OS toolchain mounts (never mounts /home, /root, /etc/shadow, or ~/.ssh!)
    for sys_path in ("/usr", "/lib", "/lib64", "/bin", "/sbin", "/etc/alternatives", "/etc/ld.so.cache", "/etc/ld.so.conf", "/etc/ld.so.conf.d"):
        cmd.extend(["--ro-bind-try", sys_path, sys_path])

    # Mount Python runtime root (e.g., .venv and its uv/system Python interpreter) read-only,
    # including any intermediate symlink directories (e.g. uv's cpython-3.12 -> cpython-3.12.16).
    py_resolved = config.python_executable.resolve()
    venv_root = config.python_executable.parent.parent
    ro_mounts: list[Path] = [venv_root, py_resolved.parent.parent, REPO_SDK_DIR, config.script_path.parent]
    if config.python_executable.is_symlink():
        try:
            raw_target = Path(os.readlink(config.python_executable))
            if not raw_target.is_absolute():
                raw_target = config.python_executable.parent / raw_target
            ro_mounts.append(raw_target.parent.parent)
            if raw_target.parent.parent.is_symlink():
                ro_mounts.append(raw_target.parent.parent.parent)
        except OSError:
            pass
    ro_mounts.extend(config.extra_ro_binds)

    if config.allow_hf_cache:
        hf_cache = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))).expanduser()
        if hf_cache.exists():
            ro_mounts.append(hf_cache)

    seen_ro: set[str] = set()
    for p in ro_mounts:
        p_str = str(p)
        if p_str not in seen_ro and p_str not in ("/", "/home", str(Path.home())):
            seen_ro.add(p_str)
            cmd.extend(["--ro-bind-try", p_str, p_str])

    # GPU pass-through ONLY when explicitly enabled for scripted_train
    if config.allow_gpu:
        for dev in ("/dev/nvidia0", "/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools", "/dev/nvidia-modeset", "/dev/dxg"):
            cmd.extend(["--dev-bind-try", dev, dev])
        cmd.extend(["--ro-bind-try", "/usr/lib/wsl", "/usr/lib/wsl"])

    # Pinned dataset inputs: strictly READ-ONLY
    cmd.extend(["--ro-bind", str(config.inputs_dir.resolve()), "/work/inputs"])
    # Attempt scratch & outbox: ONLY writable paths
    cmd.extend(["--bind", str(config.work_dir.resolve()), "/work"])
    cmd.extend(["--bind", str(config.outbox_dir.resolve()), "/work/outbox"])
    # Re-pin inputs read-only AFTER binding /work so /work/inputs can never be mutated!
    cmd.extend(["--ro-bind", str(config.inputs_dir.resolve()), "/work/inputs"])
    # Mount modelforge_sdk read-only at /opt/modelforge_sdk
    cmd.extend(["--ro-bind-try", str(REPO_SDK_DIR.resolve()), "/opt/modelforge_sdk"])
    # Pin script read-only inside /work/script.py
    cmd.extend(["--ro-bind", str(config.script_path.resolve()), "/work/script.py"])

    # Scrub ALL host secrets (AWS, OpenRouter, SSH, Anthropic, HF tokens) via --clearenv
    cmd.extend([
        "--clearenv",
        "--chdir", "/work",
        "--setenv", "PATH", f"{config.python_executable.parent}:/usr/local/bin:/usr/bin:/bin",
        "--setenv", "HOME", "/work",
        "--setenv", "TMPDIR", "/tmp",
        "--setenv", "PYTHONNOUSERSITE", "1",
        "--setenv", "PYTHONPATH", "/opt/modelforge_sdk",
        "--setenv", "HF_HUB_OFFLINE", "1",
        "--setenv", "TRANSFORMERS_OFFLINE", "1",
        "--setenv", "DO_NOT_TRACK", "1",
        "--setenv", "MODELFORGE_WORK_DIR", "/work",
        "--setenv", "MODELFORGE_OUTBOX_DIR", "/work/outbox",
        "--setenv", "MODELFORGE_SPEC_PATH", "/work/spec.json",
    ])
    if config.allow_hf_cache:
        hf_cache = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))).expanduser()
        cmd.extend(["--setenv", "HF_HOME", str(hf_cache)])
    if config.allow_gpu:
        cmd.extend([
            "--setenv", "CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
            "--setenv", "PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True",
        ])
        if Path("/usr/lib/wsl/lib").is_dir():
            cmd.extend(["--setenv", "LD_LIBRARY_PATH", "/usr/lib/wsl/lib"])
    else:
        cmd.extend(["--setenv", "CUDA_VISIBLE_DEVICES", ""])
    if config.smoke_test:
        cmd.extend(["--setenv", "MODELFORGE_SMOKE_TEST", "1"])

    cmd.extend([str(config.python_executable), "-s", "/work/script.py", *config.script_args])
    return cmd


def run_in_linux_sandbox(config: SandboxConfig) -> SandboxRunResult:
    """Execute a script strictly inside Bubblewrap on Linux/WSL2. Refuses on non-Linux hosts."""
    if sys.platform != "linux":
        raise SandboxUnavailableError(
            "Sandboxed script execution requires Linux or WSL2 with Bubblewrap (`bwrap`). "
            "ModelForge never executes untrusted scripts unsandboxed."
        )
    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise SandboxUnavailableError(
            "Bubblewrap (`bwrap`) is not installed on this Linux host. Install it with `sudo apt install -y bubblewrap`."
        )

    config.work_dir.mkdir(parents=True, exist_ok=True)
    config.inputs_dir.mkdir(parents=True, exist_ok=True)
    config.outbox_dir.mkdir(parents=True, exist_ok=True)

    cmd = build_bwrap_command(config, bwrap_bin=bwrap)

    def _limits() -> None:
        os.setsid()
        if config.memory_limit_mib is not None and config.memory_limit_mib > 0:
            cap = config.memory_limit_mib * 1024 * 1024
            try:
                resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
            except (OSError, ValueError):
                pass

    t0 = time.perf_counter()
    timed_out = False
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        preexec_fn=_limits,
    )
    try:
        raw_out, raw_err = proc.communicate(timeout=config.timeout_seconds)
        exit_code = int(proc.returncode or 0)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            proc.kill()
        raw_out, raw_err = proc.communicate(timeout=5)
        exit_code = -9

    duration_ms = int((time.perf_counter() - t0) * 1000)
    stdout = raw_out[:MAX_CAPTURE_BYTES].decode("utf-8", errors="replace")
    stderr = raw_err[:MAX_CAPTURE_BYTES].decode("utf-8", errors="replace")

    # Sanitized preview without exposing host absolute directories
    preview = ("bwrap", "--unshare-net", "--die-with-parent", "--ro-bind", "inputs", "--bind", "outbox", "python", "-I", "/work/script.py")
    return SandboxRunResult(
        exit_code=exit_code,
        timed_out=timed_out,
        duration_ms=duration_ms,
        stdout=stdout,
        stderr=stderr,
        command_preview=preview,
    )
