"""Operator commands for the local workbench and SSH worker enrollment.

`check` reports what stops the controller or training from working, and how to fix each problem.
It never imports torch, creates folders, or opens the data directory. `start` runs the same checks,
then serves the browser app and API in the foreground. Both listen on 127.0.0.1 only, because
the controller's request checks aren't authentication.
"""

import argparse
import errno
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, TextIO

from .api import build_local_app
from .compute_inventory import COMFORTABLE_TRAINING_BYTES, GIB, MIN_FREE_BYTES
from .local_attempt_host import worker_environment
from .local_recipes import load_recipe_catalog
from .runtime_launch import APPLY_CONFIG_ENV, DESCRIPTOR_PIN_ENV, RuntimeConfigError, read_runtime_config
from .sft_jobs import load_training_setup
from .ssh_enrollment import EnrollmentError, enroll_ssh_worker
from .ssh_grant_cli import add_commands as add_worker_grant_commands, run_command as run_worker_grant_command
from .ssh_worker import SshIdentityError, SshProtocolError, SshTimedOut, SshWorkerConfig, SshWorkerError
from .worker_preflight import STAGE_FILE, _runtime_id, check_host


HOST = "127.0.0.1"
DEFAULT_PORT = 8000
# Source checkouts keep the browser build and the training runtime next to the package.
REPO_ROOT = Path(__file__).resolve().parents[2]
# Shared with the Settings page's inventory, so `check` and the browser agree on the thresholds.
# Below the minimum, imports and runs can't be stored. Training needs about 20 GiB for checkpoints and models.
_CONTROLLER_ONLY = "The controller still starts, and CPU test runs work."

Status = Literal["ok", "warn", "fail", "info"]


@dataclass(frozen=True)
class Finding:
    status: Status
    message: str
    fix: str | None = None


@dataclass
class Report:
    controller: list[Finding] = field(default_factory=list)
    training: list[Finding] = field(default_factory=list)
    # Whether the user asked for training with --runtime or MODELFORGE_SFT_RUNTIME.
    training_requested: bool = False
    # Set only if the runtime folder is complete enough for the controller to load.
    runtime: Path | None = None
    recipes: tuple[str, ...] = ()

    @property
    def controller_ready(self) -> bool:
        return all(finding.status != "fail" for finding in self.controller)

    @property
    def training_ready(self) -> bool:
        return self.runtime is not None and all(finding.status != "fail" for finding in self.training)


@dataclass(frozen=True)
class Settings:
    port: int
    data_dir: Path
    runtime: Path | None
    runtime_source: str
    web_dist: Path | None


def _port(text: str) -> int:
    try:
        port = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} isn't a port number. Use a number from 1 to 65535.") from None
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError(f"{port} isn't a port number. Use a number from 1 to 65535.")
    return port


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="modelforge", description="Check and start the local ModelForge workbench or enroll an SSH worker.",
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="{check,start,worker,recipe,mcp,agent}")
    summaries = {
        "check": "Report what is missing and how to fix it. Changes nothing.",
        "start": "Check, then serve the app in the foreground. Press Ctrl+C to stop.",
    }
    for name, summary in summaries.items():
        command = commands.add_parser(
            name, help=summary, description=summary + " The controller listens on 127.0.0.1 only.",
        )
        command.add_argument("--port", type=_port, default=DEFAULT_PORT, help=f"Port on 127.0.0.1. Default: {DEFAULT_PORT}.")
        command.add_argument(
            "--data-dir", metavar="DIR",
            help="Where datasets, runs and artifacts are stored. Default: MODELFORGE_DATA_DIR, then ~/.modelforge.",
        )
        command.add_argument(
            "--runtime", metavar="DIR",
            help="A training runtime folder, such as runtimes/unsloth. Default: MODELFORGE_SFT_RUNTIME. "
                 "Without one, use a verified active managed release if enabled, or CPU test runs only.",
        )
    worker = commands.add_parser("worker", help="Manage SSH worker enrollment and exact run permissions.")
    worker_commands = worker.add_subparsers(dest="worker_command", required=True)
    enroll = worker_commands.add_parser("enroll", help="Verify and save a pre-pinned SSH worker.", allow_abbrev=False)
    enroll.add_argument("--host", required=True, help="SSH hostname, IPv4 address, or unbracketed IPv6 address.")
    enroll.add_argument("--port", default="22", help="SSH port. Default: 22.")
    enroll.add_argument("--user", required=True, help="SSH login name.")
    enroll.add_argument("--host-id", required=True, help="Expected ID from the worker's agent configuration.")
    enroll.add_argument("--known-hosts", required=True, metavar="FILE",
                        help="Absolute path to a file containing one preverified known_hosts entry.")
    enroll.add_argument("--identity-file", required=True, metavar="FILE",
                        help="Absolute path to the dedicated, private SSH client key.")
    enroll.add_argument("--data-dir", metavar="DIR",
                        help="Profile store root. Default: MODELFORGE_DATA_DIR, then ~/.modelforge.")
    add_worker_grant_commands(worker_commands)
    recipe = commands.add_parser("recipe", help="Add, test, and list local Hugging Face recipes.")
    recipe_commands = recipe.add_subparsers(dest="recipe_action", required=True)
    for action in ("add", "verify", "setup", "list"):
        command = recipe_commands.add_parser(action)
        if action != "list":
            command.add_argument("subject", metavar="OWNER/MODEL" if action in ("add", "setup") else "RECIPE_ID")
            command.add_argument("--use-hf-token", action="store_true",
                                 help="Use your existing Hugging Face token for this command only.")
        if action in ("add", "setup"):
            command.add_argument("--revision", help="Full commit ID, otherwise pin the current Hub revision.")
        if action in ("verify", "setup"):
            command.add_argument("--timeout", type=int, default=1200,
                                 help="Seconds allowed for the GPU smoke attempt (default: 1200).")
        command.add_argument("--data-dir", help="Private catalog root. Defaults to MODELFORGE_DATA_DIR or ~/.modelforge.")
        command.add_argument("--runtime", help="Installed runtime directory. Defaults to MODELFORGE_SFT_RUNTIME.")
    mcp_cmd = commands.add_parser("mcp", help="Run the ModelForge MCP server over stdio for local coding agents.")
    mcp_cmd.add_argument("--data-dir", metavar="DIR", help="Data folder root. Default: MODELFORGE_DATA_DIR, then ~/.modelforge.")
    mcp_cmd.add_argument("--runtime", metavar="DIR", help="Optional installed training runtime directory.")
    agent_cmd = commands.add_parser("agent", help="Connect external coding agents (Claude Code, Codex, Gemini, Cursor) via MCP.")
    agent_sub = agent_cmd.add_subparsers(dest="agent_action", required=True)
    connect_cmd = agent_sub.add_parser("connect", help="Print compliant MCP setup commands and config snippets.")
    connect_cmd.add_argument("client", choices=("claude", "codex", "gemini", "cursor"))
    connect_cmd.add_argument("--data-dir", metavar="DIR", help="Optional custom data folder to pin in the MCP command.")
    connect_cmd.add_argument("--json", action="store_true", help="Print machine-readable JSON guide.")
    return parser


def _recipe_command(options: argparse.Namespace, environ: Mapping[str, str], out: TextIO, err: TextIO) -> int:
    configured = options.runtime or environ.get("MODELFORGE_SFT_RUNTIME")
    if not configured:
        print("Choose an installed Unsloth runtime with --runtime or MODELFORGE_SFT_RUNTIME.", file=err)
        return 1
    runtime = Path(configured).expanduser().absolute()
    data_dir = _data_directory(options.data_dir, environ)
    action = options.recipe_action
    if action == "list":
        recipes, warnings = load_recipe_catalog(runtime, data_dir)
        for warning in warnings:
            print(warning, file=err)
        for recipe in recipes.values():
            if recipe.recipe_id.startswith("local-hf-"):
                state = "works on this machine (worker checked again at preflight)" if recipe.status == "verified" else "untested"
                print(f"{recipe.recipe_id}: {state} ({recipe.base_model.repo_id}@{recipe.base_model.revision})", file=out)
        return 0
    python = runtime / ".venv" / "bin" / "python"
    if not python.is_file() or not (runtime / STAGE_FILE).is_file():
        print("Install the selected Unsloth runtime with uv sync --locked before adding or testing recipes.", file=err)
        return 1
    args = [str(python), "-P", "-m", "modelforge.local_recipes", action, options.subject,
            "--runtime", str(runtime), "--data-dir", str(data_dir)]
    env = worker_environment()
    if options.use_hf_token:
        args.append("--use-hf-token")
        for field in ("HF_TOKEN_PATH", "HF_TOKEN"):
            if field in environ:
                env[field] = environ[field]
    if action in ("add", "setup") and options.revision:
        args.extend(("--revision", options.revision))
    if action in ("verify", "setup"):
        if not 15 <= options.timeout <= 10800:
            print("Choose a smoke test timeout from 15 to 10800 seconds.", file=err)
            return 1
        args.extend(("--timeout", str(options.timeout)))
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        if environ.get(key) in ("1", "ON", "YES", "TRUE"):
            env[key] = "1"
    try:
        if out is sys.stdout and err is sys.stderr:
            return subprocess.run(args, env=env).returncode
        result = subprocess.run(args, env=env, capture_output=True, text=True)
        print(result.stdout, end="", file=out)
        print(result.stderr, end="", file=err)
        return result.returncode
    except (OSError, KeyboardInterrupt):
        print("The recipe operation could not run or was cancelled.", file=err)
        return 1


def _data_directory(option: str | None, environ: Mapping[str, str]) -> Path:
    data = option or environ.get("MODELFORGE_DATA_DIR")
    data_dir = Path(data).expanduser() if data else Path.home() / ".modelforge"
    return data_dir.absolute()


def _settings(options: argparse.Namespace, environ: Mapping[str, str]) -> Settings:
    if options.runtime:
        runtime, source = Path(options.runtime), "--runtime"
    elif environ.get("MODELFORGE_SFT_RUNTIME"):
        runtime, source = Path(environ["MODELFORGE_SFT_RUNTIME"]), "MODELFORGE_SFT_RUNTIME"
    else:
        runtime, source = None, ""
    if configured := environ.get("MODELFORGE_WEB_DIST"):
        web_dist = Path(configured).expanduser()
    elif (REPO_ROOT / "pyproject.toml").is_file() and (REPO_ROOT / "apps" / "web").is_dir():
        web_dist = REPO_ROOT / "apps" / "web" / "dist"
    else:
        web_dist = None
    return Settings(
        port=options.port, data_dir=_data_directory(options.data_dir, environ),
        runtime=Path(os.path.abspath(runtime.expanduser())) if runtime else None,
        runtime_source=source, web_dist=web_dist,
    )


def _enroll(options: argparse.Namespace, environ: Mapping[str, str], out: TextIO, err: TextIO) -> int:
    try:
        try:
            port = int(options.port)
        except ValueError:
            raise EnrollmentError("Use an SSH port number from 1 to 65535") from None
        try:
            config = SshWorkerConfig(
                host=options.host, port=port, user=options.user, host_id=options.host_id,
                known_hosts=Path(options.known_hosts), identity_file=Path(options.identity_file),
            )
        except ValueError as error:
            raise EnrollmentError(str(error)) from None
        try:
            data_dir = _data_directory(options.data_dir, environ)
        except (OSError, RuntimeError):
            raise EnrollmentError("Could not determine the data directory") from None
        enroll_ssh_worker(config, data_dir)
    except EnrollmentError as error:
        message = str(error)
    except SshIdentityError:
        message = "SSH worker agent did not match the expected ID"
    except SshProtocolError:
        message = "SSH worker returned an invalid or incompatible handshake"
    except SshTimedOut:
        message = "SSH worker verification timed out"
    except SshWorkerError:
        message = "SSH worker verification failed. Check the host pin, client key, and worker agent setup"
    else:
        print("SSH worker verified and enrolled.", file=out)
        return 0
    print(f"SSH enrollment failed. {message}.", file=err)
    return 1


# ==================== Controller checks ====================


def _gib(size: int) -> str:
    return f"{size / GIB:.1f} GiB"


def _browser_build(web_dist: Path | None) -> Finding:
    if web_dist is not None and (web_dist / "index.html").is_file():
        return Finding("ok", f"Browser build: {web_dist}")
    where = f" (looked in {web_dist})" if web_dist is not None else ""
    return Finding(
        "fail", f"The browser build is missing{where}.",
        "Install the Node.js release in .node-version, then run `npm --prefix apps/web ci` and "
        "`npm --prefix apps/web run build` from the repository root. Or set MODELFORGE_WEB_DIST to a built folder.",
    )


def _port_problem(port: int) -> Finding | None:
    """Try to bind the port on the loopback address the controller will use, then let go of it."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        if os.name != "nt":
            # Match the server: a port in TIME_WAIT after a restart is still usable.
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((HOST, port))
        except OSError as error:
            if error.errno == errno.EADDRINUSE or getattr(error, "winerror", None) == 10048:
                find = f"`lsof -i :{port}`" if os.name != "nt" else f"`netstat -ano | findstr :{port}`"
                return Finding(
                    "fail", f"Port {port} is already in use.",
                    f"Choose another with `--port`, or stop the program using it. Find it with {find}.",
                )
            if error.errno == errno.EACCES:
                return Finding(
                    "fail", f"This account can't listen on port {port}.", "Choose a port above 1023 with `--port`.",
                )
            return Finding(
                "fail", f"Port {port} can't be used ({error.strerror or type(error).__name__}).",
                "Choose another with `--port`.",
            )
    return None


def _existing_ancestor(path: Path) -> Path:
    while not path.exists() and path.parent != path:
        path = path.parent
    return path


def _on_windows_drive(path: Path) -> bool:
    parts = path.parts
    return sys.platform == "linux" and len(parts) >= 3 and parts[1] == "mnt" and re.fullmatch(r"[A-Za-z]", parts[2]) is not None


def _data_dir_findings(data_dir: Path, training_requested: bool) -> list[Finding]:
    """Look at the data folder without creating or opening anything in it."""
    findings = []
    where = _existing_ancestor(data_dir)
    if not where.is_dir():
        return [Finding(
            "fail", f"{where} isn't a folder, so ModelForge can't store data in {data_dir}.",
            "Choose another folder with `--data-dir`.",
        )]
    if not os.access(where, os.W_OK | os.X_OK):
        return [Finding(
            "fail", f"ModelForge can't write to {where}, which holds the data folder {data_dir}.",
            "Fix the folder's permissions, or choose another with `--data-dir`.",
        )]
    note = "" if where == data_dir else " (it will be created)"
    findings.append(Finding("ok", f"Data folder: {data_dir}{note}"))
    if _on_windows_drive(data_dir):
        findings.append(Finding(
            "warn", f"{data_dir} is on a Windows drive. ModelForge needs hard links and file locks, which these drives may not support.",
            "Use a folder in the Linux file system, such as the default ~/.modelforge.",
        ))
    try:
        free = shutil.disk_usage(where).free
    except OSError as error:
        findings.append(Finding("warn", f"Free space on {where} couldn't be measured ({type(error).__name__})."))
        return findings
    if free < MIN_FREE_BYTES:
        findings.append(Finding(
            "fail", f"Only {_gib(free)} of free space is left where the data folder is stored. ModelForge needs at least {_gib(MIN_FREE_BYTES)}.",
            "Free up space, or choose another folder with `--data-dir`.",
        ))
    elif training_requested and free < COMFORTABLE_TRAINING_BYTES:
        findings.append(Finding(
            "warn",
            f"Only {_gib(free)} of free space is left where the data folder is stored. "
            f"Training checkpoints and model files need about {_gib(COMFORTABLE_TRAINING_BYTES)}.",
            f"Free up at least {_gib(COMFORTABLE_TRAINING_BYTES)}, or choose another folder with `--data-dir`.",
        ))
    else:
        findings.append(Finding("ok", f"Free space: {_gib(free)}"))
    return findings


# ==================== Training checks ====================

_RESTORE = "Restore it with `git restore runtimes/unsloth/recipes`, or use the runtimes folder from your ModelForge checkout."


def _runtime_findings(settings: Settings, report: Report) -> None:
    """The problems that `load_training_setup` would stop on, each with its fix. These are controller problems."""
    runtime, source = settings.runtime, settings.runtime_source
    assert runtime is not None
    problems = report.controller
    stage, lock = runtime / STAGE_FILE, runtime / "uv.lock"
    if not stage.is_file() or not lock.is_file():
        problems.append(Finding(
            "fail", f"{runtime} isn't a ModelForge training runtime.",
            f"Check {source}. In a source checkout, the runtime is `runtimes/unsloth`.",
        ))
        return
    if not (runtime / ".venv" / "bin" / "python").is_file():
        if sys.platform != "linux" or platform.machine() != "x86_64":
            problems.append(Finding(
                "fail", "The training runtime only installs on Linux x86_64. On Windows, use WSL2.",
                f"Start without {source} to run CPU test runs here, or run ModelForge on Linux or in WSL2.",
            ))
        else:
            problems.append(Finding(
                "fail", "The training runtime isn't installed.", f"Run `(cd {runtime} && uv sync --locked)`.",
            ))
        return
    recipes, warnings = load_recipe_catalog(runtime, settings.data_dir)
    for warning in warnings:
        problems.append(Finding("warn" if recipes and not warning.startswith("More than one") else "fail", warning, _RESTORE))
    if not recipes:
        if not warnings:
            problems.append(Finding("fail", f"{runtime} has no training recipes.", _RESTORE))
        return
    report.runtime, report.recipes = runtime, tuple(recipes)
    problems.append(Finding("ok", f"Training runtime: {runtime}"))
    problems.append(Finding("ok", f"Recipes: {len(recipes)} ({', '.join(recipes)})"))

    # The same ID the worker computes after torch loads, using the locked version of unsloth.
    try:
        locked = tomllib.loads(lock.read_text(encoding="utf-8"))["package"]
        unsloth = next((package.get("version") for package in locked if package["name"] == "unsloth"), None)
    except (OSError, ValueError, KeyError, TypeError):
        report.training.append(Finding("fail", f"{lock} can't be read.", "Restore it with `git restore runtimes/unsloth/uv.lock`."))
        return
    actual = _runtime_id(lock.read_bytes(), unsloth)
    for recipe in recipes.values():
        if recipe.runtime_id != actual and not recipe.recipe_id.startswith("local-hf-"):
            report.training.append(Finding(
                "fail", f"Recipe {recipe.recipe_id} needs runtime {recipe.runtime_id}, but this runtime's lockfile gives {actual}.",
                "Use the recipes and the runtime from the same ModelForge version.",
            ))


def _host_findings(report: Report) -> None:
    for issue in check_host():
        # An unconfigured runtime isn't a failure, but the reader should still learn what this machine lacks.
        report.training.append(Finding("fail" if report.training_requested else "info", issue.message))


# ==================== Running the commands ====================


def diagnose(settings: Settings) -> Report:
    training_requested = settings.runtime is not None
    report = Report(training_requested=training_requested)
    report.controller.append(_browser_build(settings.web_dist))
    if (port := _port_problem(settings.port)) is None:
        report.controller.append(Finding("ok", f"Port {settings.port} is free on {HOST}"))
    else:
        report.controller.append(port)
    report.controller.extend(_data_dir_findings(settings.data_dir, training_requested))
    if training_requested:
        _runtime_findings(settings, report)
    _host_findings(report)
    return report


def _show(finding: Finding, out: TextIO) -> None:
    label = {"ok": "ok", "warn": "warn", "fail": "FAIL", "info": "info"}[finding.status]
    print(f"  {label:<5} {finding.message}", file=out)
    if finding.fix:
        print(f"        Fix: {finding.fix}", file=out)


def _print_report(report: Report, out: TextIO, *, only_problems: bool) -> None:
    def shown(findings: Sequence[Finding]) -> list[Finding]:
        return [finding for finding in findings if finding.status != "ok"] if only_problems else list(findings)

    if shown(report.controller):
        print("Controller", file=out)
        for finding in shown(report.controller):
            _show(finding, out)
    # `start` hasn't bound the port or taken the data folder's lock yet, so passing checks isn't being ready.
    passed = "checks passed" if only_problems else "ready"
    print(f"Controller: {passed if report.controller_ready else 'not ready. Fix the problems above, then run this again'}", file=out)
    print(file=out)
    if shown(report.training):
        print("Training (reported separately)", file=out)
        for finding in shown(report.training):
            _show(finding, out)
    if not report.training_requested:
        print(
            "Training: not configured. Only CPU test runs work. To enable it, run "
            "`(cd runtimes/unsloth && uv sync --locked)` on Linux with an NVIDIA GPU, then add "
            "`--runtime runtimes/unsloth`.", file=out,
        )
    elif report.runtime is None:
        print("Training: not ready. Fix the training runtime problem above.", file=out)
    elif not report.training_ready:
        print(f"Training: not ready. {_CONTROLLER_ONLY} Fix the problems above to train.", file=out)
    else:
        print(
            f"Training: host checks passed ({', '.join(report.recipes)}). "
            "The GPU, driver version and model download are checked when a run starts.", file=out,
        )


def _serve(app: Any, *, host: str, port: int, on_ready: Callable[[], None]) -> int:
    """Run Uvicorn and call `on_ready` only after it has taken the lock and bound the port.

    Uvicorn runs the app's startup, which takes the data folder's lock, and then binds the port.
    Either can fail, so only the end of its own startup shows that the controller is serving.
    Returns the exit code: 0 after a normal stop, and nonzero if the server never started.
    """
    import uvicorn

    class Server(uvicorn.Server):
        async def startup(self, sockets: Any = None) -> None:
            await super().startup(sockets)
            if self.started and not self.should_exit:
                on_ready()

    server = Server(uvicorn.Config(app, host=host, port=port))
    try:
        server.run()
    except SystemExit as error:
        # Uvicorn exits this way if it can't bind the port.
        return error.code if isinstance(error.code, int) and error.code else 1
    # A failed app startup, such as a data folder another controller holds, ends without an exception.
    return 0 if server.started else 1


def main(
    argv: Sequence[str] | None = None, *, environ: Mapping[str, str] | None = None, stdout: TextIO | None = None,
    serve: Callable[..., int | None] = _serve, stderr: TextIO | None = None,
) -> int:
    options = _parser().parse_args(argv)
    environ = os.environ if environ is None else environ
    out = sys.stdout if stdout is None else stdout
    if options.command == "worker":
        err = sys.stderr if stderr is None else stderr
        if options.worker_command == "enroll":
            return _enroll(options, environ, out, err)
        return run_worker_grant_command(options, _data_directory(getattr(options, "data_dir", None), environ), out, err)
    if options.command == "recipe":
        return _recipe_command(options, environ, out, sys.stderr if stderr is None else stderr)
    if options.command == "mcp":
        from .mcp_server import ModelForgeMcpServer
        data_dir = _data_directory(options.data_dir, environ)
        configured_rt = options.runtime or environ.get("MODELFORGE_SFT_RUNTIME")
        runtime_dir = Path(configured_rt).expanduser().absolute() if configured_rt else None
        server = ModelForgeMcpServer(data_dir, runtime_dir=runtime_dir)
        return server.serve_stdio()
    if options.command == "agent":
        from .agent_connect import build_mcp_client_guide
        custom_dir = Path(options.data_dir).expanduser().absolute() if options.data_dir else None
        guide = build_mcp_client_guide(options.client, data_dir=custom_dir)
        if options.json:
            print(guide.model_dump_json(indent=2), file=out)
        else:
            print(f"{guide.display_name}", file=out)
            print(f"CLI command:\n  {guide.cli_command}\n", file=out)
            print(f"Config ({guide.config_path_hint}):\n{guide.config_snippet}\n", file=out)
            print(f"Note: {guide.notes}", file=out)
        return 0
    settings = _settings(options, environ)
    is_start = options.command == "start"
    use_managed = settings.runtime is None
    try:
        installer = read_runtime_config(environ, settings.data_dir)
        active = installer.active_runtime() if installer and use_managed else None
    except RuntimeConfigError as error:
        print(f"Runtime installer configuration: {error}", file=out)
        print(f"To turn managed runtime Apply off, unset {APPLY_CONFIG_ENV} and {DESCRIPTOR_PIN_ENV}.", file=out)
        if is_start:
            print("ModelForge did not start.", file=out)
        return 1
    if active is not None:
        settings = replace(settings, runtime=active.path, runtime_source="the pinned managed release")
    report = diagnose(settings)
    if installer is not None:
        report.controller.append(Finding("ok", "Browser Apply: operator-pinned Linux release configured; GPU verification is separate."))
    if not is_start:
        print("ModelForge check\n", file=out)
    _print_report(report, out, only_problems=is_start)
    if not report.controller_ready:
        if is_start:
            print("\nModelForge did not start.", file=out)
            if report.training_requested and report.runtime is None and settings.runtime_source == "MODELFORGE_SFT_RUNTIME":
                print(
                    "To start CPU-only instead, unset MODELFORGE_SFT_RUNTIME for this command. "
                    "See \"Start without training\" in docs/development.md.", file=out,
                )
        return 1
    if not is_start:
        return 0

    try:
        setup = load_training_setup(report.runtime, data_dir=settings.data_dir) if report.runtime is not None else None
        apply = {"runtime_apply": installer.service(active, use_managed=use_managed)} if installer is not None else {}
        app = build_local_app(setup, data_dir=settings.data_dir, web_dist=settings.web_dist, **apply)
    except (RuntimeConfigError, OSError):
        print("ModelForge did not start. Check the runtime directory and private installer storage.", file=out)
        return 1
    url = f"http://{HOST}:{settings.port}"
    # This only says what is about to happen. The data folder's lock and the port are taken after it.
    print(
        f"\nStarting ModelForge in the foreground at {url}. Press Ctrl+C to stop it.\n"
        f"  Data folder: {settings.data_dir}\n"
        f"  Listening on {HOST} only.",
        file=out, flush=True,
    )

    def on_ready() -> None:
        print(f"\nModelForge is ready. Open the app at {url}", file=out, flush=True)

    try:
        code = serve(app, host=HOST, port=settings.port, on_ready=on_ready)
    except SystemExit as error:
        code = error.code if isinstance(error.code, int) else 1
    except KeyboardInterrupt:
        code = 0
    if code:
        print(
            "\nModelForge did not start. Fix the error above, then run this again. If the port is taken, "
            "use `--port`. If another controller holds the data folder, use another `--data-dir`.",
            file=out, flush=True,
        )
    return code or 0


if __name__ == "__main__":
    raise SystemExit(main())
