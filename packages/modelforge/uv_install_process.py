"""Bounded subprocess adapter for the fixed uv install plan of #69. Internal; nothing constructs it in production.

It satisfies the `InstallRunner` protocol of the install orchestrator by duck typing; the orchestrator doesn't import it. It has no
route, no UI and no activation. The orchestrator's `start` hands it a plan; this module runs exactly that plan or
refuses.

Rules it enforces:
- It runs only the tool it was built with. The plan must equal `installer_plan(uv, <root>/runs/<job_id>)` exactly:
  same argv, same environment, same paths. The child gets that environment alone (nothing from this process), no shell,
  no stdin, no output capture (so no log can hold credentials or private data), and the job's own `home` as its
  working directory.
- Each job starts at most once, ever: a private marker is created before the process, so a restart can't relaunch.
- The child leads its own session and process group and has a time limit. At the limit, and on `stop`, the group is
  killed while this object still holds the unreaped leader, so the group ID can't have been reused.
- Only a process this object started and has not yet collected is ever signalled. No process ID is saved or read back.
  After a restart a job with a start marker and no recorded exit is `unknown` (never `absent`, never signalled), so the
  orchestrator keeps it running for a human. An exit this object observed is recorded and reported as `exited`.
"""

import json
import os
import signal
import stat
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from modelforge.install_job_journal import CONFIRMATION_ID
from modelforge.install_runner import RunnerStatus
from modelforge.release_bundle import InstallerPlan, installer_plan
from modelforge.worker_protocol import sync_directory, write_new

DEFAULT_TIMEOUT_SECONDS = 3600.0
STOP_GRACE_SECONDS = 5.0
RECORDS = "uv-process"


class ProcessRefused(Exception):
    """The plan, tool or root isn't exactly what this adapter runs. Nothing was started."""


@dataclass
class _Owned:
    process: subprocess.Popen
    timer: threading.Timer | None = None
    timed_out: bool = False


class UvInstallProcessRunner:
    def __init__(self, root: Path, uv: Path, *, timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
                 stop_grace_seconds: float = STOP_GRACE_SECONDS) -> None:
        root, uv = Path(root), Path(uv)
        if not root.is_absolute() or not uv.is_absolute():
            raise ProcessRefused("the root and the uv path must be absolute")
        if not (0 < timeout_seconds < float("inf")) or not (0 <= stop_grace_seconds < float("inf")):
            raise ProcessRefused("the time limit must be positive and finite")
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if root.is_symlink() or root.resolve(strict=True) != root:
            raise ProcessRefused("the root must be at its resolved path")
        info = root.stat()
        if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o077:
            raise ProcessRefused("the root must be private to this user")
        self.root, self.uv = root, uv
        self.timeout_seconds, self.stop_grace_seconds = timeout_seconds, stop_grace_seconds
        self._records = root / RECORDS
        self._records.mkdir(mode=0o700, exist_ok=True)
        self._owned: dict[str, _Owned] = {}
        self._lock = threading.RLock()

    # -- paths ------------------------------------------------------------------------------------------------
    def _check_id(self, job_id: object) -> str:
        if not isinstance(job_id, str) or not CONFIRMATION_ID.fullmatch(job_id):
            raise ProcessRefused("job ID must be 32 lowercase hex characters")
        return job_id

    def _started(self, job_id: str) -> Path:
        return self._records / f"{job_id}.started"

    def _exit(self, job_id: str) -> Path:
        return self._records / f"{job_id}.exit"

    def _job_root(self, job_id: str) -> Path:
        return self.root / "runs" / job_id

    # -- the protocol -----------------------------------------------------------------------------------------
    def start(self, job_id: str, plan: InstallerPlan) -> None:
        job_id = self._check_id(job_id)
        job_root = self._job_root(job_id)
        expected = installer_plan(self.uv, job_root)
        if plan != expected:
            raise ProcessRefused("the plan is not the fixed uv install plan for this job")
        uv_info = os.lstat(self.uv) if self.uv.exists() or self.uv.is_symlink() else None
        if uv_info is None or not stat.S_ISREG(uv_info.st_mode) or not os.access(self.uv, os.X_OK):
            raise ProcessRefused("the uv tool is not an executable regular file")  # a link is refused: the path is the tool
        if job_root.is_symlink() or not job_root.is_dir() or job_root.resolve(strict=True) != job_root:
            raise ProcessRefused("the job root must exist at its resolved path")
        home = Path(expected.env["HOME"])
        if home.is_symlink():
            raise ProcessRefused("the job's home is a link")
        home.mkdir(mode=0o700, exist_ok=True)
        with self._lock:
            try:
                write_new(self._started(job_id), b"started\n")  # before the process: a restart can never launch again
            except FileExistsError:
                raise ProcessRefused("this job already started once") from None
            sync_directory(self._records)
            process = subprocess.Popen(
                list(expected.argv), executable=str(self.uv), shell=False, env=dict(expected.env), cwd=home,
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                close_fds=True, start_new_session=True,
            )
            owned = _Owned(process)
            owned.timer = threading.Timer(self.timeout_seconds, self._expire, args=(job_id,))
            owned.timer.daemon = True
            self._owned[job_id] = owned
            owned.timer.start()

    def poll(self, job_id: str):
        job_id = self._check_id(job_id)
        with self._lock:
            owned = self._owned.get(job_id)
            if owned is None:
                return self._after_restart(job_id)
            return self._status(job_id, owned)

    def stop(self, job_id: str):
        job_id = self._check_id(job_id)
        with self._lock:
            owned = self._owned.get(job_id)
            if owned is None:
                return self._after_restart(job_id)  # nothing verified as ours: signal nothing
            process = owned.process
            if process.poll() is None:
                self._signal_group(process, signal.SIGTERM)
                try:
                    process.wait(timeout=self.stop_grace_seconds)
                except subprocess.TimeoutExpired:
                    pass
                if process.poll() is None:  # the leader is still unreaped here, so its group ID is still ours
                    self._signal_group(process, signal.SIGKILL)
                    try:
                        process.wait(timeout=self.stop_grace_seconds)
                    except subprocess.TimeoutExpired:
                        pass
            return self._status(job_id, owned)

    # -- internals --------------------------------------------------------------------------------------------
    def _status(self, job_id: str, owned: _Owned):
        code = owned.process.poll()
        if code is None:
            return RunnerStatus("running")
        if owned.timer is not None:
            owned.timer.cancel()
        self._record_exit(job_id, code, owned.timed_out)
        return RunnerStatus("exited", code)

    def _after_restart(self, job_id: str):
        try:
            recorded = json.loads(self._exit(job_id).read_text())
            code = recorded["exit_code"]
            if type(code) is int:
                return RunnerStatus("exited", code)
        except (OSError, ValueError, KeyError, TypeError):
            pass
        if self._started(job_id).exists() or self._exit(job_id).exists():
            return RunnerStatus("unknown")  # a launch happened and we hold no process: can't tell, signal nothing
        return RunnerStatus("absent")  # no marker is written after the process exists, so none was ever started

    def _record_exit(self, job_id: str, code: int, timed_out: bool) -> None:
        body = (json.dumps({"exit_code": code, "timed_out": timed_out}, sort_keys=True) + "\n").encode()
        try:
            write_new(self._exit(job_id), body)
            sync_directory(self._records)
        except FileExistsError:
            pass

    @staticmethod
    def _signal_group(process: subprocess.Popen, sig: int) -> None:
        try:
            os.killpg(process.pid, sig)  # only called while `process` is unreaped, so the group can't be someone else's
        except (ProcessLookupError, PermissionError):
            pass

    def _expire(self, job_id: str) -> None:
        with self._lock:
            owned = self._owned.get(job_id)
            if owned is None or owned.process.poll() is not None:
                return
            owned.timed_out = True
            self._signal_group(owned.process, signal.SIGKILL)
            try:
                owned.process.wait(timeout=self.stop_grace_seconds)
            except subprocess.TimeoutExpired:
                return
            self._status(job_id, owned)
