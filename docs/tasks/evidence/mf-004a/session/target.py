"""The parts of MF-004a's GPU session that run on the training machine, using only the standard library.

    python3 -I target.py COMMAND SESSION [ARGUMENT]

Every command reads or changes only the session folder, its controller, or that controller's workers. It
prints one JSON object. Raw training output never leaves the machine: `log` prints only its size and SHA-256.

    controller-start  start the controller described by SESSION/controller.json, and wait until it answers
    controller-kill   kill that controller with SIGKILL, as a crash would. Its workers keep running
    kill-group        kill an attempt's whole worker group, then wait until its processes and the GPU lock are gone
    log               the size and SHA-256 of an attempt's worker.log
    listening         the addresses the controller's port is listening on
    leftovers         processes whose command line names the session folder
    plan              rehearsal only: write the stand-in stages' plan.json
    release           rehearsal only: create a control file that lets a waiting stand-in stage continue
"""

import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def out(**values):
    print(json.dumps(values, sort_keys=True))


def processes():
    listing = subprocess.run(["ps", "-axo", "pid=,pgid=,command="], capture_output=True, text=True, check=True).stdout
    for line in listing.splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3:
            yield int(parts[0]), int(parts[1]), parts[2]


def attempt_processes(attempt):
    """An attempt's processes, found by its folder in their commands, as MF-006b's session did."""
    return [
        (pid, pgid, command) for pid, pgid, command in processes()
        if (f"/attempts/{attempt}" in command and "sft_supervisor" in command)
        or re.search(rf"(sft_stage|eval_stage|fake_stage)\.py .*/attempts/{attempt}$", command)
    ]


def held(path):
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return False
    try:
        fcntl.flock(descriptor, fcntl.LOCK_SH | fcntl.LOCK_NB)
        return False
    except BlockingIOError:
        return True
    finally:
        os.close(descriptor)


def controller_spec(session):
    return json.loads((session / "controller.json").read_text())


def controller_pid(session, spec):
    """The controller's process, checked by its command so that a reused process ID is never signalled."""
    pidfile = session / "controller.pid"
    if not pidfile.exists():
        return None
    pid = int(pidfile.read_text())
    for found, _, command in processes():
        if found == pid and "uvicorn" in command and f"--port {spec['port']}" in command:
            return pid
    return None


def answers(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=2) as response:
            return response.status == 200
    except OSError:
        return False


def controller_start(session):
    spec = controller_spec(session)
    if controller_pid(session, spec) is not None or answers(spec["port"]):
        raise SystemExit("A controller is already running on the session's port.")
    log = open(session / "controller.log", "ab")
    process = subprocess.Popen(
        spec["argv"], cwd=spec["cwd"], env={**os.environ, **spec["env"]}, stdin=subprocess.DEVNULL,
        stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
    )
    (session / "controller.pid").write_text(str(process.pid))
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise SystemExit(f"The controller exited with {process.returncode}. See controller.log.")
        if answers(spec["port"]):
            out(pid=process.pid, started=True)
            return
        time.sleep(0.2)
    raise SystemExit("The controller didn't answer within 120 seconds.")


def controller_kill(session):
    spec = controller_spec(session)
    pid = controller_pid(session, spec)
    if pid is None:
        raise SystemExit("The session's controller isn't running.")
    os.kill(pid, signal.SIGKILL)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and any(found == pid for found, _, _ in processes()):
        time.sleep(0.05)
    (session / "controller.pid").unlink()
    out(pid=pid, killed=True, answers=answers(spec["port"]))


def kill_group(session, attempt):
    found = attempt_processes(attempt)
    leaders = [pid for pid, pgid, command in found if pid == pgid and "sft_supervisor" in command]
    if len(leaders) != 1:
        raise SystemExit(f"Expected one supervisor for {attempt}, found {len(leaders)}.")
    leader = leaders[0]
    groups = sorted({pgid for _, pgid, _ in found})
    os.killpg(leader, signal.SIGKILL)
    lock = session / "state" / "modelforge" / "gpu-0.lock"
    started, last_held = time.monotonic(), None
    while time.monotonic() - started < 30:
        alive, locked = attempt_processes(attempt), held(lock)
        if locked:
            last_held = time.monotonic() - started
        if not alive and not locked:
            break
        time.sleep(0.02)
    out(leader=leader, groups=groups, processes=len(found), stopped_seconds=round(time.monotonic() - started, 3),
        remaining=len(attempt_processes(attempt)), gpu_lock_held=held(lock), last_held_seconds=last_held)


def log(session, attempt):
    path = session / "data" / "attempts" / attempt / "worker.log"
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    out(size=path.stat().st_size, sha256=digest)


def listening(session):
    port = controller_spec(session)["port"]
    if shutil.which("ss"):
        lines = subprocess.run(["ss", "-ltnH"], capture_output=True, text=True, check=True).stdout.splitlines()
        addresses = sorted({line.split()[3] for line in lines if line.split()[3].rsplit(":", 1)[-1] == str(port)})
    else:
        lines = subprocess.run(["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN"], capture_output=True, text=True).stdout
        addresses = sorted({line.split()[8] for line in lines.splitlines()[1:]})
    out(port=port, addresses=addresses)


def leftovers(session):
    marker, me = str(session), os.getpid()
    found = [command[:120] for pid, _, command in processes() if marker in command and pid != me and "target.py" not in command]
    out(processes=found)


def plan(session, text):
    control = session / "control"
    if not control.is_dir():
        raise SystemExit("Only a rehearsal has stand-in stages.")
    (control / "plan.json").write_text(json.dumps(json.loads(text)))
    (control / "continue").unlink(missing_ok=True)
    (control / "step.waiting").unlink(missing_ok=True)
    out(written=True)


def release(session, name):
    control = session / "control"
    if not control.is_dir() or not re.fullmatch(r"[a-z]+", name):
        raise SystemExit("Only a rehearsal has stand-in stages to release.")
    (control / name).touch()
    out(released=name)


def main():
    command, session = sys.argv[1], Path(os.path.abspath(os.path.expanduser(sys.argv[2])))
    if not (session / "controller.json").is_file():
        raise SystemExit(f"{session} isn't a session folder.")
    match command:
        case "controller-start": controller_start(session)
        case "controller-kill": controller_kill(session)
        case "kill-group": kill_group(session, sys.argv[3])
        case "log": log(session, sys.argv[3])
        case "listening": listening(session)
        case "leftovers": leftovers(session)
        case "plan": plan(session, sys.argv[3])
        case "release": release(session, sys.argv[3])
        case _: raise SystemExit(f"Unknown command: {command}")


if __name__ == "__main__":
    main()
