"""Linux-only fixture prototype for #69: durable, launch-bound exit evidence that exists only after the owned tree drained.

Test prototype, not production wiring: nothing imports it and it runs no uv, network, SSH or GPU. It uses private temp directories and
synthetic Python children that only block on a pipe. Nothing here signals a process, saves a PID or reads one back (a PID is only
reported over a pipe so the tests can witness exit with a pidfd opened while the child was alive).

Shape (the design in docs/tasks/compute-install-restart-design.md, reduced to what the probes proved):
- `start` (the controller side) creates `<id>.alive`, takes `flock(LOCK_EX)`, records the launch in `<id>.started` (random launch ID, lock
  file device and inode), spawns a detached supervisor with the descriptor, and closes its own copy.
- `supervise` becomes a child subreaper, runs a synthetic leader that orphans a descendant (new session, lock descriptor closed), and
  after the leader exits reaps with `waitpid(-1)` until ECHILD. Only then does it write `<id>.exit` once (job ID, launch ID, exit code,
  `drained`), and then it exits, which frees the lock. Evidence is written after the drain or not at all.
- `reconcile` uses files only, so a restarted controller can call it. `.exit` counts only if the lock is free and everything matches.

Fixture-only choices and limits:
- No time limit, stop request or escalation; the synthetic children end when the test closes a pipe. There is no real SIGKILL of the
  supervisor: loss is `os._exit(137)`, as in the subreaper probe. No PDEATHSIG, so a lost supervisor's leader would live on.
- A leader killed by a signal gets no evidence (exit codes only), so it stays unknown.
- Reconcile probes the lock with a short `LOCK_SH`; a concurrent exclusive taker could briefly see it as held. Nothing else takes it.
- The `.started` record and the lock inode are checked, but nothing proves the supervisor process is the one that was launched.
"""

import fcntl
import json
import os
import re
import secrets
import select
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from test_install_flock_probe import LINUX, WAIT, exit_state

HERE = os.path.dirname(os.path.abspath(__file__))
SCHEMA = 1
HEX32 = re.compile(r"^[0-9a-f]{32}$")
MAX_RECORD = 4096
STARTED_KEYS = {"schema", "job_id", "launch_id", "lock_dev", "lock_ino"}
EXIT_KEYS = {"schema", "job_id", "launch_id", "exit_code", "drained"}

# Synthetic children. The orphan closes no lock descriptor because it never receives it (the harder case for a lock-only design).
ORPHAN = "import os,sys; s,r=map(int,sys.argv[1:3]); os.write(s,f'orphan {os.getpid()}\\n'.encode()); os.read(r,1)"
LEADER = (
    "import os,subprocess,sys; s,r,code=map(int,sys.argv[1:4]); "
    "subprocess.Popen([sys.executable,'-I','-c',sys.argv[4],str(s),str(r)],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,"
    "stderr=subprocess.DEVNULL,pass_fds=(s,r),start_new_session=True); os._exit(code)"
)
ENTRY = "import sys; sys.path.insert(0, sys.argv[1]); import test_install_supervisor_prototype as p; p.supervise(*sys.argv[2:])"


def _acceptable(info: os.stat_result) -> bool:
    return (stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_uid == os.getuid()
            and not stat.S_IMODE(info.st_mode) & 0o077)


def _read_private(path: Path) -> bytes | None:
    """The file's bytes, or None unless it is a private, singly linked regular file of ours (a link is refused)."""
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError:
        return None
    with os.fdopen(descriptor, "rb") as stream:
        if not _acceptable(os.fstat(stream.fileno())):
            return None
        raw = stream.read(MAX_RECORD + 1)
    return raw if len(raw) <= MAX_RECORD else None


def _decode(raw: bytes | None, keys: set) -> dict | None:
    try:
        body = json.loads(raw) if raw is not None else None
    except ValueError:
        return None
    return body if isinstance(body, dict) and set(body) == keys and body["schema"] == SCHEMA else None


def _write_new(path: Path, body: dict) -> None:
    """Complete, synced, and never replacing (link into place); then sync the directory."""
    draft = path.with_name(f".{path.name}.{secrets.token_hex(8)}")
    descriptor = os.open(draft, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write((json.dumps(body, sort_keys=True) + "\n").encode())
            stream.flush()
            os.fsync(stream.fileno())
        os.link(draft, path, follow_symlinks=False)
    finally:
        os.unlink(draft)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


# -- controller side --------------------------------------------------------------------------------------------------
def start(records, job_id: str, passed: tuple, leader_exit: int, mode: str = "drain") -> str:
    """Create the lock and the launch record, spawn the detached supervisor, and drop this process's copy. Returns the launch ID."""
    records = Path(records)
    launch_id = secrets.token_hex(16)
    lock = os.open(records / f"{job_id}.alive", os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    fcntl.flock(lock, fcntl.LOCK_EX)  # never free between the record and the supervisor
    info = os.fstat(lock)
    _write_new(records / f"{job_id}.started", {"schema": SCHEMA, "job_id": job_id, "launch_id": launch_id,
                                                "lock_dev": info.st_dev, "lock_ino": info.st_ino})
    subprocess.Popen(
        [sys.executable, "-I", "-c", ENTRY, HERE, str(records), job_id, str(lock), mode, str(leader_exit), *map(str, passed)],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        pass_fds=(lock, *passed), start_new_session=True,
    )
    os.close(lock)
    return launch_id


# -- supervisor side --------------------------------------------------------------------------------------------------
def supervise(records, job_id, lockfd, mode, leader_exit, statfd, relfd) -> None:
    import ctypes

    records, lockfd, leader_exit, statfd, relfd = Path(records), int(lockfd), int(leader_exit), int(statfd), int(relfd)
    started = _decode(_read_private(records / f"{job_id}.started"), STARTED_KEYS)
    info = os.fstat(lockfd)
    if (started is None or started["job_id"] != job_id or not HEX32.fullmatch(str(started["launch_id"]))
            or (started["lock_dev"], started["lock_ino"]) != (info.st_dev, info.st_ino)):
        os._exit(2)  # not this launch's record or lock: start nothing, write nothing
    if ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        os._exit(3)
    leader = subprocess.Popen(
        [sys.executable, "-I", "-c", LEADER, str(statfd), str(relfd), str(leader_exit), ORPHAN],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        pass_fds=(statfd, relfd), start_new_session=True,
    )
    code = leader.wait()
    os.write(statfd, b"leader_exited\n")
    if mode == "lose":
        os._exit(137)  # stands in for losing the supervisor before the drain: no evidence
    reaped = 0
    while True:
        try:
            os.waitpid(-1, 0)
        except ChildProcessError:
            break  # ECHILD: nothing the subreaper owns is left
        reaped += 1
    os.write(statfd, f"drained {reaped}\n".encode())
    if code >= 0:
        _write_new(records / f"{job_id}.exit", {"schema": SCHEMA, "job_id": job_id, "launch_id": started["launch_id"],
                                                 "exit_code": code, "drained": True})
    os.write(statfd, b"recorded\n")
    # Exiting closes the lock descriptor, the last holder, so the lock frees only after the evidence is durable.


# -- after a restart: files only --------------------------------------------------------------------------------------
def reconcile(records, job_id: str) -> tuple:
    """(kind, exit_code). `exited` needs a free lock and a valid record for this job and launch; anything doubtful is `unknown`."""
    records = Path(records)
    started_path, exit_path, alive = (records / f"{job_id}.{kind}" for kind in ("started", "exit", "alive"))
    if not any(os.path.lexists(p) for p in (started_path, exit_path, alive)):
        return "absent", None
    started = _decode(_read_private(started_path), STARTED_KEYS)
    if (started is None or started["job_id"] != job_id or not HEX32.fullmatch(str(started["launch_id"]))
            or type(started["lock_dev"]) is not int or type(started["lock_ino"]) is not int):
        return "unknown", None
    try:
        lock = os.open(alive, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError:
        return "unknown", None
    try:
        info = os.fstat(lock)
        if not _acceptable(info) or (info.st_dev, info.st_ino) != (started["lock_dev"], started["lock_ino"]):
            return "unknown", None  # replaced or tampered lock file
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return "running", None  # even with an exit record: the writer hasn't finished
        except OSError:
            return "unknown", None
        fcntl.flock(lock, fcntl.LOCK_UN)
    finally:
        os.close(lock)
    done = _decode(_read_private(exit_path), EXIT_KEYS)  # read after the lock was seen free: the record is final
    if (done is None or done["job_id"] != job_id or done["launch_id"] != started["launch_id"]
            or type(done["exit_code"]) is not int or done["drained"] is not True):
        return "unknown", None
    return "exited", done["exit_code"]


# -- tests ------------------------------------------------------------------------------------------------------------
JOB, OTHER = "a" * 32, "b" * 32


class ReconcileTests(unittest.TestCase):
    """Record handling only; runs wherever flock does."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.records = Path(self._tmp.name) / "uv-process"
        self.records.mkdir(mode=0o700)
        self.launch = "c" * 32

    def plant(self, **exit_overrides):
        """A free lock, a matching launch record and a valid exit record, then apply overrides (None removes a key)."""
        alive = self.records / f"{JOB}.alive"
        alive.touch(mode=0o600)
        info = alive.stat()
        _write_new(self.records / f"{JOB}.started", {"schema": SCHEMA, "job_id": JOB, "launch_id": self.launch,
                                                      "lock_dev": info.st_dev, "lock_ino": info.st_ino})
        body = {"schema": SCHEMA, "job_id": JOB, "launch_id": self.launch, "exit_code": 0, "drained": True, **exit_overrides}
        _write_new(self.records / f"{JOB}.exit", {k: v for k, v in body.items() if v is not None})

    def test_no_records_is_absent_and_valid_evidence_is_exited(self):
        self.assertEqual(reconcile(self.records, JOB), ("absent", None))
        self.plant(exit_code=7)
        self.assertEqual(reconcile(self.records, JOB), ("exited", 7))

    def test_held_lock_is_running_even_with_an_exit_record(self):
        self.plant()
        holder = os.open(self.records / f"{JOB}.alive", os.O_RDWR)
        self.addCleanup(os.close, holder)
        fcntl.flock(holder, fcntl.LOCK_EX)
        self.assertEqual(reconcile(self.records, JOB), ("running", None))

    def test_lost_invalid_or_ambiguous_evidence_is_unknown(self):
        cases = {
            "other launch": dict(launch_id="d" * 32), "other job": dict(job_id=OTHER), "not drained": dict(drained=False),
            "drained missing": dict(drained=None), "bool exit code": dict(exit_code=True), "string exit code": dict(exit_code="0"),
            "float exit code": dict(exit_code=0.0), "null exit code": dict(exit_code=None), "wrong schema": dict(schema=2),
            "extra key": dict(extra=1),
        }
        for name, overrides in cases.items():
            with self.subTest(name):
                for path in self.records.iterdir():
                    path.unlink()
                self.plant(**overrides)
                self.assertEqual(reconcile(self.records, JOB), ("unknown", None))

    def test_damaged_files_are_unknown(self):
        def truncate(): (self.records / f"{JOB}.exit").write_bytes(b'{"schema": 1, "job_id"')
        def missing_exit(): (self.records / f"{JOB}.exit").unlink()
        def oversized(): (self.records / f"{JOB}.exit").write_bytes(b" " * (MAX_RECORD + 1))
        def group_readable(): os.chmod(self.records / f"{JOB}.exit", 0o640)
        def hard_linked(): os.link(self.records / f"{JOB}.exit", self.records / "second-name")
        def exit_symlink():
            target = self.records / "target"
            (self.records / f"{JOB}.exit").rename(target)
            os.symlink(target, self.records / f"{JOB}.exit")
        def lock_replaced():  # same name, new inode (the old file stays linked elsewhere so its inode number can't be reused)
            (self.records / f"{JOB}.alive").rename(self.records / "old-lock")
            (self.records / f"{JOB}.alive").touch(mode=0o600)
        def lock_deleted(): (self.records / f"{JOB}.alive").unlink()
        def lock_symlink():
            (self.records / f"{JOB}.alive").rename(self.records / "real-lock")
            os.symlink(self.records / "real-lock", self.records / f"{JOB}.alive")
        def started_corrupt(): (self.records / f"{JOB}.started").write_bytes(b"started\n")
        def started_other_job():
            path = self.records / f"{JOB}.started"
            body = json.loads(path.read_text())
            path.unlink()
            _write_new(path, {**body, "job_id": OTHER})
        def started_missing(): (self.records / f"{JOB}.started").unlink()

        damage = [truncate, missing_exit, oversized, group_readable, hard_linked, exit_symlink, lock_replaced, lock_deleted,
                  lock_symlink, started_corrupt, started_other_job, started_missing]
        for break_it in damage:
            with self.subTest(break_it.__name__):
                for path in self.records.iterdir():
                    path.unlink()
                self.plant()
                self.assertEqual(reconcile(self.records, JOB), ("exited", 0))
                break_it()
                self.assertEqual(reconcile(self.records, JOB), ("unknown", None))

    def test_this_file_never_signals_or_saves_a_pid(self):
        source = Path(__file__).read_text()
        for forbidden in ("os." + "kill", "kill" + "pg", "send_" + "signal", "." + "terminate(", "pid" + "file"):
            self.assertNotIn(forbidden, source, forbidden)


@unittest.skipUnless(LINUX and sys.platform.startswith("linux"), "needs Linux (subreaper, pidfd on kernel 5.3 or later)")
class SupervisorLifecycleTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.records = Path(self._tmp.name) / "uv-process"
        self.records.mkdir(mode=0o700)
        self.stat_r, self.stat_w = os.pipe()
        self.rel_r, self.rel_w = os.pipe()
        self.open = {self.stat_r, self.stat_w, self.rel_r, self.rel_w}
        self.witness, self.reports, self.buffer = None, [], b""
        self.addCleanup(self._cleanup)

    def _close(self, fd):
        if fd in self.open:
            self.open.discard(fd)
            os.close(fd)

    def _cleanup(self):
        self._close(self.rel_w)  # releases any blocked synthetic child; nothing is signalled
        deadline = time.monotonic() + WAIT
        while reconcile(self.records, JOB)[0] == "running" and time.monotonic() < deadline:
            time.sleep(0.05)
        if self.witness is not None:
            self.assertEqual(exit_state(self.witness, WAIT), "exited", "synthetic orphan did not exit")
            os.close(self.witness)
        for fd in list(self.open):
            self._close(fd)
        self._tmp.cleanup()

    def launch(self, leader_exit=0, mode="drain"):
        """Run the controller as its own short-lived process, so the supervisor outlives it and only files remain."""
        code = ("import sys; sys.path.insert(0, sys.argv[1]); import test_install_supervisor_prototype as p; "
                "p.start(sys.argv[2], sys.argv[3], (int(sys.argv[4]), int(sys.argv[5])), int(sys.argv[6]), sys.argv[7])")
        done = subprocess.run(
            [sys.executable, "-I", "-c", code, HERE, str(self.records), JOB, str(self.stat_w), str(self.rel_r), str(leader_exit), mode],
            stdin=subprocess.DEVNULL, capture_output=True, timeout=WAIT, pass_fds=(self.stat_w, self.rel_r),
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self._close(self.stat_w)
        self._close(self.rel_r)

    def wait_for(self, word):
        deadline = time.monotonic() + WAIT
        while not any(r.split()[0] == word for r in self.reports):
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([self.stat_r], [], [], left)[0]:
                self.fail(f"no {word!r} report (got {self.reports}); that is unknown, not success")
            chunk = os.read(self.stat_r, 4096)
            if not chunk:
                self.fail(f"status pipe closed before {word!r} (got {self.reports})")
            self.buffer += chunk
            while b"\n" in self.buffer:
                line, self.buffer = self.buffer.split(b"\n", 1)
                self.reports.append(line.decode())
        return next(r.split()[1:] for r in self.reports if r.split()[0] == word)

    def witness_orphan(self):
        (pid,) = self.wait_for("orphan")
        self.witness = os.pidfd_open(int(pid))  # opened while the orphan is blocked, so it is the right process
        return pid

    def settle(self):
        """Poll files only until the lock is free (the supervisor exited)."""
        deadline = time.monotonic() + WAIT
        while time.monotonic() < deadline:
            status = reconcile(self.records, JOB)
            if status[0] != "running":
                return status
            time.sleep(0.05)
        self.fail("still running")

    def test_exit_evidence_appears_only_after_the_orphan_drains(self):
        self.launch(leader_exit=0)
        self.witness_orphan()
        self.wait_for("leader_exited")
        # The leader is gone and the orphan lives, in another session, holding no lock descriptor.
        self.assertEqual(exit_state(self.witness, 0.2), "alive")
        self.assertEqual(reconcile(self.records, JOB), ("running", None))
        self.assertFalse(os.path.lexists(self.records / f"{JOB}.exit"))
        self._close(self.rel_w)  # the orphan ends
        self.wait_for("drained")
        self.wait_for("recorded")
        self.assertEqual(exit_state(self.witness, 0), "exited", "evidence must not exist before the orphan is gone")
        self.assertEqual(self.settle(), ("exited", 0))
        done = json.loads((self.records / f"{JOB}.exit").read_text())
        started = json.loads((self.records / f"{JOB}.started").read_text())
        self.assertEqual((done["launch_id"], done["job_id"], done["drained"]), (started["launch_id"], JOB, True))
        print(f"OBSERVED: evidence after drain; exit_code {done['exit_code']}; reconcile {reconcile(self.records, JOB)}")

    def test_nonzero_exit_code_is_recorded_exactly(self):
        self.launch(leader_exit=3)
        self.witness_orphan()
        self._close(self.rel_w)
        self.assertEqual(self.settle(), ("exited", 3))

    def test_lost_supervisor_leaves_unknown_while_the_orphan_lives(self):
        self.launch(mode="lose")
        self.witness_orphan()
        self.wait_for("leader_exited")
        deadline = time.monotonic() + WAIT
        while reconcile(self.records, JOB)[0] == "running" and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(exit_state(self.witness, 0.2), "alive")
        self.assertEqual(reconcile(self.records, JOB), ("unknown", None))
        self.assertFalse(os.path.lexists(self.records / f"{JOB}.exit"))
        print("OBSERVED: supervisor lost, orphan alive, lock free, no evidence -> unknown")
        self._close(self.rel_w)
        self.assertEqual(exit_state(self.witness, WAIT), "exited")
        self.assertEqual(reconcile(self.records, JOB), ("unknown", None))  # a later exit never mints evidence

    def test_supervisor_refuses_a_launch_record_that_does_not_match_its_lock(self):
        alive = self.records / f"{JOB}.alive"
        lock = os.open(alive, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o600)
        self.addCleanup(os.close, lock)
        fcntl.flock(lock, fcntl.LOCK_EX)
        info = os.fstat(lock)
        _write_new(self.records / f"{JOB}.started", {"schema": SCHEMA, "job_id": JOB, "launch_id": "e" * 32,
                                                      "lock_dev": info.st_dev, "lock_ino": info.st_ino + 1})
        done = subprocess.run(
            [sys.executable, "-I", "-c", ENTRY, HERE, str(self.records), JOB, str(lock), "drain", "0", str(self.stat_w), str(self.rel_r)],
            stdin=subprocess.DEVNULL, capture_output=True, timeout=WAIT, pass_fds=(lock, self.stat_w, self.rel_r),
        )
        self.assertEqual(done.returncode, 2, done.stderr)
        self.assertFalse(os.path.lexists(self.records / f"{JOB}.exit"))
        self.assertEqual(select.select([self.stat_r], [], [], 0.1)[0], [], "nothing may have been started")


if __name__ == "__main__":
    unittest.main()
