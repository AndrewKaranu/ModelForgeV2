"""Linux-only fixture prototype for #69: durable, launch-bound exit evidence that exists only after the owned tree drained.

Test prototype, not production wiring: nothing imports it and it runs no uv, network, SSH or GPU. It uses private temp directories and
synthetic Python children that only block on a pipe. Nothing here signals a process, saves a PID or reads one back (a PID is only
reported over a pipe so the tests can witness exit with a pidfd opened while the child was alive).

The record layer (pins, private reads, atomic never-replacing writes, confirmation) lives in `modelforge.install_launch_evidence`;
this file keeps only the synthetic controller and supervisor and tests both.

Shape (the design in docs/tasks/compute-install-restart-design.md, reduced to what the probes proved):
- `start` (the controller side) creates `<id>.alive`, takes `flock(LOCK_EX)`, records the launch in `<id>.started` (pins: job ID, random
  launch ID, boot ID, plan SHA, lock device and inode), spawns a detached supervisor with the descriptor, and closes its own copy.
- `supervise` loads the launch record, refuses unless it matches its lock, becomes a child subreaper, runs a synthetic leader that
  orphans a descendant (new session, lock descriptor closed), and after the leader exits reaps with `waitpid(-1)` until ECHILD. Only then
  does it write `<id>.exit` once, and then it exits, which frees the lock. Evidence is written after the drain or not at all.
- `confirm` uses files only, so a restarted controller can call it with the pins it holds. `.exit` counts only if the lock is free and
  every pin matches.

Fixture-only choices and limits:
- No time limit, stop request or escalation; the synthetic children end when the test closes a pipe. There is no real SIGKILL of the
  supervisor: loss is `os._exit(137)`, as in the subreaper probe. No PDEATHSIG, so a lost supervisor's leader would live on.
- A leader killed by a signal gets no evidence (exit codes only), so it stays unknown.
- Confirmation probes the lock with a short `LOCK_SH`; a concurrent exclusive taker could briefly see it as held. Nothing else takes it.
- The launch record and the lock inode are checked, but nothing proves the supervisor process is the one that was launched.
"""

import fcntl
import json
import os
import select
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from modelforge import install_launch_evidence as evidence
from modelforge.install_launch_evidence import MAX_RECORD, EvidenceError, LaunchPins, confirm, write_exit, write_launch
from test_install_flock_probe import LINUX, WAIT, exit_state

HERE = os.path.dirname(os.path.abspath(__file__))
PLAN = "1" * 64

# Synthetic children. The orphan closes no lock descriptor because it never receives it (the harder case for a lock-only design).
ORPHAN = "import os,sys; s,r=map(int,sys.argv[1:3]); os.write(s,f'orphan {os.getpid()}\\n'.encode()); os.read(r,1)"
LEADER = (
    "import os,subprocess,sys; s,r,code=map(int,sys.argv[1:4]); "
    "subprocess.Popen([sys.executable,'-I','-c',sys.argv[4],str(s),str(r)],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,"
    "stderr=subprocess.DEVNULL,pass_fds=(s,r),start_new_session=True); os._exit(code)"
)
ENTRY = "import sys; sys.path.insert(0, sys.argv[1]); import test_install_supervisor_prototype as p; p.supervise(*sys.argv[2:])"


# -- controller side --------------------------------------------------------------------------------------------------
def start(records, job_id: str, passed: tuple, leader_exit: int, mode: str = "drain") -> LaunchPins:
    """Create the lock and the launch record, spawn the detached supervisor, and drop this process's copy. Returns the pins."""
    records = Path(records)
    boot_id = evidence.current_boot_id()
    if boot_id is None:
        raise EvidenceError("no boot ID on this machine")
    lock = os.open(evidence.lock_path(records, job_id), os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    fcntl.flock(lock, fcntl.LOCK_EX)  # never free between the record and the supervisor
    pins = LaunchPins(job_id, evidence.new_launch_id(), boot_id, PLAN, *evidence.lock_identity(lock))
    write_launch(records, pins)
    subprocess.Popen(
        [sys.executable, "-I", "-c", ENTRY, HERE, str(records), job_id, str(lock), mode, str(leader_exit), *map(str, passed)],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        pass_fds=(lock, *passed), start_new_session=True,
    )
    os.close(lock)
    return pins


# -- supervisor side --------------------------------------------------------------------------------------------------
def supervise(records, job_id, lockfd, mode, leader_exit, statfd, relfd) -> None:
    import ctypes

    records, lockfd, leader_exit, statfd, relfd = Path(records), int(lockfd), int(leader_exit), int(statfd), int(relfd)
    pins = evidence.load_launch(records, job_id)
    if pins is None or (pins.lock_dev, pins.lock_ino) != evidence.lock_identity(lockfd):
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
        write_exit(records, pins, code)
    os.write(statfd, b"recorded\n")
    # Exiting closes the lock descriptor, the last holder, so the lock frees only after the evidence is durable.


# -- tests ------------------------------------------------------------------------------------------------------------
JOB, OTHER = "a" * 32, "b" * 32
BOOT = "0123456789abcdef0123456789abcdef"


class EvidenceTests(unittest.TestCase):
    """Record handling only; runs wherever flock does. The boot ID is passed in, so no /proc is needed."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.records = Path(self._tmp.name) / "uv-process"
        self.records.mkdir(mode=0o700)
        self.launch = "c" * 32
        self.pins = None

    def pins_for(self, alive: Path, **overrides) -> LaunchPins:
        info = alive.stat()
        fields = dict(job_id=JOB, launch_id=self.launch, boot_id=BOOT, plan_sha=PLAN, lock_dev=info.st_dev, lock_ino=info.st_ino)
        return LaunchPins(**{**fields, **overrides})

    def plant(self, started=None, exit_record=None, code=0):
        """A free lock, a launch record and an exit record, each optionally for different pins (e.g. `dict(launch_id=...)`)."""
        alive = self.records / f"{JOB}.alive"
        alive.touch(mode=0o600)
        self.pins = self.pins_for(alive)
        write_launch(self.records, self.pins_for(alive, **(started or {})))
        write_exit(self.records, self.pins_for(alive, **(exit_record or {})), code)

    def check(self, **kwargs):
        return confirm(self.records, self.pins, boot_id=kwargs.get("boot_id", BOOT))

    def test_no_records_is_absent_and_matching_evidence_is_exited(self):
        alive = self.records / f"{JOB}.alive"
        alive.touch(mode=0o600)
        self.assertEqual(confirm(self.records, self.pins_for(alive), boot_id=BOOT).kind, "unknown")  # lock alone, no launch record
        alive.unlink()
        self.assertEqual(confirm(self.records, self.pins_for(self._spare()), boot_id=BOOT), ("absent", None))
        self.plant(code=7)
        self.assertEqual(self.check(), ("exited", 7))
        self.assertEqual(self.check(boot_id=None).kind, "unknown")  # no current boot ID on this machine in a test: not confirmable

    def _spare(self) -> Path:
        spare = self.records / "spare"
        spare.touch(mode=0o600)
        return spare

    def test_held_lock_is_running_even_with_an_exit_record(self):
        self.plant()
        holder = os.open(self.records / f"{JOB}.alive", os.O_RDWR)
        self.addCleanup(os.close, holder)
        fcntl.flock(holder, fcntl.LOCK_EX)
        self.assertEqual(self.check(), ("running", None))

    def test_exit_record_for_other_pins_is_unknown(self):
        cases = {
            "other launch": dict(launch_id="d" * 32), "other job": dict(job_id=OTHER), "other boot": dict(boot_id="f" * 32),
            "other plan": dict(plan_sha="2" * 64), "other lock inode": dict(lock_ino=1), "other lock device": dict(lock_dev=1),
        }
        for name, overrides in cases.items():
            with self.subTest("exit: " + name):
                self._reset()
                self.plant(exit_record=overrides)
                self.assertEqual(self.check(), ("unknown", None))
            with self.subTest("launch: " + name):
                self._reset()
                self.plant(started=overrides)
                self.assertEqual(self.check(), ("unknown", None))

    def test_the_callers_pins_decide_not_the_files(self):
        self.plant()
        for name, other in {"launch": dict(launch_id="d" * 32), "boot": dict(boot_id="f" * 32), "plan": dict(plan_sha="2" * 64),
                            "inode": dict(lock_ino=self.pins.lock_ino + 1)}.items():
            with self.subTest(name):
                wanted = LaunchPins(**{**self.pins.__dict__, **other})
                self.assertEqual(confirm(self.records, wanted, boot_id=BOOT), ("unknown", None))
        self.assertEqual(self.check(boot_id="f" * 32), ("unknown", None))  # the machine rebooted since the launch

    def test_invalid_exit_fields_are_unknown(self):
        def rewrite(**changes):
            path = self.records / f"{JOB}.exit"
            body = json.loads(path.read_text())
            path.unlink()
            path.write_text(json.dumps({k: v for k, v in {**body, **changes}.items() if v is not None}))
            os.chmod(path, 0o600)
        cases = {
            "not drained": dict(drained=False), "drained missing": dict(drained=None), "bool exit code": dict(exit_code=True),
            "string exit code": dict(exit_code="0"), "float exit code": dict(exit_code=0.0), "null exit code": dict(exit_code=None),
            "negative exit code": dict(exit_code=-1), "huge exit code": dict(exit_code=256), "wrong schema": dict(schema=2),
            "extra key": dict(extra=1), "float inode": "float inode",
        }
        for name, changes in cases.items():
            with self.subTest(name):
                self._reset()
                self.plant()
                self.assertEqual(self.check(), ("exited", 0))
                if changes == "float inode":
                    changes = dict(lock_ino=float(self.pins.lock_ino))
                rewrite(**changes)
                self.assertEqual(self.check(), ("unknown", None))

    def _reset(self):
        for path in self.records.iterdir():
            path.unlink()

    def test_damaged_files_are_unknown(self):
        def truncate(): (self.records / f"{JOB}.exit").write_bytes(b'{"schema": 1, "job_id"')
        def truncated_launch(): (self.records / f"{JOB}.started").write_bytes(b'{"schema": 1, "job_id"')
        def missing_exit(): (self.records / f"{JOB}.exit").unlink()
        def oversized(): (self.records / f"{JOB}.exit").write_bytes(b" " * (MAX_RECORD + 1))
        def group_readable(): os.chmod(self.records / f"{JOB}.exit", 0o640)
        def launch_group_readable(): os.chmod(self.records / f"{JOB}.started", 0o644)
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
        def started_missing(): (self.records / f"{JOB}.started").unlink()
        def folder_open(): os.chmod(self.records, 0o755)
        def replace_with_fifo(kind):
            path = self.records / f"{JOB}.{kind}"
            path.unlink()
            os.mkfifo(path, 0o600)

        damage = [truncate, truncated_launch, missing_exit, oversized, group_readable, launch_group_readable, hard_linked,
                  exit_symlink, lock_replaced, lock_deleted, lock_symlink, started_corrupt, started_missing, folder_open,
                  *(lambda kind=kind: replace_with_fifo(kind) for kind in ("started", "exit", "alive"))]
        for break_it in damage:
            with self.subTest(break_it.__name__):
                os.chmod(self.records, 0o700)
                self._reset()
                self.plant()
                self.assertEqual(self.check(), ("exited", 0))
                break_it()
                self.assertEqual(self.check(), ("unknown", None))

    def test_launch_reader_refuses_ambiguous_json_and_schema_types(self):
        self.plant()
        path = self.records / f"{JOB}.started"
        original = path.read_bytes()
        parsed = json.loads(original)
        for invalid in (
            json.dumps(parsed | {"schema": True}).encode(),
            json.dumps(parsed | {"schema": 1.0}).encode(),
            b'{"schema": 1, ' + original[1:],
        ):
            with self.subTest(raw=invalid):
                path.write_bytes(invalid)
                self.assertIsNone(evidence.load_launch(self.records, JOB))
                self.assertEqual(self.check(), ("unknown", None))
        path.write_bytes(original)
        with patch.object(evidence.json, "loads", side_effect=RecursionError):
            self.assertEqual(self.check(), ("unknown", None))

    def test_writes_never_overwrite_and_leave_no_drafts(self):
        self.plant(code=5)
        before = {name: (self.records / name).read_bytes() for name in (f"{JOB}.started", f"{JOB}.exit")}
        self.assertEqual(sorted(p.name for p in self.records.iterdir()), sorted([f"{JOB}.alive", *before]))
        other = LaunchPins(**{**self.pins.__dict__, "launch_id": "d" * 32})
        with self.assertRaises(FileExistsError):
            write_launch(self.records, other)
        with self.assertRaises(FileExistsError):
            write_exit(self.records, other, 9)
        with self.assertRaises(FileExistsError):
            write_exit(self.records, self.pins, 5)
        self.assertEqual({name: (self.records / name).read_bytes() for name in before}, before)
        self.assertEqual(self.check(), ("exited", 5))
        self.assertEqual(sorted(p.name for p in self.records.iterdir()), sorted([f"{JOB}.alive", *before]))
        for mode in (0o600,):
            self.assertEqual((self.records / f"{JOB}.exit").stat().st_mode & 0o777, mode)

    def test_a_planted_file_is_not_replaced_by_a_write(self):
        target = self.records / f"{JOB}.exit"
        target.write_text("planted")
        pins = LaunchPins(JOB, self.launch, BOOT, PLAN, 1, 2)
        with self.assertRaises(FileExistsError):
            write_exit(self.records, pins, 0)
        self.assertEqual(target.read_text(), "planted")
        link = self.records / f"{JOB}.started"
        os.symlink(target, link)
        with self.assertRaises(FileExistsError):
            write_launch(self.records, pins)
        self.assertTrue(link.is_symlink())
        self.assertEqual(target.read_text(), "planted")

    def test_malformed_pins_and_codes_are_refused_before_any_write(self):
        good = dict(job_id=JOB, launch_id=self.launch, boot_id=BOOT, plan_sha=PLAN, lock_dev=1, lock_ino=2)
        for name, bad in {"job": dict(job_id="A" * 32), "short launch": dict(launch_id="c" * 31), "plan": dict(plan_sha="1" * 63),
                          "boot": dict(boot_id="../etc"), "bool inode": dict(lock_ino=True), "negative dev": dict(lock_dev=-1),
                          "none boot": dict(boot_id=None)}.items():
            with self.subTest(name), self.assertRaises(EvidenceError):
                LaunchPins(**{**good, **bad})
        pins = LaunchPins(**good)
        for code in (True, -1, 256, "0", 1.0, None):
            with self.subTest(repr(code)), self.assertRaises(EvidenceError):
                write_exit(self.records, pins, code)
        self.assertEqual(list(self.records.iterdir()), [])

    def test_boot_id_reader_accepts_only_a_well_formed_id(self):
        path = self.records / "boot_id"
        path.write_text(BOOT[:8] + "-" + BOOT[8:] + "\n")
        self.assertEqual(evidence.current_boot_id(path), BOOT[:8] + "-" + BOOT[8:])
        for text in ("", "short", "x" * 32, "../" * 8):
            path.write_text(text)
            self.assertIsNone(evidence.current_boot_id(path))
        self.assertIsNone(evidence.current_boot_id(self.records / "missing"))

    def test_the_modules_never_signal_or_save_a_pid(self):
        forbidden = ("os." + "kill", "kill" + "pg", "send_" + "signal", "." + "terminate(", "pid" + "file")
        for source in (Path(__file__).read_text(), Path(evidence.__file__).read_text()):
            for word in forbidden:
                self.assertNotIn(word, source, word)
        self.assertNotIn("getp" + "id", Path(evidence.__file__).read_text())  # (the synthetic children here report theirs over a pipe)


@unittest.skipUnless(LINUX and sys.platform.startswith("linux"), "needs Linux (subreaper, pidfd on kernel 5.3 or later)")
class SupervisorLifecycleTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.records = Path(self._tmp.name) / "uv-process"
        self.records.mkdir(mode=0o700)
        self.stat_r, self.stat_w = os.pipe()
        self.rel_r, self.rel_w = os.pipe()
        self.open = {self.stat_r, self.stat_w, self.rel_r, self.rel_w}
        self.witness, self.reports, self.buffer, self.pins = None, [], b"", None
        self.addCleanup(self._cleanup)

    def _close(self, fd):
        if fd in self.open:
            self.open.discard(fd)
            os.close(fd)

    def _cleanup(self):
        self._close(self.rel_w)  # releases any blocked synthetic child; nothing is signalled
        deadline = time.monotonic() + WAIT
        while self.pins and confirm(self.records, self.pins)[0] == "running" and time.monotonic() < deadline:
            time.sleep(0.05)
        if self.witness is not None:
            self.assertEqual(exit_state(self.witness, WAIT), "exited", "synthetic orphan did not exit")
            os.close(self.witness)
        for fd in list(self.open):
            self._close(fd)
        self._tmp.cleanup()

    def launch(self, leader_exit=0, mode="drain"):
        """Run the controller as its own short-lived process, so the supervisor outlives it and only files remain.

        The pins come back over its stdout, so confirmation compares the files against what the controller said, not against themselves.
        """
        code = ("import sys, json; sys.path.insert(0, sys.argv[1]); import test_install_supervisor_prototype as p; "
                "pins = p.start(sys.argv[2], sys.argv[3], (int(sys.argv[4]), int(sys.argv[5])), int(sys.argv[6]), sys.argv[7]); "
                "print(json.dumps(pins.__dict__))")
        done = subprocess.run(
            [sys.executable, "-I", "-c", code, HERE, str(self.records), JOB, str(self.stat_w), str(self.rel_r), str(leader_exit), mode],
            stdin=subprocess.DEVNULL, capture_output=True, timeout=WAIT, pass_fds=(self.stat_w, self.rel_r),
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.pins = LaunchPins(**json.loads(done.stdout))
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
            status = confirm(self.records, self.pins)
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
        self.assertEqual(confirm(self.records, self.pins), ("running", None))
        self.assertFalse(os.path.lexists(self.records / f"{JOB}.exit"))
        self._close(self.rel_w)  # the orphan ends
        self.wait_for("drained")
        self.wait_for("recorded")
        self.assertEqual(exit_state(self.witness, 0), "exited", "evidence must not exist before the orphan is gone")
        self.assertEqual(self.settle(), ("exited", 0))
        done = json.loads((self.records / f"{JOB}.exit").read_text())
        started = json.loads((self.records / f"{JOB}.started").read_text())
        self.assertEqual((done["launch_id"], done["job_id"], done["drained"]), (started["launch_id"], JOB, True))
        self.assertEqual((done["boot_id"], done["plan_sha"]), (self.pins.boot_id, PLAN))
        print(f"OBSERVED: evidence after drain; exit_code {done['exit_code']}; confirm {confirm(self.records, self.pins)}")

    def test_nonzero_exit_code_is_recorded_exactly(self):
        self.launch(leader_exit=3)
        self.witness_orphan()
        self._close(self.rel_w)
        self.assertEqual(self.settle(), ("exited", 3))

    def test_evidence_does_not_confirm_a_different_launch_of_the_same_job(self):
        self.launch()
        self.witness_orphan()
        self._close(self.rel_w)
        self.assertEqual(self.settle(), ("exited", 0))
        stale = LaunchPins(**{**self.pins.__dict__, "launch_id": evidence.new_launch_id()})
        self.assertEqual(confirm(self.records, stale), ("unknown", None))

    def test_lost_supervisor_leaves_unknown_while_the_orphan_lives(self):
        self.launch(mode="lose")
        self.witness_orphan()
        self.wait_for("leader_exited")
        deadline = time.monotonic() + WAIT
        while confirm(self.records, self.pins)[0] == "running" and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(exit_state(self.witness, 0.2), "alive")
        self.assertEqual(confirm(self.records, self.pins), ("unknown", None))
        self.assertFalse(os.path.lexists(self.records / f"{JOB}.exit"))
        print("OBSERVED: supervisor lost, orphan alive, lock free, no evidence -> unknown")
        self._close(self.rel_w)
        self.assertEqual(exit_state(self.witness, WAIT), "exited")
        self.assertEqual(confirm(self.records, self.pins), ("unknown", None))  # a later exit never mints evidence

    def test_supervisor_refuses_a_launch_record_that_does_not_match_its_lock(self):
        alive = evidence.lock_path(self.records, JOB)
        lock = os.open(alive, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o600)
        self.addCleanup(os.close, lock)
        fcntl.flock(lock, fcntl.LOCK_EX)
        dev, ino = evidence.lock_identity(lock)
        write_launch(self.records, LaunchPins(JOB, "e" * 32, BOOT, PLAN, dev, ino + 1))
        done = subprocess.run(
            [sys.executable, "-I", "-c", ENTRY, HERE, str(self.records), JOB, str(lock), "drain", "0", str(self.stat_w), str(self.rel_r)],
            stdin=subprocess.DEVNULL, capture_output=True, timeout=WAIT, pass_fds=(lock, self.stat_w, self.rel_r),
        )
        self.assertEqual(done.returncode, 2, done.stderr)
        self.assertFalse(os.path.lexists(self.records / f"{JOB}.exit"))
        self.assertEqual(select.select([self.stat_r], [], [], 0.1)[0], [], "nothing may have been started")


if __name__ == "__main__":
    unittest.main()
