"""Opt-in Linux-only scratch probe for #69: can a dedicated subreaper supervisor see and reap an orphan that closed the lock fd?

Scratch acceptance probe, not production wiring. Run it only with MODELFORGE_PROBE_SUBREAPER=1 on Linux (kernel 5.3 or later for pidfd).
It uses private temp directories, pipes and harmless Python subprocesses that only block on a pipe. It never runs uv, signals a process
by a stored PID, writes a PID file, touches the network or changes the machine. The only "signal" is the synthetic supervisor ending
itself with os._exit, to stand in for losing it.

Questions:
1. A supervisor that set PR_SET_CHILD_SUBREAPER spawns a leader. The leader starts an orphan (new session, closes the inherited lock fd)
   and exits. Does the supervisor see the orphan as its own child and reap it, so "drained" is a fact it witnessed?
2. Control: the same tree with no subreaper. Is "drained" then reported while the orphan is still alive?
3. If the supervisor is lost before it drains, is the outcome unknown: lock free, no exit record, orphan alive?

Evidence rules, as in test_install_flock_probe: lock state comes from a fresh open file description and flock(LOCK_NB); process exit is
witnessed only through a pidfd opened while the process was alive. Tests print OBSERVED: lines.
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

from test_install_flock_probe import LINUX, WAIT, exit_state, lock_state

OPT_IN = os.environ.get("MODELFORGE_PROBE_SUBREAPER") == "1"
LAUNCH_ID = "probe-launch-0001"

ORPHAN = r'''
import os, sys

lockfd, statfd, relfd = map(int, sys.argv[1:4])
os.close(lockfd)  # the inherited lock descriptor is dropped: the lock no longer covers this process
os.write(statfd, f"orphan {os.getpid()}\n".encode())
os.read(relfd, 1)  # returns on a byte or when every write end is closed
'''

LEADER = r'''
import os, subprocess, sys

lockfd, statfd, relfd = map(int, sys.argv[1:4])
subprocess.Popen(
    [sys.executable, "-I", os.path.join(os.path.dirname(os.path.abspath(__file__)), "orphan.py"), *sys.argv[1:4]],
    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    pass_fds=(lockfd, statfd, relfd), start_new_session=True,
)
# the leader exits at once, orphaning the child
'''

SUPERVISOR = r'''
import ctypes, json, os, subprocess, sys, time

mode = sys.argv[1]  # "subreaper" or "plain"
lockfd, statfd, relfd, ctlfd = map(int, sys.argv[2:6])
exit_path, launch_id = sys.argv[6], sys.argv[7]
here = os.path.dirname(os.path.abspath(__file__))


def say(word, *values):
    os.write(statfd, (" ".join([word, *map(str, values)]) + "\n").encode())


libc = ctypes.CDLL(None, use_errno=True)
if mode == "subreaper" and libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
    say("prctl_failed", ctypes.get_errno())
    os._exit(3)
flag = ctypes.c_int(-1)
libc.prctl(37, ctypes.byref(flag), 0, 0, 0)  # PR_GET_CHILD_SUBREAPER
say("subreaper", flag.value)

leader = subprocess.Popen(
    [sys.executable, "-I", os.path.join(here, "leader.py"), str(lockfd), str(statfd), str(relfd)],
    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    pass_fds=(lockfd, statfd, relfd),
)
leader.wait()
say("leader_exited", leader.pid)


def my_children():
    me, found = os.getpid(), []
    for name in os.listdir("/proc"):
        if name.isdigit():
            try:
                with open(f"/proc/{name}/stat") as handle:
                    stat = handle.read()
            except OSError:
                continue
            if int(stat.rsplit(")", 1)[1].split()[1]) == me:  # field 4, the parent PID
                found.append(int(name))
    return found


deadline = time.monotonic() + (10 if mode == "subreaper" else 1.5)
adopted = []
while time.monotonic() < deadline:
    adopted = my_children()
    if adopted:
        break
    time.sleep(0.05)
say("adopted", *adopted)

if os.read(ctlfd, 1) == b"x":
    os._exit(137)  # supervisor lost: no drain, no exit record, nothing signalled

reaped = []
while True:
    try:
        pid, status = os.waitpid(-1, 0)
    except ChildProcessError:
        break
    reaped.append(pid)
say("drained", *reaped)

fd = os.open(exit_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
os.write(fd, json.dumps({"launch_id": launch_id, "reaped": reaped}).encode())
os.fsync(fd)
os.close(fd)
say("recorded")
'''


def classify(lock, exit_path, launch_id):
    """The design's table, reduced: running, exited or unknown. A free lock alone is never exited."""
    state = lock_state(lock)
    if state == "held":
        return "running"
    if state != "free":
        return "unknown"
    try:
        record = json.loads(Path(exit_path).read_text())
    except (OSError, ValueError):
        return "unknown"
    return "exited" if isinstance(record, dict) and record.get("launch_id") == launch_id else "unknown"


@unittest.skipUnless(OPT_IN, "opt-in: set MODELFORGE_PROBE_SUBREAPER=1")
@unittest.skipUnless(LINUX, "needs Linux and os.pidfd_open (kernel 5.3 or later); the probe is Linux only")
class SubreaperDrainProbe(unittest.TestCase):
    def setUp(self):
        try:
            os.close(os.pidfd_open(os.getpid()))
        except OSError as error:
            self.skipTest(f"pidfd_open unavailable: {error}")
        self._dirs = [tempfile.TemporaryDirectory(), tempfile.TemporaryDirectory()]
        self.scripts, self.data = (Path(d.name) for d in self._dirs)
        (self.scripts / "orphan.py").write_text(ORPHAN)
        (self.scripts / "leader.py").write_text(LEADER)
        (self.scripts / "supervisor.py").write_text(SUPERVISOR)
        self.lock = self.data / "job.alive"
        self.exit_path = self.data / "job.exit"
        self.stat_r, self.stat_w = os.pipe()
        self.rel_r, self.rel_w = os.pipe()
        self.ctl_r, self.ctl_w = os.pipe()
        self.open_fds = {self.stat_r, self.stat_w, self.rel_r, self.rel_w, self.ctl_r, self.ctl_w}
        self.supervisor = None
        self.witness = None
        self.reports, self.buffer = {}, b""
        self.addCleanup(self._cleanup)

    def _close(self, fd):
        if fd in self.open_fds:
            self.open_fds.discard(fd)
            os.close(fd)

    def _cleanup(self):
        # Closing the write ends releases every blocked process; nothing is signalled.
        self._close(self.rel_w)
        self._close(self.ctl_w)
        try:
            if self.supervisor is not None:
                self.supervisor.wait(WAIT)
            if self.witness is not None:
                self.assertEqual(exit_state(self.witness, WAIT), "exited", "owned orphan did not exit")
        finally:
            if self.supervisor is not None and self.supervisor.stderr is not None:
                self.supervisor.stderr.close()
            for fd in list(self.open_fds):
                self._close(fd)
            if self.witness is not None:
                os.close(self.witness)
            for d in self._dirs:
                d.cleanup()

    def observe(self, text):
        print(f"OBSERVED: {text}")

    def launch(self, mode):
        lock_fd = os.open(self.lock, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        self.supervisor = subprocess.Popen(
            [sys.executable, "-I", str(self.scripts / "supervisor.py"), mode, str(lock_fd), str(self.stat_w),
             str(self.rel_r), str(self.ctl_r), str(self.exit_path), LAUNCH_ID],
            cwd=self.data, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            pass_fds=(lock_fd, self.stat_w, self.rel_r, self.ctl_r),
        )
        os.close(lock_fd)  # the lock now lives only in the supervisor tree
        for fd in (self.stat_w, self.rel_r, self.ctl_r):
            self._close(fd)

    def wait_for(self, word):
        """Block until the status pipe has reported `word`; returns its integer values."""
        deadline = time.monotonic() + WAIT
        while word not in self.reports:
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([self.stat_r], [], [], left)[0]:
                self.fail(f"no {word!r} report (got {self.reports}); treating as unknown")
            chunk = os.read(self.stat_r, 4096)
            if not chunk:
                self.fail(f"status pipe closed before {word!r} (got {self.reports}); stderr={self._stderr()}")
            self.buffer += chunk
            while b"\n" in self.buffer:
                line, self.buffer = self.buffer.split(b"\n", 1)
                head, *values = line.decode().split()
                self.reports[head] = [int(v) for v in values]
        return self.reports[word]

    def _stderr(self):
        if self.supervisor is None or self.supervisor.poll() is None:
            return ""
        return self.supervisor.stderr.read().decode(errors="replace")

    def witness_orphan(self):
        (pid,) = self.wait_for("orphan")
        self.witness = os.pidfd_open(pid)  # opened while the orphan is blocked, so it is the right process
        return pid

    def command(self, byte):
        os.write(self.ctl_w, byte)

    def test_subreaper_adopts_and_reaps_orphan_that_closed_the_lock_fd(self):
        self.launch("subreaper")
        self.assertEqual(self.wait_for("subreaper"), [1])
        orphan = self.witness_orphan()
        self.wait_for("leader_exited")
        self.assertEqual(self.wait_for("adopted"), [orphan])
        self.assertEqual(exit_state(self.witness, 0.2), "alive")
        self.observe(f"subreaper adopted orphan {orphan} after leader exit; orphan closed its lock fd; "
                     f"lock {lock_state(self.lock)}, status {classify(self.lock, self.exit_path, LAUNCH_ID)}")
        # Held only because the supervisor itself keeps the descriptor, not because of the orphan.
        self.assertEqual(classify(self.lock, self.exit_path, LAUNCH_ID), "running")
        self.command(b"d")
        self.assertEqual(select.select([self.stat_r], [], [], 0.3)[0], [], "drain must not report while the orphan runs")
        self._close(self.rel_w)
        self.assertEqual(self.wait_for("drained"), [orphan])
        self.assertEqual(self.wait_for("recorded"), [])
        self.assertEqual(exit_state(self.witness, WAIT), "exited")
        self.assertEqual(self.supervisor.wait(WAIT), 0, self._stderr())
        record = json.loads(self.exit_path.read_text())
        self.assertEqual(record["reaped"], [orphan])
        status = classify(self.lock, self.exit_path, LAUNCH_ID)
        self.observe(f"supervisor reaped {orphan} (waitpid), wrote record, exited 0; status {status}")
        self.assertEqual(status, "exited")

    def test_control_without_subreaper_reports_drained_while_orphan_lives(self):
        """LIMITATION: without the subreaper, an empty waitpid(-1) loop proves nothing about descendants."""
        self.launch("plain")
        self.assertEqual(self.wait_for("subreaper"), [0])
        orphan = self.witness_orphan()
        self.assertEqual(self.wait_for("adopted"), [])
        self.command(b"d")
        self.assertEqual(self.wait_for("drained"), [])
        self.wait_for("recorded")
        self.assertEqual(self.supervisor.wait(WAIT), 0, self._stderr())
        alive = exit_state(self.witness, 0.2)
        status = classify(self.lock, self.exit_path, LAUNCH_ID)
        self.observe(f"no subreaper: supervisor saw no child, reported drained, record written; orphan {orphan} {alive.upper()}; "
                     f"status {status}")
        self.assertEqual(alive, "alive")
        self.assertEqual(status, "exited", "control: the record claims drained although the orphan lives")

    def test_lost_supervisor_leaves_outcome_unknown(self):
        self.launch("subreaper")
        orphan = self.witness_orphan()
        self.assertEqual(self.wait_for("adopted"), [orphan])
        self.command(b"x")
        self.assertEqual(self.supervisor.wait(WAIT), 137)
        self.assertEqual(exit_state(self.witness, 0.2), "alive")
        lock = lock_state(self.lock)
        status = classify(self.lock, self.exit_path, LAUNCH_ID)
        self.observe(f"supervisor lost; orphan {orphan} ALIVE; lock {lock}; exit record "
                     f"{'present' if self.exit_path.exists() else 'absent'}; status {status}")
        self.assertEqual(lock, "free")
        self.assertFalse(self.exit_path.exists())
        self.assertEqual(status, "unknown")
        # Releasing the orphan afterwards is only cleanup: nothing owned it, and nothing writes a record.
        self._close(self.rel_w)
        self.assertEqual(exit_state(self.witness, WAIT), "exited")
        self.assertFalse(self.exit_path.exists())
        self.assertEqual(classify(self.lock, self.exit_path, LAUNCH_ID), "unknown")


if __name__ == "__main__":
    unittest.main()
