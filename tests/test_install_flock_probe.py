"""Linux-only scratch probe for #69: does an inherited flock outlive the controller and say when the last inheritor is gone?

Scratch acceptance probe, not production wiring. It uses a temp directory and harmless Python subprocesses that only block on a pipe.
It never runs uv, signals a process, writes a PID file, touches the network or changes the machine.

Evidence rules:
- Lock state is read by opening the lock file again and trying `flock(LOCK_EX | LOCK_NB)`. A second open file description conflicts with the inherited one, so this is a true probe.
- Process exit is witnessed only through a `pidfd` opened while the process was known to be alive. Without that witness the answer is "unknown", never "exited".
- Every test prints `OBSERVED:` lines so the limits below can be quoted from a real run.

Limits this probe is built to expose (see the tests that name them):
- A descendant that closes the inherited descriptor stops being covered by the lock.
- Any inheritor can release the shared lock for everyone with `flock(LOCK_UN)`, even while other inheritors still run.
So "lock free" means "no inheritor still holds the descriptor", not "no descendant is left".
"""

import errno
import fcntl
import os
import select
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

LINUX = sys.platform.startswith("linux") and hasattr(os, "pidfd_open")
WAIT = 10.0

NODE = r'''
import fcntl, os, subprocess, sys

role, lockfd, statfd, relfd, relafd = sys.argv[1], *map(int, sys.argv[2:6])
child_role = sys.argv[6] if len(sys.argv) > 6 else None


def say(word):
    os.write(statfd, f"{word} {os.getpid()}\n".encode())


def wait(fd):
    os.read(fd, 1)  # returns on a byte or when every write end is closed


if role == "hold":
    say("hold")
    wait(relfd)
elif role == "close":
    os.close(lockfd)
    say("close")
    wait(relfd)
elif role == "unlock":
    fcntl.flock(lockfd, fcntl.LOCK_UN)
    say("unlock")
    wait(relfd)
elif role in ("parent", "parent_closes"):
    subprocess.Popen(
        [sys.executable, "-I", __file__, child_role, *map(str, (lockfd, statfd, relfd, relafd))],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        pass_fds=(lockfd, statfd, relfd, relafd), start_new_session=True,
    )
    if role == "parent_closes":
        os.close(lockfd)
    say(role)
    wait(relafd)
'''

CONTROLLER = r'''
import fcntl, os, subprocess, sys

lock_path, role, statfd, relfd, relafd = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:6])
child_role = sys.argv[6] if len(sys.argv) > 6 else None
node = os.path.join(os.path.dirname(os.path.abspath(__file__)), "node.py")
fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
fcntl.flock(fd, fcntl.LOCK_EX)
args = [sys.executable, "-I", node, role, *map(str, (fd, statfd, relfd, relafd))]
if child_role:
    args.append(child_role)
subprocess.Popen(
    args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    pass_fds=(fd, statfd, relfd, relafd), start_new_session=True,
)
os.close(fd)  # the controller's own copy; the lock now lives only in the spawned process(es)
'''


def lock_state(path):
    """held, free, or unknown. Takes and immediately drops a probe lock through a fresh open file description."""
    try:
        fd = os.open(path, os.O_RDWR)
    except OSError:
        return "unknown"
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            return "held" if error.errno in (errno.EWOULDBLOCK, errno.EAGAIN) else "unknown"
        fcntl.flock(fd, fcntl.LOCK_UN)
        return "free"
    finally:
        os.close(fd)


def exit_state(witness, timeout):
    """exited, alive, or unknown. Without a pidfd witness the answer is unknown, never exited."""
    if witness is None:
        return "unknown"
    poller = select.poll()
    poller.register(witness, select.POLLIN)
    return "exited" if poller.poll(timeout * 1000) else "alive"


@unittest.skipUnless(LINUX, "needs Linux and os.pidfd_open (kernel 5.3 or later); the probe is Linux only")
class InheritedFlockProbe(unittest.TestCase):
    def setUp(self):
        try:
            os.close(os.pidfd_open(os.getpid()))
        except OSError as error:
            self.skipTest(f"pidfd_open unavailable: {error}")
        self._dirs = [tempfile.TemporaryDirectory(), tempfile.TemporaryDirectory(), tempfile.TemporaryDirectory()]
        self.scripts, self.work, self.data = (Path(d.name) for d in self._dirs)
        (self.scripts / "node.py").write_text(NODE)
        (self.scripts / "controller.py").write_text(CONTROLLER)
        self.lock = self.data / "job.alive"
        self.stat_r, self.stat_w = os.pipe()
        self.rel_r, self.rel_w = os.pipe()
        self.rela_r, self.rela_w = os.pipe()
        self.release_ends = [self.rel_w, self.rela_w]
        self.witnesses = {}
        self.controller = None
        self.addCleanup(self._cleanup)

    def _cleanup(self):
        # Closing the write ends releases every blocked node; nothing is signalled.
        for fd in self.release_ends:
            self._close(fd)
        if self.controller is not None:
            try:
                self.controller.wait(WAIT)
            finally:
                if self.controller.stderr is not None:
                    self.controller.stderr.close()
        for fd in (self.stat_r, self.stat_w, self.rel_r, self.rela_r, *self.witnesses.values()):
            if fd is not None:
                self._close(fd)
        for d in self._dirs:
            d.cleanup()

    @staticmethod
    def _close(fd):
        try:
            os.close(fd)
        except OSError:
            pass

    def observe(self, text):
        print(f"OBSERVED: {text}")

    def launch(self, role, child_role=None, expect_lines=1):
        """Run a real controller that takes the lock, spawns the node tree and exits. Returns {word: pid}."""
        args = [sys.executable, "-I", str(self.scripts / "controller.py"), str(self.lock), role,
                str(self.stat_w), str(self.rel_r), str(self.rela_r)]
        if child_role:
            args.append(child_role)
        self.controller = subprocess.Popen(
            args, cwd=self.work, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            pass_fds=(self.stat_w, self.rel_r, self.rela_r),
        )
        self._close(self.stat_w)
        self._close(self.rel_r)
        self._close(self.rela_r)
        self.stat_w = self.rel_r = self.rela_r = -1
        # Let the controller exit before any observation is made.
        self.assertEqual(self.controller.wait(WAIT), 0, self.controller.stderr.read())
        reports, buffer = {}, b""
        deadline = time.monotonic() + WAIT
        while len(reports) < expect_lines:
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([self.stat_r], [], [], left)[0]:
                self.fail(f"missing status from nodes (got {reports}); treating as unknown")
            chunk = os.read(self.stat_r, 4096)
            if not chunk:
                self.fail(f"status pipe closed early (got {reports})")
            buffer += chunk
            while b"\n" in buffer:
                line, buffer = buffer.split(b"\n", 1)
                word, pid = line.decode().split()
                reports[word] = int(pid)
        for word, pid in reports.items():
            try:  # opened while the node is blocked, so the witness is for the right process
                self.witnesses[word] = os.pidfd_open(pid)
            except OSError:
                self.witnesses[word] = None
        return reports

    def release(self, which):
        fd = {"holders": self.rel_w, "parent": self.rela_w}[which]
        self._close(fd)
        self.release_ends.remove(fd)

    def alive(self, word, wait=0.2):
        return exit_state(self.witnesses.get(word), wait)

    def test_lock_outlives_controller_and_frees_after_last_inheritor_exits(self):
        self.launch("hold")
        self.assertEqual(self.controller.returncode, 0)
        self.assertEqual(self.alive("hold"), "alive")
        self.observe(f"controller exited 0; holder alive; lock {lock_state(self.lock)}")
        self.assertEqual(lock_state(self.lock), "held")
        self.release("holders")
        self.assertEqual(self.alive("hold", WAIT), "exited")
        self.observe(f"holder exited (pidfd); lock {lock_state(self.lock)}")
        self.assertEqual(lock_state(self.lock), "free")

    def test_lock_stays_held_until_the_last_of_parent_and_grandchild_exits(self):
        self.launch("parent", "hold", expect_lines=2)
        self.assertEqual(lock_state(self.lock), "held")
        self.release("parent")
        self.assertEqual(self.alive("parent", WAIT), "exited")
        self.assertEqual(self.alive("hold"), "alive")
        self.observe(f"first-level node exited, grandchild alive; lock {lock_state(self.lock)}")
        self.assertEqual(lock_state(self.lock), "held")
        self.release("holders")
        self.assertEqual(self.alive("hold", WAIT), "exited")
        self.observe(f"last inheritor exited; lock {lock_state(self.lock)}")
        self.assertEqual(lock_state(self.lock), "free")

    def test_lock_stays_held_when_one_inheritor_closes_but_another_keeps_it(self):
        self.launch("parent_closes", "hold", expect_lines=2)
        self.assertEqual((self.alive("parent_closes"), self.alive("hold")), ("alive", "alive"))
        self.observe(f"parent closed its descriptor, grandchild keeps it; lock {lock_state(self.lock)}")
        self.assertEqual(lock_state(self.lock), "held")

    def test_descendant_that_closes_the_inherited_fd_is_not_covered(self):
        """LIMITATION: the lock cannot see a descendant that closed the descriptor."""
        self.launch("close")
        self.assertEqual(self.controller.returncode, 0)
        self.assertEqual(self.alive("close"), "alive")
        state = lock_state(self.lock)
        self.observe(f"controller exited, only inheritor closed the fd and is still ALIVE; lock {state}")
        self.assertEqual(state, "free", "a closed descriptor must not keep the lock; free lock != nothing left")
        self.assertEqual(self.alive("close"), "alive")

    def test_any_inheritor_can_unlock_the_shared_lock_for_everyone(self):
        """LIMITATION: LOCK_UN on an inherited descriptor frees the lock while the other holder still runs."""
        self.launch("parent", "unlock", expect_lines=2)
        self.assertEqual((self.alive("parent"), self.alive("unlock")), ("alive", "alive"))
        state = lock_state(self.lock)
        self.observe(f"child called LOCK_UN; parent still ALIVE and holding its fd; lock {state}")
        self.assertEqual(state, "free")
        self.assertEqual(self.alive("parent"), "alive")

    def test_missing_exit_evidence_is_unknown_not_exited(self):
        self.launch("hold")
        self.assertEqual(exit_state(None, 0.1), "unknown")
        self.assertEqual(self.alive("hold"), "alive")
        # A free lock without a witness proves nothing about exit: the closing-descriptor test shows free with a live process.
        self.assertEqual(exit_state(None, 0.1), "unknown")
        self.observe("no pidfd witness -> unknown; a live process is never reported exited")


if __name__ == "__main__":
    unittest.main()
