"""Acceptance harness (#69): the real install orchestrator driving the real uv process runner.

Only a synthetic bundle and a harmless shell script standing in for uv are used. No real uv, network, GPU, SSH, browser or
user data. It shows what the pairing guarantees inside one controller lifetime, and where a restart leaves it (`unknown`,
which needs a supervisor to resolve, see the last tests).
"""

import os
import signal
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from modelforge.install_job_journal import CANCELLED, FAILED, RUNNING, SUCCEEDED
from modelforge.install_runner import CancelUnconfirmed, Consent, InstallOrchestrator, NotActivatable
from modelforge.release_bundle import build_bundle
from modelforge.uv_install_process import UvInstallProcessRunner

try:
    from test_release_bundle import RUNTIME, ROOT_PYPROJECT, make_wheel
except ImportError:  # run as tests.test_install_supervised
    from tests.test_release_bundle import RUNTIME, ROOT_PYPROJECT, make_wheel

A, B, C, D = "a" * 32, "b" * 32, "c" * 32, "d" * 32

# The job id is the name of the job root, which is HOME/.. . The mode and the launch log live beside the tool, outside
# the job root, because the orchestrator clears the job root before it stages the bundle.
FIXTURE = """#!/bin/sh
here=$(dirname "$0")
job=$(cd "$HOME/.." && pwd)
id=$(basename "$job")
echo "$id" >> "$here/launches"
mode=$(cat "$here/mode-$id")
case "$mode" in
  ok) exit 0 ;;
  fail) exit 3 ;;
  hang) sleep 60 & echo $! > "$job/child-pid"; echo $$ > "$job/self-pid"; wait ;;
esac
"""


def wait_for(condition, seconds=10.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.02)
    return False


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


class SupervisedInstallTests(TestCase):
    def setUp(self):
        self.dir = Path(self.enterContext(TemporaryDirectory(prefix="supervised-"))).resolve()
        wheels = self.dir / "wheel"
        wheels.mkdir()
        self.source = self.dir / "source"
        result = build_bundle(make_wheel(wheels), ROOT_PYPROJECT, RUNTIME, self.source)
        self.assertEqual(result.findings, [])
        self.digest = result.manifest_sha256
        self.state = self.dir / "state"
        self.uv = self.dir / "tools" / "uv"
        self.uv.parent.mkdir()
        self.uv.write_text(FIXTURE)
        self.uv.chmod(0o755)
        self.pairs: list[tuple[InstallOrchestrator, UvInstallProcessRunner]] = []
        self.addCleanup(self._reap)

    def _reap(self):
        for _, runner in self.pairs:
            for owned in list(runner._owned.values()):
                if owned.timer:
                    owned.timer.cancel()
                if owned.process.poll() is None:
                    os.killpg(owned.process.pid, signal.SIGKILL)
                    owned.process.wait()

    def make(self, **runner_kwargs):
        """A fresh orchestrator and runner over the same state folder, as after a controller restart."""
        runner = UvInstallProcessRunner(self.state, self.uv, **runner_kwargs)
        orch = InstallOrchestrator(self.state, runner, self.uv, trusted_bundle_digest=self.digest)
        self.pairs.append((orch, runner))
        return orch, runner

    def start(self, orch, job_id, mode):
        (self.uv.parent / f"mode-{job_id}").write_text(mode)
        _, digest = orch.plan_for(job_id)
        return orch.start(Consent(job_id, digest, self.digest), self.source)

    def launches(self, job_id):
        try:
            return (self.uv.parent / "launches").read_text().split().count(job_id)
        except FileNotFoundError:
            return 0

    def pid(self, job_id, name):
        path = self.state / "runs" / job_id / name
        self.assertTrue(wait_for(lambda: path.exists() and path.read_text().strip()))
        return int(path.read_text())

    def settle(self, orch, job_id):
        self.assertTrue(wait_for(lambda: orch.refresh(job_id).state != RUNNING))
        return orch.journal.get(job_id)

    def events(self, orch, job_id):
        return [e["event"] for e in orch.evidence(job_id)]

    # -- success, failure ------------------------------------------------------------------------------------
    def test_success_runs_once_and_replay_launches_nothing(self):
        orch, _ = self.make()
        self.assertEqual(self.start(orch, A, "ok").state, RUNNING)
        self.assertEqual(self.settle(orch, A).state, SUCCEEDED)
        self.assertEqual(orch.installed_environment(A), self.state / "runs" / A / "venv")
        self.assertEqual(self.start(orch, A, "ok").state, SUCCEEDED)  # replay returns the record
        second, _ = self.make()
        self.assertEqual(self.start(second, A, "ok").state, SUCCEEDED)  # and so does a replay after restart
        self.assertEqual(self.launches(A), 1)
        self.assertEqual(self.events(orch, A), ["prepared", "launched", "exited"])

    def test_failure_is_failed_and_yields_no_environment(self):
        orch, _ = self.make()
        self.start(orch, B, "fail")
        self.assertEqual(self.settle(orch, B).state, FAILED)
        self.assertIn({"event": "exited", "exit_code": 3}, orch.evidence(B))
        with self.assertRaises(NotActivatable):
            orch.installed_environment(B)
        self.assertEqual(self.start(orch, B, "fail").state, FAILED)
        self.assertEqual(self.launches(B), 1)

    def test_time_limit_kill_settles_as_failed(self):
        orch, _ = self.make(timeout_seconds=0.5, stop_grace_seconds=2)
        self.start(orch, C, "hang")
        child = self.pid(C, "child-pid")
        self.assertEqual(self.settle(orch, C).state, FAILED)
        self.assertTrue(wait_for(lambda: not alive(child)))

    # -- cancel ----------------------------------------------------------------------------------------------
    def test_cancel_ends_only_after_the_whole_group_is_gone(self):
        orch, _ = self.make(stop_grace_seconds=2)
        self.start(orch, A, "hang")
        leader, child = self.pid(A, "self-pid"), self.pid(A, "child-pid")
        self.assertEqual(orch.cancel(A).state, CANCELLED)
        self.assertTrue(wait_for(lambda: not alive(child)))
        self.assertFalse(alive(leader))
        with self.assertRaises(NotActivatable):
            orch.installed_environment(A)
        self.assertEqual(orch.cancel(A).state, CANCELLED)  # idempotent
        self.assertEqual(self.start(orch, A, "hang").state, CANCELLED)  # replay can't relaunch a cancelled job
        self.assertEqual(self.launches(A), 1)

    # -- restart ---------------------------------------------------------------------------------------------
    def test_restart_after_the_exit_was_observed_settles_without_a_second_launch(self):
        first, runner = self.make()
        self.start(first, A, "fail")
        self.assertTrue(wait_for(lambda: runner.poll(A).kind == "exited"))  # exit recorded; journal still says running
        self.assertEqual(first.journal.get(A).state, RUNNING)
        second, _ = self.make()
        self.assertEqual([j.state for j in second.recover()], [FAILED])
        self.assertEqual(self.launches(A), 1)

    def test_restart_while_running_keeps_it_unconfirmed_and_never_signals_or_duplicates(self):
        first, owner = self.make(stop_grace_seconds=2)
        self.start(first, A, "hang")
        leader, child = self.pid(A, "self-pid"), self.pid(A, "child-pid")
        second, _ = self.make()
        self.assertEqual([j.state for j in second.recover()], [RUNNING])  # can't tell, so it changes nothing
        self.assertIn("unconfirmed", self.events(second, A))
        with self.assertRaises(CancelUnconfirmed):
            second.cancel(A)  # the new runner holds no process, so it can't confirm and won't signal
        self.assertEqual(self.start(second, A, "hang").state, RUNNING)  # replay: no relaunch
        self.assertTrue(alive(leader) and alive(child))
        self.assertEqual(self.launches(A), 1)
        # Only the object that still owns the unreaped leader can confirm the exit; here that's the old runner.
        self.assertEqual(first.cancel(A).state, CANCELLED)
        self.assertTrue(wait_for(lambda: not alive(child)))
        self.assertEqual(second.recover()[0].state, CANCELLED)
        self.assertEqual(self.launches(A), 1)

    def test_restart_with_an_intent_but_no_running_mark_fails_without_launching(self):
        orch, _ = self.make()
        _, digest = orch.plan_for(D)
        orch.journal.confirm(D, digest, self.digest)
        (self.state / "records" / f"{D}.intent").write_text("launch intent\n")
        second, _ = self.make()
        self.assertEqual([j.state for j in second.recover()], [FAILED])
        self.assertEqual(self.launches(D), 0)
