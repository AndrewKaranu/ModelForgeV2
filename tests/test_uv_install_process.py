"""The uv install process adapter (#69) against a harmless fixture executable. No real uv, network, GPU or user data."""

import json
import os
import signal
import stat
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from modelforge.install_runner import RunnerStatus
from modelforge.release_bundle import installer_plan
from modelforge.uv_install_process import ProcessRefused, UvInstallProcessRunner

A, B, C = "a" * 32, "b" * 32, "c" * 32

# Stands in for uv. It only reads and writes inside its job root (HOME is <job>/home) and never touches the network.
FIXTURE = """#!/bin/sh
job="$HOME/.."
mode=$(cat "$job/mode")
/usr/bin/env > "$job/seen-env"
printf '%s\\n' "$@" > "$job/seen-argv"
pwd > "$job/seen-cwd"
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


class UvProcessTests(TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory(prefix="uv-process-")
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name).resolve()
        self.root = self.base / "state"
        self.uv = self.base / "tools" / "uv"
        self.uv.parent.mkdir()
        self.uv.write_text(FIXTURE)
        self.uv.chmod(0o755)
        self.runners = []

    def runner(self, **kwargs):
        runner = UvInstallProcessRunner(self.root, self.uv, **kwargs)
        self.runners.append(runner)
        return runner

    def job(self, job_id, mode):
        job_root = self.root / "runs" / job_id
        job_root.mkdir(parents=True, mode=0o700, exist_ok=True)
        (job_root / "mode").write_text(mode)
        return job_root, installer_plan(self.uv, job_root)

    def tearDown(self):
        for runner in self.runners:
            for owned in list(runner._owned.values()):
                if owned.timer:
                    owned.timer.cancel()
                if owned.process.poll() is None:
                    os.killpg(owned.process.pid, signal.SIGKILL)
                    owned.process.wait()

    def settle(self, runner, job_id):
        self.assertTrue(wait_for(lambda: runner.poll(job_id).kind != "running"))
        return runner.poll(job_id)

    # -- running ---------------------------------------------------------------------------------------------
    def test_success_and_failure_report_the_exit_code(self):
        runner = self.runner()
        _, plan_ok = self.job(A, "ok")
        _, plan_fail = self.job(B, "fail")
        runner.start(A, plan_ok)
        runner.start(B, plan_fail)
        self.assertEqual(self.settle(runner, A), RunnerStatus("exited", 0))
        self.assertEqual(self.settle(runner, B), RunnerStatus("exited", 3))

    def test_child_gets_exactly_the_plan_and_nothing_ambient(self):
        os.environ["MODELFORGE_TEST_AMBIENT"] = "leak"
        self.addCleanup(os.environ.pop, "MODELFORGE_TEST_AMBIENT", None)
        runner = self.runner()
        job_root, plan = self.job(A, "ok")
        runner.start(A, plan)
        self.settle(runner, A)
        seen = dict(line.split("=", 1) for line in (job_root / "seen-env").read_text().splitlines() if "=" in line)
        seen.pop("PWD", None)
        seen.pop("OLDPWD", None)
        seen.pop("SHLVL", None)
        seen.pop("_", None)
        self.assertEqual(seen, plan.env)
        self.assertEqual((job_root / "seen-argv").read_text().splitlines(), list(plan.argv[1:]))
        self.assertEqual(Path((job_root / "seen-cwd").read_text().strip()).resolve(), job_root / "home")

    # -- refusals --------------------------------------------------------------------------------------------
    def test_refuses_any_plan_that_is_not_the_fixed_one(self):
        runner = self.runner()
        job_root, plan = self.job(A, "ok")
        import dataclasses

        for changed in (
            dataclasses.replace(plan, argv=(*plan.argv, "--extra")),
            dataclasses.replace(plan, argv=("/bin/echo", *plan.argv[1:])),
            dataclasses.replace(plan, env={**plan.env, "UV_INDEX_URL": "https://example.invalid"}),
            dataclasses.replace(plan, venv=str(self.base / "elsewhere")),
        ):
            with self.assertRaises(ProcessRefused):
                runner.start(A, changed)
        self.assertEqual(runner.poll(A), RunnerStatus("absent"))  # nothing was started, nothing was marked

    def test_refuses_a_plan_for_a_different_job_root(self):
        runner = self.runner()
        _, plan_b = self.job(B, "ok")
        self.job(A, "ok")
        with self.assertRaises(ProcessRefused):
            runner.start(A, plan_b)

    def test_refuses_bad_ids_and_unsafe_tool_or_root(self):
        runner = self.runner()
        _, plan = self.job(A, "ok")
        for bad in ("../x", "A" * 32, "a" * 31, 7):
            with self.assertRaises(ProcessRefused):
                runner.start(bad, plan)
        link = self.base / "uvlink"
        link.symlink_to(self.uv)
        with self.assertRaises(ProcessRefused):
            UvInstallProcessRunner(self.root, link).start(A, installer_plan(link, self.root / "runs" / A))
        plain = self.base / "plain"
        plain.write_text("x")
        with self.assertRaises(ProcessRefused):
            UvInstallProcessRunner(self.root, plain).start(A, installer_plan(plain, self.root / "runs" / A))
        with self.assertRaises(ProcessRefused):
            UvInstallProcessRunner(Path("relative"), self.uv)
        open_root = self.base / "open"
        open_root.mkdir(mode=0o755)
        open_root.chmod(0o755)
        with self.assertRaises(ProcessRefused):
            UvInstallProcessRunner(open_root, self.uv)
        with self.assertRaises(ProcessRefused):
            UvInstallProcessRunner(self.root, self.uv, timeout_seconds=0)

    def test_a_job_starts_at_most_once_even_across_a_restart(self):
        runner = self.runner()
        job_root, plan = self.job(A, "ok")
        runner.start(A, plan)
        self.settle(runner, A)
        with self.assertRaises(ProcessRefused):
            runner.start(A, plan)
        with self.assertRaises(ProcessRefused):
            self.runner().start(A, plan)

    # -- bounds ----------------------------------------------------------------------------------------------
    def test_time_limit_kills_the_whole_group(self):
        runner = self.runner(timeout_seconds=0.5, stop_grace_seconds=2)
        job_root, plan = self.job(A, "hang")
        runner.start(A, plan)
        self.assertTrue(wait_for(lambda: (job_root / "child-pid").exists() and (job_root / "child-pid").read_text().strip()))
        child = int((job_root / "child-pid").read_text())
        status = self.settle(runner, A)
        self.assertEqual(status.kind, "exited")
        self.assertNotEqual(status.exit_code, 0)
        self.assertTrue(wait_for(lambda: not alive(child)))
        self.assertTrue(json.loads((self.root / "uv-process" / f"{A}.exit").read_text())["timed_out"])

    def test_stop_ends_the_group_and_reports_it(self):
        runner = self.runner(stop_grace_seconds=2)
        job_root, plan = self.job(A, "hang")
        runner.start(A, plan)
        self.assertTrue(wait_for(lambda: (job_root / "child-pid").exists() and (job_root / "child-pid").read_text().strip()))
        child = int((job_root / "child-pid").read_text())
        self.assertEqual(runner.poll(A), RunnerStatus("running"))
        status = runner.stop(A)
        self.assertEqual(status.kind, "exited")
        self.assertNotEqual(status.exit_code, 0)
        self.assertTrue(wait_for(lambda: not alive(child)))
        self.assertEqual(runner.stop(A), status)  # stopping again just reports

    # -- restart ---------------------------------------------------------------------------------------------
    def test_after_restart_a_running_job_is_unknown_and_never_signalled(self):
        first = self.runner()
        job_root, plan = self.job(A, "hang")
        first.start(A, plan)
        self.assertTrue(wait_for(lambda: (job_root / "self-pid").exists() and (job_root / "self-pid").read_text().strip()))
        pid = int((job_root / "self-pid").read_text())
        second = self.runner()
        self.assertEqual(second.poll(A), RunnerStatus("unknown"))
        self.assertEqual(second.stop(A), RunnerStatus("unknown"))
        self.assertTrue(alive(pid))  # the second runner didn't touch it
        self.assertEqual(first.stop(A).kind, "exited")  # the owner still can

    def test_after_restart_a_recorded_exit_is_reported_and_unknown_jobs_are_absent(self):
        first = self.runner()
        _, plan = self.job(A, "fail")
        first.start(A, plan)
        self.settle(first, A)
        second = self.runner()
        self.assertEqual(second.poll(A), RunnerStatus("exited", 3))
        self.assertEqual(second.poll(C), RunnerStatus("absent"))
        self.assertEqual(second.stop(C), RunnerStatus("absent"))
        # a start marker with no recorded exit and no owned process is unknown, not absent
        (self.root / "uv-process" / f"{B}.started").write_text("started\n")
        self.assertEqual(second.poll(B), RunnerStatus("unknown"))

    def test_records_hold_no_argv_env_or_paths(self):
        runner = self.runner()
        _, plan = self.job(A, "ok")
        runner.start(A, plan)
        self.settle(runner, A)
        for path in (self.root / "uv-process").iterdir():
            text = path.read_text()
            self.assertNotIn(str(self.base), text)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode) & 0o077, 0)
