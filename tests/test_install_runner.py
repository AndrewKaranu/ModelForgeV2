"""Install orchestration (#69) with a fake runner and synthetic bundles. No process, network, uv, GPU or real data."""

import ast
import dataclasses
import hashlib
import stat
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from modelforge import install_runner
from modelforge.install_job_journal import (
    CANCELLED, FAILED, PENDING, RUNNING, SUCCEEDED, ConfirmationMismatch, IllegalTransition, InvalidInput, UnknownJob,
)
from modelforge.install_runner import (
    CancelUnconfirmed, Consent, InstallOrchestrator, LaunchRefused, NotActivatable, PlanMismatch, RunnerStatus,
    plan_digest,
)
from modelforge.release_bundle import BundleError, build_bundle

try:
    from test_release_bundle import RUNTIME, ROOT_PYPROJECT, make_wheel
except ImportError:  # run as tests.test_install_runner
    from tests.test_release_bundle import RUNTIME, ROOT_PYPROJECT, make_wheel

REPO = Path(__file__).resolve().parents[1]
A, B, C = "a" * 32, "b" * 32, "c" * 32
UV = Path("/opt/fixture/uv")
RUNNING_ = RunnerStatus("running")
ABSENT = RunnerStatus("absent")
UNKNOWN = RunnerStatus("unknown")


def exited(code):
    return RunnerStatus("exited", code)


class FakeRunner:
    """Scripted stand-in. Records every call; `status` is what poll and stop report next."""

    def __init__(self, status=ABSENT, stop=None, start_error=None):
        self.started: list[tuple[str, object]] = []
        self.stopped: list[str] = []
        self.status, self.stop_status, self.start_error = status, stop, start_error

    def start(self, job_id, plan):
        self.started.append((job_id, plan))
        if self.start_error:
            raise self.start_error
        self.status = RUNNING_

    def poll(self, job_id):
        return self.status

    def stop(self, job_id):
        self.stopped.append(job_id)
        if self.stop_status is not None:
            self.status = self.stop_status
        return self.status


def tree_digest(path: Path) -> str:
    digest = hashlib.sha256()
    for item in sorted(path.rglob("*")):
        digest.update(str(item.relative_to(path)).encode())
        if item.is_file():
            digest.update(item.read_bytes())
    return digest.hexdigest()


class Fixture(TestCase):
    def setUp(self):
        self.temp = self.enterContext(TemporaryDirectory())
        self.dir = Path(self.temp).resolve()
        wheel_dir = self.dir / "wheel"
        wheel_dir.mkdir()
        self.source = self.dir / "source"
        result = build_bundle(make_wheel(wheel_dir), ROOT_PYPROJECT, RUNTIME, self.source)
        self.assertEqual(result.findings, [])
        self.digest = result.manifest_sha256
        self.state = self.dir / "state"
        self.active = self.dir / "active-runtime"  # stands in for the live runtime: it must never change
        (self.active / ".venv").mkdir(parents=True)
        (self.active / ".venv" / "marker").write_text("live")
        self.active_before = tree_digest(self.active)
        self.runner = FakeRunner()
        self.orch = self.make()

    def make(self, runner=None):
        return InstallOrchestrator(self.state, runner or self.runner, UV, trusted_bundle_digest=self.digest)

    def consent(self, job_id=A, orch=None, bundle=None):
        _, digest = (orch or self.orch).plan_for(job_id)
        return Consent(job_id, digest, bundle or self.digest)

    def start(self, job_id=A, **kw):
        return self.orch.start(self.consent(job_id, **kw), self.source)

    def events(self, job_id=A, orch=None):
        return [e["event"] for e in (orch or self.orch).evidence(job_id)]


class SuccessTests(Fixture):
    def test_consent_verifies_stages_launches_once_inside_the_job_root(self):
        job = self.start()
        self.assertEqual(job.state, RUNNING)
        (job_id, plan), = self.runner.started
        root = self.state / "runs" / A
        self.assertEqual(plan, self.orch.plan_for(A)[0])
        self.assertTrue(install_runner._plan_confined(plan, root))
        self.assertTrue((root / "bundle" / "release-bundle.json").is_file())
        self.assertEqual(stat.S_IMODE(root.stat().st_mode), 0o700)
        self.assertEqual(self.orch.journal.get(A).bundle_digest, self.digest)
        self.assertEqual(self.orch.journal.get(A).plan_hash, plan_digest(plan))
        self.assertEqual(tree_digest(self.active), self.active_before)
        self.assertEqual(self.events(), ["prepared", "launched"])

    def test_progress_is_exposed_as_evidence_and_success_needs_exit_zero(self):
        self.start()
        self.runner.status = RunnerStatus("running", phase="resolving")
        self.orch.refresh(A)
        self.orch.refresh(A)  # the same phase isn't recorded twice
        self.runner.status = RunnerStatus("running", phase="installing")
        self.orch.refresh(A)
        self.assertEqual(self.orch.journal.get(A).state, RUNNING)
        with self.assertRaises(NotActivatable):
            self.orch.installed_environment(A)
        self.runner.status = exited(0)
        self.assertEqual(self.orch.refresh(A).state, SUCCEEDED)
        phases = [e["phase"] for e in self.orch.evidence(A) if e["event"] == "progress"]
        self.assertEqual(phases, ["resolving", "installing"])
        self.assertEqual(self.orch.installed_environment(A), self.state / "runs" / A / "venv")

    def test_evidence_holds_no_paths_argv_or_environment(self):
        self.start()
        text = (self.state / "records" / f"{A}.events").read_text()
        self.assertNotIn(self.temp, text)
        self.assertNotIn("sync", text)
        self.assertEqual(stat.S_IMODE((self.state / "records" / f"{A}.events").stat().st_mode), 0o600)


class RefusalTests(Fixture):
    def test_a_plan_digest_the_user_did_not_see_is_refused_before_any_write(self):
        with self.assertRaises(PlanMismatch):
            self.orch.start(Consent(A, "0" * 64, self.digest), self.source)
        self.assertEqual(list((self.state / "journal" / "jobs").iterdir()), [])
        self.assertEqual(list((self.state / "runs").iterdir()), [])
        self.assertEqual(self.runner.started, [])

    def test_a_consent_for_another_job_root_does_not_fit(self):
        other = self.consent(B)
        with self.assertRaises(PlanMismatch):
            self.orch.start(Consent(A, other.plan_digest, self.digest), self.source)

    def test_bad_job_id_refused(self):
        with self.assertRaises(InvalidInput):
            self.orch.start(Consent("../x", "0" * 64, self.digest), self.source)

    def test_untrusted_bundle_digest_never_launches_and_leaves_nothing_staged(self):
        with self.assertRaises(BundleError):
            self.orch.start(self.consent(bundle="9" * 64), self.source)
        self.assertEqual(self.runner.started, [])
        with self.assertRaises(UnknownJob):
            self.orch.journal.get(A)
        self.assertFalse((self.state / "runs" / A).exists())

    def test_a_tampered_source_is_refused(self):
        wheel = next((self.source / "wheels").iterdir())
        wheel.write_bytes(wheel.read_bytes() + b"x")
        with self.assertRaises(BundleError):
            self.start()
        self.assertEqual(self.runner.started, [])
        self.assertFalse((self.state / "runs" / A / "bundle").exists())

    def test_same_confirmation_with_a_different_bundle_digest_is_refused(self):
        self.start()
        with self.assertRaises(ConfirmationMismatch):
            self.orch.start(self.consent(bundle="9" * 64), self.source)
        self.assertEqual(len(self.runner.started), 1)

    def test_a_plan_that_leaves_the_job_root_is_not_confined(self):
        plan = self.orch.plan_for(A)[0]
        root = self.state / "runs" / A
        for field in ("venv", "uv_cache", "python_dir", "staged_bundle"):
            self.assertFalse(install_runner._plan_confined(dataclasses.replace(plan, **{field: str(self.active / ".venv")}), root))
        env = dict(plan.env, UV_PROJECT_ENVIRONMENT=str(self.active / ".venv"))
        self.assertFalse(install_runner._plan_confined(dataclasses.replace(plan, env=env), root))
        self.assertTrue(install_runner._plan_confined(plan, root))


class FailureTests(Fixture):
    def test_nonzero_exit_fails_and_can_never_be_activated(self):
        self.start()
        self.runner.status = exited(3)
        self.assertEqual(self.orch.refresh(A).state, FAILED)
        with self.assertRaises(NotActivatable):
            self.orch.installed_environment(A)
        self.assertEqual(self.orch.evidence(A)[-1], {"event": "exited", "exit_code": 3})
        self.assertEqual(tree_digest(self.active), self.active_before)

    def test_replay_of_a_failed_job_returns_it_and_launches_nothing(self):
        self.start()
        self.runner.status = exited(1)
        self.orch.refresh(A)
        again = self.start()
        self.assertEqual((again.state, len(self.runner.started)), (FAILED, 1))
        self.assertEqual(self.orch.evidence(A).count({"event": "launched"}), 1)

    def test_a_lost_process_with_no_exit_status_is_a_failure(self):
        self.start()
        self.runner.status = ABSENT
        self.assertEqual(self.orch.refresh(A).state, FAILED)

    def test_a_runner_that_cannot_say_changes_nothing(self):
        self.start()
        self.runner.status = UNKNOWN
        self.assertEqual(self.orch.refresh(A).state, RUNNING)
        self.assertEqual(self.events()[-1], "unconfirmed")

    def test_launch_error_is_settled_and_never_retried(self):
        self.runner.start_error = OSError("boom")
        with self.assertRaises(LaunchRefused):
            self.start()
        self.assertEqual(self.orch.journal.get(A).state, FAILED)  # poll said absent
        self.assertEqual(self.start().state, FAILED)
        self.assertEqual(len(self.runner.started), 1)

    def test_launch_error_with_an_unknown_process_stays_running_and_is_not_relaunched(self):
        self.runner.start_error = OSError("boom")
        self.runner.status = UNKNOWN
        with self.assertRaises(LaunchRefused):
            self.start()
        self.assertEqual(self.orch.journal.get(A).state, RUNNING)
        self.assertEqual(self.start().state, RUNNING)
        self.assertEqual(len(self.runner.started), 1)


class CancelTests(Fixture):
    def test_pending_cancel_needs_no_runner(self):
        self.orch.journal.confirm(A, self.consent().plan_digest, self.digest)
        self.assertEqual(self.orch.cancel(A).state, CANCELLED)
        self.assertEqual(self.runner.stopped, [])
        self.assertEqual(self.start().state, CANCELLED)  # replay: no launch
        self.assertEqual(self.runner.started, [])

    def test_running_cancel_ends_only_after_the_runner_confirms_the_stop(self):
        self.start()
        self.runner.stop_status = RUNNING_  # asked, but still alive
        with self.assertRaises(CancelUnconfirmed):
            self.orch.cancel(A)
        self.assertEqual(self.orch.journal.get(A).state, RUNNING)
        self.runner.stop_status = UNKNOWN
        with self.assertRaises(CancelUnconfirmed):
            self.orch.cancel(A)
        self.assertEqual(self.orch.journal.get(A).state, RUNNING)
        self.runner.stop_status = exited(-15)
        job = self.orch.cancel(A)
        self.assertEqual(job.state, CANCELLED)
        self.assertEqual(self.orch.cancel(A), job)  # idempotent
        self.assertEqual(self.start().state, CANCELLED)
        self.assertEqual(len(self.runner.started), 1)
        with self.assertRaises(NotActivatable):
            self.orch.installed_environment(A)

    def test_cancel_after_the_install_already_finished_reports_success_honestly(self):
        self.start()
        self.runner.stop_status = exited(0)
        self.assertEqual(self.orch.cancel(A).state, SUCCEEDED)

    def test_cancel_of_a_finished_failed_job_is_refused(self):
        self.start()
        self.runner.status = exited(1)
        with self.assertRaises(IllegalTransition):
            self.orch.cancel(A)
        self.assertEqual(self.runner.stopped, [])


class RestartTests(Fixture):
    def restart(self, status):
        runner = FakeRunner(status)
        return self.make(runner), runner

    def test_running_job_survives_restart_without_a_second_launch(self):
        self.start()
        orch, runner = self.restart(RUNNING_)
        self.assertEqual([j.state for j in orch.recover()], [RUNNING])
        self.assertEqual(orch.start(self.consent(orch=orch), self.source).state, RUNNING)  # replay of consent
        self.assertEqual(runner.started, [])
        self.assertEqual(len(self.runner.started), 1)

    def test_restart_settles_from_the_runner_and_never_launches(self):
        for status, state in ((exited(0), SUCCEEDED), (exited(2), FAILED), (ABSENT, FAILED), (UNKNOWN, RUNNING)):
            with self.subTest(status=status):
                self.state = self.dir / f"state-{state}-{status.kind}"
                self.runner = FakeRunner()
                self.orch = self.make()
                self.start()
                orch, runner = self.restart(status)
                self.assertEqual(orch.recover()[0].state, state)
                self.assertEqual(runner.started, [])
                self.assertEqual(orch.recover()[0].state, state)  # recovering again changes nothing more

    def test_crash_after_intent_before_running_never_launches_and_fails(self):
        self.orch.journal.confirm(A, self.consent().plan_digest, self.digest)
        (self.state / "records" / f"{A}.intent").write_bytes(b"launch intent\n")  # the crash point
        orch, runner = self.restart(ABSENT)
        self.assertEqual(orch.recover()[0].state, FAILED)
        self.assertEqual(orch.start(self.consent(orch=orch), self.source).state, FAILED)
        self.assertEqual(runner.started, [])
        self.assertIn("interrupted_before_launch", self.events(orch=orch))

    def test_consented_but_never_prepared_job_stays_pending_and_is_not_auto_started(self):
        self.orch.journal.confirm(A, self.consent().plan_digest, self.digest)
        orch, runner = self.restart(ABSENT)
        self.assertEqual(orch.recover()[0].state, PENDING)
        self.assertEqual(runner.started, [])
        self.assertEqual(orch.start(self.consent(orch=orch), self.source).state, RUNNING)  # only an explicit start
        self.assertEqual(len(runner.started), 1)

    def test_cancel_after_restart_still_needs_confirmation(self):
        self.start()
        orch, runner = self.restart(RUNNING_)
        runner.stop_status = RUNNING_
        with self.assertRaises(CancelUnconfirmed):
            orch.cancel(A)
        runner.stop_status = ABSENT
        self.assertEqual(orch.cancel(A).state, CANCELLED)

    def test_jobs_are_independent(self):
        self.start(A)
        self.start(B)
        self.assertEqual([j for j, _ in self.runner.started], [A, B])
        self.assertNotEqual(self.orch.plan_for(A)[1], self.orch.plan_for(B)[1])
        self.runner.status = exited(1)
        self.assertEqual(self.orch.refresh(A).state, FAILED)
        self.assertEqual(self.orch.journal.get(B).state, RUNNING)


class BoundaryTests(TestCase):
    def test_module_starts_no_process_and_only_installer_modules_import_it(self):
        source = (REPO / "packages" / "modelforge" / "install_runner.py").read_text()
        imported = set()
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                imported |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                imported.add((node.module or "").split(".")[0])
        self.assertFalse(imported & {"subprocess", "socket", "urllib", "http", "asyncio", "multiprocessing", "requests"})
        for path in (REPO / "packages").rglob("*.py"):
            if path.name not in {"install_runner.py", "uv_install_process.py", "runtime_activation.py", "runtime_apply_api.py", "runtime_apply_config.py"}:
                self.assertNotIn("install_runner", path.read_text(), path.name)

    def test_there_is_no_activation_entry_point(self):
        names = {n for n in dir(InstallOrchestrator) if not n.startswith("_")}
        self.assertFalse({n for n in names if "activate" in n.lower() or n in {"apply", "execute"}})
