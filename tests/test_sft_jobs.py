"""Training attempts with real processes: normal runs, crashes, restarts, cancellation, and output."""

import io
import json
import os
import shutil
import signal
import socket
import sqlite3
import stat
import subprocess
import sys
import time
from contextlib import closing, contextmanager
from hashlib import sha256
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from local_client import TestClient
from run_controls import cancel, confirmed, confirmed_over_http, retry
from sft_controller import RECIPE, ROOT, setup

from modelforge.api import build_local_app
from modelforge.dataset_contracts import DatasetManifest
from modelforge.dataset_store import DatasetStore
from modelforge.job_ledger import JobError, JobLedger
from modelforge.local_attempt_host import LocalAttemptHost
from modelforge.process_lock import gpu_lock_path, is_locked, try_lock
from modelforge.run_contracts import RetryRunRequest, SftJobRequest, TrainingOptions
from modelforge.sft_jobs import SftCoordinator
from modelforge.training_contracts import SftConfigError, validate_run_events
from modelforge.worker_protocol import AttemptSpec, write_new

FIXTURES = ROOT / "runtimes/unsloth/fixtures"
PRIVATE = "PRIVATE-ROW-TEXT"
SECRETS = {"OPENROUTER_API_KEY": "secret-openrouter", "HF_TOKEN": "secret-hf", "UNRELATED": "secret-other"}
ENDED = {"succeeded", "failed", "cancelled", "interrupted"}
DISCONNECTED = ("interrupted", "worker_disconnected")
# What cleanup removes from an attempt's folder. The last one is Unsloth's generated code.
LARGE = ["inputs", "outbox", "unsloth_compiled_cache"]


def publish(store, name):
    manifest = DatasetManifest.model_validate_json((FIXTURES / f"spike-{name}.manifest.json").read_bytes())
    for suffix in ("messages", "rows"):
        store.artifacts.put(io.BytesIO((FIXTURES / f"spike-{name}.{suffix}.jsonl").read_bytes()))
    ref = store.publish(manifest)
    return {"dataset_id": manifest.dataset_id, "version_id": manifest.version_id, "manifest": ref.model_dump()}


def make_request(store, **changes):
    return SftJobRequest.model_validate_json(json.dumps({"kind": "sft", "sft": {
        "schema_version": 1, "method": "sft_lora",
        "recipe": {"recipe_id": RECIPE.recipe_id, "recipe_version": RECIPE.recipe_version},
        "train_dataset": publish(store, "train"), "validation_dataset": publish(store, "validation"), **changes,
    }}))


def row_issue(number):
    return {"code": "dataset_incompatible", "message": "Too long.",
            "row": {"split": "train", "row_id": f"row-{number}", "reason": "too_long"}}


@skipUnless(os.name == "posix", "training needs POSIX locks and process groups")
class TrainingTestCase(TestCase):
    def setUp(self):
        self.temporary = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.root, self.control = self.temporary / "data", self.temporary / "control"
        self.control.mkdir()
        self.enterContext(patch.dict(os.environ, {
            "XDG_STATE_HOME": str(self.temporary / "state"), "MODELFORGE_DATA_DIR": str(self.root),
            "MODELFORGE_WEB_DIST": "", **SECRETS,
        }))
        self.store = DatasetStore(self.root)
        self.ledger = JobLedger(self.store.artifacts)
        self.ledger.migrate()
        self.request = make_request(self.store)
        self.addCleanup(self.end_every_process)
        self.plan()
        self.training = self.new_coordinator()

    def plan(self, **stages):
        draft = self.control / "plan.draft"
        draft.write_text(json.dumps(stages))
        draft.replace(self.control / "plan.json")

    def release(self, name):
        (self.control / name).touch()

    def stages(self, stage=None):
        path = self.control / "stages.jsonl"
        found = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        return [item for item in found if stage in (None, item["stage"])]

    def new_coordinator(self, root=None):
        """As after a restart: nothing is remembered except what's on disk."""
        worker = setup(self.control)
        host = LocalAttemptHost(root or self.root, worker.command)
        return SftCoordinator(self.ledger, self.store, host, worker.recipes)

    def folder(self, run):
        return self.root / "attempts" / run.attempt_id

    def spec(self, run):
        return AttemptSpec.model_validate_json((self.folder(run) / "spec.json").read_bytes())

    def end_every_process(self):
        host = LocalAttemptHost(self.root)
        for folder in (self.root / "attempts").glob("[!.]*"):
            host.request_stop(folder.name)
            deadline = time.monotonic() + 3
            host.kill(folder.name)
            while is_locked(folder / "attempt.lock") and time.monotonic() < deadline:
                time.sleep(0.05)
        # If a test fails, this ends anything left. Only this test uses this path.
        try:
            subprocess.run(["pkill", "-KILL", "-f", str(self.temporary)], capture_output=True)
        except FileNotFoundError:
            pass

    def submit(self, key="run"):
        return self.training.submit(self.request, key)

    def drive(self, condition, *, training=None, seconds=25):
        """Run the coordinator until the condition is true."""
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            (training or self.training).tick()
            if found := condition():
                return found
            time.sleep(0.03)
        self.fail("The condition wasn't met in time")

    def wait(self, condition, seconds=20):
        """Wait without running the coordinator."""
        deadline = time.monotonic() + seconds
        while not (found := condition()):
            if time.monotonic() > deadline:
                self.fail("The condition wasn't met in time")
            time.sleep(0.02)
        return found

    def finish(self, run, **options):
        """Run the coordinator until the run ends and every process is released."""
        def ended():
            current = self.ledger.get(run.run_id)
            return current if current.state in ENDED and not current.worker_active else None
        return self.drive(ended, **options)

    @contextmanager
    def changed_supervisor(self, *changes):
        """Run these lines in each new supervisor before it starts."""
        code = "\n".join((
            "import os, signal, sys, modelforge.sft_supervisor as supervisor", *changes,
            "sys.exit(supervisor.main(sys.argv[1:]))",
        ))
        real = subprocess.Popen

        def popen(command, **options):
            arguments = command[command.index("modelforge.sft_supervisor") + 1:]
            return real([command[0], "-c", code, *arguments], **options)

        with patch("modelforge.local_attempt_host.subprocess.Popen", popen):
            yield

    @contextmanager
    def recorded_guards(self):
        """Save each new guard's process ID, so tests don't need to list other programs' processes."""
        path = str(self.control / "guard.pid")
        with self.changed_supervisor(
            "start = supervisor.Guard.start",
            "def recorded(folder):",
            "    guard = start(folder)",
            f"    open({path!r}, 'w').write(str(guard.pid))",
            "    return guard",
            "supervisor.Guard.start = recorded",
        ):
            yield

    def guard(self):
        return int((self.control / "guard.pid").read_text())

    def start_until_waiting(self, stage, run=None, **options):
        self.plan(**{stage: {"wait_for": "go", **options}})
        run = run or self.submit()
        self.drive((self.control / f"{stage}.waiting").exists)
        # Save everything the attempt has reported so far.
        self.training.tick()
        return self.ledger.get(run.run_id)

    def events(self, run):
        found, after = [], 0
        while True:
            page = self.ledger.events(run.run_id, after, 100)
            found.extend(page.events)
            after = page.next_after
            if not page.has_more:
                self.assertEqual(validate_run_events(found), self.ledger.get(run.run_id).state)
                return found

    def outcome(self, run):
        return run.state, run.error.code if run.error else None

    def assert_succeeded_once(self, run):
        self.assertEqual(self.outcome(run), ("succeeded", None))
        types = [event.payload.type for event in self.events(run)]
        self.assertEqual([types.count(kind) for kind in (
            "preflight_completed", "attempt_pinned", "log", "metric", "artifact_ready")], [1, 1, 1, 3, 1])
        self.assertEqual([item["stage"] for item in self.stages()], ["preflight", "train", "verify"])
        artifact = self.ledger.artifact(run.run_id)
        self.assertEqual((artifact.run_id, artifact.attempt_id), (run.run_id, run.attempt_id))
        for file in artifact.files:
            with self.store.artifacts.open(file.artifact):
                pass


class TrainingRunTests(TrainingTestCase):
    def test_a_run_saves_its_values_before_training_and_publishes_its_model(self):
        run = self.finish(self.submit())
        self.assert_succeeded_once(run)
        attempt = self.ledger.attempt(run.run_id, run.attempt_id)
        artifact = self.ledger.artifact(run.run_id)
        self.assertEqual((artifact.resolved_config, artifact.runtime), (attempt.resolved_config, attempt.runtime))
        self.assertEqual(attempt.resolved_config.precision, "bf16")
        self.assertEqual({file.path for file in artifact.files}, {
            "adapter_config.json", "adapter_model.safetensors", "tokenizer.json", "tokenizer_config.json"})
        self.assertIsNotNone(attempt.released_at)
        self.assertEqual((run.worker.worker_id, run.worker.health), ("local", "disconnected"))
        self.assertTrue(self.ledger.preflight(run.run_id, run.attempt_id).passed)

        # The config and runtime were in the journal and on disk before the train stage started.
        train = self.stages("train")[0]
        self.assertEqual(train["journal"], ["preflight_reported", "values_pinned", "state_entered"])
        self.assertEqual(train["saved"], ["resolved-config.json", "runtime.json"])
        self.assertEqual([(item["stage"], item["environment"].get("HF_HUB_OFFLINE")) for item in self.stages()],
                         [("preflight", None), ("train", "1"), ("verify", "1")])
        # Each stage is a new process with the same supervisor.
        self.assertEqual(len({item["pid"] for item in self.stages()}), 3)
        self.assertEqual(len({item["parent"] for item in self.stages()}), 1)

        # Large files are removed. Records and output are kept, and they're private.
        names = {path.name for path in self.folder(run).iterdir()}
        self.assertFalse({"inputs", "outbox"} & names)
        self.assertLessEqual({"spec.json", "journal.jsonl", "worker.log", "started.json", "stop"}, names)
        self.assertEqual(stat.S_IMODE(self.folder(run).stat().st_mode), 0o700)
        for path in self.folder(run).iterdir():
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600, path.name)

    def test_events_keep_the_workers_times(self):
        run = self.finish(self.submit())
        recorded = {}
        for line in (self.folder(run) / "journal.jsonl").read_text().splitlines():
            message = json.loads(line)
            recorded[message["at"]] = message["number"]
        events = [event for event in self.events(run) if event.payload.type in ("metric", "log", "attempt_pinned")]
        self.assertEqual([recorded[json.loads(event.model_dump_json())["at"]] for event in events], [2, 4, 5, 6, 7])

    def test_preflight_lists_some_issues_and_saves_them_all(self):
        self.plan(preflight={"dataset_issues": [row_issue(number) for number in range(60)]})
        run = self.finish(self.submit())
        self.assertEqual(self.outcome(run), ("failed", "dataset_incompatible"))
        self.assertIn("60 rows", run.error.message)
        event = next(event.payload for event in self.events(run) if event.payload.type == "preflight_completed")
        self.assertEqual((event.passed, len(event.dataset_issues), event.total_dataset_issues), (False, 50, 60))
        self.assertEqual(len(self.ledger.preflight(run.run_id, run.attempt_id).dataset_issues), 60)
        self.assertEqual(len(self.stages()), 1)
        self.assertIsNone(self.ledger.attempt(run.run_id, run.attempt_id).resolved_config)

    def test_worker_problems_can_be_retried_but_dataset_problems_cannot(self):
        issue = {"code": "compiler_missing", "message": "Install a compiler."}
        self.plan(preflight={"worker_issues": [issue]})
        run = self.finish(self.submit())
        self.assertEqual(self.outcome(run), ("interrupted", "worker_incompatible"))
        self.assertEqual(self.ledger.preflight(run.run_id, run.attempt_id).worker_issues[0].code, "compiler_missing")
        self.plan(preflight={"worker_issues": [issue], "dataset_issues": [row_issue(1)]})
        retry(self.ledger, run.run_id, run.attempt_id)
        self.assertEqual(self.outcome(self.finish(run)), ("failed", "dataset_incompatible"))

    def test_every_attempt_must_use_the_runs_first_saved_config(self):
        self.plan(train={"kill": True})
        run = self.finish(self.submit())
        first = self.ledger.attempt(run.run_id, run.attempt_id).resolved_config
        self.assertEqual(first.precision, "bf16")
        # Changing the recipes doesn't affect this run.
        self.training.recipes = {RECIPE.recipe_id: RECIPE.model_copy(update={"recipe_version": 99})}
        self.plan(preflight={"precision": "fp16"})
        retry(self.ledger, run.run_id, run.attempt_id)
        run = self.finish(run)
        self.assertEqual(self.outcome(run), ("interrupted", "worker_incompatible"))
        self.assertIn("uses bf16", run.error.message)
        self.plan()
        retry(self.ledger, run.run_id, run.attempt_id)
        run = self.finish(run)
        self.assertEqual((run.state, run.attempt_number), ("succeeded", 3))
        self.assertEqual(self.ledger.attempt(run.run_id, run.attempt_id).resolved_config, first)

    def test_stage_failures_have_typed_safe_results(self):
        def failure(code, retryable):
            return {"fail": {"code": code, "message": "Safe message.", "retryable": retryable}}

        crash = ("interrupted", "runtime_error")
        damaged = ("interrupted", "artifact_invalid")
        metric = '{"type":"metric","step":1,"epoch":0.1,"loss":1.0}\n'
        cases = {
            "killed": ("train", {"kill": True, "print": PRIVATE}, crash),
            "exited early": ("preflight", {"exit": 0}, crash),
            "error exit": ("verify", {"exit": 1}, crash),
            "error exit after its result": ("train", {"exit_after": 1}, crash),
            "out of memory": ("train", failure("out_of_memory", False), ("failed", "out_of_memory")),
            "base model": ("preflight", failure("base_model_unavailable", True), ("interrupted", "base_model_unavailable")),
            "failed reload": ("verify", failure("artifact_invalid", False), ("failed", "artifact_invalid")),
            "failure, then a crash": ("train", {**failure("non_finite_loss", False), "kill": True}, ("failed", "non_finite_loss")),
            "unreadable message": ("train", {"raw": f"{PRIVATE}\n"}, crash),
            "unexpected message": ("preflight", {"raw": metric}, crash),
            "another stage's result": ("verify", {"raw": '{"type":"training_done","metrics":'
                '{"global_steps":1,"supervised_tokens":1,"final_train_loss":1.0}}\n'}, crash),
            "two results": ("preflight", {"results": 2}, crash),
            "incomplete model": ("train", {"files": {"adapter_config.json": "{}"}}, damaged),
            "no model files": ("train", {"files": {}}, damaged),
            "training state in the model": ("train", {"files": {
                "adapter_config.json": "{}", "adapter_model.safetensors": "x", "optimizer.pt": "x"}}, damaged),
            "link in the model": ("train", {"link": True}, damaged),
            "model changed while verifying": ("verify", {"change_model": True}, damaged),
        }
        # Later checks would also stop these, so the message shows that the supervisor did.
        messages = {
            "unexpected message": "sent an unexpected message", "another stage's result": "sent an unexpected message",
            "unreadable message": "couldn't be read", "two results": "sent two results",
            "incomplete model": "didn't save a usable model", "model changed while verifying": "changed during verification",
        }
        for name, (stage, plan, expected) in cases.items():
            with self.subTest(name):
                self.plan(**{stage: plan})
                run = self.finish(self.submit(name))
                self.assertEqual(self.outcome(run), expected)
                self.assertIn(messages.get(name, ""), run.error.message)
                self.assertEqual(run.error.retryable, expected[0] == "interrupted")
                self.assertIsNone(run.artifact)
                shown = "".join(event.model_dump_json() for event in self.events(run))
                self.assertNotIn(PRIVATE, shown)
                self.assertEqual(stage, self.stages()[-1]["stage"])

    def test_a_supervisor_that_cannot_start_stops_being_launched(self):
        for name, command in (("missing", (str(self.temporary / "missing"), "x")), ("broken", ("/usr/bin/false", "x"))):
            with self.subTest(name):
                self.training.host.command = command
                with patch.object(self.training.host, "launch", wraps=self.training.host.launch) as launch:
                    run = self.finish(self.submit(name))
                self.assertEqual(self.outcome(run), ("interrupted", "worker_incompatible"))
                self.assertEqual(launch.call_count, 3)
                self.assertTrue((self.folder(run) / "stop").exists())
        self.assertEqual(self.stages(), [])
        self.training.host.command = setup(self.control).command
        retry(self.ledger, run.run_id, run.attempt_id)
        self.assertEqual(self.finish(run).state, "succeeded")

    def test_missing_or_damaged_datasets_fail_before_launch(self):
        shard = DatasetManifest.model_validate_json(
            (FIXTURES / "spike-train.manifest.json").read_bytes()).shards[0].artifact
        for ref in (shard, self.request.sft.validation_dataset.manifest):
            path = self.store.artifacts.objects / ref.sha256
            content = path.read_bytes()
            for name, damage, code in (
                ("missing", path.unlink, "dataset_unavailable"),
                ("damaged", lambda: path.write_bytes(b"x" + content[1:]), "dataset_checksum_mismatch"),
            ):
                with self.subTest(name, size=ref.size_bytes):
                    run = self.submit(f"{name}-{ref.sha256}")
                    damage()
                    run = self.finish(run)
                    path.write_bytes(content)
                    self.assertEqual(self.outcome(run), ("failed", code))
                    self.assertFalse(self.folder(run).exists())
        self.assertEqual(self.stages(), [])


class OwnershipTests(TrainingTestCase):
    def test_launching_an_attempt_twice_runs_it_once(self):
        with patch.object(self.training.host, "launch", side_effect=self.training.host.launch) as launch:
            real = launch.side_effect
            launch.side_effect = lambda spec: (real(spec), real(spec))
            run = self.finish(self.submit())
        self.assert_succeeded_once(run)

    def test_a_recorded_start_blocks_another_one_even_without_a_journal(self):
        # As if the first supervisor stopped between recording its start and creating the journal.
        with patch.object(self.training.host, "launch"):
            run = self.submit()
            self.drive(lambda: self.ledger.attempt(run.run_id, run.attempt_id).launched_at)
        write_new(self.folder(run) / "started.json", b'{"pid": 4242}')
        late = LocalAttemptHost(self.root, setup(self.control).command)
        late.launch(self.spec(run))
        self.wait(lambda: not late.is_starting(run.attempt_id))
        self.assertFalse((self.folder(run) / "journal.jsonl").exists())
        self.assertEqual(self.stages(), [])
        self.assertEqual(self.outcome(self.finish(run)), DISCONNECTED)

    def test_a_supervisor_started_after_its_attempt_was_released_does_nothing(self):
        self.training.host.command = ("/usr/bin/false", "x")
        run = self.finish(self.submit())
        self.assertFalse((self.folder(run) / "started.json").exists())
        late = LocalAttemptHost(self.root, setup(self.control).command)
        late.launch(self.spec(run))
        self.wait(lambda: late.probe(run.attempt_id) == "exited")
        self.assertEqual(self.stages(), [])
        self.assertFalse((self.folder(run) / "outbox").exists())
        self.assertEqual(self.ledger.get(run.run_id), run)

    def test_a_process_that_starts_during_release_is_not_released(self):
        # It checks for the stop file just before it's written, so release must check for it again.
        # After a restart, the controller has no handle on the process, only its locks.
        run = self.start_until_waiting("train")
        (attempt,) = self.ledger.training_attempts()
        restarted = self.new_coordinator()
        self.assertFalse(restarted.host.is_starting(run.attempt_id))
        restarted._finish(attempt, "not_started", None)
        self.assertIsNone(self.ledger.attempt(run.run_id, run.attempt_id).released_at)
        self.assertEqual(self.outcome(self.finish(run, training=restarted)), DISCONNECTED)

    def freeze_launches(self, count):
        """Freeze the first few launched processes before they can start their guards."""
        real, frozen = self.training.host.launch, []

        def launch(spec):
            real(spec)
            if len(frozen) < count:
                process = self.training.host._launched[spec.attempt_id]
                os.kill(process.pid, signal.SIGSTOP)
                frozen.append(process.pid)

        self.enterContext(patch.object(self.training.host, "launch", side_effect=launch))
        return frozen

    def test_a_process_frozen_at_startup_is_replaced(self):
        # Review finding: nothing limited how long a launched process could take to start.
        frozen = self.freeze_launches(1)
        run = self.submit()
        self.drive(lambda: frozen)
        for _ in range(3):
            self.training.tick()
        self.assertEqual(self.training._launches, {run.attempt_id: 1})
        with patch("modelforge.sft_jobs.START_SECONDS", 0.5):
            self.drive(lambda: self.training._launches[run.attempt_id] == 2)
        finished = self.finish(run)
        self.assertEqual(finished.attempt_number, 1)
        self.assert_succeeded_once(finished)
        with self.assertRaises(ProcessLookupError):
            os.kill(frozen[0], 0)

    def test_processes_that_always_freeze_at_startup_interrupt_the_run(self):
        frozen = self.freeze_launches(3)
        waiting = [self.submit(), self.submit("next")]
        with patch("modelforge.sft_jobs.START_SECONDS", 0.3):
            self.assertEqual(self.outcome(self.finish(waiting[0])), ("interrupted", "worker_incompatible"))
        self.assertEqual(len(frozen), 3)
        self.assertEqual(self.finish(waiting[1]).state, "succeeded")

    def test_cancelling_a_process_frozen_at_startup_releases_the_queue(self):
        frozen = self.freeze_launches(1)
        run, waiting = self.submit(), self.submit("next")
        self.drive(lambda: frozen)
        cancel(self.ledger, run.run_id, run.attempt_id)
        self.training.tick()
        self.assertTrue(self.ledger.get(run.run_id).worker_active)
        with patch("modelforge.sft_jobs._KILL_SECONDS", 0.1):
            self.assertEqual(self.finish(run).state, "cancelled")
        self.assertFalse((self.folder(run) / "started.json").exists())
        self.assertEqual(self.finish(waiting).state, "succeeded")

    def test_a_frozen_process_that_resumes_after_a_restart_does_nothing(self):
        # It froze before taking any locks, so the new controller can't see it, but it can't do any work.
        frozen = self.freeze_launches(1)
        run = self.submit()
        self.drive(lambda: frozen)
        cancel(self.ledger, run.run_id, run.attempt_id)
        self.assertEqual(self.finish(run, training=self.new_coordinator()).state, "cancelled")
        before = self.ledger.get(run.run_id)
        os.kill(frozen[0], signal.SIGCONT)
        self.wait(lambda: not self.training.host.is_starting(run.attempt_id))
        self.assertEqual(self.stages(), [])
        self.assertEqual(self.ledger.get(run.run_id), before)

    def launch_stalled_with_locks(self, start_seconds):
        """Freeze a supervisor after it takes its locks, but before it records its start."""
        with self.changed_supervisor(
            f"supervisor.START_SECONDS = {start_seconds}",
            "supervisor.write_new = lambda *args: os.kill(os.getpid(), signal.SIGSTOP)",
        ):
            run = self.submit()
            self.drive(lambda: self.folder(run).exists() and is_locked(self.folder(run) / "attempt.lock"))
        return run

    def test_the_startup_limit_ends_once_the_attempt_has_started(self):
        # Otherwise, every run longer than the limit would be killed.
        with self.changed_supervisor("supervisor.START_SECONDS = 2"):
            run = self.start_until_waiting("train")
        until = time.monotonic() + 4
        while time.monotonic() < until:
            self.training.tick()
            time.sleep(0.1)
        self.assertEqual(self.ledger.get(run.run_id).state, "running")
        self.release("go")
        self.assert_succeeded_once(self.finish(run))

    def test_a_frozen_startup_group_that_holds_the_locks_is_replaced(self):
        # Its guard is frozen too, so only the controller that launched it can end it.
        run = self.launch_stalled_with_locks(60)
        os.killpg(self.training.host._launched[run.attempt_id].pid, signal.SIGSTOP)
        self.assertEqual(self.training.host.probe(run.attempt_id), "running")
        with patch("modelforge.sft_jobs.START_SECONDS", 0.3):
            self.drive(lambda: self.training._launches[run.attempt_id] == 2)
        self.assert_succeeded_once(self.finish(run))

    def test_a_stall_with_the_locks_held_is_ended_after_a_restart(self):
        # The new controller has no handle on the process, so only its guard can end it.
        run, waiting = self.launch_stalled_with_locks(60), self.submit("next")
        restarted = self.new_coordinator()
        self.assertEqual(restarted.host.probe(run.attempt_id), "running")
        self.assertFalse(restarted.host.has_started(run.attempt_id))
        restarted.tick()
        self.assertEqual(restarted._launches, {})
        cancel(self.ledger, run.run_id, run.attempt_id)
        with patch("modelforge.sft_jobs._KILL_SECONDS", 0.1):
            self.assertEqual(self.finish(run, training=restarted).state, "cancelled")
        self.assertEqual(self.finish(waiting, training=restarted).state, "succeeded")

    def test_the_guard_limits_startup_even_without_a_controller(self):
        run = self.launch_stalled_with_locks(1)
        self.wait(lambda: not is_locked(self.folder(run) / "attempt.lock"))
        self.assertFalse((self.folder(run) / "kill").exists())
        finished = self.finish(run, training=self.new_coordinator())
        self.assertEqual(finished.attempt_number, 1)
        self.assert_succeeded_once(finished)

    def run_beside_another_program(self, command, *, leads_group):
        """Run a command in a shared session, and check that another program in its group survives.

        The session is separate from this test's. If this protection breaks, the guard can only
        kill processes started here, not the whole test run.
        """
        code = (
            "import json, os, subprocess, sys, time\n"
            "leads = sys.argv[1] == 'True'\n"
            "process = subprocess.Popen(sys.argv[2:], stderr=subprocess.PIPE, process_group=0 if leads else None)\n"
            "sleep = [sys.executable, '-c', 'import time; time.sleep(60)']\n"
            "other = subprocess.Popen(sleep, process_group=process.pid if leads else None)\n"
            "assert os.getpgid(other.pid) == (process.pid if leads else os.getpgrp())\n"
            "error = process.communicate()[1].decode()\n"
            "time.sleep(0.5)\n"
            "print(json.dumps([other.poll() is None, process.returncode, error]))\n"
            "other.kill()"
        )
        outer = subprocess.run(
            [sys.executable, "-c", code, str(leads_group), *command],
            capture_output=True, text=True, start_new_session=True, timeout=30)
        self.assertEqual(outer.returncode, 0, f"Another program's process group was killed, or the test failed: {outer.stderr}")
        survived, returncode, error = json.loads(outer.stdout)
        self.assertTrue(survived, "Another program in the group was killed")
        return returncode, error

    def test_only_a_supervisor_in_its_own_session_can_start(self):
        run = self.submit()
        self.training.host.command = ("/usr/bin/false", "x")
        self.drive(lambda: self.folder(run).exists())
        command = [
            sys.executable, "-m", "modelforge.sft_supervisor", str(self.folder(run)),
            sha256(self.spec(run).encode()).hexdigest(), "/usr/bin/false",
        ]
        # Review finding: a group's leader can share its session, so other programs can join its group.
        for leads_group in (False, True):
            with self.subTest(leads_group=leads_group):
                returncode, error = self.run_beside_another_program(command, leads_group=leads_group)
                self.assertEqual(returncode, 2)
                self.assertIn("own session", error)
                self.assertFalse((self.folder(run) / "started.json").exists())

    def test_a_guard_never_starts_in_a_shared_session(self):
        # This doesn't rely on the supervisor's own check.
        code = "import sys; from pathlib import Path; from modelforge.sft_supervisor import Guard; Guard.start(Path(sys.argv[1]))"
        for leads_group in (False, True):
            with self.subTest(leads_group=leads_group):
                returncode, error = self.run_beside_another_program(
                    [sys.executable, "-c", code, str(self.temporary)], leads_group=leads_group)
                self.assertEqual(returncode, 1)
                self.assertIn("contains only its own attempt", error)

    def test_other_sessions_cannot_join_a_supervisors_group(self):
        run = self.start_until_waiting("train")
        group = json.loads((self.folder(run) / "started.json").read_text())["pid"]
        with self.assertRaises((PermissionError, subprocess.SubprocessError)):
            subprocess.Popen([sys.executable, "-c", ""], process_group=group).wait()
        self.release("go")
        self.assertEqual(self.finish(run).state, "succeeded")

    def test_the_gpu_is_shared_across_data_directories(self):
        held = try_lock(gpu_lock_path())
        self.addCleanup(lambda: os.close(held) if held is not None else None)
        run = self.finish(self.submit())
        self.assertEqual(self.outcome(run), ("interrupted", "worker_incompatible"))
        self.assertEqual(self.ledger.preflight(run.run_id, run.attempt_id).worker_issues[0].code, "gpu_busy")
        self.assertEqual(self.stages(), [])
        os.close(held)
        held = None
        # Another controller's training holds the lock too.
        retry(self.ledger, run.run_id, run.attempt_id)
        run = self.start_until_waiting("train", run)
        other = DatasetStore(self.temporary / "other")
        ledger = JobLedger(other.artifacts)
        ledger.migrate()
        worker = setup(self.control)
        second = SftCoordinator(ledger, other, LocalAttemptHost(other.artifacts.root, worker.command), worker.recipes)
        blocked = second.submit(make_request(other), "blocked")
        self.drive(lambda: ledger.get(blocked.run_id).state == "interrupted", training=second)
        self.assertEqual(ledger.preflight(blocked.run_id, blocked.attempt_id).worker_issues[0].code, "gpu_busy")
        self.release("go")
        self.assertEqual(self.finish(run).state, "succeeded")

    def test_files_in_the_attempt_folder_cannot_replace_python_modules(self):
        real = self.training.host.launch

        def launch(spec):
            (self.root / "attempts" / spec.attempt_id / "pydantic.py").write_text("raise SystemExit(9)")
            real(spec)

        with patch.object(self.training.host, "launch", side_effect=launch):
            self.assert_succeeded_once(self.finish(self.submit()))

    def test_the_worker_gets_no_credentials(self):
        with patch.dict(os.environ, {"CC": "/opt/custom-cc"}):
            run = self.finish(self.submit())
        for item in self.stages():
            environment = item["environment"]
            self.assertFalse(set(SECRETS) & set(environment))
            self.assertFalse(set(SECRETS.values()) & set(environment.values()))
            self.assertEqual(environment["CC"], "/opt/custom-cc")
            self.assertEqual((environment["HF_HUB_DISABLE_TELEMETRY"], environment["HF_HUB_DISABLE_IMPLICIT_TOKEN"]),
                             ("1", "1"))
        self.assertEqual(run.state, "succeeded")


class RecoveryTests(TrainingTestCase):
    def test_a_new_coordinator_reconnects_to_running_training(self):
        run = self.start_until_waiting("train")
        restarted = self.new_coordinator()
        for _ in range(3):
            restarted.tick()
        self.assertEqual(self.ledger.get(run.run_id).state, "running")
        self.release("go")
        finished = self.finish(run, training=restarted)
        self.assertEqual(finished.attempt_id, run.attempt_id)
        self.assert_succeeded_once(finished)

    def test_a_run_that_finishes_without_a_controller_is_saved_once(self):
        run = self.start_until_waiting("train")
        self.release("go")
        self.wait(lambda: self.training.host.probe(run.attempt_id) == "exited")
        self.assertEqual(self.ledger.get(run.run_id).state, "running")
        finished = self.finish(run, training=self.new_coordinator())
        self.assert_succeeded_once(finished)
        self.new_coordinator().tick()
        self.assertEqual(self.ledger.get(run.run_id), finished)

    def test_a_run_that_finishes_after_its_journal_is_read_is_not_interrupted(self):
        run = self.start_until_waiting("train")
        real = self.training._save_messages

        def finish_after_reading(attempt, *, host=None):
            problem = real(attempt, host=host)
            self.release("go")
            self.wait(lambda: LocalAttemptHost(self.root).probe(run.attempt_id) == "exited")
            return problem

        with patch.object(self.training, "_save_messages", side_effect=finish_after_reading):
            self.training.tick()
        self.assert_succeeded_once(self.finish(run))

    def test_the_worker_has_its_own_session_and_private_files(self):
        run = self.start_until_waiting("train")
        pid = self.supervisor(run)
        # Closing the controller's terminal can't stop it, and killing its group can't affect anything else.
        self.assertEqual((os.getsid(pid), os.getpgid(pid)), (pid, pid))
        self.assertEqual(os.getpgid(self.stages("train")[0]["pid"]), pid)
        for name in ("preflight.created", "train.created"):
            self.assertEqual(stat.S_IMODE((self.folder(run) / "outbox" / name).stat().st_mode), 0o600)
        self.release("go")
        self.assertEqual(self.finish(run).state, "succeeded")

    def test_old_contact_never_changes_the_run(self):
        run = self.start_until_waiting("train")
        with closing(sqlite3.connect(self.ledger.database_path)) as db, db:
            db.execute("UPDATE run_attempts SET last_contact_at = '2020-01-01T00:00:00+00:00'")
        with patch.object(self.training, "_save_contact"):
            for _ in range(3):
                self.training.tick()
        current = self.ledger.get(run.run_id)
        self.assertEqual((current.state, current.worker.health, current.worker_active), ("running", "disconnected", True))
        self.assertFalse((self.folder(run) / "stop").exists())
        self.release("go")
        self.assertEqual(self.finish(run).state, "succeeded")

    def supervisor(self, run):
        return json.loads((self.folder(run) / "started.json").read_text())["pid"]

    def test_a_killed_worker_group_is_interrupted_and_can_be_retried(self):
        run = self.start_until_waiting("train")
        os.killpg(self.supervisor(run), signal.SIGKILL)
        interrupted = self.finish(run)
        self.assertEqual(self.outcome(interrupted), DISCONNECTED)
        self.plan()
        retry(self.ledger, run.run_id, run.attempt_id)
        finished = self.finish(run)
        self.assertEqual((finished.state, finished.attempt_number), ("succeeded", 2))
        self.assertNotEqual(finished.attempt_id, run.attempt_id)
        self.assertEqual(self.ledger.artifact(run.run_id).attempt_id, finished.attempt_id)

    def test_the_guard_ends_leftover_stages_without_a_controller(self):
        run = self.start_until_waiting("train", ignore_term=True)
        waiting = self.submit("next")
        os.kill(self.supervisor(run), signal.SIGKILL)
        self.wait(lambda: not is_locked(self.folder(run) / "attempt.lock"))
        self.assertFalse(is_locked(gpu_lock_path()))
        self.assertFalse((self.folder(run) / "kill").exists())
        self.assertEqual(self.ledger.get(run.run_id).state, "running")
        self.plan()
        self.assertEqual(self.outcome(self.finish(run)), DISCONNECTED)
        self.assertEqual(self.finish(waiting).state, "succeeded")

    def test_the_guard_outlasts_signals_sent_to_its_group(self):
        for sent in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            with self.subTest(sent.name):
                (self.control / "train.waiting").unlink(missing_ok=True)
                run = self.start_until_waiting("train", self.submit(sent.name), ignore_term=True)
                supervisor = self.supervisor(run)
                os.killpg(supervisor, sent)
                # A background job or nohup can make the supervisor ignore the signal, so end it
                # separately. Only the guard can then end the stage, which ignores all three.
                try:
                    os.kill(supervisor, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.wait(lambda: not is_locked(self.folder(run) / "attempt.lock"))
                self.assertEqual(self.outcome(self.finish(run)), DISCONNECTED)

    def test_the_guard_never_holds_the_locks(self):
        # A frozen guard must not keep an attempt, or the GPU, locked after everything else has exited.
        with self.recorded_guards():
            run = self.start_until_waiting("train")
        stage, guard = self.stages("train")[0]["pid"], self.guard()
        os.kill(guard, signal.SIGSTOP)
        os.kill(self.supervisor(run), signal.SIGKILL)
        self.wait(lambda: not is_locked(self.folder(run) / "supervisor.lock"))
        os.kill(stage, signal.SIGKILL)
        self.wait(lambda: not is_locked(self.folder(run) / "attempt.lock"))
        self.assertFalse(is_locked(gpu_lock_path()))
        # It's still frozen, so this is still its ID.
        os.kill(guard, signal.SIGKILL)
        self.assertEqual(self.outcome(self.finish(run)), DISCONNECTED)

    def test_a_supervisor_without_its_guard_stops_safely(self):
        with self.recorded_guards():
            run = self.start_until_waiting("train")
        os.kill(self.guard(), signal.SIGKILL)
        finished = self.finish(run)
        self.assertEqual(self.outcome(finished), ("interrupted", "runtime_error"))
        self.assertIn("protects this training attempt", finished.error.message)
        self.assertFalse(is_locked(self.folder(run) / "attempt.lock"))

    def test_nothing_starts_or_is_signalled_while_an_unreachable_stage_is_running(self):
        # With no guard or supervisor, nothing can safely end the stage. The controller must wait.
        with self.recorded_guards():
            run = self.start_until_waiting("train", ignore_term=True)
        waiting = self.submit("next")
        child, guard, supervisor = self.stages("train")[0]["pid"], self.guard(), self.supervisor(run)
        # Freeze the supervisor, so it can't stop its stage when the guard dies.
        os.kill(supervisor, signal.SIGSTOP)
        os.kill(guard, signal.SIGKILL)
        os.kill(supervisor, signal.SIGKILL)
        self.wait(lambda: not is_locked(self.folder(run) / "supervisor.lock"))
        for training in (self.training, self.new_coordinator()):
            with patch("modelforge.sft_jobs._KILL_SECONDS", 0), patch("os.killpg") as signalled:
                self.assertEqual(training.host.probe(run.attempt_id), "orphaned")
                for _ in range(3):
                    training.tick()
                signalled.assert_not_called()
            current = self.ledger.get(run.run_id)
            self.assertEqual((current.state, current.worker_active), ("running", True))
            self.assertEqual(self.ledger.get(waiting.run_id).state, "queued")
            # The stage could still be using the GPU, so other controllers must not use it.
            self.assertTrue(is_locked(gpu_lock_path()))
        os.kill(child, signal.SIGKILL)
        self.plan()
        self.assertEqual(self.outcome(self.finish(run)), DISCONNECTED)
        self.assertEqual(self.finish(waiting).state, "succeeded")

    def test_a_process_left_by_a_stage_cannot_keep_the_locks(self):
        # No controller is running, so the supervisor must clean up before it exits.
        run = self.start_until_waiting("train", leave_child=True)
        self.release("go")
        self.wait(lambda: self.training.host.probe(run.attempt_id) == "exited")
        self.assertFalse(is_locked(gpu_lock_path()))
        run = self.finish(run)
        self.assertEqual(run.state, "succeeded")
        self.assertFalse(is_locked(self.folder(run) / "attempt.lock"))
        self.assertFalse(is_locked(gpu_lock_path()))

    def test_bad_journals_stop_the_worker_and_interrupt_the_run(self):
        def append(content):
            def change(run):
                with (self.folder(run) / "journal.jsonl").open("ab") as journal:
                    journal.write(content(run))
            return change

        def copy(**changes):
            def content(run):
                last = json.loads((self.folder(run) / "journal.jsonl").read_text().splitlines()[-1])
                return json.dumps({**last, "number": last["number"] + 1,
                                   "body": {"type": "log", "stream": "system", "text": "x"}, **changes}).encode() + b"\n"
            return content

        for name, content in {
            "invalid": lambda run: f"{PRIVATE}\n".encode(), "gap": copy(number=99), "repeated": copy(number=1),
            "another attempt": copy(attempt_id="other"), "another fence": copy(fence="other"),
        }.items():
            with self.subTest(name):
                (self.control / "train.waiting").unlink(missing_ok=True)
                run = self.start_until_waiting("train", self.submit(name))
                before = len(self.events(run))
                append(content)(run)
                finished = self.finish(run)
                self.assertEqual(self.outcome(finished), ("interrupted", "runtime_error"))
                # Only the interruption is added.
                self.assertEqual(len(self.events(finished)), before + 1)
                self.assertNotIn(PRIVATE, finished.model_dump_json())

    def test_an_unfinished_last_line_is_ignored(self):
        run = self.start_until_waiting("train")
        os.killpg(self.supervisor(run), signal.SIGKILL)
        before = len(self.events(run))
        with (self.folder(run) / "journal.jsonl").open("ab") as journal:
            journal.write(b'{"schema_version":1,"attempt')
        finished = self.finish(run)
        self.assertEqual(self.outcome(finished), DISCONNECTED)
        self.assertEqual(len(self.events(finished)), before + 1)

    def test_damaged_outbox_files_are_never_published(self):
        def model(run):
            return self.folder(run) / "outbox" / "model" / "adapter_model.safetensors"

        def manifest(run):
            return self.folder(run) / "outbox" / "model.manifest.json"

        def link(path):
            path.unlink()
            path.symlink_to(self.folder(run) / "spec.json")

        for name, path, damage in (
            ("changed model", model, lambda p: p.write_text("changed")), ("missing model", model, Path.unlink),
            ("linked model", model, link), ("changed manifest", manifest, lambda p: p.write_text("{}")),
            ("missing manifest", manifest, Path.unlink),
        ):
            with self.subTest(name):
                (self.control / "go").unlink(missing_ok=True)
                (self.control / "train.waiting").unlink(missing_ok=True)
                run = self.start_until_waiting("train", self.submit(name))
                self.release("go")
                self.wait(lambda: self.training.host.probe(run.attempt_id) == "exited")
                damage(path(run))
                finished = self.finish(run)
                self.assertEqual(self.outcome(finished), ("interrupted", "artifact_invalid"))
                self.assertIsNone(finished.artifact)
                self.assertNotIn("artifact_ready", [event.payload.type for event in self.events(finished)])

    def test_unavailable_storage_never_interrupts_training(self):
        run = self.start_until_waiting("train")
        self.release("go")
        self.wait(lambda: self.training.host.probe(run.attempt_id) == "exited")
        busy = sqlite3.OperationalError("database is locked")
        for target, name, error in (
            (self.store.artifacts, "put", OSError(28, "No space left")), (self.ledger, "apply", busy),
            (self.ledger, "get", busy), (self.ledger, "mark_released", busy),
        ):
            with self.subTest(name), patch.object(target, name, side_effect=error):
                for _ in range(2):
                    self.training.tick()
                self.assertTrue(JobLedger(self.store.artifacts).get(run.run_id).worker_active)
        self.assert_succeeded_once(self.finish(run))

    def test_a_lost_response_does_not_repeat_a_message(self):
        real, calls = self.ledger.apply, []

        def apply(attempt, message):
            real(attempt, message)
            calls.append(message.number)
            if len(calls) % 2:
                raise sqlite3.OperationalError("database is locked")

        with patch.object(self.ledger, "apply", side_effect=apply):
            run = self.finish(self.submit())
        self.assertGreater(len(calls), 5)
        self.assert_succeeded_once(run)


class CancellationTests(TrainingTestCase):
    def assert_cancelled(self, run):
        self.assertEqual(self.outcome(run), ("cancelled", "cancelled_by_user"))
        self.assertIsNone(run.artifact)
        self.assertEqual(self.events(run)[-1].payload.to_state, "cancelled")
        self.assertFalse(is_locked(self.folder(run) / "attempt.lock"))

    def test_cancelling_a_queued_run_never_starts_it(self):
        run = self.submit()
        cancel(self.ledger, run.run_id, run.attempt_id)
        for _ in range(3):
            self.training.tick()
        self.assertFalse(self.folder(run).exists())
        self.assertEqual(self.stages(), [])

    def test_cancelling_during_launch_publishes_nothing(self):
        host = self.training.host
        for name, target, when in (
            ("before copying", host, "prepare"), ("before the launch is saved", self.ledger, "mark_launched"),
            ("before the process starts", host, "launch"),
        ):
            with self.subTest(name):
                run, real = self.submit(name), getattr(target, when)

                def cancel_first(*args, **kwargs):
                    cancel(self.ledger, run.run_id, run.attempt_id)
                    return real(*args, **kwargs)

                with patch.object(target, when, side_effect=cancel_first):
                    cancelled = self.finish(run)
                self.assert_cancelled(cancelled)
                self.assertFalse((self.folder(run) / "inputs").exists())
        self.assertNotIn("train", [item["stage"] for item in self.stages()])

    def test_cancelling_each_stage_stops_it_before_the_next_run_starts(self):
        for stage in ("preflight", "train", "verify"):
            with self.subTest(stage):
                run = self.start_until_waiting(stage, self.submit(stage))
                waiting = self.submit(f"after-{stage}")
                cancelled = cancel(self.ledger, run.run_id, run.attempt_id)
                self.assertEqual((cancelled.state, cancelled.worker_active), ("cancelled", True))
                self.assertFalse(self.ledger.claim_training())
                before = len(self.events(run))
                self.plan()

                def released_first():
                    current = self.ledger.get(run.run_id)
                    if current.worker_active:
                        self.assertEqual(self.ledger.get(waiting.run_id).state, "queued")
                    return current if not current.worker_active else None

                self.assert_cancelled(self.drive(released_first))
                self.assertEqual(len(self.events(run)), before)
                self.assertEqual(self.finish(waiting).state, "succeeded")

    def test_a_stage_that_ignores_sigterm_is_killed(self):
        run = self.start_until_waiting("train", ignore_term=True)
        cancel(self.ledger, run.run_id, run.attempt_id)
        started = time.monotonic()
        self.assert_cancelled(self.finish(run))
        # The supervisor waits 10 seconds before it kills the stage.
        self.assertGreater(time.monotonic() - started, 8)

    def test_a_stuck_supervisor_is_killed_with_its_stages(self):
        for name in ("same controller", "restarted controller"):
            with self.subTest(name):
                (self.control / "train.waiting").unlink(missing_ok=True)
                run = self.start_until_waiting("train", self.submit(name))
                # After a restart, the new controller must rely on the guard.
                training = self.training if name.startswith("same") else self.new_coordinator()
                os.kill(json.loads((self.folder(run) / "started.json").read_text())["pid"], signal.SIGSTOP)
                cancel(self.ledger, run.run_id, run.attempt_id)
                training.tick()
                self.assertTrue(self.ledger.get(run.run_id).worker_active)
                with patch("modelforge.sft_jobs._KILL_SECONDS", 0.1):
                    self.assert_cancelled(self.finish(run, training=training))

    def test_a_frozen_group_is_killed_by_the_controller_that_launched_it(self):
        # Its guard is frozen too.
        run = self.start_until_waiting("train")
        os.killpg(json.loads((self.folder(run) / "started.json").read_text())["pid"], signal.SIGSTOP)
        cancel(self.ledger, run.run_id, run.attempt_id)
        with patch("modelforge.sft_jobs._KILL_SECONDS", 0.1):
            self.assert_cancelled(self.finish(run))

    def test_a_restart_before_the_stop_request_still_stops_the_worker(self):
        run = self.start_until_waiting("train")
        cancel(self.ledger, run.run_id, run.attempt_id)
        self.assertFalse((self.folder(run) / "stop").exists())
        self.assert_cancelled(self.finish(run, training=self.new_coordinator()))

    def test_finished_work_is_not_published_after_cancellation(self):
        run = self.start_until_waiting("train")
        self.release("go")
        self.wait(lambda: self.training.host.probe(run.attempt_id) == "exited")
        cancel(self.ledger, run.run_id, run.attempt_id)
        before = len(self.events(run))
        self.assert_cancelled(self.finish(run))
        self.assertEqual(len(self.events(run)), before)

    def test_an_old_attempt_cannot_affect_its_replacement(self):
        run = self.start_until_waiting("train")
        (old,) = self.ledger.training_attempts()
        messages = list(LocalAttemptHost(self.root).read_messages(run.attempt_id, 0))
        os.killpg(json.loads((self.folder(run) / "started.json").read_text())["pid"], signal.SIGKILL)
        self.finish(run)
        retry(self.ledger, run.run_id, run.attempt_id)
        before = self.ledger.get(run.run_id)
        for message in messages:
            with self.assertRaises(JobError) as refused:
                self.ledger.apply(old, message)
            self.assertEqual(refused.exception.code, "stale_attempt")
        self.assertEqual(self.ledger.get(run.run_id), before)


class CleanupTests(TrainingTestCase):
    def large(self, attempt_id):
        folder = self.root / "attempts" / attempt_id
        paths = [folder / name for name in LARGE]
        return sorted(path.name for path in (*paths, folder.with_name(f".{attempt_id}")) if os.path.lexists(path))

    def test_cleanup_is_retried_after_a_restart_and_keeps_records(self):
        # Review finding: released attempts were never looked at again.
        with patch.object(self.training.host, "discard_files", side_effect=OSError("stopped")):
            run = self.finish(self.submit())
        self.assertEqual(self.large(run.attempt_id), LARGE)
        before = self.ledger.get(run.run_id)
        self.new_coordinator().tick()
        self.assertEqual(self.large(run.attempt_id), [])
        names = {path.name for path in self.folder(run).iterdir()}
        self.assertLessEqual({
            "spec.json", "started.json", "journal.jsonl", "worker.log", "resolved-config.json", "runtime.json", "stop",
        }, names)
        self.assertTrue(self.training.output(run.run_id, run.attempt_id, 0).complete)
        self.assertEqual(self.ledger.get(run.run_id), before)
        self.assert_succeeded_once(before)

    def test_generated_code_left_by_older_attempts_is_removed(self):
        # GPU session finding: earlier versions removed the inputs and outbox, but not this folder.
        run = self.finish(self.submit())
        self.assertEqual(self.large(run.attempt_id), [])
        cache = self.folder(run) / "unsloth_compiled_cache"
        (cache / ".locks").mkdir(parents=True)
        (cache / "UnslothSFTTrainer.py").touch()
        (self.folder(run) / "unsloth_other").mkdir()
        before = sorted(path.name for path in self.folder(run).iterdir() if path != cache)
        self.assertEqual(self.training.host.attempts_to_clean(), {run.attempt_id})
        self.new_coordinator().tick()
        # Records and unknown files stay, and nothing is left to clean.
        self.assertEqual(sorted(path.name for path in self.folder(run).iterdir()), before)
        self.assertEqual(self.training.host.attempts_to_clean(), set())

    def test_failed_cleanup_is_retried_without_restarting(self):
        remove = shutil.rmtree

        def fail_inputs(path, *args, **kwargs):
            if Path(path).name == "inputs":
                raise PermissionError("unavailable")
            return remove(path, *args, **kwargs)

        with patch("modelforge.worker_protocol.shutil.rmtree", side_effect=fail_inputs):
            run = self.finish(self.submit())
            self.training._next_cleanup = 0
            self.training.tick()
        self.assertEqual(self.large(run.attempt_id), ["inputs"])
        self.training.tick()
        self.assertEqual(self.large(run.attempt_id), ["inputs"])
        self.training._next_cleanup = 0
        self.training.tick()
        self.assertEqual(self.large(run.attempt_id), [])

    def test_cleanup_keeps_running_at_its_interval(self):
        with patch("modelforge.sft_jobs._CLEAN_SECONDS", 0.5):
            with patch("modelforge.local_attempt_host.shutil.rmtree"):
                run = self.finish(self.submit())
                self.training.tick()
            self.assertEqual(self.large(run.attempt_id), LARGE)
            # Nothing else changes, and the cleanup time isn't reset.
            self.drive(lambda: not self.large(run.attempt_id), seconds=5)

    def test_unfinished_input_copies_are_removed(self):
        run = self.submit()
        with patch("modelforge.local_attempt_host.write_new", side_effect=OSError("stopped")):
            self.drive(lambda: self.large(run.attempt_id))
        self.assertEqual(self.large(run.attempt_id), [f".{run.attempt_id}"])
        cancel(self.ledger, run.run_id, run.attempt_id)
        self.new_coordinator().tick()
        self.assertEqual(self.large(run.attempt_id), [])

    def test_only_finished_attempts_in_this_database_are_cleaned(self):
        running = self.start_until_waiting("train")
        queued = self.submit("queued")
        attempts = self.root / "attempts"
        for name in ("unknown", ".unknown", queued.attempt_id):
            (attempts / name / "inputs").mkdir(parents=True)
        outside = self.temporary / "outside"
        (outside / "inputs").mkdir(parents=True)
        (attempts / "linked").symlink_to(outside, target_is_directory=True)
        self.new_coordinator().tick()
        self.assertEqual(self.large(running.attempt_id), LARGE)
        self.assertEqual(self.large(queued.attempt_id), ["inputs"])
        self.assertTrue((attempts / "unknown/inputs").exists() and (attempts / ".unknown/inputs").exists())
        self.assertTrue((outside / "inputs").exists())

        # A cancelled attempt's files are kept until every process has exited.
        cancel(self.ledger, running.run_id, running.attempt_id)
        self.assertEqual(self.ledger.finished_attempts([running.attempt_id]), set())
        for name in ("unknown", ".unknown", "linked"):
            path = attempts / name
            path.unlink() if path.is_symlink() else shutil.rmtree(path)

    def test_cleanup_errors_never_stop_training(self):
        with patch.object(self.training.host, "attempts_to_clean", side_effect=OSError("unavailable")):
            self.assert_succeeded_once(self.finish(self.submit()))


class OutputTests(TrainingTestCase):
    def read(self, run, offset=0):
        return self.training.output(run.run_id, run.attempt_id, offset)

    def test_output_can_be_read_during_and_after_training_and_across_restarts(self):
        run = self.start_until_waiting("train", print=f"{PRIVATE} café\n")
        live = self.read(run)
        self.assertIn(f"{PRIVATE} café", live.text)
        self.assertFalse(live.complete)
        self.assertEqual(live.next_offset, len(live.text.encode()))
        self.training = self.new_coordinator()
        again = self.read(run, live.next_offset)
        self.assertEqual((again.text, again.next_offset, again.complete), ("", live.next_offset, False))
        before = self.ledger.get(run.run_id)
        self.read(run)
        self.assertEqual(self.ledger.get(run.run_id), before)

        self.release("go")
        finished = self.finish(run)
        final = self.read(finished, live.next_offset)
        self.assertTrue(final.complete)
        self.assertNotIn(PRIVATE, finished.model_dump_json())
        for event in self.events(finished):
            self.assertNotIn(PRIVATE, event.model_dump_json())
        self.assertNotIn(PRIVATE, self.ledger.preflight(run.run_id, run.attempt_id).model_dump_json())

    def test_output_is_available_for_older_attempts(self):
        self.plan(train={"print": "first attempt", "kill": True})
        first = self.finish(self.submit())
        self.plan(train={"print": "second attempt"})
        retry(self.ledger, first.run_id, first.attempt_id)
        second = self.finish(first)
        self.assertIn("first attempt", self.read(first).text)
        self.assertIn("second attempt", self.read(second).text)

    def test_pages_never_split_characters_or_repeat_output(self):
        run = self.finish(self.submit())
        path = self.folder(run) / "worker.log"
        content = ("é" * 5 + "日本語🙂" * 20_000).encode()
        path.write_bytes(content)
        text, offset, pages = "", 0, 0
        while True:
            page = self.read(run, offset)
            self.assertEqual(page.offset, offset)
            self.assertLessEqual(page.next_offset - offset, 64 * 1024)
            text, offset, pages = text + page.text, page.next_offset, pages + 1
            if page.complete:
                break
        self.assertEqual((text, offset), (content.decode(), len(content)))
        self.assertGreater(pages, 2)
        for past in (len(content), len(content) + 100, (1 << 63) - 1):
            page = self.read(run, past)
            self.assertEqual((page.text, page.next_offset, page.complete), ("", past, True))

        path.write_bytes(b"ok \xff done \xf0\x9f")
        page = self.read(run)
        self.assertEqual((page.text, page.complete), ("ok � done �", True))
        # Until the attempt is released, the last character could still be completed.
        chunk = self.training.host.read_output(run.attempt_id, 0, final=False)
        self.assertEqual((chunk.text, chunk.next_offset, chunk.at_end), ("ok � done ", 10, False))

    def test_unsafe_missing_and_foreign_output_is_refused(self):
        run, other = self.finish(self.submit()), self.finish(self.submit("other"))
        path = self.folder(run) / "worker.log"

        def refused(run_id, attempt_id, code):
            with self.assertRaises(JobError) as error:
                self.training.output(run_id, attempt_id, 0)
            self.assertEqual(error.exception.code, code)

        refused(run.run_id, other.attempt_id, "attempt_not_found")
        refused(run.run_id, "../../control", "attempt_not_found")
        refused("unknown", run.attempt_id, "run_not_found")
        path.unlink()
        refused(run.run_id, run.attempt_id, "output_not_found")
        path.symlink_to(self.folder(other) / "worker.log")
        refused(run.run_id, run.attempt_id, "output_not_found")
        path.unlink()
        os.mkfifo(path)
        refused(run.run_id, run.attempt_id, "output_not_found")
        path.unlink()
        self.folder(run).rename(self.temporary / "moved")
        (self.temporary / "moved" / "worker.log").write_text("moved")
        self.folder(run).symlink_to(self.temporary / "moved", target_is_directory=True)
        refused(run.run_id, run.attempt_id, "output_not_found")
        self.folder(run).unlink()


class SubmissionTests(TrainingTestCase):
    def issues(self, request):
        with self.assertRaises(SftConfigError) as refused:
            self.training.submit(request, "refused")
        self.assertEqual(self.ledger.list(0, 10).runs, ())
        return [(issue.code, issue.field_path, issue.row.reason if issue.row else None)
                for issue in refused.exception.issues]

    def changed(self, **changes):
        return self.request.model_copy(update={"sft": self.request.sft.model_copy(update=changes)})

    def test_datasets_must_be_saved_versions(self):
        for field in ("train_dataset", "validation_dataset"):
            dataset = getattr(self.request.sft, field)
            for change in ({"version_id": "other"}, {"dataset_id": "other"}, {"manifest": self.request.sft.train_dataset.manifest.model_copy(update={"size_bytes": 1})}):
                with self.subTest(field=field, change=list(change)):
                    request = self.changed(**{field: dataset.model_copy(update=change)})
                    self.assertEqual(self.issues(request), [("invalid_value", (field,), None)])

    def test_unsupported_rows_and_recipes_are_refused(self):
        limited = RECIPE.model_copy(update={"supports_tools": False})
        self.training.recipes = {RECIPE.recipe_id: limited}
        issues = self.issues(self.request)
        self.assertEqual(len(issues), 28)
        self.assertEqual(set(issues), {("dataset_incompatible", (), "tools_unsupported")})

        self.training.recipes = {RECIPE.recipe_id: RECIPE.model_copy(update={"recipe_version": 1})}
        old = self.changed(recipe=self.request.sft.recipe.model_copy(update={"recipe_version": 1}))
        self.assertEqual(self.issues(old), [("unsupported_setting", ("recipe",), None)])
        self.assertEqual(self.issues(self.request)[0][0], "recipe_version_mismatch")

    def test_repeating_a_submission_ignores_later_changes(self):
        run = self.submit()
        self.training.recipes = {}
        with patch.object(self.store, "get_version_ref", side_effect=AssertionError("Checked the dataset")):
            self.assertEqual(self.submit().run_id, run.run_id)
            with self.assertRaises(JobError) as conflict:
                self.training.submit(self.changed(output_label="different"), "run")
        self.assertEqual(conflict.exception.code, "idempotency_conflict")

    def test_training_that_cannot_start_is_refused_or_interrupted(self):
        self.plan(train={"kill": True})
        run = self.finish(self.submit())
        waiting = self.submit("waiting")
        worker = setup(self.control)
        for host, recipes in (
            (None, worker.recipes), (LocalAttemptHost(self.root), worker.recipes),
            (LocalAttemptHost(self.root, worker.command), {}),
        ):
            unavailable = SftCoordinator(self.ledger, self.store, host, recipes)
            self.assertEqual(unavailable.options(), TrainingOptions(available=False, recipes=()))
            for attempt in (
                lambda: unavailable.submit(self.request, "new"),
                lambda: unavailable.retry(run.run_id, RetryRunRequest(**confirmed(self.ledger, run.run_id))),
            ):
                with self.assertRaises(JobError) as refused:
                    attempt()
                self.assertEqual(refused.exception.code, "training_unavailable")
            unavailable.tick()
            self.assertEqual(self.ledger.get(waiting.run_id).state, "queued")
        # Every usable recipe is listed, sorted by ID.
        host = LocalAttemptHost(self.root, worker.command)
        second = RECIPE.model_copy(update={"recipe_id": "a-second-recipe"})
        both = SftCoordinator(self.ledger, self.store, host, {RECIPE.recipe_id: RECIPE, second.recipe_id: second})
        self.assertEqual(both.options(), TrainingOptions(available=True, recipes=(second, RECIPE)))
        # Submission refuses version 1 of the Llama recipe, which doesn't record its template arguments,
        # so it's never listed. Without another recipe, training isn't available.
        refused = RECIPE.model_copy(update={"recipe_version": 1})
        only_refused = SftCoordinator(self.ledger, self.store, host, {refused.recipe_id: refused})
        request = self.request.model_copy(update={"sft": self.request.sft.model_copy(update={
            "recipe": self.request.sft.recipe.model_copy(update={"recipe_version": 1})})})
        with self.assertRaises(SftConfigError) as rejected:
            only_refused.submit(request, "refused")
        self.assertEqual(rejected.exception.issues[0].field_path, ("recipe",))
        self.assertEqual(only_refused.options(), TrainingOptions(available=False, recipes=()))
        mixed = SftCoordinator(self.ledger, self.store, host, {refused.recipe_id: refused, second.recipe_id: second})
        self.assertEqual(mixed.options(), TrainingOptions(available=True, recipes=(second,)))
        # It was claimed before the setup was removed.
        self.assertTrue(self.ledger.claim_training())
        SftCoordinator(self.ledger, self.store, LocalAttemptHost(self.root), {}).tick()
        self.assertEqual(self.outcome(self.ledger.get(waiting.run_id)), ("interrupted", "worker_incompatible"))


@skipUnless(os.name == "posix", "training needs POSIX locks and process groups")
class ControllerTestCase(TrainingTestCase):
    """Real controller processes that can be killed at any point."""

    def setUp(self):
        super().setUp()
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            self.port = probe.getsockname()[1]

    @contextmanager
    def controller(self, crash=""):
        environment = {
            **os.environ, "PYTHONPATH": str(ROOT / "tests"), "MODELFORGE_TEST_CONTROL": str(self.control),
            "MODELFORGE_TEST_CRASH": crash,
        }
        process = subprocess.Popen([
            sys.executable, "-m", "uvicorn", "sft_controller:create", "--factory", "--host", "127.0.0.1",
            "--port", str(self.port), "--log-level", "warning",
        ], env=environment, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        try:
            def ready():
                if process.poll() is not None:
                    return True
                try:
                    return self.http("GET", "/api/health")[0] == 200
                except OSError:
                    return False
            self.wait(ready)
            yield process
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=15)
            self.errors = process.stderr.read().decode()
            process.stderr.close()

    def http(self, method, path, body=None, key=None):
        headers = {"Content-Type": "application/json"} if body is not None else {}
        if key:
            headers["Idempotency-Key"] = key
        with closing(HTTPConnection("127.0.0.1", self.port, timeout=5)) as connection:
            connection.request(method, path, json.dumps(body) if body is not None else None, headers)
            response = connection.getresponse()
            return response.status, json.loads(response.read())

    def submit_over_http(self, key="run"):
        status, run = self.http("POST", "/api/runs", self.request.model_dump(mode="json"), key)
        self.assertEqual(status, 201, run)
        return run["run_id"]

    def released(self, run_id):
        def check():
            run = self.http("GET", f"/api/runs/{run_id}")[1]
            return run if run["state"] in ENDED and not run["worker_active"] else None
        return self.wait(check, seconds=40)


class ControllerTests(ControllerTestCase):
    def test_a_controller_killed_around_any_save_recovers_without_repeating_work(self):
        points = [f"{name}:{when}:1" for name in ("prepare", "mark_launched", "launch", "released")
                  for when in ("before", "after")]
        points += ["claim:after:1", "discard:before:1", "put:after:1", "put:before:4"]
        points += [f"apply:{when}:{number}" for number in (1, 2, 3, 6, 9) for when in ("before", "after")]
        for point in points:
            with self.subTest(point):
                (self.control / "stages.jsonl").unlink(missing_ok=True)
                with self.controller(point) as first:
                    try:
                        run_id = self.submit_over_http(point)
                    except OSError:
                        # It can die before it answers.
                        run_id = self.ledger.list(0, 1).runs[0].run_id
                    self.assertEqual(first.wait(timeout=30), -signal.SIGKILL)
                with self.controller():
                    self.assertEqual(self.submit_over_http(point), run_id)
                    self.released(run_id)
                run = self.ledger.get(run_id)
                self.assertEqual(run.attempt_number, 1)
                self.assert_succeeded_once(run)
                self.assertFalse({"inputs", "outbox"} & {path.name for path in self.folder(run).iterdir()})

    def test_training_outlives_killed_and_stopped_controllers_and_lost_clients(self):
        self.plan(train={"wait_for": "go"})
        with self.controller() as first:
            run_id = self.submit_over_http()
            self.wait((self.control / "train.waiting").exists)
            # This client disconnects without reading its response.
            client = HTTPConnection("127.0.0.1", self.port, timeout=5)
            client.request("GET", f"/api/runs/{run_id}/events")
            client.close()
            first.kill()
            first.wait(timeout=5)
        attempt_id = self.ledger.get(run_id).attempt_id
        self.assertEqual(LocalAttemptHost(self.root).probe(attempt_id), "running")
        with self.controller():
            # The worker doesn't hold the first controller's lock.
            run = self.wait(lambda: (found := self.http("GET", f"/api/runs/{run_id}")[1])["state"] == "running" and found)
            self.assertEqual((run["attempt_id"], run["worker_active"]), (attempt_id, True))
        # That controller stopped normally, and training is still running.
        self.assertEqual(self.ledger.get(run_id).state, "running")
        self.assertEqual(LocalAttemptHost(self.root).probe(attempt_id), "running")
        self.release("go")
        with self.controller():
            self.released(run_id)
            output = self.http("GET", f"/api/runs/{run_id}/attempts/{attempt_id}/output")
            self.assertEqual((output[0], output[1]["complete"]), (200, True))
        run = self.ledger.get(run_id)
        self.assertEqual(run.attempt_id, attempt_id)
        self.assert_succeeded_once(run)

    def test_a_controller_killed_while_stopping_a_run_still_stops_it(self):
        for point in ("cancel:after:1", "request_stop:before:1", "request_stop:after:1", "released:before:1"):
            with self.subTest(point):
                (self.control / "train.waiting").unlink(missing_ok=True)
                self.plan(train={"wait_for": "go"})
                with self.controller(point) as first:
                    run_id = self.submit_over_http(point)
                    self.wait((self.control / "train.waiting").exists)
                    try:
                        self.http(
                            "POST", f"/api/runs/{run_id}/cancel",
                            confirmed(self.ledger, run_id),
                        )
                    except OSError:
                        pass
                    self.assertEqual(first.wait(timeout=30), -signal.SIGKILL)
                self.assertEqual(self.ledger.get(run_id).state, "cancelled")
                with self.controller():
                    self.assertEqual(self.released(run_id)["state"], "cancelled")
                self.assertEqual(LocalAttemptHost(self.root).probe(self.ledger.get(run_id).attempt_id), "exited")

    def test_private_text_reaches_only_the_output_route(self):
        self.plan(train={"print": f"{PRIVATE}\n", "raw": f"{PRIVATE}\n"})
        with self.controller():
            run_id = self.submit_over_http()
            run = self.released(run_id)
            route = f"/api/runs/{run_id}"
            attempt = f"{route}/attempts/{run['attempt_id']}"
            for path in ("/api/runs", route, f"{route}/events", f"{route}/attempts", f"{attempt}/preflight"):
                status, body = self.http("GET", path)
                self.assertEqual(status, 200)
                self.assertNotIn(PRIVATE, json.dumps(body))
            self.assertIn(PRIVATE, self.http("GET", f"{attempt}/output")[1]["text"])
        self.assertNotIn(PRIVATE, self.errors)
        for secret in SECRETS.values():
            self.assertNotIn(secret, self.errors)
            self.assertNotIn(secret, (self.folder(self.ledger.get(run_id)) / "worker.log").read_text())


class ApiTests(TrainingTestCase):
    def test_routes_submit_cancel_and_refuse_training(self):
        body = self.request.model_dump(mode="json")
        with TestClient(build_local_app(setup(self.control))) as client:
            self.plan(train={"wait_for": "go"})
            created = client.post("/api/runs", json=body, headers={"Idempotency-Key": "api"})
            self.assertEqual((created.status_code, created.json()["kind"]), (201, "sft"))
            self.wait((self.control / "train.waiting").exists)
            route = f"/api/runs/{created.json()['run_id']}"
            self.assertEqual(client.post(
                f"{route}/cancel", json=confirmed_over_http(lambda path: client.get(path).json(), route),
            ).json()["state"], "cancelled")
            self.wait(lambda: not client.get(route).json()["worker_active"])
            missing = json.loads(json.dumps(body))
            missing["sft"]["train_dataset"]["version_id"] = "other"
            refused = client.post("/api/runs", json=missing, headers={"Idempotency-Key": "missing"})
            self.assertEqual((refused.status_code, refused.json()["code"], refused.json()["total_issues"]),
                             (422, "config_invalid", 1))
            self.assertEqual(refused.json()["issues"][0]["field_path"], ["train_dataset"])

    def import_dataset(self, client):
        source = ROOT / "docs/tasks/fixtures/mf-001b-mixed-conversations.jsonl"
        staged = client.post("/api/datasets/imports", files={"file": (source.name, source.read_bytes())})
        self.assertEqual(staged.status_code, 202, staged.text)
        route = f"/api/datasets/imports/{staged.json()['import_id']}"
        self.wait(lambda: client.get(route).json()["state"] == "ready")
        published = client.post(
            f"{route}/publish", json={"name": "Returns", "allow_excluded_rows": True},
            headers={"Idempotency-Key": "publish"},
        )
        self.assertEqual(published.status_code, 201, published.text)
        return published.json()

    def version_ref(self, client, dataset_id, version_id):
        response = client.get(f"/api/datasets/{dataset_id}/versions/{version_id}/ref")
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def submit_datasets(self, client, key, train, validation=None):
        return client.post("/api/runs", headers={"Idempotency-Key": key}, json={"kind": "sft", "sft": {
            "schema_version": 1, "method": "sft_lora",
            "recipe": {"recipe_id": RECIPE.recipe_id, "recipe_version": RECIPE.recipe_version},
            "train_dataset": train, "validation_dataset": validation,
        }})

    def train_datasets(self, client, key, train, validation=None):
        """Submit a run, wait until it succeeds, and check that it used exactly these references."""
        created = self.submit_datasets(client, key, train, validation)
        self.assertEqual(created.status_code, 201, created.text)
        route = f"/api/runs/{created.json()['run_id']}"

        def ended():
            run = client.get(route).json()
            return run if run["state"] in ENDED and not run["worker_active"] else None

        run = self.wait(ended)
        self.assertEqual((run["state"], run["error"]), ("succeeded", None))
        attempts = client.get(f"{route}/attempts").json()["attempts"]
        self.assertEqual(len(attempts), 1)
        for config in (run["request"]["sft"], attempts[0]["resolved_config"]):
            self.assertEqual((config["train_dataset"], config["validation_dataset"]), (train, validation))

    def test_an_imported_dataset_can_be_trained_using_only_http(self):
        with TestClient(build_local_app(setup(self.control))) as client:
            published = self.import_dataset(client)
            ref = self.version_ref(client, published["dataset_id"], published["version_id"])
            self.train_datasets(client, "imported", ref)

    def test_existing_datasets_can_be_chosen_from_the_list(self):
        # These datasets were saved before this controller started.
        saved = [self.request.sft.train_dataset, self.request.sft.validation_dataset]
        with TestClient(build_local_app(setup(self.control))) as client:
            listed = client.get("/api/datasets").json()["datasets"]
            refs = {item["dataset_id"]: self.version_ref(client, item["dataset_id"], item["latest_version_id"])
                    for item in listed}
            self.assertEqual(refs, {ref.dataset_id: ref.model_dump(mode="json") for ref in saved})
            train, validation = (refs[ref.dataset_id] for ref in saved)
            self.train_datasets(client, "existing", train, validation)

    def test_each_version_of_a_dataset_has_its_own_reference(self):
        with TestClient(build_local_app(setup(self.control))) as client:
            first = self.import_dataset(client)
            dataset_id = first["dataset_id"]
            first_ref = self.version_ref(client, dataset_id, first["version_id"])
            # Imports always create a new dataset, so add its second version directly.
            self.store.publish(DatasetManifest.model_validate_json(json.dumps({
                **first, "version_id": "second", "version_number": 2, "parent_version_id": first["version_id"],
                "name": "Returns, second version",
            })))

            listed = {item["dataset_id"]: item for item in client.get("/api/datasets").json()["datasets"]}
            latest_id = listed[dataset_id]["latest_version_id"]
            self.assertEqual(latest_id, "second")
            latest = client.get(f"/api/datasets/{dataset_id}/versions/{latest_id}").json()
            second_ref = self.version_ref(client, dataset_id, latest_id)
            # An older version is found through its child, and its reference never changes.
            self.assertEqual(self.version_ref(client, dataset_id, latest["parent_version_id"]), first_ref)
            self.assertNotEqual(first_ref["manifest"], second_ref["manifest"])

            for ref in (first_ref, second_ref):
                self.train_datasets(client, ref["version_id"], ref)
            mixed = self.submit_datasets(client, "mixed", {**first_ref, "manifest": second_ref["manifest"]})
            self.assertEqual((mixed.status_code, mixed.json()["code"]), (422, "config_invalid"))
            self.assertEqual(mixed.json()["issues"][0]["field_path"], ["train_dataset"])

    def test_the_options_list_each_loaded_recipe_only_when_training_can_start(self):
        with TestClient(build_local_app(setup(self.control))) as client:
            options = client.get("/api/training/options")
            self.assertEqual(options.status_code, 200, options.text)
            self.assertEqual(options.json(), {"available": True, "recipes": [RECIPE.model_dump(mode="json")], "workers": []})
            # It's a separate route, so it never reaches the run routes.
            self.assertEqual(client.get("/api/runs/options").json()["code"], "run_not_found")
        with TestClient(build_local_app(None)) as client:
            self.assertEqual(client.get("/api/training/options").json(), {"available": False, "recipes": [], "workers": []})

    def test_a_normal_install_cannot_start_training(self):
        self.plan(train={"kill": True})
        run = self.finish(self.submit())
        with TestClient(build_local_app(None)) as client:
            responses = (
                client.post("/api/runs", json=self.request.model_dump(mode="json"), headers={"Idempotency-Key": "new"}),
                client.post(f"/api/runs/{run.run_id}/retry", json=confirmed(self.ledger, run.run_id)),
            )
            for response in responses:
                self.assertEqual((response.status_code, response.json()["code"]), (503, "training_unavailable"))
            # Existing runs and their output can still be read.
            self.assertEqual(client.get(f"/api/runs/{run.run_id}").json()["state"], "interrupted")
            output = client.get(f"/api/runs/{run.run_id}/attempts/{run.attempt_id}/output")
            self.assertEqual(output.status_code, 200)
            self.assertEqual(len(client.get("/api/runs").json()["runs"]), 1)
