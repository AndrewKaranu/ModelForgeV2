"""CPU checks for the MF-007c GPU session evidence.

The session drove real training through the browser on PR 54's final commit. These tests recheck its claims
from the runs exported through the API, instead of trusting the session's own results. They can't show that
the GPU run happened. That still needs review.
"""

import json
import re
from hashlib import sha256
from pathlib import Path
from unittest import TestCase

from modelforge.dataset_contracts import ArtifactRef
from modelforge.run_contracts import JobRun, PreflightReport, RunAttempt, RunCheckpoint
from modelforge.training_contracts import ModelArtifactManifest, RunEvent, validate_run_events

from test_mf006b_evidence import Run as Mf006bRun
from test_mf006b_evidence import parse

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/tasks/evidence/mf-007c"
FIXTURES = ROOT / "runtimes/unsloth/fixtures"
# PR 54's final commit, which the session checked out unchanged.
COMMIT = "215cd71413dca2439740d3e97f0cd61088987454"
CHECKS = ["V1", "V5", "V2", "V4", "V3", "V6", "V7", "after"]
# Each run started through the page, and the uninterrupted MF-006b run that it must match.
MATCHING = {"short": "g3", "medium": "g4-reference", "long": "browsers"}
# The only settings the page changed for each run. Everything else came from the recipe or the hardware.
CHANGED = {
    "short": {"keep_checkpoints": 4},
    "medium": {"max_steps": 120},
    "long": {"max_steps": 900, "eval_every_steps": 300, "save_every_steps": 300},
    "cancel": {"max_steps": 120},
}


class Run:
    def __init__(self, label):
        saved = json.loads((EVIDENCE / f"runs/{label}.json").read_text(encoding="utf-8"))
        lines = (EVIDENCE / f"runs/{label}.events.jsonl").read_text(encoding="utf-8").splitlines()
        self.events = [RunEvent.model_validate_json(line) for line in lines]
        self.run = parse(JobRun, saved["run"])
        self.attempts = sorted((parse(RunAttempt, item) for item in saved["attempts"]), key=lambda item: item.number)
        self.checkpoints = [parse(RunCheckpoint, item) for item in saved["checkpoints"]]
        self.model = parse(ModelArtifactManifest, saved["model"]) if "model" in saved else None
        self.preflight = {name: parse(PreflightReport, item) for name, item in saved.items() if name.startswith("preflight-")}

    def payloads(self, kind, attempt=None):
        return [event.payload for event in self.events
                if event.payload.type == kind and attempt in (None, event.attempt_id)]

    def losses(self, name="loss", attempt=None):
        """The latest value for each step."""
        return {metric.step: getattr(metric, name) for metric in self.payloads("metric", attempt)
                if getattr(metric, name) is not None}

    @property
    def adapter(self):
        return next(file.artifact for file in self.model.files if file.path == "adapter_model.safetensors")


class SessionEvidenceTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = {path.stem: Run(path.stem) for path in sorted((EVIDENCE / "runs").glob("*.json"))}
        cls.results = json.loads((EVIDENCE / "results.json").read_text(encoding="utf-8"))

    def test_every_check_passed_on_the_final_commit(self):
        self.assertEqual(set(self.runs), {"short", "medium", "long", "cancel"})
        self.assertEqual((self.results["mode"], self.results["commit"]), ("real", COMMIT))
        # The session used the scripts that are in the repository.
        scripts = {path.name: sha256(path.read_bytes()).hexdigest() for path in (EVIDENCE / "session").iterdir()}
        self.assertEqual(self.results["scripts"], scripts)
        self.assertEqual([check["name"] for check in self.results["checks"]], CHECKS)
        for check in self.results["checks"]:
            with self.subTest(check["name"]):
                self.assertTrue(check["passed"])
                self.assertTrue(check["conditions"])
                self.assertTrue(all(condition["passed"] for condition in check["conditions"]))

    def test_every_output_belongs_to_the_attempt_that_made_it(self):
        for label, run in self.runs.items():
            with self.subTest(label):
                self.assertEqual(validate_run_events(run.events), run.run.state)
                self.assertEqual([event.sequence for event in run.events], list(range(1, len(run.events) + 1)))
                self.assertEqual(run.events[-1].sequence, run.run.last_sequence)
                self.assertEqual({event.run_id for event in run.events}, {run.run.run_id})
                attempts = {attempt.attempt_id for attempt in run.attempts}
                self.assertLessEqual({event.attempt_id for event in run.events}, attempts)
                self.assertEqual(run.attempts[-1].attempt_id, run.run.attempt_id)

                saved = {payload.checkpoint_id: payload for payload in run.payloads("checkpoint_saved")}
                self.assertEqual(set(saved), {checkpoint.checkpoint_id for checkpoint in run.checkpoints})
                for checkpoint in run.checkpoints:
                    self.assertIn(checkpoint.attempt_id, attempts)
                    self.assertEqual((checkpoint.manifest, checkpoint.global_step),
                                     (saved[checkpoint.checkpoint_id].manifest, saved[checkpoint.checkpoint_id].global_step))

                for name, report in run.preflight.items():
                    attempt = run.attempts[int(name.removeprefix("preflight-")) - 1]
                    (completed,) = run.payloads("preflight_completed", attempt.attempt_id)
                    self.assertEqual(completed.report, ArtifactRef.from_bytes(report.model_dump_json().encode()))
                    self.assertTrue(report.passed)

                if run.run.state != "succeeded":
                    self.assertIsNone(run.model)
                    continue
                last, model = run.attempts[-1], run.model
                self.assertEqual((model.run_id, model.attempt_id), (run.run.run_id, last.attempt_id))
                self.assertEqual((model.resolved_config, model.runtime), (last.resolved_config, last.runtime))
                (ready,) = run.payloads("artifact_ready")
                self.assertEqual(ready.manifest, ArtifactRef.from_bytes(model.model_dump_json().encode()))
                self.assertEqual(run.run.artifact, ready.manifest)

    def test_the_page_sent_only_the_changed_settings(self):
        for label, run in self.runs.items():
            with self.subTest(label):
                request = run.run.request.sft
                self.assertEqual(request.output_label, label)
                sent = {name: value for name, value in request.settings.model_dump().items() if value is not None}
                self.assertEqual(sent, CHANGED[label])
                for attempt in run.attempts:
                    config = attempt.resolved_config
                    chosen = {item.field for item in config.resolutions if item.source == "requested"}
                    self.assertEqual(chosen, set(CHANGED[label]))
                    self.assertLessEqual({item.source for item in config.resolutions},
                                         {"requested", "recipe_default", "hardware", "not_applicable"})
                    for name, value in CHANGED[label].items():
                        self.assertEqual(getattr(config.settings, name), value)
                self.assertIsNotNone(request.validation_dataset)
                self.assertNotEqual(request.train_dataset, request.validation_dataset)
        # Every run used the same two dataset versions, which V1 imported through the page.
        self.assertEqual(len({(run.run.request.sft.train_dataset, run.run.request.sft.validation_dataset)
                              for run in self.runs.values()}), 1)

    def test_runs_started_from_the_page_match_mf006b(self):
        for label, reference in MATCHING.items():
            with self.subTest(label):
                run, expected = self.runs[label], Mf006bRun(reference)
                self.assertEqual(run.run.state, "succeeded")
                self.assertEqual(run.model.resolved_config.settings.model_dump(exclude={"keep_checkpoints"}),
                                 expected.model.resolved_config.settings.model_dump(exclude={"keep_checkpoints"}))
                for name in ("loss", "eval_loss"):
                    self.assertEqual(run.losses(name), expected.losses(name))
                self.assertEqual(run.adapter, expected.adapter)

    def test_v2_kept_one_attempt_through_the_controller_restart(self):
        run = self.runs["long"]
        self.assertEqual(len(run.attempts), 1)
        self.assertEqual(sorted(run.losses()), list(range(1, 901)))
        self.assertEqual([change.to_state for change in run.payloads("state_changed")],
                         ["queued", "validating", "running", "finalizing", "succeeded"])

    def test_v3_retried_from_an_older_checkpoint(self):
        run = self.runs["medium"]
        first, second = run.attempts
        changes = [(change.to_state, change.error.code if change.error else None) for change in run.payloads("state_changed")]
        self.assertEqual(changes, [
            ("queued", None), ("validating", None), ("running", None), ("interrupted", "worker_disconnected"),
            ("queued", None), ("validating", None), ("running", None), ("finalizing", None), ("succeeded", None),
        ])
        saved = run.payloads("checkpoint_saved", first.attempt_id)
        self.assertGreaterEqual(len(saved), 3)
        (start,) = [payload for payload in saved if payload.checkpoint_id == second.start_checkpoint_id]
        # Older than the first attempt's newest checkpoint, so the retry didn't just use the latest one.
        self.assertLess(start.global_step, saved[-1].global_step)
        (pinned,) = run.payloads("attempt_pinned", second.attempt_id)
        self.assertEqual((pinned.start_checkpoint_id, pinned.start_step), (start.checkpoint_id, start.global_step))
        self.assertEqual(sorted(run.losses(attempt=second.attempt_id)), list(range(start.global_step + 1, 121)))

    def test_v6_the_cancelled_run_published_nothing(self):
        run = self.runs["cancel"]
        self.assertEqual((run.run.state, run.model, run.run.artifact, len(run.attempts)), ("cancelled", None, None, 1))
        last = run.payloads("state_changed")[-1]
        self.assertEqual((last.to_state, last.error.code, last.error.retryable), ("cancelled", "cancelled_by_user", False))
        self.assertFalse(run.run.worker_active)

    def test_the_evidence_has_no_private_data(self):
        texts = set()
        for path in FIXTURES.glob("*.messages.jsonl"):
            for line in path.read_text(encoding="utf-8").splitlines():
                for message in json.loads(line)["messages"]:
                    if len(message.get("content") or "") > 20:
                        # Saved text can be plain, or encoded once as JSON.
                        texts.update({message["content"], json.dumps(message["content"])[1:-1]})
        self.assertGreater(len(texts), 100)
        private = re.compile(
            r"/home/|/Users/|/root/|/tmp/|/mnt/|[A-Za-z]:\\\\|\.ssh|hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9-]{16,}"
            r"|Traceback|@[a-z0-9-]+\.[a-z]{2,}")
        files = [path for path in EVIDENCE.rglob("*") if path.is_file() and path.parent.name != "session"]
        self.assertLessEqual({path.suffix for path in files}, {".json", ".jsonl"})
        for path in files:
            content = path.read_text(encoding="utf-8")
            with self.subTest(path.name):
                self.assertIsNone(private.search(content))
                self.assertFalse([text for text in texts if text in content])
