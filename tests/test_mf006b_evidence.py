"""CPU checks for the MF-006b GPU acceptance evidence.

These recheck the claims from the saved events and manifests, instead of trusting the session's
own results. They can't show that the GPU run happened. That still needs review.
"""

import json
import re
from hashlib import sha256
from pathlib import Path
from unittest import TestCase

from modelforge.dataset_contracts import ArtifactRef
from modelforge.run_contracts import JobRun, PreflightReport, RunAttempt, RunCheckpoint
from modelforge.training_contracts import (
    CheckpointManifest,
    ModelArtifactManifest,
    RunEvent,
    can_resume,
    validate_run_events,
)
from modelforge.worker_preflight import RUNTIME_PACKAGES

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/tasks/evidence/mf-006b"
MF003A = ROOT / "docs/tasks/evidence/mf-003a"
FIXTURES = ROOT / "runtimes/unsloth/fixtures"
PACKAGE_ORDER = [*RUNTIME_PACKAGES, "python", "modelforge_trainer"]
# The merge of PR 43. This PR doesn't change the app.
COMMIT = "e8a82decff27715ff5ae806d1dcf985b781d2407"
CHECKS = {
    "setup", "g0", "g1", "g2", "g3", "g4", "g5", "g6", "g7", "g8", "g9", "limits", "g10", "g10_models", "g11", "g12",
    "browsers", "cleanup",
}
# Interrupted and restarted runs, and the uninterrupted run that each one must match.
MATCHING = {
    "g4": "g4-reference", "g5": "g4-reference", "g12-output": "g4-reference", "g6-supervisor": "g3",
    "g6-finished": "g3", "g8": "g3", "g9-original": "g3",
}
# Attempts that must be refused before training: their error, starting step, whether a worker was
# launched, and the problems in their preflight report. None means there's no report.
REFUSED = {
    ("g1-no-compiler", 1): ("worker_incompatible", 0, True, ["compiler_missing"]),
    ("g1-no-headers", 1): ("worker_incompatible", 0, True, ["python_headers_missing"]),
    ("g7-busy", 1): ("worker_incompatible", 0, True, ["gpu_busy"]),
    ("g8", 2): ("checkpoint_invalid", 20, False, None),
    ("g9-source", 2): ("checkpoint_incompatible", 20, True, []),
    ("g9-package", 2): ("worker_incompatible", 20, True, ["runtime_mismatch"]),
    ("g9-details", 2): ("checkpoint_incompatible", 20, False, None),
}
# Attempts that started training, then were stopped on purpose. G8 and G9 all use the same one.
STOPPED = {
    ("g5", 1): "worker_disconnected", ("g6-supervisor", 1): "worker_disconnected",
    ("g7-cancelled", 1): "cancelled_by_user",
    **{(label, 1): "runtime_error" for label in ("g8", "g9-source", "g9-package", "g9-details", "g9-original")},
}
# G9 changed only this package's version, in a copy of one checkpoint's manifest.
CHANGED_PACKAGE, CHANGED_VERSION = "peft", "0.0.1"


def load(path):
    return json.loads((EVIDENCE / path).read_text(encoding="utf-8"))


def in_stored_order(value):
    """Put packages back in the order that the worker records them.

    The saved evidence has sorted keys. Contracts put their own fields back in order, but packages
    keep the order they're given. Checksums need the stored order, and still cover every byte.
    """
    if isinstance(value, list):
        return [in_stored_order(item) for item in value]
    if not isinstance(value, dict):
        return value
    value = {key: in_stored_order(item) for key, item in value.items()}
    if isinstance(packages := value.get("packages"), dict):
        value["packages"] = dict(sorted(packages.items(), key=lambda item: PACKAGE_ORDER.index(item[0])))
    return value


def parse(model, value):
    return model.model_validate_json(json.dumps(in_stored_order(value)))


class Run:
    def __init__(self, label):
        saved = load(f"runs/{label}.json")
        lines = (EVIDENCE / f"runs/{label}.events.jsonl").read_text(encoding="utf-8").splitlines()
        self.events = [RunEvent.model_validate_json(line) for line in lines]
        self.run = parse(JobRun, saved["run"])
        self.attempts = sorted((parse(RunAttempt, item) for item in saved["attempts"]), key=lambda item: item.number)
        self.checkpoints = [parse(RunCheckpoint, item) for item in saved["checkpoints"]]
        self.manifests = {name: parse(CheckpointManifest, item) for name, item in saved["checkpoint_manifests"].items()}
        self.model = parse(ModelArtifactManifest, saved["model"]) if "model" in saved else None
        self.preflight = {name: parse(PreflightReport, item) for name, item in saved.items() if name.startswith("preflight-")}

    def payloads(self, kind, attempt=None):
        return [event.payload for event in self.events
                if event.payload.type == kind and attempt in (None, event.attempt_id)]

    def losses(self, name="loss", attempt=None):
        """The latest value for each step."""
        return {metric.step: getattr(metric, name) for metric in self.payloads("metric", attempt)
                if getattr(metric, name) is not None}

    def newest_checkpoint(self, attempt):
        """The last checkpoint this attempt saved."""
        return self.payloads("checkpoint_saved", attempt.attempt_id)[-1]

    @property
    def adapter(self):
        return next(file.artifact for file in self.model.files if file.path == "adapter_model.safetensors")


class AcceptanceEvidenceTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = {path.stem: Run(path.stem) for path in sorted((EVIDENCE / "runs").glob("*.json"))}

    def test_every_check_passed_on_one_commit(self):
        results = {path.stem: load(f"results/{path.name}") for path in (EVIDENCE / "results").glob("*.json")}
        self.assertEqual(set(results), CHECKS)
        scripts = {path.name: sha256(path.read_bytes()).hexdigest() for path in (EVIDENCE / "session").glob("*.py")}
        for name, result in results.items():
            with self.subTest(name):
                self.assertEqual((result["check"], result["passed"], result["rehearsal"], result["error"]),
                                 (name, True, False, None))
                self.assertTrue(result["conditions"] and all(result["conditions"].values()))
                # Every check used the same unchanged commit, and the scripts that are in the repository.
                self.assertEqual((result["commit"], result["changed_files"]), (COMMIT, []))
                self.assertEqual(result["scripts"], scripts)

    def test_every_output_belongs_to_the_attempt_that_made_it(self):
        for label, run in self.runs.items():
            with self.subTest(label):
                self.assertEqual(validate_run_events(run.events), run.run.state)
                last_change = run.payloads("state_changed")[-1]
                self.assertEqual((last_change.to_state, last_change.error), (run.run.state, run.run.error))
                self.assertEqual({event.run_id for event in run.events}, {run.run.run_id})
                attempts = {attempt.attempt_id: attempt for attempt in run.attempts}
                self.assertLessEqual({event.attempt_id for event in run.events}, set(attempts))
                self.assertEqual(run.attempts[-1].attempt_id, run.run.attempt_id)

                saved = {payload.checkpoint_id: payload for payload in run.payloads("checkpoint_saved")}
                self.assertEqual(set(saved), {checkpoint.checkpoint_id for checkpoint in run.checkpoints})
                changed = [checkpoint.checkpoint_id for checkpoint in run.checkpoints
                           if checkpoint.manifest != saved[checkpoint.checkpoint_id].manifest]
                # G9 changed one checkpoint's details in a copy. Another test checks exactly what changed.
                self.assertEqual(changed, [run.attempts[-1].start_checkpoint_id] if label == "g9-details" else [])
                self.assertEqual(set(run.manifests), set(saved))
                for checkpoint in run.checkpoints:
                    manifest, owner = run.manifests[checkpoint.checkpoint_id], attempts[checkpoint.attempt_id]
                    # This includes the changed manifest, which has its own stored checksum.
                    self.assertEqual(checkpoint.manifest, ArtifactRef.from_bytes(manifest.model_dump_json().encode()))
                    self.assertEqual((manifest.run_id, manifest.attempt_id, manifest.global_step),
                                     (run.run.run_id, checkpoint.attempt_id, checkpoint.global_step))
                    if checkpoint.checkpoint_id in changed:
                        self.assertFalse(can_resume(manifest, owner.resolved_config, owner.runtime))
                        continue
                    self.assertEqual(manifest.runtime, owner.runtime)
                    self.assertTrue(can_resume(manifest, owner.resolved_config, owner.runtime))

                if run.run.state != "succeeded":
                    self.assertIsNone(run.model)
                    continue
                last, model = run.attempts[-1], run.model
                self.assertEqual((model.run_id, model.attempt_id), (run.run.run_id, last.attempt_id))
                self.assertEqual((model.resolved_config, model.runtime), (last.resolved_config, last.runtime))
                (ready,) = run.payloads("artifact_ready")
                self.assertEqual(ready.manifest, ArtifactRef.from_bytes(model.model_dump_json().encode()))
                (evidence,) = {payload.config_sha256 for payload in run.payloads("attempt_pinned")}
                self.assertEqual(evidence, model.resolved_config.config_sha256)

    def test_interrupted_runs_match_uninterrupted_ones(self):
        for label, reference in MATCHING.items():
            with self.subTest(label):
                run, expected = self.runs[label], self.runs[reference]
                self.assertEqual(run.model.resolved_config.settings, expected.model.resolved_config.settings)
                for name in ("loss", "eval_loss"):
                    self.assertEqual(run.losses(name), expected.losses(name))
                self.assertEqual(run.adapter, expected.adapter)
        for label in ("g4", "g6-finished", "g12-output"):
            self.assertEqual(len(self.runs[label].attempts), 1)

    def test_retries_continue_from_a_saved_checkpoint(self):
        for label in ("g5", "g6-supervisor", "g8", "g9-original"):
            with self.subTest(label):
                run = self.runs[label]
                last = run.attempts[-1]
                (pinned,) = run.payloads("attempt_pinned", last.attempt_id)
                start = run.manifests[last.start_checkpoint_id]
                self.assertEqual((pinned.start_checkpoint_id, pinned.start_step), (start.checkpoint_id, start.global_step))
                self.assertNotEqual(start.attempt_id, last.attempt_id)
                steps = max(run.losses())
                self.assertEqual(sorted(run.losses(attempt=last.attempt_id)), list(range(start.global_step + 1, steps + 1)))

    def test_every_failed_attempt_has_the_expected_error(self):
        # A later attempt can succeed, so a run's final state doesn't show every failure.
        found = {}
        for label, run in self.runs.items():
            numbers = {attempt.attempt_id: attempt.number for attempt in run.attempts}
            for event in run.events:
                if event.payload.type == "state_changed" and event.payload.error is not None:
                    self.assertNotIn((label, numbers[event.attempt_id]), found)
                    error = event.payload.error
                    found[label, numbers[event.attempt_id]] = (event.payload.to_state, error.code, error.retryable)
        expected = {**{key: value[0] for key, value in REFUSED.items()}, **STOPPED}
        self.assertEqual(found, {
            key: ("cancelled", code, False) if code == "cancelled_by_user" else ("interrupted", code, True)
            for key, code in expected.items()
        })
        # Every other attempt finished its run.
        for label, run in self.runs.items():
            finished = [attempt.number for attempt in run.attempts if (label, attempt.number) not in expected]
            self.assertEqual(finished, [len(run.attempts)] if run.run.state == "succeeded" else [], label)

    def test_refused_attempts_never_trained(self):
        for (label, number), (_, start_step, launched, issues) in REFUSED.items():
            with self.subTest(label):
                run = self.runs[label]
                attempt = run.attempts[number - 1]
                self.assertEqual(attempt.number, number)
                self.assertEqual((attempt.launched_at is not None, attempt.resolved_config, attempt.runtime),
                                 (launched, None, None))
                if start_step == 0:
                    self.assertIsNone(attempt.start_checkpoint_id)
                else:
                    # It tried the newest checkpoint from the stopped attempt, and used nothing in its place.
                    newest = run.newest_checkpoint(run.attempts[0])
                    self.assertEqual((attempt.start_checkpoint_id, newest.global_step), (newest.checkpoint_id, start_step))

                # Only state changes and a preflight result, so there are no saved values, metrics, or checkpoints.
                kinds = [event.payload.type for event in run.events if event.attempt_id == attempt.attempt_id]
                preflight = [] if issues is None else ["preflight_completed"]
                self.assertEqual(kinds, ["state_changed", "state_changed", *preflight, "state_changed"])
                self.assertEqual([change.to_state for change in run.payloads("state_changed", attempt.attempt_id)],
                                 ["queued", "validating", "interrupted"])
                report = run.preflight.get(f"preflight-{number}")
                if issues is None:
                    self.assertIsNone(report)
                else:
                    self.assertEqual(([issue.code for issue in report.worker_issues], report.dataset_issues, report.passed),
                                     (issues, (), not issues))

    def test_preflight_reports_match_their_events(self):
        for label, run in self.runs.items():
            with self.subTest(label):
                reports = {}
                for attempt in run.attempts:
                    for completed in run.payloads("preflight_completed", attempt.attempt_id):
                        reports[f"preflight-{attempt.number}"] = completed
                self.assertEqual(set(run.preflight), set(reports))
                for name, completed in reports.items():
                    report = run.preflight[name]
                    self.assertEqual(completed.report, ArtifactRef.from_bytes(report.model_dump_json().encode()))
                    self.assertEqual((completed.passed, completed.worker_issues), (report.passed, report.worker_issues))
                    attempt = run.attempts[int(name.removeprefix("preflight-")) - 1]
                    self.assertEqual((report.run_id, report.attempt_id), (run.run.run_id, attempt.attempt_id))

    def test_g9_changed_only_one_package_version(self):
        run, original_run = self.runs["g9-details"], self.runs["g9-original"]
        changed_id = run.attempts[-1].start_checkpoint_id
        (event,) = [payload for payload in run.payloads("checkpoint_saved") if payload.checkpoint_id == changed_id]
        changed, original = run.manifests[changed_id], original_run.manifests[changed_id]
        # The original is exactly what the checkpoint's event recorded, in both copies of the run.
        self.assertEqual(event.manifest, ArtifactRef.from_bytes(original.model_dump_json().encode()))
        self.assertIn(event, original_run.payloads("checkpoint_saved"))
        expected = original.model_dump(mode="json")
        self.assertNotEqual(expected["runtime"]["packages"][CHANGED_PACKAGE], CHANGED_VERSION)
        expected["runtime"]["packages"][CHANGED_PACKAGE] = CHANGED_VERSION
        self.assertEqual(changed.model_dump(mode="json"), expected)

    def test_a_cancelled_run_publishes_nothing_more(self):
        cancelled, queued = self.runs["g7-cancelled"], self.runs["g7-queued"]
        self.assertEqual((cancelled.run.state, cancelled.model), ("cancelled", None))
        self.assertEqual(cancelled.events[-1].payload.to_state, "cancelled")
        self.assertLessEqual(cancelled.attempts[0].released_at, queued.attempts[0].launched_at)
        busy = self.runs["g7-busy"]
        self.assertEqual((len(busy.attempts), busy.run.state), (2, "succeeded"))

    def test_the_standard_run_matches_mf003a(self):
        run = self.runs["g3"]
        metrics = [json.loads(line) for line in (MF003A / "run_a-metrics.jsonl").read_text().splitlines()]
        for name in ("loss", "eval_loss"):
            self.assertEqual(run.losses(name), {item["step"]: item[name] for item in metrics if item.get(name) is not None})
        before = ModelArtifactManifest.model_validate_json((MF003A / "model-artifact.manifest.json").read_bytes())
        self.assertIn(run.adapter, [file.artifact for file in before.files])
        self.assertEqual(run.model.runtime.runtime_id, before.runtime.runtime_id)
        self.assertEqual({key: value for key, value in run.model.runtime.packages.items() if key in before.runtime.packages},
                         before.runtime.packages)

    def test_every_run_used_the_same_prompt_for_training_and_inference(self):
        prompt = load("prompt.json")
        self.assertEqual(sha256(prompt["text"].encode()).hexdigest(), prompt["prompt_sha256"])
        expected = {"prompt_sha256": prompt["prompt_sha256"], "input_ids": prompt["input_ids"]}
        self.assertEqual(len(expected["input_ids"]), 223)
        for label, run in self.runs.items():
            if run.model is None:
                continue
            with self.subTest(label):
                found = [re.fullmatch(r"Prompt check \((\w+)\): (\{.*\})", line.text) for line in run.payloads("log")]
                found = [match for match in found if match]
                self.assertEqual({match[1] for match in found}, {"train", "verify"})
                self.assertTrue(all(json.loads(match[2]) == expected for match in found))
                self.assertEqual(run.model.verification.prompt_sha256, expected["prompt_sha256"])

    def test_short_limits_and_held_out_rows(self):
        self.assertEqual({label: self.runs[label].model.resolved_config.settings.max_seq_length
                          for label in ("limit-long", "limit-short")}, {"limit-long": 251, "limit-short": 129})
        rows = load("held-out.json")
        self.assertEqual((len(rows), len({row["row_id"] for row in rows})), (12, 12))
        self.assertTrue(any(row["with_adapter_sha256"] != row["without_adapter_sha256"] for row in rows))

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
        files = [path for path in EVIDENCE.rglob("*") if path.is_file() and path.suffix != ".py" and "__pycache__" not in path.parts]
        self.assertLessEqual({path.suffix for path in files}, {".json", ".jsonl"})
        for path in files:
            content = path.read_text(encoding="utf-8")
            with self.subTest(path.name):
                self.assertIsNone(private.search(content))
                self.assertFalse([text for text in texts if text in content])
