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
REFUSED = {
    "g1-no-compiler": "worker_incompatible", "g1-no-headers": "worker_incompatible",
    "g9-source": "checkpoint_incompatible", "g9-package": "worker_incompatible", "g9-details": "checkpoint_incompatible",
}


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
                validate_run_events(run.events)
                self.assertEqual({event.run_id for event in run.events}, {run.run.run_id})
                attempts = {attempt.attempt_id: attempt for attempt in run.attempts}
                self.assertLessEqual({event.attempt_id for event in run.events}, set(attempts))
                self.assertEqual(run.attempts[-1].attempt_id, run.run.attempt_id)

                saved = {payload.checkpoint_id: payload for payload in run.payloads("checkpoint_saved")}
                self.assertEqual(set(saved), {checkpoint.checkpoint_id for checkpoint in run.checkpoints})
                for checkpoint in run.checkpoints:
                    if label == "g9-details" and checkpoint.manifest != saved[checkpoint.checkpoint_id].manifest:
                        # G9 changed this checkpoint's details in a copy, and it was refused.
                        continue
                    manifest, owner = run.manifests[checkpoint.checkpoint_id], attempts[checkpoint.attempt_id]
                    self.assertEqual(checkpoint.manifest, ArtifactRef.from_bytes(manifest.model_dump_json().encode()))
                    self.assertEqual(checkpoint.manifest, saved[checkpoint.checkpoint_id].manifest)
                    self.assertEqual((manifest.run_id, manifest.attempt_id, manifest.global_step),
                                     (run.run.run_id, checkpoint.attempt_id, checkpoint.global_step))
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

    def test_refused_attempts_never_trained(self):
        for label, code in REFUSED.items():
            with self.subTest(label):
                run = self.runs[label]
                last = run.attempts[-1]
                self.assertEqual((run.run.state, run.run.error.code), ("interrupted", code))
                self.assertIsNone(last.resolved_config)
                for kind in ("attempt_pinned", "metric", "checkpoint_saved"):
                    self.assertEqual(run.payloads(kind, last.attempt_id), [])
                self.assertEqual(last.launched_at is None, label == "g9-details")

    def test_a_cancelled_run_publishes_nothing_more(self):
        cancelled, queued = self.runs["g7-cancelled"], self.runs["g7-queued"]
        self.assertEqual((cancelled.run.state, cancelled.model), ("cancelled", None))
        self.assertEqual(cancelled.events[-1].payload.to_state, "cancelled")
        self.assertLessEqual(cancelled.attempts[0].released_at, queued.attempts[0].launched_at)
        busy = self.runs["g7-busy"]
        self.assertEqual([issue.code for issue in busy.preflight["preflight-1"].worker_issues], ["gpu_busy"])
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
