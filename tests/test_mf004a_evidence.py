"""CPU checks for the MF-004a GPU session evidence.

These recheck the session's claims from the exported runs. Model outputs aren't in the evidence, only their
SHA-256, so these tests can't rescore them or recheck a full report's checksum. They also can't show that the
GPU runs happened. The private session folder has the full reports for review.
"""

import json
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path
from unittest import TestCase

from modelforge.dataset_contracts import ArtifactRef, ConversationRow
from modelforge.eval_scoring import case_from_row, compare_reports
from modelforge.evaluation_contracts import EvalAdapterModel, EvalReport
from modelforge.run_contracts import JobRun, RunAttempt
from modelforge.training_contracts import ModelArtifactManifest, RunEvent, validate_run_events

from test_mf006b_evidence import Run as Mf006bRun
from test_mf006b_evidence import parse

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/tasks/evidence/mf-004a"
FIXTURES = ROOT / "runtimes/unsloth/fixtures"
# PR 57's final app code, which the session checked out unchanged.
COMMIT = "c2b57dab186459e268e63cb983161c822c0bf659"
CHECKS = {"E1": 26, "E2": 5, "E4": 9, "E5": 10, "E6": 5, "E7": 7, "E8": 13, "after": 2}
TRAINED = {"adapter", "queue-train"}
# Evaluations that must have exactly the same outputs: the base model's, then the adapter's.
BASE, TUNED = ("base", "base-again", "interrupted", "queued"), ("tuned", "restart")


def load(path):
    return json.loads((EVIDENCE / path).read_text(encoding="utf-8"))


class Run:
    def __init__(self, label):
        saved = load(f"runs/{label}.json")
        lines = (EVIDENCE / f"runs/{label}.events.jsonl").read_text(encoding="utf-8").splitlines()
        self.events = [RunEvent.model_validate_json(line) for line in lines]
        self.run = parse(JobRun, saved["run"])
        self.attempts = sorted((parse(RunAttempt, item) for item in saved["attempts"]), key=lambda item: item.number)
        self.model = parse(ModelArtifactManifest, saved["model"]) if "model" in saved else None
        self.report, self.outputs = None, None
        if "report" in saved:
            results = saved["report"]["results"]
            assert not any("output" in result for result in results)
            self.outputs = {result["row_id"]: result.pop("output_sha256") for result in results}
            # The contract needs an output. Nothing below uses this placeholder.
            for result in results:
                result["output"] = ""
            self.report = parse(EvalReport, saved["report"])

    def payloads(self, kind, attempt_id=None):
        return [event.payload for event in self.events
                if event.payload.type == kind and attempt_id in (None, event.attempt_id)]

    def losses(self, name):
        return {metric.step: getattr(metric, name) for metric in self.payloads("metric") if getattr(metric, name) is not None}


class SessionEvidenceTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = {path.stem: Run(path.stem) for path in sorted((EVIDENCE / "runs").glob("*.json"))}

    def test_every_check_passed_on_the_tested_commit(self):
        self.assertEqual(set(self.runs), {*TRAINED, *BASE, *TUNED, "cancel"})
        results = load("results.json")
        self.assertEqual((results["mode"], results["commit"]), ("real", COMMIT))
        self.assertEqual({check["name"]: len(check["conditions"]) for check in results["checks"]}, CHECKS)
        for check in results["checks"]:
            with self.subTest(check["name"]):
                self.assertTrue(check["passed"] and all(item["passed"] for item in check["conditions"]))
        for name, digest in results["scripts"].items():
            self.assertEqual(sha256((EVIDENCE / "session" / name).read_bytes()).hexdigest(), digest, name)
        self.assertEqual(set(results["runs"].values()), {run.run.run_id for run in self.runs.values()})

    def test_the_failed_first_attempt_is_kept(self):
        first = load("results-attempt-1.json")
        (check,) = first["checks"]
        self.assertEqual((first["commit"], first["runs"], check["name"], check["passed"]), (COMMIT, {}, "E1", False))
        self.assertIn("ERR_EMPTY_RESPONSE", check["conditions"][0]["detail"])
        self.assertEqual(first["scripts"], load("results.json")["scripts"])

    def test_every_result_belongs_to_its_run_and_last_attempt(self):
        for label, run in self.runs.items():
            with self.subTest(label):
                self.assertEqual(validate_run_events(run.events, run_kind=run.run.kind), run.run.state)
                self.assertEqual([event.sequence for event in run.events], list(range(1, run.run.last_sequence + 1)))
                self.assertEqual({event.run_id for event in run.events}, {run.run.run_id})
                self.assertLessEqual({event.attempt_id for event in run.events}, {item.attempt_id for item in run.attempts})
                self.assertEqual(run.attempts[-1].attempt_id, run.run.attempt_id)
                if label == "cancel":
                    self.assertEqual((run.run.state, run.run.artifact, run.report), ("cancelled", None, None))
                    continue
                self.assertEqual(run.run.state, "succeeded")
                (ready,) = run.payloads("artifact_ready")
                self.assertEqual(ready.manifest, run.run.artifact)
                artifact = run.model if label in TRAINED else run.report
                self.assertEqual((artifact.run_id, artifact.attempt_id), (run.run.run_id, run.run.attempt_id))

    def test_the_adapter_matches_g3_and_is_the_one_evaluated(self):
        adapter, g3 = self.runs["adapter"], Mf006bRun("g3")
        for name in ("loss", "eval_loss"):
            self.assertEqual(adapter.losses(name), g3.losses(name))
        weights = next(file.artifact for file in adapter.model.files if file.path == "adapter_model.safetensors")
        self.assertEqual(weights, g3.adapter)
        raw = adapter.model.model_dump_json().encode()
        self.assertEqual(ArtifactRef.from_bytes(raw), adapter.run.artifact)
        for label in TUNED:
            self.assertEqual(self.runs[label].report.model, EvalAdapterModel.from_manifest(raw))

    def test_every_report_covers_the_suite_under_one_protocol(self):
        lines = (FIXTURES / "spike-test.rows.jsonl").read_bytes().splitlines()
        # An import gives rows a new source ID, so compare their line numbers and kinds.
        expected = {number: case_from_row(ConversationRow.model_validate_json(line)).kind
                    for number, line in enumerate(lines, 1)}
        protocol = self.runs["base"].report.protocol
        for label in (*BASE, *TUNED):
            with self.subTest(label):
                run = self.runs[label]
                found = {int(result.row_id.rsplit(":", 1)[1]): result.kind for result in run.report.results}
                self.assertEqual((len(run.report.results), found), (32, expected))
                self.assertEqual(run.report.protocol, protocol)
                self.assertEqual(run.report.request, run.run.request)
                (pinned,) = {payload.config_sha256 for payload in run.payloads("attempt_pinned", run.run.attempt_id)}
                self.assertEqual(pinned, run.report.protocol_sha256)
                self.assertEqual(run.report.runtime, run.attempts[-1].runtime)
                progress = [(item.done, item.total) for item in run.payloads("eval_progress", run.run.attempt_id)]
                self.assertEqual(progress, [(done, 32) for done in range(1, 33)])
        self.assertEqual((protocol.decoding, protocol.max_new_tokens, protocol.quantization, protocol.precision),
                         ("greedy", 256, "4bit", "bf16"))

    def test_repeated_retried_and_restarted_outputs_are_identical(self):
        for labels in (BASE, TUNED):
            for label in labels[1:]:
                with self.subTest(label):
                    self.assertEqual(self.runs[label].outputs, self.runs[labels[0]].outputs)
                    self.assertEqual(self.runs[label].report.metrics, self.runs[labels[0]].report.metrics)
        self.assertEqual([len(self.runs[label].attempts) for label in ("interrupted", "restart")], [2, 1])
        first = self.runs["interrupted"].attempts[0].attempt_id
        self.assertLess(len(self.runs["interrupted"].payloads("eval_progress", first)), 32)
        stopped = [change.error.code for change in self.runs["interrupted"].payloads("state_changed", first) if change.error]
        self.assertEqual(stopped, ["worker_disconnected"])

    def test_the_comparison_and_its_limits(self):
        base, tuned = self.runs["base"].report, self.runs["tuned"].report
        compared = compare_reports(base, tuned)
        self.assertTrue(compared.comparable)
        self.assertEqual({item.kind: (item.base.correct, item.tuned.correct, item.tuned.total) for item in compared.counts},
                         {"overall": (2, 32, 32), "json": (2, 12, 12), "tool_call": (0, 10, 10), "text": (0, 10, 10)})
        self.assertEqual(Counter(row.change for row in compared.rows), {"fixed": 30, "still_correct": 2})
        self.assertEqual((base.overlap, tuned.overlap), (None, 0))
        # Every base tool call was unparsed. The record explains why that isn't the same as choosing the wrong tool.
        self.assertEqual({result.parse for result in base.results if result.kind == "tool_call"}, {"unparsed"})

    def test_training_and_evaluation_took_turns(self):
        training, queued = self.runs["queue-train"], self.runs["queued"]
        self.assertLess(queued.run.created_at, training.attempts[0].released_at)
        self.assertLessEqual(training.attempts[0].released_at, queued.attempts[0].launched_at)

    def test_e3_matches_g11_and_explains_the_longer_replies(self):
        saved = {row["row_id"]: row for row in json.loads((ROOT / "docs/tasks/evidence/mf-006b/held-out.json").read_text())}
        for name, same_base in (("e3.json", 4), ("e3-limit.json", 12)):
            with self.subTest(name):
                found = load(name)
                g11 = {row["row_id"]: row for row in found["g11"]}
                self.assertEqual(set(g11), set(saved))
                for row_id, row in g11.items():
                    for key in ("with_adapter_sha256", "without_adapter_sha256"):
                        self.assertEqual(row[key], saved[row_id][key])
                for key, part, correct, same in (
                    ("without_adapter_sha256", "product_base", 2, same_base),
                    ("with_adapter_sha256", "product_adapter", 12, 12),
                ):
                    self.assertEqual({row["row_id"] for row in found[part]}, set(saved))
                    self.assertEqual(sum(row["correct"] is True for row in found[part]), correct)
                    self.assertEqual(sum(row["stripped_sha256"] == g11[row["row_id"]][key] for row in found[part]), same)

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
        files = [path for path in EVIDENCE.rglob("*") if path.is_file() and "session" not in path.relative_to(EVIDENCE).parts]
        self.assertEqual({path.suffix for path in files}, {".json", ".jsonl"})
        for path in files:
            content = path.read_text(encoding="utf-8")
            with self.subTest(path.name):
                self.assertIsNone(private.search(content))
                self.assertFalse([text for text in texts if text in content])
