"""Run API contract checks: the exported schema, example responses, and retry and output rules."""

import json
import runpy
from pathlib import Path
from unittest import TestCase

from pydantic import ValidationError

from modelforge.dataset_contracts import ArtifactRef
from modelforge.evaluation_contracts import EvalReport, IncomparableEval
from modelforge.run_contracts import (
    RUN_REQUEST,
    AttemptPage,
    CheckpointPage,
    EventPage,
    JobPage,
    OutputPage,
    PreflightReport,
    RetryRunRequest,
    RunApiError,
    TrainingOptions,
)
from modelforge.training_contracts import RunEvent, validate_run_events

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "contracts" / "fixtures"
RUNS = FIXTURES / "runs"


class RunFixtureTests(TestCase):
    def test_fixtures_match_the_generator(self):
        generated = runpy.run_path(str(ROOT / "scripts" / "generate_training_fixtures.py"))["build_run_fixtures"]()
        self.assertEqual(sorted(generated), sorted(path.name for path in RUNS.iterdir()))
        for name, expected in generated.items():
            with self.subTest(fixture=name):
                self.assertEqual((RUNS / name).read_text(encoding="utf-8"), expected)

    def test_exported_schema_matches_the_router(self):
        export = runpy.run_path(str(ROOT / "scripts" / "export_run_openapi.py"))
        self.assertEqual(export["PATH"].read_text(encoding="utf-8"), export["build_schema"]())

    def test_examples_are_complete_responses(self):
        document = json.loads((RUNS / "run-api.json").read_text(encoding="utf-8"))
        self.assertIn("examples only", document.pop("note"))
        models = {
            "runs": JobPage, "attempts": AttemptPage, "checkpoints": CheckpointPage, "events": EventPage,
            "output": OutputPage, "retry_from_checkpoint": RetryRunRequest,
            "training_options": TrainingOptions, "training_options_unavailable": TrainingOptions,
            "evaluation_report": EvalReport, "evaluation_incomparable": IncomparableEval,
            "error_settings": RunApiError, "error_training_unavailable": RunApiError,
            "error_attempt_changed": RunApiError, "error_run_changed": RunApiError,
        }
        self.assertEqual(document.keys(), models.keys())
        parsed = {}
        for name, model in models.items():
            with self.subTest(example=name):
                parsed[name] = model.model_validate_json(json.dumps(document[name]))
                self.assertEqual(parsed[name].model_dump(mode="json"), document[name])

        # State, contact, and worker activity are separate facts, so views must show all three.
        shown = {(run.kind, run.state, run.worker and run.worker.health, run.worker_active)
                 for run in parsed["runs"].runs}
        self.assertLessEqual({
            ("sft", "running", "connected", True), ("sft", "running", "disconnected", True),
            ("sft", "cancelled", "stale", True), ("sft", "queued", None, True),
            ("cpu_test", "running", None, False),
        }, shown)
        self.assertIn(None, [run.request for run in parsed["runs"].runs])
        self.assertEqual({c.available for c in parsed["checkpoints"].checkpoints}, {True, False})
        self.assertEqual(validate_run_events(parsed["events"].events), "running")
        pins = [e.payload for e in parsed["events"].events if e.payload.type == "attempt_pinned"]
        newest = parsed["attempts"].attempts[0]
        self.assertEqual((pins[-1].start_checkpoint_id, pins[-1].config_sha256),
                         (newest.start_checkpoint_id, newest.resolved_config.config_sha256))
        output = parsed["output"]
        self.assertEqual(output.next_offset - output.offset, len(output.text.encode("utf-8")))

    def test_preflight_report_matches_its_event(self):
        raw = (RUNS / "preflight-report.json").read_bytes()
        report = PreflightReport.model_validate_json(raw)
        events = [
            RunEvent.model_validate_json(line)
            for line in (FIXTURES / "training" / "run-events-preflight-failed.jsonl").read_text().splitlines()
        ]
        event = next(e for e in events if e.payload.type == "preflight_completed")
        self.assertEqual((event.run_id, event.attempt_id), (report.run_id, report.attempt_id))
        self.assertEqual(event.payload.report, ArtifactRef.from_bytes(raw))
        self.assertEqual(event.payload.dataset_issues, report.dataset_issues)
        self.assertEqual(events[-1].payload.error.code, "dataset_incompatible")


class RunRequestTests(TestCase):
    def test_kind_selects_the_request(self):
        sft = json.loads((FIXTURES / "training" / "sft-request-minimal.json").read_text())
        self.assertEqual(RUN_REQUEST.validate_json('{"kind":"cpu_test"}').steps, 20)
        self.assertEqual(RUN_REQUEST.validate_json(json.dumps({"kind": "sft", "sft": sft})).sft.method, "sft_lora")
        for bad in ({"kind": "cpu_test", "sft": sft}, {"kind": "sft"}, {"kind": "sft", "sft": sft, "steps": 2}, sft):
            with self.subTest(request=bad), self.assertRaises(ValidationError):
                RUN_REQUEST.validate_json(json.dumps(bad))

    def test_retry_names_a_checkpoint_only_when_starting_from_one(self):
        seen = {"expected_attempt_id": "attempt", "expected_event": {"sequence": 1}}
        self.assertEqual(RetryRunRequest(**seen).start_from, "latest")
        RetryRunRequest(**seen, start_from="checkpoint", checkpoint_id="ckpt")
        for bad in (
            {}, {**seen, "expected_attempt_id": " "}, {**seen, "expected_event": None},
            {"expected_attempt_id": "attempt"}, {"expected_event": {"sequence": 1}},
            {**seen, "start_from": "checkpoint"},
            {**seen, "checkpoint_id": "ckpt"},
            {**seen, "start_from": "beginning", "checkpoint_id": "ckpt"},
        ):
            with self.subTest(retry=bad), self.assertRaises(ValidationError):
                RetryRunRequest(**bad)

    def test_preflight_report_outcome_and_output_offsets_are_consistent(self):
        report = json.loads((RUNS / "preflight-report.json").read_text())
        for changes in ({"passed": True}, {"dataset_issues": []},
                        {"dataset_issues": [{"code": "invalid_value", "message": "Bad."}]}):
            with self.subTest(report=changes), self.assertRaises(ValidationError):
                PreflightReport.model_validate_json(json.dumps({**report, **changes}))
        with self.assertRaises(ValidationError):
            OutputPage(run_id="r", attempt_id="a", offset=2, next_offset=1, text="", complete=False)
