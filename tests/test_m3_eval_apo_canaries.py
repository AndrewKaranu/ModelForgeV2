"""CPU unit & API tests for Milestone 3 Evaluation Intelligence:
- #20 Classification metrics (Macro-F1, Confusion Matrix) & JSON field accuracy
- #20 Persistent Blind Review votes & Position-Swapped Calibrated Rubric Judge
- #21 Automated Prompt Optimization (APO) with strict validation/test isolation
- #22 Public Regression Canary diagnostics & experiment preference toggle
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from local_client import TestClient

from modelforge.api import build_local_app
from modelforge.apo_jobs import ApoRunRequest, run_apo_optimization
from modelforge.benchmark_canary import PROTOCOL, SAMPLE_SIZE
from modelforge.blind_review_store import BlindVoteRequest, EvalIntelligenceStore
from modelforge.canary_diagnostics import CanaryImportRequest, validate_and_build_canary_record
from modelforge.dataset_contracts import (
    ArtifactRef,
    AssistantMessage,
    ConversationRow,
    SourceRow,
    TextMessage,
)
from modelforge.eval_advanced_metrics import compare_advanced_metrics
from modelforge.evaluation_contracts import (
    EvalBaseModel,
    EvalBaseTarget,
    EvalCaseResult,
    EvalFieldResult,
    EvalMetrics,
    EvalProtocol,
    EvalReport,
    EvalRequest,
)
from modelforge.rubric_judge import RubricJudgeRequest, run_rubric_judge
from modelforge.training_contracts import BaseModelRef, DatasetVersionRef, RecipeRef, RuntimeFingerprint


def _sha(label: str) -> str:
    from hashlib import sha256
    return sha256(label.encode("utf-8")).hexdigest()


def _ref(version_id: str) -> DatasetVersionRef:
    return DatasetVersionRef(
        dataset_id="ds-eval",
        version_id=version_id,
        manifest=ArtifactRef.from_bytes(version_id.encode("utf-8")),
    )


def _row(idx: int, prompt: str, answer: str) -> ConversationRow:
    return ConversationRow(
        row_id=f"r-{idx}",
        source=SourceRow(source_id="src-1", line_number=idx + 1),
        messages=(
            TextMessage(role="user", content=prompt),
            AssistantMessage(role="assistant", content=answer),
        ),
    )


def _eval_report(run_id: str, results: tuple[EvalCaseResult, ...]) -> EvalReport:
    suite = _ref("suite-1")
    base_model = BaseModelRef(repo_id="unsloth/Llama-3.2-1B-Instruct-bnb-4bit", revision="a" * 40)
    recipe = RecipeRef(recipe_id="llama-3.2-1b-instruct-qlora", recipe_version=2)
    req = EvalRequest(
        kind="eval",
        suite=suite,
        target=EvalBaseTarget(kind="base", recipe=recipe, quantization="4bit"),
        max_new_tokens=128,
    )
    proto = EvalProtocol(
        suite=suite,
        recipe=recipe,
        base_model=base_model,
        tokenizer_revision="a" * 40,
        chat_template_sha256=_sha("tmpl"),
        chat_template_kwargs={},
        quantization="4bit",
        precision="bf16",
        max_seq_length=2048,
        max_new_tokens=128,
        scorer_version=2,
        runtime_id="rt-1",
    )
    return EvalReport(
        schema_version=2,
        kind="eval_report",
        run_id=run_id,
        attempt_id="att-1",
        request=req,
        protocol=proto,
        protocol_sha256=proto.fingerprint(),
        model=EvalBaseModel(kind="base", base_model=base_model, recipe=recipe, recipe_default_quantization="4bit"),
        runtime=RuntimeFingerprint(runtime_id="rt-1", packages={"unsloth": "1.0"}),
        results=results,
        metrics=EvalMetrics.from_results(results),
        overlap=None,
    )


class TestAdvancedMetricsAndJudge(unittest.TestCase):
    def test_classification_macro_f1_confusion_matrix_and_json_fields(self) -> None:
        rows = {
            "r-0": _row(0, "t0", "billing"),
            "r-1": _row(1, "t1", "billing"),
            "r-2": _row(2, "t2", "refund"),
            "r-3": _row(3, "t3", "refund"),
            "r-4": _row(4, "t4", '{"dept":"billing","urgent":true}'),
        }
        base_results = (
            EvalCaseResult(row_id="r-0", kind="text", prompt_sha256=_sha("p0"), prompt_tokens=4, output_tokens=1, output="billing", finish="stop", parse="not_applicable", correct=True),
            EvalCaseResult(row_id="r-1", kind="text", prompt_sha256=_sha("p1"), prompt_tokens=4, output_tokens=1, output="billing", finish="stop", parse="not_applicable", correct=True),
            EvalCaseResult(row_id="r-2", kind="text", prompt_sha256=_sha("p2"), prompt_tokens=4, output_tokens=1, output="billing", finish="stop", parse="not_applicable", correct=False),
            EvalCaseResult(row_id="r-3", kind="text", prompt_sha256=_sha("p3"), prompt_tokens=4, output_tokens=1, output="billing", finish="stop", parse="not_applicable", correct=False),
            EvalCaseResult(
                row_id="r-4", kind="json", prompt_sha256=_sha("p4"), prompt_tokens=4, output_tokens=6,
                output='{"dept":"billing","urgent":false}', finish="stop", parse="parsed", correct=False,
                fields=(EvalFieldResult(field="dept", correct=True), EvalFieldResult(field="urgent", correct=False)),
            ),
        )
        tuned_results = (
            EvalCaseResult(row_id="r-0", kind="text", prompt_sha256=_sha("p0"), prompt_tokens=4, output_tokens=1, output="billing", finish="stop", parse="not_applicable", correct=True),
            EvalCaseResult(row_id="r-1", kind="text", prompt_sha256=_sha("p1"), prompt_tokens=4, output_tokens=1, output="billing", finish="stop", parse="not_applicable", correct=True),
            EvalCaseResult(row_id="r-2", kind="text", prompt_sha256=_sha("p2"), prompt_tokens=4, output_tokens=1, output="refund", finish="stop", parse="not_applicable", correct=True),
            EvalCaseResult(row_id="r-3", kind="text", prompt_sha256=_sha("p3"), prompt_tokens=4, output_tokens=1, output="refund", finish="stop", parse="not_applicable", correct=True),
            EvalCaseResult(
                row_id="r-4", kind="json", prompt_sha256=_sha("p4"), prompt_tokens=4, output_tokens=6,
                output='{"dept":"billing","urgent":true}', finish="stop", parse="parsed", correct=True,
                fields=(EvalFieldResult(field="dept", correct=True), EvalFieldResult(field="urgent", correct=True)),
            ),
        )
        comp = compare_advanced_metrics(_eval_report("base-1", base_results), _eval_report("tuned-1", tuned_results), rows)
        self.assertTrue(comp.classification_applicable)
        assert comp.base_classification is not None and comp.tuned_classification is not None
        self.assertAlmostEqual(comp.base_classification.macro_f1, 0.3333, places=3)
        self.assertAlmostEqual(comp.tuned_classification.macro_f1, 1.0, places=3)
        self.assertGreater(comp.macro_f1_delta or 0, 0.6)
        self.assertEqual(sum(sum(r) for r in comp.tuned_classification.confusion_matrix.counts), 4)
        self.assertTrue(comp.structured_applicable)
        assert comp.base_structured is not None and comp.tuned_structured is not None
        self.assertEqual(comp.base_structured.overall_field_accuracy, 0.5)
        self.assertEqual(comp.tuned_structured.overall_field_accuracy, 1.0)

    def test_position_swapped_rubric_judge_detects_bias_and_calibrates_against_human_votes(self) -> None:
        rows = {f"r-{i}": _row(i, f"Q{i}", "refund approved") for i in range(6)}
        base_res = tuple(
            EvalCaseResult(row_id=f"r-{i}", kind="text", prompt_sha256=_sha(f"p{i}"), prompt_tokens=3, output_tokens=2,
                           output="wrong text", finish="stop", parse="not_applicable", correct=False)
            for i in range(6)
        )
        tuned_res = tuple(
            EvalCaseResult(row_id=f"r-{i}", kind="text", prompt_sha256=_sha(f"p{i}"), prompt_tokens=3, output_tokens=2,
                           output="refund approved", finish="stop", parse="not_applicable", correct=True)
            for i in range(6)
        )
        base_rep = _eval_report("base-1", base_res)
        tuned_rep = _eval_report("tuned-1", tuned_res)

        with tempfile.TemporaryDirectory() as tmp:
            store = EvalIntelligenceStore(Path(tmp))
            # Save 5 human blind votes agreeing tuned wins on r-0..r-4
            votes = [
                store.save_blind_vote(BlindVoteRequest(
                    base_run_id="base-1", tuned_run_id="tuned-1", protocol_sha256=base_rep.protocol_sha256,
                    row_id=f"r-{i}", a_is_base=True, choice="b",
                ))
                for i in range(5)
            ]
            # 1) Order-invariant local heuristic judge -> 100% position consistency & strong calibration
            req = RubricJudgeRequest(base_run_id="base-1", tuned_run_id="tuned-1", backend="local_heuristic")
            report = run_rubric_judge(req, base_rep, tuned_rep, rows, human_votes=votes)
            self.assertEqual(report.position_consistency_rate, 1.0)
            self.assertEqual(report.tuned_wins, 6)
            self.assertEqual(report.calibration.tier, "strong")
            self.assertEqual(report.calibration.agreement_rate, 1.0)

            # 2) Position-biased caller (always picks "A") -> 0% consistency, all inconclusive!
            biased = run_rubric_judge(req, base_rep, tuned_rep, rows, caller=lambda *_: ("A", "always A"))
            self.assertEqual(biased.position_consistency_rate, 0.0)
            self.assertEqual(biased.inconclusive, 6)
            self.assertEqual(biased.tuned_wins, 0)


class TestApoAndCanaries(unittest.TestCase):
    def test_apo_improves_held_out_and_enforces_split_isolation(self) -> None:
        val_rows = [_row(i, f"Val ticket {i}", "billing" if i % 2 == 0 else "refund") for i in range(6)]
        test_rows = [_row(100 + i, f"Test ticket {i}", "billing" if i % 2 == 0 else "refund") for i in range(6)]
        req = ApoRunRequest(validation_dataset=_ref("val-1"), test_suite=_ref("test-1"), max_rounds=3)

        # Should refuse when validation and test overlap!
        with self.assertRaises(ValueError):
            run_apo_optimization(req, val_rows, val_rows[:2])

        report = run_apo_optimization(req, val_rows, test_rows, tuned_adapter_correct=4)
        self.assertGreater(report.test_apo_correct, report.test_base_correct)
        self.assertEqual(report.test_apo_correct, 6)
        self.assertEqual(report.recommendation, "use_apo_prompt")

    def test_canary_validation_and_api_routes(self) -> None:
        valid_payload = {
            "protocol": PROTOCOL,
            "tasks": {
                "arc_challenge": {"sample_size": SAMPLE_SIZE, "base": {"acc_norm": 0.625}, "adapter": {"acc_norm": 0.6563}},
                "ifeval": {"sample_size": SAMPLE_SIZE, "base": {"prompt_level_strict_acc": 0.75}, "adapter": {"prompt_level_strict_acc": 0.6875}},
            },
        }
        rec = validate_and_build_canary_record(CanaryImportRequest(revision_id="rev-1", report=valid_payload))
        self.assertTrue(rec.any_regression)  # IFEval dropped by -0.0625
        self.assertEqual(len(rec.tasks), 2)

        # Reject wrong protocol
        with self.assertRaises(ValueError):
            validate_and_build_canary_record(CanaryImportRequest(report={"protocol": "fake-v1", "tasks": {}}))

        with tempfile.TemporaryDirectory() as tmp:
            app = build_local_app(None, data_dir=Path(tmp))
            with TestClient(app) as client:
                status = client.get("/api/canaries/status")
                self.assertEqual(status.status_code, 200)
                self.assertEqual(status.json()["protocol"], PROTOCOL)

                pref = client.post("/api/canaries/preferences", json={"revision_id": "rev-1", "enabled": True})
                self.assertEqual(pref.status_code, 200)
                self.assertTrue(pref.json()["enabled"])

                imp = client.post("/api/canaries/import", json={"revision_id": "rev-1", "report": valid_payload})
                self.assertEqual(imp.status_code, 201)
                listed = client.get("/api/canaries/records", params={"revision_id": "rev-1"})
                self.assertEqual(listed.status_code, 200)
                self.assertTrue(listed.json()["preference_enabled"])
                self.assertEqual(len(listed.json()["records"]), 1)

                # Blind vote API persistence round-trip
                vote = client.post("/api/evaluations/blind-votes", json={
                    "base_run_id": "b1",
                    "tuned_run_id": "t1",
                    "protocol_sha256": _sha("proto"),
                    "row_id": "r-1",
                    "a_is_base": False,
                    "choice": "a",
                })
                self.assertEqual(vote.status_code, 201)
                self.assertEqual(vote.json()["preference"], "tuned")
                votes_list = client.get("/api/evaluations/blind-votes", params={"base_run_id": "b1", "tuned_run_id": "t1"})
                self.assertEqual(votes_list.status_code, 200)
                self.assertEqual(votes_list.json()["tally"]["tuned"], 1)


if __name__ == "__main__":
    unittest.main()
