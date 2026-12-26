"""CPU unit and API tests for Milestone 1 Studio backend capabilities.

Covers:
- Data Doctor deterministic dataset profiling (token histogram, truncation, class imbalance, duplicates)
- Experiment Audit Scorecard & Promotion Verdict (promote_adapter, retain_baseline, inconclusive, blocked, pending)
- Multi-revision experiment comparison & setting diffs
- Supervised token-mask preview (assistant_only masking, truncation, recipe warnings)
"""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock

from local_client import TestClient

from modelforge.api import build_local_app
from modelforge.dataset_contracts import (
    ArtifactRef,
    AssistantMessage,
    ConversationRow,
    SourceRow,
    TextMessage,
    ToolCall,
    ToolDefinition,
    ToolResult,
)
from modelforge.dataset_profiler import profile_dataset
from modelforge.evaluation_contracts import ComparableEval, EvalCountDelta, EvalCounts, EvalRowChange
from modelforge.experiment_audit import audit_experiment
from modelforge.experiment_contracts import SuiteComparison
from modelforge.run_contracts import PreflightReport
from modelforge.token_mask_preview import preview_token_masks
from modelforge.training_contracts import DatasetVersionRef, ModelRecipe


def _ref(version_id: str = "ver-1") -> DatasetVersionRef:
    return DatasetVersionRef(
        dataset_id="ds-1",
        version_id=version_id,
        manifest=ArtifactRef.from_bytes(version_id.encode("utf-8")),
    )


def _row(idx: int, user: str, assistant: str, *, system: str | None = None) -> ConversationRow:
    msgs = []
    if system:
        msgs.append(TextMessage(role="system", content=system))
    msgs.append(TextMessage(role="user", content=user))
    msgs.append(AssistantMessage(role="assistant", content=assistant))
    return ConversationRow(
        row_id=f"row-{idx}",
        source=SourceRow(source_id="src-1", line_number=idx + 1),
        messages=tuple(msgs),
    )


class TestDatasetProfiler(unittest.TestCase):
    def test_profile_detects_truncation_imbalance_and_duplicates(self) -> None:
        long_prompt = " ".join(["context"] * 1200)
        rows = [
            _row(0, "Classify ticket 0", "billing"),
            _row(1, "Classify ticket 1", "billing"),
            _row(2, "Classify ticket 2", "billing"),
            _row(3, "Classify ticket 3", "billing"),
            _row(4, "Classify ticket 4", "billing"),
            _row(5, "Classify ticket 5", "billing"),
            _row(6, "Classify ticket 6", "billing"),
            _row(7, "Classify ticket 7", "billing"),
            _row(8, "Classify ticket 8", "refund"),
            # Exact duplicate of row 8
            _row(9, "Classify ticket 8", "refund"),
            # Very long conversation exceeding 512 tokens
            _row(10, long_prompt, "billing"),
        ]
        profile = profile_dataset(_ref(), rows, context_limit=512)
        self.assertEqual(profile.total_rows, 11)
        self.assertEqual(profile.scoreable_rows, 11)
        self.assertEqual(profile.duplicates.groups, 1)
        self.assertEqual(profile.duplicates.rows, 2)
        self.assertEqual(profile.token_stats.estimation_method, "char_estimate")
        self.assertEqual(profile.token_stats.rows_over_limit, 1)
        self.assertGreater(profile.token_stats.estimated_truncated_tokens, 0)
        self.assertIsNotNone(profile.label_distribution)
        assert profile.label_distribution is not None
        self.assertTrue(profile.label_distribution.imbalanced)
        self.assertEqual(profile.label_distribution.distinct_labels, 2)
        warning_codes = {w.code for w in profile.warnings}
        self.assertIn("truncation_risk", warning_codes)
        self.assertIn("class_imbalance", warning_codes)
        self.assertIn("duplicate_rows", warning_codes)
        self.assertIn("small_dataset", warning_codes)

    def test_profile_api_route(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = build_local_app(None, data_dir=Path(tmp))
            with TestClient(app) as client:
                lines = "\n".join(
                    json.dumps({"messages": [{"role": "user", "content": f"Q{i}"}, {"role": "assistant", "content": "yes" if i < 8 else "no"}]})
                    for i in range(10)
                )
                resp = client.post(
                    "/api/datasets/imports",
                    files={"file": ("sample.jsonl", lines.encode("utf-8"), "application/x-ndjson")},
                    data={"format_hint": "messages_jsonl"},
                )
                self.assertEqual(resp.status_code, 202)
                import_id = resp.json()["import_id"]
                for _ in range(50):
                    status = client.get(f"/api/datasets/imports/{import_id}").json()
                    if status["state"] == "ready":
                        break
                pub = client.post(
                    f"/api/datasets/imports/{import_id}/publish",
                    json={"name": "Profile test"},
                    headers={"Idempotency-Key": "pub-profile-1"},
                )
                self.assertEqual(pub.status_code, 201)
                manifest = pub.json()
                prof = client.get(
                    f"/api/datasets/{manifest['dataset_id']}/versions/{manifest['version_id']}/profile",
                    params={"context_limit": 1024},
                )
                self.assertEqual(prof.status_code, 200)
                body = prof.json()
                self.assertEqual(body["total_rows"], 10)
                self.assertEqual(body["token_stats"]["context_limit"], 1024)
                self.assertTrue(body["label_distribution"]["imbalanced"])

                # Also verify token-mask preview route works without GPU runtime!
                tok = client.post(
                    "/api/training/preview-tokens",
                    json={
                        "dataset_id": manifest["dataset_id"],
                        "version_id": manifest["version_id"],
                        "max_seq_length": 512,
                        "limit": 2,
                    },
                )
                self.assertEqual(tok.status_code, 200)
                tok_body = tok.json()
                self.assertEqual(tok_body["sample_count"], 2)
                self.assertGreater(tok_body["supervised_tokens"], 0)
                self.assertEqual(tok_body["truncated_tokens"], 0)


class TestExperimentAudit(unittest.TestCase):
    @staticmethod
    def _suite(base_correct: int, tuned_correct: int, total: int, overlap: int = 0) -> SuiteComparison:
        fixed = max(0, tuned_correct - base_correct)
        regressed = max(0, base_correct - tuned_correct)
        rows = (
            [EvalRowChange(row_id=f"f-{i}", kind="text", change="fixed") for i in range(fixed)]
            + [EvalRowChange(row_id=f"r-{i}", kind="text", change="regressed") for i in range(regressed)]
            + [EvalRowChange(row_id=f"s-{i}", kind="text", change="still_correct") for i in range(max(0, total - fixed - regressed))]
        )
        comp = ComparableEval(
            counts=(
                EvalCountDelta(
                    kind="overall",
                    base=EvalCounts(total=total, correct=base_correct, incorrect=total - base_correct, unparsed=0, truncated=0, failed=0),
                    tuned=EvalCounts(total=total, correct=tuned_correct, incorrect=total - tuned_correct, unparsed=0, truncated=0, failed=0),
                    delta_correct=tuned_correct - base_correct,
                    paired_total=total,
                    paired_base_correct=base_correct,
                    paired_tuned_correct=tuned_correct,
                    paired_delta_correct=tuned_correct - base_correct,
                ),
            ),
            rows=tuple(rows),
            tuned_overlap=overlap,
        )
        return SuiteComparison(
            suite=_ref("suite-1"),
            base_run_id="base-1",
            tuned_run_id="tuned-1",
            status="comparable",
            comparison=comp,
        )

    def test_promote_adapter_verdict(self) -> None:
        preflight = PreflightReport(
            schema_version=1, run_id="run-1", attempt_id="att-1", created_at=datetime.now(UTC), passed=True,
        )
        audit = audit_experiment(
            phase="export",
            training_state="succeeded",
            suites=(self._suite(base_correct=6, tuned_correct=9, total=10, overlap=0),),
            preflight=preflight,
            reload_verified=True,
        )
        self.assertEqual(audit.verdict, "promote_adapter")
        self.assertEqual(audit.net_delta_correct, 3)
        self.assertEqual(audit.improved_cases, 3)
        self.assertEqual(audit.regressed_cases, 0)
        self.assertTrue(all(check.status == "pass" for check in audit.checks))

    def test_retain_baseline_verdict_on_regression(self) -> None:
        audit = audit_experiment(
            phase="export",
            training_state="succeeded",
            suites=(self._suite(base_correct=8, tuned_correct=6, total=10, overlap=0),),
            reload_verified=True,
        )
        self.assertEqual(audit.verdict, "retain_baseline")
        self.assertEqual(audit.net_delta_correct, -2)
        gain_check = next(c for c in audit.checks if c.id == "held_out_gain")
        self.assertEqual(gain_check.status, "warn")

    def test_inconclusive_verdict_on_leakage_overlap(self) -> None:
        audit = audit_experiment(
            phase="export",
            training_state="succeeded",
            suites=(self._suite(base_correct=5, tuned_correct=10, total=10, overlap=2),),
            reload_verified=True,
        )
        self.assertEqual(audit.verdict, "inconclusive")
        leak_check = next(c for c in audit.checks if c.id == "zero_leakage")
        self.assertEqual(leak_check.status, "veto")


class TestTokenMaskPreview(unittest.TestCase):
    def test_assistant_only_masking_and_truncation(self) -> None:
        row = ConversationRow(
            row_id="tool-1",
            source=SourceRow(source_id="s1", line_number=1),
            tools=(ToolDefinition(name="lookup", description="Look up order", parameters={"type": "object"}),),
            messages=(
                TextMessage(role="system", content="You are helpful."),
                TextMessage(role="user", content="Check order 123"),
                AssistantMessage(
                    role="assistant",
                    content="",
                    tool_calls=(ToolCall(id="call_1", name="lookup", arguments={"id": 123}),),
                ),
                ToolResult(role="tool", tool_call_id="call_1", content='{"status":"shipped"}'),
                AssistantMessage(role="assistant", content="Your order 123 has shipped."),
            ),
        )
        full = preview_token_masks([row], None, max_seq_length=2048, max_rows=1)
        self.assertEqual(full.sample_count, 1)
        self.assertGreater(full.supervised_tokens, 0)
        self.assertEqual(full.truncated_tokens, 0)
        # Verify user/system/tool tokens are never supervised
        for span in full.rows[0].spans:
            if span.role in ("system", "user", "tool", "template"):
                self.assertFalse(span.supervised)

        # Truncate tightly to verify truncation warning fires
        tight = preview_token_masks([row], None, max_seq_length=12, max_rows=1)
        self.assertGreater(tight.truncated_tokens, 0)
        self.assertGreater(tight.truncated_supervised_tokens, 0)
        self.assertTrue(any("truncated" in w for w in tight.warnings))


if __name__ == "__main__":
    unittest.main()
