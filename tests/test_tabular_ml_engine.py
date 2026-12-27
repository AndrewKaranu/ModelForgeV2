"""Tests for Milestone 2 #12: Classical ML / Tabular Baseline Engine & Runtime API routes."""

from __future__ import annotations

import io
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

from local_client import TestClient

from modelforge.api import build_local_app
from modelforge.dataset_contracts import (
    AssistantMessage,
    ConversationRow,
    DatasetManifest,
    DatasetShard,
    DatasetSource,
    SourceRow,
    TextMessage,
    ValidationSummary,
)
from modelforge.dataset_store import DatasetStore
from modelforge.tabular_baseline import TabularBaselineRequest, run_tabular_baseline
from modelforge.training_contracts import DatasetVersionRef


def _publish(store: DatasetStore, dataset_id: str, pairs: list[tuple[str, str]]) -> DatasetVersionRef:
    now = datetime.now(UTC)
    src = store.artifacts.put(io.BytesIO(b"{}\n"))
    rows = [
        ConversationRow(
            row_id=f"{dataset_id}-{i}",
            source=SourceRow(source_id="src-1", line_number=i + 1),
            messages=(TextMessage(role="user", content=q), AssistantMessage(role="assistant", content=a)),
        )
        for i, (q, a) in enumerate(pairs)
    ]
    shard = store.artifacts.put(io.BytesIO(("\n".join(r.model_dump_json() for r in rows) + "\n").encode("utf-8")))
    ver = f"dsv_{dataset_id}_v1"
    ref = store.publish(DatasetManifest(
        schema_version=1,
        dataset_id=dataset_id,
        version_id=ver,
        version_number=1,
        parent_version_id=None,
        name=dataset_id,
        created_at=now,
        sources=(DatasetSource(source_id="src-1", filename=f"{dataset_id}.jsonl", format="messages_jsonl", artifact=src),),
        shards=(DatasetShard(row_count=len(rows), artifact=shard),),
        validation=ValidationSummary(total_rows=len(rows), accepted_rows=len(rows), rejected_rows=0),
    ))
    return DatasetVersionRef(dataset_id=dataset_id, version_id=ver, manifest=ref)


class TestTabularMlEngine(unittest.TestCase):
    def test_end_to_end_cpu_baseline_and_split_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            app = build_local_app(setup=None, data_dir=data_dir)
            client = TestClient(app)

            # 1) Runtime catalog & recommendation endpoints
            runtimes = client.get("/api/runtimes")
            self.assertEqual(runtimes.status_code, 200)
            self.assertGreaterEqual(len(runtimes.json()["engines"]), 3)

            rec = client.get("/api/runtimes/recommend", params={"method": "dpo", "has_gpu": "true"})
            self.assertEqual(rec.status_code, 200)
            self.assertEqual(rec.json()["engine_id"], "hf_trl")

            # 2) Publish strictly disjoint train & test datasets
            store = DatasetStore(data_dir)
            train_ref = _publish(store, "ds_ml_train", [
                ("Charge failed on invoice credit card billing", "billing"),
                ("My monthly invoice payment failed billing", "billing"),
                ("Duplicate credit card charge billing", "billing"),
                ("Cancel subscription and refund my order", "refund"),
                ("I want a full refund for this broken item", "refund"),
                ("Please issue a refund on my order", "refund"),
            ])
            test_ref = _publish(store, "ds_ml_test", [
                ("Invoice credit card charge question", "billing"),
                ("Requesting refund for damaged order", "refund"),
            ])

            # 3) Run Classical ML baseline via HTTP API
            res = client.post("/api/runtimes/tabular-ml/run", json={
                "train_dataset": train_ref.model_dump(mode="json"),
                "test_suite": test_ref.model_dump(mode="json"),
                "preset": "tfidf_logreg",
            })
            self.assertEqual(res.status_code, 201, res.text)
            report = res.json()
            self.assertEqual(report["test_total"], 2)
            self.assertEqual(report["test_correct"], 2)
            self.assertEqual(report["macro_f1"], 1.0)

            # 4) Reject overlapping train & test rows (split isolation)
            bad = client.post("/api/runtimes/tabular-ml/run", json={
                "train_dataset": train_ref.model_dump(mode="json"),
                "test_suite": train_ref.model_dump(mode="json"),
                "preset": "tfidf_logreg",
            })
            self.assertEqual(bad.status_code, 422)
            self.assertIn("disjoint", bad.json()["message"].lower())


if __name__ == "__main__":
    unittest.main()
