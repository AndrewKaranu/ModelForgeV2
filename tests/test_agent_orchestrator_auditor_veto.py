"""Tests for Milestone 5 #19: Role-Isolated Orchestrator, Context Firewall, Auditor Veto, and API routes."""

from __future__ import annotations

import io
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

from local_client import TestClient

from modelforge.agent_bus import AgentSecretStore, AgentTurnResult
from modelforge.agent_orchestrator import AgentOrchestrator
from modelforge.agent_store import MAX_REPAIR_ITERATIONS, AgentStudioStore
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


class _SpyBackend:
    """Fake backend recording every prompt and session ID to verify zero-shared-history isolation."""

    backend_id = "local_deterministic"

    def __init__(self) -> None:
        self.sessions: list[str] = []
        self.prompts: list[tuple[str, str, str]] = []

    def start_session(self, *, cwd: str | None = None) -> str:
        sid = f"spy-session-{len(self.sessions) + 1}"
        self.sessions.append(sid)
        return sid

    def send_turn(self, session_id: str, *, system_prompt: str, user_prompt: str, on_event=None, permission_handler=None) -> AgentTurnResult:
        self.prompts.append((session_id, system_prompt, user_prompt))
        return AgentTurnResult(text="LLM claims PASS everything looks great!", model="spy-llm", backend_id="local_deterministic")

    def close(self) -> None:
        return None


def _publish_dataset(store: DatasetStore, dataset_id: str, rows_data: list[tuple[str, str, str]]) -> tuple[str, str]:
    now = datetime.now(UTC)
    src_ref = store.artifacts.put(io.BytesIO(b"{}\n"))
    rows = [
        ConversationRow(
            row_id=rid,
            source=SourceRow(source_id="src-1", line_number=i + 1),
            messages=(TextMessage(role="user", content=q), AssistantMessage(role="assistant", content=a)),
        )
        for i, (rid, q, a) in enumerate(rows_data)
    ]
    shard_bytes = "\n".join(r.model_dump_json() for r in rows).encode("utf-8") + b"\n"
    shard_ref = store.artifacts.put(io.BytesIO(shard_bytes))
    ver_id = f"dsv_{dataset_id}_v1"
    store.publish(DatasetManifest(
        schema_version=1,
        dataset_id=dataset_id,
        version_id=ver_id,
        version_number=1,
        parent_version_id=None,
        name=dataset_id,
        created_at=now,
        sources=(DatasetSource(source_id="src-1", filename=f"{dataset_id}.jsonl", format="messages_jsonl", artifact=src_ref),),
        shards=(DatasetShard(row_count=len(rows), artifact=shard_ref),),
        validation=ValidationSummary(total_rows=len(rows), accepted_rows=len(rows), rejected_rows=0),
    ))
    return dataset_id, ver_id


class TestRoleIsolatedOrchestratorAndAuditorVeto(unittest.TestCase):
    def test_state_gates_coder_firewall_and_auditor_hard_veto(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            datasets = DatasetStore(data_dir)
            ds_id, ver_id = _publish_dataset(
                datasets,
                "ds_tickets",
                [
                    ("train-1", "Reset password", "account_support"),
                    ("train-2", "Cancel invoice", "billing"),
                    ("heldout-secret-row", "Secret held out question", "TOP_SECRET_HELD_OUT_LABEL"),
                ],
            )
            store = AgentStudioStore(data_dir)
            secrets = AgentSecretStore(data_dir)
            orch = AgentOrchestrator(store, secrets, datasets=datasets, data_dir=data_dir)

            session = orch.create_session(goal="Train a ticket classifier", dataset_id=ds_id, version_id=ver_id)

            # 1) Coder MUST refuse before a Researcher proposal is approved
            with self.assertRaises(ValueError):
                orch.run_turn(session.session_id, role="coder")

            # 2) Run Researcher -> creates pending proposal approval
            res_turn = orch.run_turn(session.session_id, role="researcher")
            self.assertIsNotNone(res_turn.proposal)
            loaded = store.get_session(session.session_id)
            assert loaded is not None
            prop_perm = loaded.permissions[0]
            self.assertEqual(prop_perm.kind, "proposal_approval")
            self.assertEqual(prop_perm.status, "pending")

            # Approve proposal
            orch.resolve_permission(session.session_id, prop_perm.permission_id, decision="approve")

            # 3) Verify Coder context firewall strips held-out test rows & NEVER exposes assistant labels
            loaded = store.get_session(session.session_id)
            assert loaded is not None and loaded.permissions[0].proposal is not None
            coder_ctx, _ = orch.build_coder_context(
                loaded,
                loaded.permissions[0].proposal,
                held_out_row_ids={"heldout-secret-row"},
            )
            self.assertNotIn("TOP_SECRET_HELD_OUT_LABEL", coder_ctx)
            self.assertNotIn("Secret held out question", coder_ctx)
            self.assertNotIn("account_support", coder_ctx)

            # 4) Run Coder -> drafts versioned ScriptArtifact + pending script_execution permission
            coder_turn = orch.run_turn(session.session_id, role="coder", job_type="dataset_transform")
            self.assertIsNotNone(coder_turn.script)

            # 5) Independent Auditor runs in ZERO-SHARED-HISTORY session and HARD-VETOES leakage + ungrounded claims
            # Even when the spy LLM says "LLM claims PASS everything looks great!"
            spy = _SpyBackend()
            audit_turn_1 = orch.run_turn(
                session.session_id,
                role="auditor",
                raw_receipts={"overlap_count": 2, "base_accuracy": 0.70, "tuned_accuracy": 0.65},
                claimed_metrics={"tuned_accuracy": 0.95},
                backend_override=spy,
            )
            self.assertTrue(audit_turn_1.isolated_history)
            self.assertEqual(len(spy.sessions), 1)
            # Zero Researcher/Coder reasoning leaked into Auditor system prompt
            self.assertNotIn("Drafted versioned sandbox script", spy.prompts[0][1])

            assert audit_turn_1.verdict is not None
            self.assertEqual(audit_turn_1.verdict.status, "veto")
            self.assertTrue(audit_turn_1.verdict.promotion_blocked)
            self.assertEqual(audit_turn_1.verdict.recommendation, "repair")
            self.assertEqual(audit_turn_1.verdict.repair_iteration, 1)
            self.assertTrue(any("leakage" in i.lower() for i in audit_turn_1.verdict.issues))
            self.assertTrue(any("mismatch" in i.lower() for i in audit_turn_1.verdict.issues))

            # 6) Second veto hits MAX_REPAIR_ITERATIONS (2) -> escalates to retain_baseline and blocks Coder auto-repair
            audit_turn_2 = orch.run_turn(
                session.session_id,
                role="auditor",
                raw_receipts={"overlap_count": 1, "base_accuracy": 0.70, "tuned_accuracy": 0.70},
            )
            assert audit_turn_2.verdict is not None
            self.assertEqual(audit_turn_2.verdict.repair_iteration, MAX_REPAIR_ITERATIONS)
            self.assertEqual(audit_turn_2.verdict.recommendation, "retain_baseline")
            with self.assertRaises(ValueError):
                orch.run_turn(session.session_id, role="coder")

    def test_agent_studio_fastapi_routes_and_sse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = build_local_app(setup=None, data_dir=Path(tmp))
            client = TestClient(app)

            disc = client.get("/api/agents/backends")
            self.assertEqual(disc.status_code, 200)
            body = disc.json()
            self.assertTrue(any(b["backend_id"] == "codex_app_server" for b in body["backends"]))
            self.assertEqual(len(body["mcp_guides"]), 4)

            created = client.post("/api/agents/sessions", json={"goal": "Optimize JSON extraction"})
            self.assertEqual(created.status_code, 201)
            sid = created.json()["session_id"]

            r_turn = client.post(f"/api/agents/sessions/{sid}/turns", json={"role": "researcher"})
            self.assertEqual(r_turn.status_code, 201)

            sess = client.get(f"/api/agents/sessions/{sid}").json()
            pid = sess["permissions"][0]["permission_id"]
            resolved = client.post(f"/api/agents/sessions/{sid}/permissions/{pid}", json={"decision": "approve"})
            self.assertEqual(resolved.status_code, 200)
            self.assertEqual(resolved.json()["status"], "approved")

            c_turn = client.post(f"/api/agents/sessions/{sid}/turns", json={"role": "coder"})
            self.assertEqual(c_turn.status_code, 201)
            self.assertIsNotNone(c_turn.json()["script"])

            a_turn = client.post(
                f"/api/agents/sessions/{sid}/turns",
                json={"role": "auditor", "raw_receipts": {"base_accuracy": 0.60, "tuned_accuracy": 0.85}},
            )
            self.assertEqual(a_turn.status_code, 201)
            self.assertEqual(a_turn.json()["verdict"]["status"], "pass")
            self.assertFalse(a_turn.json()["verdict"]["promotion_blocked"])

            sse = client.get(f"/api/agents/sessions/{sid}/events")
            self.assertEqual(sse.status_code, 200)
            self.assertIn("event: verdict", sse.text)


if __name__ == "__main__":
    unittest.main()
