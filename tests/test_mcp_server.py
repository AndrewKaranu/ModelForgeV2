"""Tests for Milestone 5 #16: ModelForge MCP server (JSON-RPC 2.0 over stdio) and `agent connect` CLI."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

from modelforge.cli import main as cli_main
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
from modelforge.mcp_server import ModelForgeMcpServer


def _publish_sample_dataset(store: DatasetStore, dataset_id: str, name: str, pairs: list[tuple[str, str]]) -> tuple[str, str]:
    now = datetime.now(UTC)
    source_bytes = b'{"source": true}\n'
    source_ref = store.artifacts.put(io.BytesIO(source_bytes))
    rows = [
        ConversationRow(
            row_id=f"{dataset_id}-row-{idx}",
            source=SourceRow(source_id="src-1", line_number=idx + 1),
            messages=(
                TextMessage(role="user", content=q),
                AssistantMessage(role="assistant", content=a),
            ),
        )
        for idx, (q, a) in enumerate(pairs)
    ]
    shard_bytes = "\n".join(r.model_dump_json() for r in rows).encode("utf-8") + b"\n"
    shard_ref = store.artifacts.put(io.BytesIO(shard_bytes))
    version_id = f"dsv_{dataset_id}_v1"
    manifest = DatasetManifest(
        schema_version=1,
        dataset_id=dataset_id,
        version_id=version_id,
        version_number=1,
        parent_version_id=None,
        name=name,
        created_at=now,
        sources=(DatasetSource(source_id="src-1", filename=f"{dataset_id}.jsonl", format="messages_jsonl", artifact=source_ref),),
        shards=(DatasetShard(row_count=len(rows), artifact=shard_ref),),
        validation=ValidationSummary(total_rows=len(rows), accepted_rows=len(rows), rejected_rows=0),
    )
    store.publish(manifest)
    return dataset_id, version_id


class TestMcpServerAndCli(unittest.TestCase):
    def test_mcp_full_jsonrpc_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            store = DatasetStore(data_dir)
            ds_id, ver_id = _publish_sample_dataset(
                store,
                "ds_support",
                "Support Tickets",
                [(f"Ticket question {i}", "billing" if i < 5 else "refund") for i in range(6)],
            )
            test_ds_id, test_ver_id = _publish_sample_dataset(
                store,
                "ds_heldout",
                "Held Out Tickets",
                [(f"Held out ticket {i}", "billing" if i % 2 == 0 else "refund") for i in range(4)],
            )

            server = ModelForgeMcpServer(data_dir)

            # 1) initialize + tools/list + resources/read + prompts/get
            init = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            assert init is not None
            self.assertEqual(init["result"]["serverInfo"]["name"], "modelforge-mcp")

            tools = server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
            assert tools is not None
            tool_names = {t["name"] for t in tools["result"]["tools"]}
            self.assertTrue({"list_datasets", "profile_dataset", "sample_dataset_rows", "preview_token_mask", "run_apo_comparison"}.issubset(tool_names))

            res = server.handle_message({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "resources/read",
                "params": {"uri": "modelforge://playbook/researcher-coder-auditor"},
            })
            assert res is not None
            self.assertIn("Independent Auditor", res["result"]["contents"][0]["text"])

            # 2) list_datasets & profile_dataset
            listed = server.handle_message({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "list_datasets", "arguments": {}},
            })
            assert listed is not None
            self.assertFalse(listed["result"]["isError"])
            self.assertEqual(listed["result"]["structuredContent"]["total_returned"], 2)

            profiled = server.handle_message({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "profile_dataset", "arguments": {"dataset_id": ds_id, "version_id": ver_id}},
            })
            assert profiled is not None
            self.assertFalse(profiled["result"]["isError"])
            self.assertEqual(profiled["result"]["structuredContent"]["total_rows"], 6)

            # 3) sample_dataset_rows with redact_assistant_labels=True
            sampled = server.handle_message({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "sample_dataset_rows",
                    "arguments": {"dataset_id": test_ds_id, "version_id": test_ver_id, "limit": 2, "redact_assistant_labels": True},
                },
            })
            assert sampled is not None
            first_asst = sampled["result"]["structuredContent"]["samples"][0]["messages"][-1]["content"]
            self.assertEqual(first_asst, "[REDACTED_HELD_OUT_LABEL]")

            # 4) preview_token_mask & run_apo_comparison
            masked = server.handle_message({
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {"name": "preview_token_mask", "arguments": {"dataset_id": ds_id, "version_id": ver_id}},
            })
            assert masked is not None
            self.assertGreater(masked["result"]["structuredContent"]["supervised_tokens"], 0)

            apo = server.handle_message({
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {
                    "name": "run_apo_comparison",
                    "arguments": {
                        "validation_dataset_id": ds_id,
                        "validation_version_id": ver_id,
                        "test_dataset_id": test_ds_id,
                        "test_version_id": test_ver_id,
                    },
                },
            })
            assert apo is not None
            self.assertFalse(apo["result"]["isError"])
            self.assertGreater(apo["result"]["structuredContent"]["test_apo_correct"], apo["result"]["structuredContent"]["test_base_correct"])

    def test_mcp_stdio_subprocess_and_agent_connect_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Test `modelforge agent connect claude --json`
            out = io.StringIO()
            rc = cli_main(["agent", "connect", "claude", "--data-dir", tmp, "--json"], stdout=out)
            self.assertEqual(rc, 0)
            guide = json.loads(out.getvalue())
            self.assertEqual(guide["client"], "claude")
            self.assertIn("mcp", guide["cli_command"])

            # Test real stdio round-trip via `python -m modelforge.cli mcp --data-dir <tmp>`
            proc = subprocess.run(
                [sys.executable, "-m", "modelforge.cli", "mcp", "--data-dir", tmp],
                input=json.dumps({"jsonrpc": "2.0", "id": 10, "method": "ping", "params": {}}) + "\n",
                text=True,
                capture_output=True,
                timeout=15,
                check=True,
            )
            reply = json.loads(proc.stdout.strip().splitlines()[0])
            self.assertEqual(reply["id"], 10)
            self.assertEqual(reply["result"], {})


if __name__ == "__main__":
    unittest.main()
