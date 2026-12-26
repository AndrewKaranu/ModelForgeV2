"""Tests for Milestone 5 #17: Codex App-Server adapter, ACP stdio client, and 0600 secret store."""

from __future__ import annotations

import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

from modelforge.agent_bus import AcpStdioClient, AgentSecretStore, CodexAppServerAdapter


_MOCK_CODEX_SERVER = """
import json, sys

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    mid = msg.get("id")
    if method == "initialize":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"serverInfo": {"name": "mock-codex"}}}), flush=True)
    elif method == "thread/start":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"thread": {"id": "thr-mock-1"}}}), flush=True)
    elif method == "turn/start":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"status": "in_progress"}}), flush=True)
        print(json.dumps({"jsonrpc": "2.0", "id": 99, "method": "item/commandExecution/requestApproval", "params": {"command": "python train.py"}}), flush=True)
        approval = json.loads(sys.stdin.readline())
        decision = approval["result"]["decision"]
        print(json.dumps({"jsonrpc": "2.0", "method": "item/agentMessage/delta", "params": {"delta": f"Codex decision={decision}. "}}), flush=True)
        print(json.dumps({"jsonrpc": "2.0", "method": "item/agentMessage/delta", "params": {"delta": "Done."}}), flush=True)
        print(json.dumps({"jsonrpc": "2.0", "method": "turn/completed", "params": {"status": "completed"}}), flush=True)
"""

_MOCK_ACP_SERVER = """
import json, sys

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    mid = msg.get("id")
    if method == "initialize":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1}}), flush=True)
    elif method == "session/new":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "acp-mock-1"}}), flush=True)
    elif method == "session/prompt":
        print(json.dumps({
            "jsonrpc": "2.0",
            "id": 77,
            "method": "session/request_permission",
            "params": {
                "toolCall": {"title": "Run sandboxed script"},
                "options": [
                    {"optionId": "allow_once", "kind": "allow_once"},
                    {"optionId": "reject_once", "kind": "reject_once"},
                ],
            },
        }), flush=True)
        perm_reply = json.loads(sys.stdin.readline())
        opt = perm_reply["result"]["outcome"].get("optionId", "cancelled")
        print(json.dumps({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {"update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": f"ACP choice={opt}"}}},
        }), flush=True)
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "end_turn"}}), flush=True)
"""


class TestAgentBusAdapters(unittest.TestCase):
    def test_codex_app_server_adapter_streaming_and_approval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "mock_codex.py"
            script.write_text(_MOCK_CODEX_SERVER, encoding="utf-8")
            adapter = CodexAppServerAdapter(command=(sys.executable, str(script)))
            try:
                thread_id = adapter.start_session(cwd=tmp)
                self.assertEqual(thread_id, "thr-mock-1")
                seen_events: list[dict] = []
                res = adapter.send_turn(
                    thread_id,
                    system_prompt="Researcher prompt",
                    user_prompt="Propose experiment",
                    on_event=seen_events.append,
                    permission_handler=lambda _ev: "approve",
                )
                self.assertEqual(res.text, "Codex decision=accept. Done.")
                self.assertTrue(any(e["type"] == "permission_request" for e in seen_events))
                self.assertTrue(any(e["type"] == "permission_resolved" and e["decision"] == "approve" for e in seen_events))
            finally:
                adapter.close()

    def test_acp_stdio_client_streaming_and_permission_handshake(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "mock_acp.py"
            script.write_text(_MOCK_ACP_SERVER, encoding="utf-8")
            client = AcpStdioClient(command=(sys.executable, str(script)))
            try:
                sid = client.start_session(cwd=tmp)
                self.assertEqual(sid, "acp-mock-1")
                res = client.send_turn(
                    sid,
                    system_prompt="Coder prompt",
                    user_prompt="Draft script",
                    permission_handler=lambda _ev: "reject",
                )
                self.assertEqual(res.text, "ACP choice=reject_once")
            finally:
                client.close()

    def test_secret_store_0600_permissions_and_oauth_guardrail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = AgentSecretStore(Path(tmp))
            with self.assertRaises(ValueError):
                store.set_key("anthropic", "~/.claude/credentials.json")
            saved = store.set_key("openrouter", "sk-or-test-1234567890")
            self.assertTrue(saved.configured)
            self.assertEqual(saved.source, "local_store")
            self.assertEqual(saved.hint, "…7890")
            if os.name == "posix":
                mode = stat.S_IMODE(store.path.stat().st_mode)
                self.assertEqual(mode, 0o600)
            cleared = store.delete_key("openrouter")
            self.assertFalse(cleared.configured)


if __name__ == "__main__":
    unittest.main()
