"""Compliant Agent Client Protocol (ACP) JSON-RPC 2.0 client over stdio.

Connects to any ACP-compliant local CLI agent (e.g. Gemini CLI `--experimental-acp`,
OpenCode ACP, or custom ACP adapters) using standard `initialize`, `session/new`,
`session/prompt`, `session/update`, and `session/request_permission` handshakes.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
from collections.abc import Callable, Sequence
from typing import Any

from .protocol import AgentBackendId, AgentBusError, AgentTurnResult, PermissionDecision


class AcpStdioClient:
    """Subprocess JSON-RPC 2.0 client implementing Agent Client Protocol (ACP)."""

    backend_id: AgentBackendId = "acp_stdio"

    def __init__(
        self,
        *,
        command: Sequence[str] | None = None,
        model: str = "acp-local-agent",
    ) -> None:
        self._command = tuple(command) if command is not None else self._default_command()
        self.model = model
        self._proc: subprocess.Popen[str] | None = None
        self._next_id = 1
        self._initialized = False

    @staticmethod
    def _default_command() -> tuple[str, ...]:
        configured = os.environ.get("MODELFORGE_ACP_COMMAND", "").strip()
        if configured:
            return tuple(shlex.split(configured))
        return ("gemini", "--experimental-acp")

    def _ensure_process(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        try:
            self._proc = subprocess.Popen(
                list(self._command),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
        except OSError as exc:
            raise AgentBusError(
                "acp_not_installed",
                f"Could not launch ACP agent `{self._command[0]}`: {exc}. Set MODELFORGE_ACP_COMMAND or install an ACP CLI.",
            ) from None
        self._initialized = False
        return self._proc

    def _write(self, payload: dict[str, Any]) -> None:
        proc = self._ensure_process()
        assert proc.stdin is not None
        proc.stdin.write(json.dumps(payload) + "\n")
        proc.stdin.flush()

    def _read_message(self) -> dict[str, Any]:
        proc = self._ensure_process()
        assert proc.stdout is not None
        while True:
            line = proc.stdout.readline()
            if not line:
                stderr_text = proc.stderr.read().strip() if proc.stderr else ""
                raise AgentBusError(
                    "acp_disconnected",
                    f"ACP agent process exited unexpectedly. {stderr_text[:200]}".strip(),
                )
            text = line.strip()
            if not text:
                continue
            try:
                msg = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(msg, dict):
                return msg

    def _request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        self._write({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
        while True:
            msg = self._read_message()
            if msg.get("id") == req_id and "method" not in msg:
                if "error" in msg:
                    err = msg["error"]
                    raise AgentBusError("acp_rpc_error", str(err.get("message", "ACP RPC error")))
                return dict(msg.get("result") or {})

    def _ensure_initialized(self) -> None:
        if self._initialized:
            return
        self._request("initialize", {
            "protocolVersion": 1,
            "clientCapabilities": {"fs": {"readTextFile": False, "writeTextFile": False}},
            "clientInfo": {"name": "modelforge-studio", "version": "0.1.0"},
        })
        self._initialized = True

    def start_session(self, *, cwd: str | None = None) -> str:
        self._ensure_initialized()
        res = self._request("session/new", {
            "cwd": cwd or os.getcwd(),
            "mcpServers": [],
        })
        return str(res.get("sessionId") or f"acp-session-{self._next_id}")

    def send_turn(
        self,
        session_id: str,
        *,
        system_prompt: str,
        user_prompt: str,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        permission_handler: Callable[[dict[str, Any]], PermissionDecision] | None = None,
    ) -> AgentTurnResult:
        self._ensure_initialized()
        req_id = self._next_id
        self._next_id += 1
        combined = f"{system_prompt.strip()}\n\n{user_prompt.strip()}".strip()
        self._write({
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "session/prompt",
            "params": {
                "sessionId": session_id,
                "prompt": [{"type": "text", "text": combined}],
            },
        })

        chunks: list[str] = []
        events: list[dict[str, Any]] = []

        while True:
            msg = self._read_message()

            # Final JSON-RPC response to session/prompt
            if msg.get("id") == req_id and "method" not in msg:
                if "error" in msg:
                    raise AgentBusError("acp_prompt_error", str(msg["error"].get("message", "ACP prompt failed")))
                result = msg.get("result") or {}
                ev = {"type": "turn_complete", "stopReason": result.get("stopReason", "end_turn")}
                events.append(ev)
                if on_event:
                    on_event(ev)
                break

            method = msg.get("method")
            params = msg.get("params") or {}

            # ACP streaming updates
            if method == "session/update":
                update = params.get("update") or {}
                if update.get("sessionUpdate") == "agent_message_chunk":
                    content = update.get("content") or {}
                    text = str(content.get("text") or "")
                    if text:
                        chunks.append(text)
                        ev = {"type": "delta", "text": text}
                        events.append(ev)
                        if on_event:
                            on_event(ev)
                continue

            # ACP permission handshake
            if method == "session/request_permission" and "id" in msg:
                perm_event = {
                    "type": "permission_request",
                    "method": method,
                    "toolCall": params.get("toolCall") or {},
                    "options": params.get("options") or [],
                }
                events.append(perm_event)
                if on_event:
                    on_event(perm_event)
                decision = permission_handler(perm_event) if permission_handler else "reject"
                options = params.get("options") or []
                if decision in ("approve", "edit"):
                    allow = next(
                        (opt["optionId"] for opt in options if opt.get("kind") in ("allow_once", "allow_always")),
                        "allow_once",
                    )
                    outcome: dict[str, Any] = {"outcome": "selected", "optionId": allow}
                else:
                    reject = next(
                        (opt["optionId"] for opt in options if opt.get("kind") in ("reject_once", "reject_always")),
                        None,
                    )
                    outcome = {"outcome": "selected", "optionId": reject} if reject else {"outcome": "cancelled"}
                self._write({
                    "jsonrpc": "2.0",
                    "id": msg["id"],
                    "result": {"outcome": outcome},
                })
                resolved = {"type": "permission_resolved", "decision": decision}
                events.append(resolved)
                if on_event:
                    on_event(resolved)
                continue

        return AgentTurnResult(
            text="".join(chunks).strip(),
            model=self.model,
            backend_id=self.backend_id,
            events=tuple(events),
        )

    def close(self) -> None:
        if self._proc is None:
            return
        try:
            for stream in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
            self._proc.terminate()
            self._proc.wait(timeout=3.0)
        except (OSError, subprocess.TimeoutExpired):
            try:
                self._proc.kill()
            except OSError:
                pass
        finally:
            self._proc = None
            self._initialized = False
