"""Compliant JSON-RPC 2.0 adapter for locally installed `codex app-server`.

Speaks the official Apache-2.0 `codex app-server` protocol over stdio so users with
ChatGPT Plus/Pro/Business subscriptions run Codex directly inside ModelForge without
extracting or storing any OAuth tokens.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Callable, Sequence
from typing import Any

from .protocol import AgentBackendId, AgentBusError, AgentTurnResult, PermissionDecision


class CodexAppServerAdapter:
    """Subprocess JSON-RPC 2.0 client for `codex app-server`."""

    backend_id: AgentBackendId = "codex_app_server"

    def __init__(
        self,
        *,
        command: Sequence[str] | None = None,
        model: str = "codex-app-server",
        timeout_seconds: float = 120.0,
    ) -> None:
        self._command = tuple(command) if command is not None else self._default_command()
        self.model = model
        self.timeout_seconds = timeout_seconds
        self._proc: subprocess.Popen[str] | None = None
        self._next_id = 1
        self._initialized = False

    @staticmethod
    def _default_command() -> tuple[str, ...]:
        binary = shutil.which("codex")
        if not binary:
            return ("codex", "app-server")
        return (binary, "app-server")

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
                "codex_not_installed",
                f"Could not launch `codex app-server`: {exc}. Install Codex CLI or choose another backend.",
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
                    "codex_disconnected",
                    f"`codex app-server` exited unexpectedly. {stderr_text[:200]}".strip(),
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
            if msg.get("id") == req_id:
                if "error" in msg:
                    err = msg["error"]
                    raise AgentBusError("codex_rpc_error", str(err.get("message", "Codex RPC error")))
                return dict(msg.get("result") or {})

    def _ensure_initialized(self) -> None:
        if self._initialized:
            return
        self._request("initialize", {
            "clientInfo": {"name": "modelforge-studio", "version": "0.1.0"},
        })
        self._write({"jsonrpc": "2.0", "method": "initialized", "params": {}})
        self._initialized = True

    def start_session(self, *, cwd: str | None = None) -> str:
        self._ensure_initialized()
        params: dict[str, Any] = {}
        if cwd:
            params["cwd"] = cwd
        res = self._request("thread/start", params)
        thread = res.get("thread")
        if isinstance(thread, dict) and thread.get("id"):
            return str(thread["id"])
        return str(res.get("threadId") or f"codex-thread-{self._next_id}")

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
        combined_input = f"{system_prompt.strip()}\n\n{user_prompt.strip()}".strip()
        self._write({
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "turn/start",
            "params": {
                "threadId": session_id,
                "input": [{"type": "text", "text": combined_input}],
            },
        })

        chunks: list[str] = []
        events: list[dict[str, Any]] = []
        turn_ack = False

        while True:
            msg = self._read_message()
            # Initial response to turn/start
            if msg.get("id") == req_id and "method" not in msg:
                if "error" in msg:
                    raise AgentBusError("codex_turn_error", str(msg["error"].get("message", "Turn failed")))
                turn_ack = True
                result = msg.get("result") or {}
                if result.get("status") == "completed":
                    break
                continue

            method = msg.get("method")
            params = msg.get("params") or {}

            # Server-initiated approval request (command execution / file change)
            if method in ("item/commandExecution/requestApproval", "item/fileChange/requestApproval") and "id" in msg:
                approval_event = {
                    "type": "permission_request",
                    "method": method,
                    "params": params,
                }
                events.append(approval_event)
                if on_event:
                    on_event(approval_event)
                decision = permission_handler(approval_event) if permission_handler else "reject"
                codex_decision = "accept" if decision in ("approve", "edit") else "decline"
                self._write({
                    "jsonrpc": "2.0",
                    "id": msg["id"],
                    "result": {"decision": codex_decision},
                })
                resolved = {"type": "permission_resolved", "decision": decision}
                events.append(resolved)
                if on_event:
                    on_event(resolved)
                continue

            if method == "item/agentMessage/delta":
                delta = str(params.get("delta") or "")
                if delta:
                    chunks.append(delta)
                    ev = {"type": "delta", "text": delta}
                    events.append(ev)
                    if on_event:
                        on_event(ev)
                continue

            if method == "turn/completed":
                ev = {"type": "turn_complete", "status": params.get("status", "completed")}
                events.append(ev)
                if on_event:
                    on_event(ev)
                if turn_ack or True:
                    break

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
