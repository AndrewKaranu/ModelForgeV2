"""API-key and offline deterministic adapters for ModelForge's Local Agent Bus."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any
from uuid import uuid4

from .protocol import AgentBackendId, AgentBusError, AgentTurnResult, PermissionDecision
from .secrets import AgentSecretStore, SecretProvider


class ApiAgentAdapter:
    """Direct HTTP adapter for OpenRouter, Anthropic API, OpenAI API, and local OpenAI-compatible servers."""

    def __init__(
        self,
        backend_id: AgentBackendId,
        secret_store: AgentSecretStore,
        *,
        model: str | None = None,
        api_base_url: str | None = None,
    ) -> None:
        self.backend_id = backend_id
        self.secret_store = secret_store
        self.model = model or self._default_model(backend_id)
        self.api_base_url = api_base_url

    @staticmethod
    def _default_model(backend_id: AgentBackendId) -> str:
        return {
            "openrouter": "anthropic/claude-sonnet-4",
            "anthropic_api": "claude-sonnet-4-20250514",
            "openai_api": "gpt-4.1",
            "openai_compatible": "local-model",
            "local_deterministic": "modelforge-local-orchestrator-v1",
            "codex_app_server": "codex-app-server",
            "acp_stdio": "acp-local-agent",
        }[backend_id]

    def start_session(self, *, cwd: str | None = None) -> str:
        return f"api-{self.backend_id}-{uuid4().hex[:10]}"

    def send_turn(
        self,
        session_id: str,
        *,
        system_prompt: str,
        user_prompt: str,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        permission_handler: Callable[[dict[str, Any]], PermissionDecision] | None = None,
    ) -> AgentTurnResult:
        if self.backend_id == "anthropic_api":
            text = self._call_anthropic(system_prompt, user_prompt)
        else:
            text = self._call_openai_style(system_prompt, user_prompt)
        events = ({"type": "delta", "text": text}, {"type": "turn_complete", "status": "completed"})
        if on_event:
            for ev in events:
                on_event(ev)
        return AgentTurnResult(text=text, model=self.model, backend_id=self.backend_id, events=events)

    def _call_anthropic(self, system_prompt: str, user_prompt: str) -> str:
        api_key = self.secret_store.resolve_key("anthropic")
        if not api_key:
            raise AgentBusError(
                "missing_api_key",
                "Configure ANTHROPIC_API_KEY in Settings -> Compute & Agents (or connect Claude Code via `modelforge mcp`).",
            )
        payload = json.dumps({
            "model": self.model,
            "max_tokens": 1024,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }).encode("utf-8")
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=45.0) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            blocks = body.get("content") or []
            return "".join(str(b.get("text") or "") for b in blocks if b.get("type") == "text").strip()
        except (urllib.error.URLError, KeyError, ValueError, TimeoutError) as exc:
            raise AgentBusError("provider_request_failed", f"Anthropic API request failed: {exc}") from None

    def _call_openai_style(self, system_prompt: str, user_prompt: str) -> str:
        provider_map: dict[AgentBackendId, tuple[SecretProvider, str]] = {
            "openrouter": ("openrouter", "https://openrouter.ai/api/v1"),
            "openai_api": ("openai", "https://api.openai.com/v1"),
            "openai_compatible": ("openai_compatible", os.environ.get("MODELFORGE_OPENAI_BASE_URL", "http://127.0.0.1:11434/v1")),
        }
        provider, default_base = provider_map[self.backend_id]
        base_url = (self.api_base_url or default_base).rstrip("/")
        api_key = self.secret_store.resolve_key(provider)
        if not api_key and self.backend_id != "openai_compatible":
            raise AgentBusError("missing_api_key", f"Configure an API key for `{provider}` in Compute & Agents.")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload = json.dumps({
            "model": self.model,
            "temperature": 0.1,
            "max_tokens": 1024,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }).encode("utf-8")
        req = urllib.request.Request(f"{base_url}/chat/completions", data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=45.0) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            return str(body["choices"][0]["message"]["content"] or "").strip()
        except (urllib.error.URLError, KeyError, IndexError, ValueError, TimeoutError) as exc:
            raise AgentBusError("provider_request_failed", f"{self.backend_id} request failed: {exc}") from None

    def close(self) -> None:
        return None
