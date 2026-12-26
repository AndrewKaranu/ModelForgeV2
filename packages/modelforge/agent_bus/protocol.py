"""Unified Agent Bus protocol contracts for subscription-backed and API-backed agents."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Literal, Protocol

from pydantic import AwareDatetime, Field

from ..dataset_contracts import NonBlank, _Contract

AgentBackendId = Literal[
    "local_deterministic",
    "codex_app_server",
    "acp_stdio",
    "openrouter",
    "anthropic_api",
    "openai_api",
    "openai_compatible",
]

BackendAvailability = Literal["available", "requires_key", "not_installed", "mcp_recommended"]
AgentRole = Literal["researcher", "coder", "auditor"]
PermissionStatus = Literal["pending", "approved", "edited", "rejected"]
PermissionDecision = Literal["approve", "edit", "reject"]


class AgentBackendInfo(_Contract):
    backend_id: AgentBackendId
    display_name: NonBlank
    category: Literal["local_subscription", "api_provider", "offline"]
    status: BackendAvailability
    supports_streaming: bool
    supports_permissions: bool
    binary_path: str | None = None
    default_model: NonBlank
    policy_note: NonBlank


class AgentTurnResult(_Contract):
    text: str
    model: NonBlank
    backend_id: AgentBackendId
    events: tuple[dict[str, Any], ...] = ()
    pending_permission: dict[str, Any] | None = None


class AgentBusError(RuntimeError):
    """Typed error raised by an Agent Bus backend adapter."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class AgentBackend(Protocol):
    backend_id: AgentBackendId

    def start_session(self, *, cwd: str | None = None) -> str: ...

    def send_turn(
        self,
        session_id: str,
        *,
        system_prompt: str,
        user_prompt: str,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        permission_handler: Callable[[dict[str, Any]], PermissionDecision] | None = None,
    ) -> AgentTurnResult: ...

    def close(self) -> None: ...


def utc_now() -> AwareDatetime:
    return datetime.now(UTC)
