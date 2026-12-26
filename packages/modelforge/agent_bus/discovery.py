"""Local CLI & provider discovery for ModelForge's Subscription-First Agent Bus."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from ..agent_connect import McpClientGuide, all_mcp_client_guides
from ..dataset_contracts import NonBlank, _Contract
from .protocol import AgentBackendInfo
from .secrets import AgentSecretStore, ProviderSecretStatus


class AgentDiscoveryResponse(_Contract):
    backends: tuple[AgentBackendInfo, ...]
    mcp_guides: tuple[McpClientGuide, ...]
    secrets: tuple[ProviderSecretStatus, ...]
    compliance_notice: NonBlank


def discover_agent_backends(
    data_dir: Path,
    secret_store: AgentSecretStore,
) -> AgentDiscoveryResponse:
    codex_bin = shutil.which("codex")
    acp_cmd = os.environ.get("MODELFORGE_ACP_COMMAND", "").strip()
    gemini_bin = shutil.which("gemini")
    opencode_bin = shutil.which("opencode")
    acp_bin = acp_cmd.split()[0] if acp_cmd else (gemini_bin or opencode_bin)

    or_status = secret_store.status("openrouter")
    anth_status = secret_store.status("anthropic")
    oa_status = secret_store.status("openai")

    backends = (
        AgentBackendInfo(
            backend_id="local_deterministic",
            display_name="Local Deterministic Orchestrator (Offline)",
            category="offline",
            status="available",
            supports_streaming=True,
            supports_permissions=True,
            binary_path=None,
            default_model="modelforge-local-orchestrator-v1",
            policy_note="Runs 100% offline using Data Doctor, Experiment Audit, and deterministic verification — no API keys or data egress.",
        ),
        AgentBackendInfo(
            backend_id="codex_app_server",
            display_name="OpenAI Codex (codex app-server)",
            category="local_subscription",
            status="available" if codex_bin else "not_installed",
            supports_streaming=True,
            supports_permissions=True,
            binary_path="codex" if codex_bin else None,
            default_model="codex-app-server",
            policy_note="Connects via official Apache-2.0 `codex app-server`, inheriting your existing ChatGPT Plus/Pro/Business subscription natively.",
        ),
        AgentBackendInfo(
            backend_id="acp_stdio",
            display_name="ACP Local Agent (Gemini CLI / OpenCode / Custom ACP)",
            category="local_subscription",
            status="available" if acp_bin else "not_installed",
            supports_streaming=True,
            supports_permissions=True,
            binary_path=Path(acp_bin).name if acp_bin else None,
            default_model="acp-local-agent",
            policy_note="Uses standard Agent Client Protocol (ACP) over stdio with native session/request_permission handshakes.",
        ),
        AgentBackendInfo(
            backend_id="openrouter",
            display_name="OpenRouter (Multi-model API)",
            category="api_provider",
            status="available" if or_status.configured else "requires_key",
            supports_streaming=True,
            supports_permissions=True,
            binary_path=None,
            default_model="anthropic/claude-sonnet-4",
            policy_note="Uses an explicit OPENROUTER_API_KEY stored locally with 0600 permissions.",
        ),
        AgentBackendInfo(
            backend_id="anthropic_api",
            display_name="Anthropic API (Direct Key · Or use Claude Code via MCP)",
            category="api_provider",
            status="available" if anth_status.configured else "mcp_recommended",
            supports_streaming=True,
            supports_permissions=True,
            binary_path=None,
            default_model="claude-sonnet-4-20250514",
            policy_note="ModelForge never scrapes consumer OAuth tokens (~/.claude). Use `modelforge mcp` with Claude Code for Pro/Max subscriptions, or supply an explicit ANTHROPIC_API_KEY.",
        ),
        AgentBackendInfo(
            backend_id="openai_api",
            display_name="OpenAI API (Direct Key)",
            category="api_provider",
            status="available" if oa_status.configured else "requires_key",
            supports_streaming=True,
            supports_permissions=True,
            binary_path=None,
            default_model="gpt-4.1",
            policy_note="Uses an explicit OPENAI_API_KEY for headless/unattended runs.",
        ),
        AgentBackendInfo(
            backend_id="openai_compatible",
            display_name="Local OpenAI-Compatible Server (Ollama / vLLM / LM Studio)",
            category="offline",
            status="available",
            supports_streaming=True,
            supports_permissions=True,
            binary_path=None,
            default_model="local-model",
            policy_note="Routes turns to your local inference endpoint (MODELFORGE_OPENAI_BASE_URL, default http://127.0.0.1:11434/v1).",
        ),
    )

    return AgentDiscoveryResponse(
        backends=backends,
        mcp_guides=tuple(all_mcp_client_guides(portable=True)),
        secrets=secret_store.list_statuses(),
        compliance_notice=(
            "Subscription-first & ToS-compliant: use `modelforge mcp` for Claude Code / Codex / Gemini / Cursor, "
            "`codex app-server` or ACP for embedded local subscriptions, or explicit provider API keys. "
            "ModelForge never scrapes or stores consumer OAuth session tokens."
        ),
    )
