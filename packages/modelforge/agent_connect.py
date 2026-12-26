"""Generate compliant MCP connection snippets and playbooks for local coding agents."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

AgentClientName = Literal["claude", "codex", "gemini", "cursor"]

PLAYBOOK_PATH = Path(__file__).resolve().parents[2] / "docs" / "agent-playbooks" / "MODELFORGE_SKILL.md"


class McpClientGuide(BaseModel):
    client: AgentClientName
    display_name: str
    installed: bool
    binary_path: str | None
    cli_command: str
    config_path_hint: str
    config_snippet: str
    notes: str


def _mcp_command_args(data_dir: Path | None = None, *, portable: bool = False) -> tuple[str, list[str]]:
    args = ["mcp"]
    if data_dir is not None and not portable:
        args.extend(["--data-dir", str(data_dir)])
    if portable:
        return "modelforge", args
    exe = shutil.which("modelforge")
    if exe:
        return exe, args
    return sys.executable, ["-m", "modelforge.cli", *args]


def load_playbook_markdown() -> str:
    if PLAYBOOK_PATH.is_file():
        return PLAYBOOK_PATH.read_text(encoding="utf-8")
    return (
        "# ModelForge Agent Playbook\n"
        "Always inspect datasets with profile_dataset, keep held-out test splits isolated, "
        "and verify promotion via get_experiment_audit.\n"
    )


def build_mcp_client_guide(
    client: AgentClientName,
    *,
    data_dir: Path | None = None,
    portable: bool = False,
) -> McpClientGuide:
    command, args = _mcp_command_args(data_dir, portable=portable)
    full_cmd = " ".join([command, *args])
    mcp_entry = {"command": command, "args": args}

    if client == "claude":
        binary = shutil.which("claude")
        return McpClientGuide(
            client="claude",
            display_name="Claude Code (Pro / Max subscription via MCP)",
            installed=binary is not None,
            binary_path=("claude" if binary and portable else binary),
            cli_command=f"claude mcp add modelforge -- {full_cmd}",
            config_path_hint="~/.claude.json (mcpServers.modelforge)",
            config_snippet=json.dumps({"mcpServers": {"modelforge": mcp_entry}}, indent=2),
            notes="100% ToS-compliant: uses your official Claude Code session without scraping or storing OAuth tokens.",
        )

    if client == "codex":
        binary = shutil.which("codex")
        toml_args = ", ".join(json.dumps(item) for item in args)
        return McpClientGuide(
            client="codex",
            display_name="OpenAI Codex CLI (ChatGPT Plus / Pro / Business)",
            installed=binary is not None,
            binary_path=("codex" if binary and portable else binary),
            cli_command=f"codex mcp add modelforge -- {full_cmd}",
            config_path_hint="~/.codex/config.toml ([mcp_servers.modelforge])",
            config_snippet=(
                "[mcp_servers.modelforge]\n"
                f"command = {json.dumps(command)}\n"
                f"args = [{toml_args}]\n"
            ),
            notes="Works both via MCP and natively inside ModelForge's embedded Agent Studio via `codex app-server`.",
        )

    if client == "gemini":
        binary = shutil.which("gemini")
        return McpClientGuide(
            client="gemini",
            display_name="Gemini CLI (MCP & ACP)",
            installed=binary is not None,
            binary_path=("gemini" if binary and portable else binary),
            cli_command=f"gemini mcp add modelforge {full_cmd}",
            config_path_hint="~/.gemini/settings.json (mcpServers.modelforge)",
            config_snippet=json.dumps({"mcpServers": {"modelforge": mcp_entry}}, indent=2),
            notes="Supports both MCP tool invocation and ACP (`--experimental-acp`) inside ModelForge's Agent Bus.",
        )

    binary = shutil.which("cursor")
    return McpClientGuide(
        client="cursor",
        display_name="Cursor IDE (MCP)",
        installed=binary is not None,
        binary_path=("cursor" if binary and portable else binary),
        cli_command=f"Add to .cursor/mcp.json -> {full_cmd}",
        config_path_hint=".cursor/mcp.json (mcpServers.modelforge)",
        config_snippet=json.dumps({"mcpServers": {"modelforge": mcp_entry}}, indent=2),
        notes="Drop the JSON snippet into ~/.cursor/mcp.json or your workspace's .cursor/mcp.json.",
    )


def all_mcp_client_guides(*, data_dir: Path | None = None, portable: bool = False) -> list[McpClientGuide]:
    return [
        build_mcp_client_guide(name, data_dir=data_dir, portable=portable)
        for name in ("claude", "codex", "gemini", "cursor")
    ]
