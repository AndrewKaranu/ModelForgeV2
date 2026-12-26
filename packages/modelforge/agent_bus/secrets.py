"""Local 0600 secret store for optional provider API keys.

Policy guardrail: ModelForge ONLY stores explicit API keys supplied by the user for
openrouter / anthropic / openai / openai_compatible endpoints. It NEVER reads, imports,
or proxies consumer OAuth session tokens (e.g. ~/.claude).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal

from ..dataset_contracts import NonBlank, _Contract

SecretProvider = Literal["openrouter", "anthropic", "openai", "openai_compatible"]

_ENV_VARS: dict[SecretProvider, str] = {
    "openrouter": "OPENROUTER_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "openai_compatible": "MODELFORGE_OPENAI_COMPATIBLE_API_KEY",
}


class ProviderSecretStatus(_Contract):
    provider: SecretProvider
    env_var: NonBlank
    configured: bool
    source: Literal["environment", "local_store", "none"]
    hint: str | None = None


class AgentSecretStore:
    """Stores optional provider API keys in <data_dir>/agent_secrets.json (0600)."""

    def __init__(self, data_dir: Path) -> None:
        self.path = data_dir.expanduser().resolve() / "agent_secrets.json"

    def _read_raw(self) -> dict[str, str]:
        if not self.path.is_file():
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        if not isinstance(data, dict):
            return {}
        return {str(k): str(v) for k, v in data.items() if isinstance(v, str) and v.strip()}

    def _write_raw(self, data: dict[str, str]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(data, handle, indent=2, sort_keys=True)
        finally:
            try:
                os.chmod(tmp, 0o600)
            except OSError:
                pass
        os.replace(tmp, self.path)

    def set_key(self, provider: SecretProvider, api_key: str) -> ProviderSecretStatus:
        cleaned = api_key.strip()
        if len(cleaned) < 6:
            raise ValueError("API key must be at least 6 characters long.")
        # Explicitly reject accidental pasting of OAuth session paths or JWT session cookies.
        if cleaned.startswith("~") or "/.claude" in cleaned:
            raise ValueError("Provide an explicit provider API key, not a local session file path.")
        data = self._read_raw()
        data[provider] = cleaned
        self._write_raw(data)
        return self.status(provider)

    def delete_key(self, provider: SecretProvider) -> ProviderSecretStatus:
        data = self._read_raw()
        if provider in data:
            del data[provider]
            self._write_raw(data)
        return self.status(provider)

    def resolve_key(self, provider: SecretProvider) -> str | None:
        env_val = os.environ.get(_ENV_VARS[provider], "").strip()
        if env_val:
            return env_val
        return self._read_raw().get(provider)

    def status(self, provider: SecretProvider) -> ProviderSecretStatus:
        env_name = _ENV_VARS[provider]
        env_val = os.environ.get(env_name, "").strip()
        if env_val:
            return ProviderSecretStatus(
                provider=provider,
                env_var=env_name,
                configured=True,
                source="environment",
                hint=f"…{env_val[-4:]}" if len(env_val) >= 4 else "••••",
            )
        stored = self._read_raw().get(provider)
        if stored:
            return ProviderSecretStatus(
                provider=provider,
                env_var=env_name,
                configured=True,
                source="local_store",
                hint=f"…{stored[-4:]}" if len(stored) >= 4 else "••••",
            )
        return ProviderSecretStatus(
            provider=provider,
            env_var=env_name,
            configured=False,
            source="none",
            hint=None,
        )

    def list_statuses(self) -> tuple[ProviderSecretStatus, ...]:
        return tuple(
            self.status(p) for p in ("openrouter", "anthropic", "openai", "openai_compatible")
        )
