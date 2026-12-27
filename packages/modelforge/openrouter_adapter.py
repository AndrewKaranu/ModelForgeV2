"""OpenRouter & Local OpenAI-Compatible Inference Adapter with Spend Ceiling Enforcement (#8).

Preserves exact slash-delimited OpenRouter model IDs (e.g. `anthropic/claude-sonnet-4`),
supports capability preflight, explicit provider routing, token/USD cost tracking,
and strict spend-cap enforcement before every external call.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any, Literal

from pydantic import Field, NonNegativeFloat, NonNegativeInt, PositiveInt

from .agent_bus.secrets import AgentSecretStore
from .dataset_contracts import NonBlank, _Contract

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


class SpendLimitExceededError(ValueError):
    pass


class ModelCapability(_Contract):
    model_id: NonBlank  # Preserves slashes verbatim, e.g. "anthropic/claude-sonnet-4"
    context_length: PositiveInt
    supports_structured_outputs: bool
    supports_tool_calling: bool
    prompt_price_per_1m_usd: NonNegativeFloat
    completion_price_per_1m_usd: NonNegativeFloat


class ProviderRouting(_Contract):
    order: tuple[NonBlank, ...] = ()
    allow_fallbacks: bool = True
    require_parameters: bool = False


class CompletionUsage(_Contract):
    prompt_tokens: NonNegativeInt
    completion_tokens: NonNegativeInt
    estimated_cost_usd: NonNegativeFloat


class CompletionResult(_Contract):
    model_id: NonBlank
    content: str
    usage: CompletionUsage


DEFAULT_CATALOG: dict[str, ModelCapability] = {
    "anthropic/claude-sonnet-4": ModelCapability(
        model_id="anthropic/claude-sonnet-4",
        context_length=200_000,
        supports_structured_outputs=True,
        supports_tool_calling=True,
        prompt_price_per_1m_usd=3.0,
        completion_price_per_1m_usd=15.0,
    ),
    "meta-llama/llama-3.3-70b-instruct": ModelCapability(
        model_id="meta-llama/llama-3.3-70b-instruct",
        context_length=131_072,
        supports_structured_outputs=True,
        supports_tool_calling=True,
        prompt_price_per_1m_usd=0.35,
        completion_price_per_1m_usd=0.40,
    ),
    "openai/gpt-4.1-mini": ModelCapability(
        model_id="openai/gpt-4.1-mini",
        context_length=128_000,
        supports_structured_outputs=True,
        supports_tool_calling=True,
        prompt_price_per_1m_usd=0.40,
        completion_price_per_1m_usd=1.60,
    ),
    "local/simulator": ModelCapability(
        model_id="local/simulator",
        context_length=32_768,
        supports_structured_outputs=True,
        supports_tool_calling=True,
        prompt_price_per_1m_usd=0.0,
        completion_price_per_1m_usd=0.0,
    ),
}


class OpenRouterAdapter:
    """Authoritative LLM adapter with spend ceiling, capability preflight, and provider routing."""

    def __init__(
        self,
        *,
        secret_store: AgentSecretStore | None = None,
        api_key: str | None = None,
        base_url: str = OPENROUTER_BASE_URL,
        max_spend_usd: float = 2.0,
        catalog: dict[str, ModelCapability] | None = None,
    ) -> None:
        self.secret_store = secret_store
        self._explicit_key = api_key
        self.base_url = base_url.rstrip("/")
        self.max_spend_usd = max(0.0, float(max_spend_usd))
        self.catalog = dict(catalog or DEFAULT_CATALOG)
        self.total_spend_usd = 0.0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0

    def resolve_api_key(self) -> str | None:
        if self._explicit_key:
            return self._explicit_key
        env = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if env:
            return env
        if self.secret_store is not None:
            return self.secret_store.resolve_key("openrouter")
        return None

    def preflight_capabilities(
        self,
        model_id: str,
        *,
        require_structured_outputs: bool = False,
        require_tool_calling: bool = False,
        min_context_length: int = 4096,
    ) -> ModelCapability:
        """Verify model capability requirements while preserving slash-delimited model IDs."""
        if "/" not in model_id and self.base_url == OPENROUTER_BASE_URL:
            raise ValueError(f"OpenRouter model IDs must preserve provider/model slash syntax (got {model_id!r}).")
        cap = self.catalog.get(model_id) or ModelCapability(
            model_id=model_id,
            context_length=32_768,
            supports_structured_outputs=True,
            supports_tool_calling=True,
            prompt_price_per_1m_usd=1.0,
            completion_price_per_1m_usd=3.0,
        )
        if require_structured_outputs and not cap.supports_structured_outputs:
            raise ValueError(f"Model {model_id} does not support structured JSON outputs.")
        if require_tool_calling and not cap.supports_tool_calling:
            raise ValueError(f"Model {model_id} does not support tool calling.")
        if cap.context_length < min_context_length:
            raise ValueError(f"Model {model_id} context ({cap.context_length}) is below required {min_context_length}.")
        return cap

    def estimate_cost(self, model_id: str, prompt_tokens: int, completion_tokens: int) -> float:
        cap = self.catalog.get(model_id)
        if cap is None:
            return round((prompt_tokens * 1.0 + completion_tokens * 3.0) / 1_000_000, 6)
        return round(
            (prompt_tokens * cap.prompt_price_per_1m_usd + completion_tokens * cap.completion_price_per_1m_usd) / 1_000_000,
            6,
        )

    def check_budget(self, projected_cost_usd: float) -> None:
        if self.total_spend_usd + projected_cost_usd > self.max_spend_usd + 1e-9:
            raise SpendLimitExceededError(
                f"Projected spend (${self.total_spend_usd + projected_cost_usd:.4f}) exceeds configured ceiling "
                f"(${self.max_spend_usd:.4f}). Increase max_spend_usd or lower sample count."
            )

    def complete(
        self,
        *,
        model_id: str,
        messages: list[dict[str, str]],
        max_tokens: int = 512,
        temperature: float = 0.4,
        routing: ProviderRouting | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> CompletionResult:
        cap = self.preflight_capabilities(
            model_id,
            require_structured_outputs=(response_format is not None),
        )
        est_prompt = max(1, sum(len(m.get("content", "")) for m in messages) // 4)
        projected = self.estimate_cost(cap.model_id, est_prompt, max_tokens)
        self.check_budget(projected)

        api_key = self.resolve_api_key()
        if not api_key and self.base_url == OPENROUTER_BASE_URL:
            raise ValueError("Configure OPENROUTER_API_KEY in Settings -> Compute & Agents before calling OpenRouter.")

        body: dict[str, Any] = {
            "model": model_id,  # Exact slash-preserving model ID
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if routing is not None and (routing.order or routing.require_parameters or not routing.allow_fallbacks):
            body["provider"] = {
                "order": list(routing.order),
                "allow_fallbacks": routing.allow_fallbacks,
                "require_parameters": routing.require_parameters,
            }
        if response_format is not None:
            body["response_format"] = response_format

        headers = {"Content-Type": "application/json", "X-Title": "ModelForge Studio"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=45.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, ValueError, TimeoutError) as exc:
            raise RuntimeError(f"OpenRouter completion failed: {exc}") from None

        content = str(data["choices"][0]["message"]["content"] or "")
        raw_usage = data.get("usage") or {}
        p_tok = int(raw_usage.get("prompt_tokens", est_prompt))
        c_tok = int(raw_usage.get("completion_tokens", max(1, len(content) // 4)))
        actual_cost = self.estimate_cost(model_id, p_tok, c_tok)
        self.total_prompt_tokens += p_tok
        self.total_completion_tokens += c_tok
        self.total_spend_usd = round(self.total_spend_usd + actual_cost, 6)
        return CompletionResult(
            model_id=model_id,
            content=content,
            usage=CompletionUsage(prompt_tokens=p_tok, completion_tokens=c_tok, estimated_cost_usd=actual_cost),
        )
