"""Supervised token-mask preview for glass-box inspection before training.

Renders sample conversations into role-tagged token spans showing exactly which tokens receive
training loss (`assistant_only` vs. masked prompt/system/user/tool observations) and which tail
tokens would be truncated at a chosen `max_seq_length`.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Annotated, Literal

from pydantic import Field, NonNegativeFloat, NonNegativeInt, PositiveInt

from .dataset_contracts import AssistantMessage, ConversationRow, NonBlank, ToolResult, _Contract
from .training_contracts import ModelRecipe

_TOKEN_PIECES = re.compile(r"\s+|\w+|[^\w\s]", re.UNICODE)

TokenRole = Literal["template", "system", "user", "assistant", "tool"]


class TokenMaskRequest(_Contract):
    dataset_id: NonBlank
    version_id: NonBlank
    recipe_id: NonBlank | None = None
    max_seq_length: Annotated[int, Field(ge=64, le=131072)] = 2048
    limit: Annotated[int, Field(ge=1, le=10)] = 3


class TokenSpan(_Contract):
    index: NonNegativeInt
    text: str
    role: TokenRole
    supervised: bool
    truncated: bool


class RowTokenMaskPreview(_Contract):
    row_id: NonBlank
    total_tokens: NonNegativeInt
    supervised_tokens: NonNegativeInt
    masked_tokens: NonNegativeInt
    truncated_tokens: NonNegativeInt
    truncated_supervised_tokens: NonNegativeInt
    supervised_ratio: NonNegativeFloat
    spans: tuple[TokenSpan, ...]


class TokenMaskPreview(_Contract):
    tokenizer_mode: Literal["tokenizer", "template_approx"]
    loss_target: Literal["assistant_only"]
    max_seq_length: PositiveInt
    recipe_id: NonBlank | None = None
    sample_count: NonNegativeInt
    total_tokens: NonNegativeInt
    supervised_tokens: NonNegativeInt
    truncated_tokens: NonNegativeInt
    truncated_supervised_tokens: NonNegativeInt
    supervised_ratio: NonNegativeFloat
    warnings: tuple[NonBlank, ...]
    rows: tuple[RowTokenMaskPreview, ...]


def _split_approx_tokens(text: str) -> list[str]:
    """Split text into compact subword-like display spans (~4 chars max for long words)."""
    pieces: list[str] = []
    for match in _TOKEN_PIECES.finditer(text):
        chunk = match.group(0)
        if chunk.isspace():
            # Attach short single spaces to the following piece when possible for readable chips.
            pieces.append(chunk)
        elif len(chunk) <= 6:
            pieces.append(chunk)
        else:
            for start in range(0, len(chunk), 4):
                pieces.append(chunk[start:start + 4])
    merged: list[str] = []
    idx = 0
    while idx < len(pieces):
        if pieces[idx] == " " and idx + 1 < len(pieces) and not pieces[idx + 1].isspace():
            merged.append(" " + pieces[idx + 1])
            idx += 2
        else:
            merged.append(pieces[idx])
            idx += 1
    return merged


def _render_row_segments(row: ConversationRow, recipe: ModelRecipe | None) -> list[tuple[TokenRole, bool, str]]:
    """Build ordered (role, supervised, text) segments matching assistant_only supervision."""
    segments: list[tuple[TokenRole, bool, str]] = [("template", False, "<|begin_of_text|>")]
    if row.tools:
        tool_json = json.dumps(
            [tool.model_dump(mode="json", exclude_none=True) for tool in row.tools],
            separators=(",", ":"),
            ensure_ascii=False,
        )
        segments.append(("template", False, "<|tools|>"))
        segments.append(("tool", False, tool_json))
        segments.append(("template", False, "<|/tools|>\n"))

    for message in row.messages:
        if isinstance(message, AssistantMessage):
            segments.append(("template", False, "<|start_header|>assistant<|end_header|>\n"))
            if message.content:
                segments.append(("assistant", True, message.content))
            if message.tool_calls:
                for call in message.tool_calls:
                    payload = json.dumps({"name": call.name, "arguments": call.arguments}, ensure_ascii=False)
                    segments.append(("assistant", True, f"<tool_call>{payload}</tool_call>"))
            segments.append(("assistant", True, "<|eot|>"))
        elif isinstance(message, ToolResult):
            segments.append(("template", False, f"<|start_header|>tool:{message.tool_call_id}<|end_header|>\n"))
            segments.append(("tool", False, message.content))
            segments.append(("template", False, "<|eot|>\n"))
        else:
            role: TokenRole = "system" if message.role == "system" else "user"
            segments.append(("template", False, f"<|start_header|>{role}<|end_header|>\n"))
            segments.append((role, False, message.content))
            segments.append(("template", False, "<|eot|>\n"))
    return segments


def preview_token_masks(
    rows: Sequence[ConversationRow],
    recipe: ModelRecipe | None = None,
    *,
    max_seq_length: int = 2048,
    max_rows: int = 3,
) -> TokenMaskPreview:
    """Produce a token-level supervision & truncation preview for the first `max_rows` examples."""
    sampled = rows[:max_rows]
    previews: list[RowTokenMaskPreview] = []
    agg_total = 0
    agg_supervised = 0
    agg_truncated = 0
    agg_trunc_sup = 0
    zero_supervised_rows = 0

    for row in sampled:
        segments = _render_row_segments(row, recipe)
        spans: list[TokenSpan] = []
        token_idx = 0
        sup_kept = 0
        masked_kept = 0
        trunc_total = 0
        trunc_sup = 0

        for role, supervised, text in segments:
            pieces = [text] if role == "template" else _split_approx_tokens(text)
            for piece in pieces:
                truncated = token_idx >= max_seq_length
                if truncated:
                    trunc_total += 1
                    if supervised:
                        trunc_sup += 1
                elif supervised:
                    sup_kept += 1
                else:
                    masked_kept += 1
                spans.append(TokenSpan(
                    index=token_idx,
                    text=piece,
                    role=role,
                    supervised=supervised and not truncated,
                    truncated=truncated,
                ))
                token_idx += 1

        if sup_kept == 0:
            zero_supervised_rows += 1

        ratio = round(sup_kept / token_idx, 4) if token_idx else 0.0
        previews.append(RowTokenMaskPreview(
            row_id=row.row_id,
            total_tokens=token_idx,
            supervised_tokens=sup_kept,
            masked_tokens=masked_kept,
            truncated_tokens=trunc_total,
            truncated_supervised_tokens=trunc_sup,
            supervised_ratio=ratio,
            spans=tuple(spans),
        ))
        agg_total += token_idx
        agg_supervised += sup_kept
        agg_truncated += trunc_total
        agg_trunc_sup += trunc_sup

    warnings: list[str] = []
    if zero_supervised_rows > 0:
        warnings.append(
            f"{zero_supervised_rows} sampled {'row has' if zero_supervised_rows == 1 else 'rows have'} "
            "0 supervised tokens within the context limit."
        )
    if agg_trunc_sup > 0:
        warnings.append(
            f"{agg_trunc_sup} supervised assistant tokens are truncated past {max_seq_length:,} tokens in this preview."
        )
    if recipe is not None and not recipe.supports_system_role:
        if any(any(msg.role == "system" for msg in r.messages) for r in sampled):
            warnings.append("This recipe does not support system messages; system turns may be rejected at preflight.")
    if recipe is not None and not recipe.supports_tools:
        if any(r.tools or any(isinstance(m, AssistantMessage) and m.tool_calls for m in r.messages) for r in sampled):
            warnings.append("This recipe does not support tool calls; tool rows will be rejected at preflight.")

    return TokenMaskPreview(
        tokenizer_mode="template_approx",
        loss_target="assistant_only",
        max_seq_length=max_seq_length,
        recipe_id=recipe.recipe_id if recipe is not None else None,
        sample_count=len(previews),
        total_tokens=agg_total,
        supervised_tokens=agg_supervised,
        truncated_tokens=agg_truncated,
        truncated_supervised_tokens=agg_trunc_sup,
        supervised_ratio=round(agg_supervised / agg_total, 4) if agg_total else 0.0,
        warnings=tuple(warnings),
        rows=tuple(previews),
    )
