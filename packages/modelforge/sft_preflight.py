"""Dataset checks that must pass before SFT training.

Every row is checked, and every problem names its row. Rows are never dropped or truncated,
and issues never include row text.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from .chat_rendering import IGNORED_LABEL, EncodedRow, RenderError, encode_conversation, encode_row
from .dataset_contracts import AssistantMessage, ConversationRow
from .qwen3_mask_encoder import (
    MODEL_REPO as QWEN3_MODEL_REPO,
    PINNED_QWEN3_TEMPLATE,
    RECIPE_ID as QWEN3_RECIPE_ID,
    check_qwen3_recipe,
    encode_qwen3_full_render_row,
)
from .training_contracts import ConfigIssue, DatasetSplit, IssueRow, ModelRecipe, RowIssueReason


@dataclass(frozen=True)
class PreparedSplit:
    """A split's encoded rows, in dataset order. Train only if there are no issues."""

    rows: tuple[EncodedRow, ...] = field(repr=False)
    issues: tuple[ConfigIssue, ...]


def _issue(split: DatasetSplit, row_id: str, reason: RowIssueReason, message: str) -> ConfigIssue:
    return ConfigIssue(
        code="dataset_incompatible", message=message, row=IssueRow(split=split, row_id=row_id, reason=reason),
    )


def check_row_support(recipe: ModelRecipe, split: DatasetSplit, row: ConversationRow) -> tuple[ConfigIssue, ...]:
    """Find features the recipe doesn't support. This needs no tokenizer, so submission can use it too."""
    issues = []
    # A tool result always follows a call, so there's no need to look for results too.
    uses_tools = bool(row.tools) or any(
        isinstance(message, AssistantMessage) and message.tool_calls for message in row.messages
    )
    if uses_tools and not recipe.supports_tools:
        issues.append(_issue(
            split, row.row_id, "tools_unsupported", "The row uses tools, but this recipe doesn't support them.",
        ))
    if not recipe.supports_system_role and any(message.role == "system" for message in row.messages):
        issues.append(_issue(
            split, row.row_id, "system_role_unsupported",
            "The row has a system message, but this recipe doesn't support them.",
        ))
    return tuple(issues)


def _check_length(split: DatasetSplit, row: EncodedRow, max_seq_length: int) -> tuple[ConfigIssue, ...]:
    tokens = len(row.input_ids)
    kept = any(label != IGNORED_LABEL for label in row.labels[:max_seq_length])
    if tokens > max_seq_length:
        effect = "some tokens that receive loss" if kept else "no tokens that receive loss"
        issues = [_issue(
            split, row.row_id, "too_long",
            f"The row has {tokens:,} tokens, but the limit is {max_seq_length:,}. Cutting it to fit would leave {effect}.",
        )]
        if not kept:
            issues.append(_issue(
                split, row.row_id, "no_supervised_tokens", "Nothing would receive loss if the row were cut to fit.",
            ))
        return tuple(issues)
    if not kept:
        return (_issue(split, row.row_id, "no_supervised_tokens", "Nothing in the row would receive loss."),)
    return ()


RowEncoder = Callable[[Any, ModelRecipe, ConversationRow], EncodedRow]


def pinned_candidate_encoder(recipe: ModelRecipe) -> RowEncoder | None:
    """The explicit encoder for a pinned candidate recipe, or None for every other recipe.

    A recipe that names the pinned Qwen3 recipe id or model repository must match it exactly
    (id, version, repository, revisions, template digest, and arguments). Anything else that
    claims it is refused here, and never encoded by `encode_row`. Nothing is chosen from row
    text, and recipes that don't claim it keep using `encode_row`. Call this once per split,
    so a refusal doesn't depend on there being rows.
    """
    if recipe.recipe_id.startswith("local-hf-") or (
        recipe.recipe_id != QWEN3_RECIPE_ID and recipe.base_model.repo_id != QWEN3_MODEL_REPO
    ):
        return None
    check_qwen3_recipe(recipe, PINNED_QWEN3_TEMPLATE)
    pin = PINNED_QWEN3_TEMPLATE
    return lambda tokenizer, recipe, row: encode_qwen3_full_render_row(tokenizer, recipe, row, pin=pin)


def prepare_split(
    tokenizer: Any, recipe: ModelRecipe, max_seq_length: int, split: DatasetSplit, rows: Iterable[ConversationRow],
    *, on_encoded: Callable[[EncodedRow], None] | None = None,
) -> PreparedSplit:
    """Check and encode every row. Preflight and training both use this, so they can't disagree."""
    encoded: list[EncodedRow] = []
    issues: list[ConfigIssue] = []
    pinned = pinned_candidate_encoder(recipe)
    for row in rows:
        found = check_row_support(recipe, split, row)
        if not found:
            try:
                prepared = encode_conversation(tokenizer, recipe, row, pinned or encode_row, allow_split=pinned is None)
            except RenderError as error:
                found = (_issue(split, row.row_id, error.reason, str(error)),)
            else:
                found = tuple(dict.fromkeys(
                    (issue.row.reason, issue.message)
                    for example in prepared for issue in _check_length(split, example, max_seq_length)
                ))
                if found:
                    found = tuple(_issue(split, row.row_id, reason, message) for reason, message in found)
                else:
                    if on_encoded is None:
                        encoded.extend(prepared)
                    else:
                        for example in prepared:
                            on_encoded(example)
        issues.extend(found)
    return PreparedSplit(rows=tuple(encoded), issues=tuple(issues))
