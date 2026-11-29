"""Dataset checks that must pass before SFT training.

Every row is checked, and every problem names its row. Rows are never dropped or truncated,
and issues never include row text.
"""

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from .chat_rendering import IGNORED_LABEL, EncodedRow, RenderError, encode_row
from .dataset_contracts import AssistantMessage, ConversationRow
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


def prepare_split(
    tokenizer: Any, recipe: ModelRecipe, max_seq_length: int, split: DatasetSplit, rows: Iterable[ConversationRow],
) -> PreparedSplit:
    """Check and encode every row. Preflight and training both use this, so they can't disagree."""
    encoded: list[EncodedRow] = []
    issues: list[ConfigIssue] = []
    for row in rows:
        found = check_row_support(recipe, split, row)
        if not found:
            try:
                prepared = encode_row(tokenizer, recipe, row)
            except RenderError as error:
                found = (_issue(split, row.row_id, error.reason, str(error)),)
            else:
                found = _check_length(split, prepared, max_seq_length)
                if not found:
                    encoded.append(prepared)
        issues.extend(found)
    return PreparedSplit(rows=tuple(encoded), issues=tuple(issues))
