"""Chat rendering and loss masks shared by training, evaluation, and inference.

Use these functions for every prompt, so a model is served exactly what it was trained on.
They take a loaded tokenizer and don't import any ML libraries.

Error messages never include row text. Template exceptions can quote it, so they are not
chained or repeated.
"""

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from hashlib import sha256
from typing import Any

from .dataset_contracts import AssistantMessage, ConversationRow, Message, ToolDefinition, ToolResult
from .training_contracts import ModelRecipe, RowIssueReason, RunError


# Version 1 was trained with a date that its recipe doesn't record. Its empty arguments look
# the same as arguments that were never set, so nothing can prove which date to use.
_REFUSED_RECIPES = frozenset({("llama-3.2-1b-instruct-qlora", 1)})

# Labels with this value receive no loss.
IGNORED_LABEL = -100


class RecipeRefusedError(ValueError):
    """The recipe can't be used for training, resume, reload, or evaluation."""

    def __init__(self, message: str):
        super().__init__(message)
        self.error = RunError(code="config_invalid", message=message, retryable=False)


class RenderError(ValueError):
    """A row can't be rendered or masked correctly."""

    def __init__(self, reason: RowIssueReason, message: str):
        super().__init__(message)
        self.reason: RowIssueReason = reason


def template_arguments(recipe: ModelRecipe) -> dict[str, Any]:
    """The only source of chat template arguments. Refuses recipes that don't record theirs."""
    if (recipe.recipe_id, recipe.recipe_version) in _REFUSED_RECIPES:
        raise RecipeRefusedError(
            f"Recipe {recipe.recipe_id} version {recipe.recipe_version} doesn't record its template arguments. "
            "Start a new run with a later version."
        )
    return dict(recipe.chat_template_kwargs)


def check_chat_template(tokenizer: Any, recipe: ModelRecipe) -> None:
    """Refuse a tokenizer whose template isn't the one the recipe was verified with."""
    template = getattr(tokenizer, "chat_template", None)
    if not isinstance(template, str) or sha256(template.encode("utf-8")).hexdigest() != recipe.chat_template_sha256:
        raise RecipeRefusedError("The tokenizer's chat template doesn't match the recipe.")


def _template_message(message: Message) -> dict[str, Any]:
    if isinstance(message, AssistantMessage):
        rendered: dict[str, Any] = {"role": "assistant", "content": message.content or ""}
        # Some templates check only whether this key exists, so leave it out when there are no calls.
        if message.tool_calls:
            rendered["tool_calls"] = [
                {"type": "function", "id": call.id, "function": {"name": call.name, "arguments": call.arguments}}
                for call in message.tool_calls
            ]
        return rendered
    if isinstance(message, ToolResult):
        # Always the stored string, never parsed JSON. Inference must do the same.
        return {"role": "tool", "tool_call_id": message.tool_call_id, "content": message.content}
    return {"role": message.role, "content": message.content}


def render_chat(
    tokenizer: Any,
    recipe: ModelRecipe,
    messages: Sequence[Message],
    tools: Sequence[ToolDefinition] = (),
    *,
    add_generation_prompt: bool = False,
) -> str:
    """Render messages with exactly the recipe's template arguments."""
    arguments = template_arguments(recipe)
    try:
        rendered = tokenizer.apply_chat_template(
            [_template_message(message) for message in messages],
            tools=[{"type": "function", "function": tool.model_dump(exclude_none=True)} for tool in tools] or None,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            **arguments,
        )
    except Exception:
        raise RenderError("template_error", "The chat template can't render this conversation.") from None
    return rendered


def prompt_sha256(prompt: str) -> str:
    """Identify a rendered prompt, to compare training, verification, and evaluation."""
    return sha256(prompt.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class EncodedRow:
    """A full, untruncated row. Only assistant text, tool calls, and their end tokens receive loss."""

    row_id: str
    input_ids: tuple[int, ...] = field(repr=False)
    labels: tuple[int, ...] = field(repr=False)

    @property
    def supervised_tokens(self) -> int:
        return sum(label != IGNORED_LABEL for label in self.labels)


def _json_text(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)[1:-1]


def _includes(rendered: str, text: str | None) -> bool:
    """Whether rendered text keeps this text, allowing trimmed ends and JSON escaping."""
    text = (text or "").strip()
    return text in rendered or _json_text(text) in rendered


def _check_content(row: ConversationRow, full: str, spans: dict[int, tuple[int, int]]) -> None:
    """Catch text, tool calls, or tools that the template silently leaves out.

    Prefix checks can't catch this, because a template can leave the same text out of every
    render. These checks find missing text, but can't prove that everything rendered correctly.
    """
    for index, message in enumerate(row.messages):
        start, end = spans.get(index, (0, len(full)))
        rendered = full[start:end]
        if not _includes(rendered, message.content):
            raise RenderError("content_not_rendered", f"The chat template leaves out text from message {index + 1}.")
        if isinstance(message, AssistantMessage):
            for name, calls in Counter(call.name for call in message.tool_calls).items():
                if max(rendered.count(name), rendered.count(_json_text(name))) < calls:
                    raise RenderError(
                        "content_not_rendered", f"The chat template leaves out a tool call from message {index + 1}.",
                    )
    if not all(_includes(full, tool.name) for tool in row.tools):
        raise RenderError("content_not_rendered", "The chat template leaves out a tool definition.")


def encode_row(tokenizer: Any, recipe: ModelRecipe, row: ConversationRow) -> EncodedRow:
    """Tokenize a whole row and label only its assistant messages.

    The spans come from rendering each prefix, not from role markers. Tool results, user text,
    and system text are never supervised, whatever markers the template uses.
    """
    full = render_chat(tokenizer, recipe, row.messages, row.tools)
    spans: dict[int, tuple[int, int]] = {}
    for index, message in enumerate(row.messages):
        if not isinstance(message, AssistantMessage):
            continue
        prefix = render_chat(tokenizer, recipe, row.messages[:index], row.tools, add_generation_prompt=True)
        through = render_chat(tokenizer, recipe, row.messages[:index + 1], row.tools)
        if not through.startswith(prefix) or not full.startswith(through):
            raise RenderError(
                "prefix_unstable", f"The chat template changes earlier text when it renders message {index + 1}.",
            )
        spans[index] = (len(prefix), len(through))
    _check_content(row, full, spans)

    encoded = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
    input_ids, starts = encoded["input_ids"], [start for start, _ in encoded["offset_mapping"]]
    labels = [IGNORED_LABEL] * len(input_ids)
    for index, (start, end) in spans.items():
        supervised = [position for position, offset in enumerate(starts) if start <= offset < end]
        if tokenizer.decode([input_ids[position] for position in supervised]) != full[start:end]:
            raise RenderError(
                "span_mismatch", f"The supervised tokens don't match the assistant text in message {index + 1}.",
            )
        for position in supervised:
            labels[position] = input_ids[position]
    return EncodedRow(row_id=row.row_id, input_ids=tuple(input_ids), labels=tuple(labels))
