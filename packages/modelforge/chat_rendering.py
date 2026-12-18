"""Chat rendering and loss masks shared by training, evaluation, and inference.

Use these functions for every prompt, so a model is served exactly what it was trained on.
They take a loaded tokenizer and don't import any ML libraries.

Error messages never include row text. Template and tokenizer exceptions can quote it, so
they are not chained or repeated.
"""

import json
from collections.abc import Callable, Sequence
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
        if not isinstance(rendered, str):
            raise TypeError("The template did not return text")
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


def _includes(rendered: str, text: str) -> bool:
    """Whether this text was rendered, as it is or with JSON escaping."""
    return text in rendered or _json_text(text) in rendered


def _check_content(
    tokenizer: Any, recipe: ModelRecipe, row: ConversationRow, full: str, spans: dict[int, tuple[int, int]],
    *, final_reply_only: bool = False,
) -> None:
    """Catch text, tool calls, or tools that the template silently leaves out.

    Prefix checks can't catch this, because a template can leave the same text out of every
    render. Searching for the text can't either, because it can match something else, such as
    a tool call with the same name. So this also removes each part and renders again. If
    nothing changes, the template was already leaving that part out.
    """

    def unchanged(rendered: str, messages: Sequence[Message], tools: Sequence[ToolDefinition]) -> bool:
        try:
            return render_chat(tokenizer, recipe, messages, tools) == rendered
        except RenderError:
            # Some templates need the part that was removed, so they do use it.
            return False

    for index, message in enumerate(row.messages):
        is_assistant = isinstance(message, AssistantMessage)
        if final_reply_only and is_assistant and index not in spans:
            continue  # Earlier replies are checked separately in the actual inference prompt.
        # Compare an assistant message without later ones, which may depend on its calls.
        start, end = spans.get(index, (0, len(full)))
        following = () if is_assistant else row.messages[index + 1:]

        def unused(**changes: Any) -> bool:
            changed = message.model_copy(update=changes)
            return unchanged(full[:end], (*row.messages[:index], changed, *following), row.tools)

        # Templates often trim the ends, which is fine.
        text = (message.content or "").strip()
        if not _includes(full[start:end], text) or (text and unused(content="")):
            raise RenderError("content_not_rendered", f"The chat template leaves out text from message {index + 1}.")
        if is_assistant:
            calls = message.tool_calls
            if any(not _includes(full[start:end], call.name) for call in calls) or any(
                unused(tool_calls=calls[:number] + calls[number + 1:]) for number in range(len(calls))
            ):
                raise RenderError(
                    "content_not_rendered", f"The chat template leaves out a tool call from message {index + 1}.",
                )
    for number, tool in enumerate(row.tools):
        others = row.tools[:number] + row.tools[number + 1:]
        if not _includes(full, tool.name) or unchanged(full, row.messages, others):
            raise RenderError("content_not_rendered", "The chat template leaves out a tool definition.")


def _check_assistant_history(
    tokenizer: Any, recipe: ModelRecipe, history: Sequence[Message], tools: Sequence[ToolDefinition], prompt: str,
) -> None:
    """Require earlier assistant meaning in this inference context, not its original formatting."""
    # A matching string elsewhere (e.g. tool definition or result) is not proof the earlier turn survived.
    marker = "modelforge_history_probe"
    while marker in prompt:
        marker += "_"

    for index, message in enumerate(history):
        if not isinstance(message, AssistantMessage):
            continue

        def changed_prompt(**fields: Any) -> str:
            changed = (*history[:index], message.model_copy(update=fields), *history[index + 1:])
            try:
                return render_chat(tokenizer, recipe, changed, tools, add_generation_prompt=True)
            except RenderError:
                return ""  # Failure is not evidence that historical content is preserved.

        text = (message.content or "").strip()
        if text and (not _includes(prompt, text) or marker not in changed_prompt(content=marker)):
            raise RenderError(
                "content_not_rendered", f"The inference prompt leaves out text from earlier message {index + 1}.",
            )
        for number, call in enumerate(message.tool_calls):
            calls = message.tool_calls
            # Keep call IDs and position so linked results and ordinary renderer semantics are preserved.
            changed_name = call.model_copy(update={"name": marker})
            names = changed_prompt(tool_calls=(*calls[:number], changed_name, *calls[number + 1:]))
            # Change existing fields, rather than adding one: a template that drops a real
            # argument but renders unknown keys must not appear faithful.
            probes = {key: f"{marker}{offset}_end" for offset, key in enumerate(call.arguments)}
            args = ""
            if probes:
                changed_args = call.model_copy(update={"arguments": probes})
                args = changed_prompt(tool_calls=(*calls[:number], changed_args, *calls[number + 1:]))
            if not _includes(prompt, call.name) or marker not in names or any(tag not in args for tag in probes.values()):
                raise RenderError(
                    "content_not_rendered", f"The inference prompt leaves out a tool call from earlier message {index + 1}.",
                )


def _tokenize(tokenizer: Any, text: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return each token and where it starts in the text."""
    try:
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        input_ids = tuple(encoded["input_ids"])
        starts = tuple(start for start, _ in encoded["offset_mapping"])
        if len(input_ids) != len(starts):
            raise ValueError("Every token needs a position")
    except Exception:
        raise RenderError("span_mismatch", "The tokenizer can't encode this row.") from None
    return input_ids, starts


def _decode(tokenizer: Any, input_ids: list[int]) -> str:
    try:
        return tokenizer.decode(input_ids)
    except Exception:
        raise RenderError("span_mismatch", "The tokenizer can't decode this row.") from None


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
    _check_content(tokenizer, recipe, row, full, spans)

    input_ids, starts = _tokenize(tokenizer, full)
    labels = [IGNORED_LABEL] * len(input_ids)
    for index, (start, end) in spans.items():
        supervised = [position for position, offset in enumerate(starts) if start <= offset < end]
        if _decode(tokenizer, [input_ids[position] for position in supervised]) != full[start:end]:
            raise RenderError(
                "span_mismatch", f"The supervised tokens don't match the assistant text in message {index + 1}.",
            )
        for position in supervised:
            labels[position] = input_ids[position]
    return EncodedRow(row_id=row.row_id, input_ids=input_ids, labels=tuple(labels))


def encode_reply_rows(tokenizer: Any, recipe: ModelRecipe, row: ConversationRow) -> tuple[EncodedRow, ...]:
    """Render each reply against exactly the prompt used when serving that reply."""
    examples = []
    for index, message in enumerate(row.messages):
        if not isinstance(message, AssistantMessage):
            continue
        prefix = render_chat(tokenizer, recipe, row.messages[:index], row.tools, add_generation_prompt=True)
        turn = row.model_copy(update={"messages": row.messages[:index + 1]})
        full = render_chat(tokenizer, recipe, turn.messages, row.tools)
        if not prefix or not full.startswith(prefix) or full == prefix:
            raise RenderError("prefix_unstable", f"Message {index + 1} doesn't follow its inference prompt.")
        start, end = len(prefix), len(full)
        _check_content(tokenizer, recipe, turn, full, {index: (start, end)}, final_reply_only=True)
        _check_assistant_history(tokenizer, recipe, turn.messages[:-1], turn.tools, prefix)
        try:
            encoded = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
            ids = tuple(encoded["input_ids"])
            offsets = tuple(encoded["offset_mapping"])
            prompt_ids = tuple(tokenizer(prefix, add_special_tokens=False, return_offsets_mapping=True)["input_ids"])
            boundary = len(prompt_ids)
            if not 0 < boundary < len(ids) or ids[:boundary] != prompt_ids or len(offsets) != len(ids):
                raise ValueError("Prompt tokens must be an exact, nonempty prefix")
            if any(not 0 <= lower < upper <= (start if n < boundary else end) or (
                n >= boundary and lower < start
            ) for n, (lower, upper) in enumerate(offsets)):
                raise ValueError("A token straddles the reply boundary or has no source text")
        except Exception:
            raise RenderError("span_mismatch", f"Message {index + 1} can't be separated at a token boundary.") from None
        if _decode(tokenizer, list(ids[boundary:])) != full[start:]:
            raise RenderError("span_mismatch", f"Message {index + 1} doesn't decode to its rendered reply.")
        examples.append(EncodedRow(row_id=row.row_id, input_ids=ids, labels=(IGNORED_LABEL,) * boundary + ids[boundary:]))
    return tuple(examples)


def encode_conversation(
    tokenizer: Any, recipe: ModelRecipe, row: ConversationRow,
    fast: Callable[[Any, ModelRecipe, ConversationRow], EncodedRow],
    *, allow_split: bool = True,
) -> tuple[EncodedRow, ...]:
    """Prefer the cheaper full-row mask; never move a fallback example to a different split."""
    try:
        return (fast(tokenizer, recipe, row),)
    except RenderError as error:
        if (
            not allow_split or error.reason not in ("prefix_unstable", "span_mismatch")
            or sum(isinstance(message, AssistantMessage) for message in row.messages) < 2
        ):
            raise
    return encode_reply_rows(tokenizer, recipe, row)
