"""Assistant-only loss masks for one pinned Qwen3 recipe, taken from a single full render.

The pinned template can't be rendered prefix by prefix, so `encode_row` refuses its
multi-turn rows. This module is a separate, explicit entry point for exactly one recipe and
one template. Nothing selects it from row text or from the catalog, and `encode_row` is
unchanged. It asks the tokenizer for Transformers' assistant mask using the pinned template
with generation markers inserted at two fixed anchors, then checks that mask against an
ordinary tokenization of the original render before trusting it.

Every refusal is a fixed message. Row text, tool payloads, and tokenizer exceptions are never
quoted or chained.
"""

import json
import re
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

from .chat_rendering import (
    IGNORED_LABEL,
    EncodedRow,
    RecipeRefusedError,
    RenderError,
    _template_message,
    check_chat_template,
    render_chat,
    template_arguments,
)
from .dataset_contracts import AssistantMessage, ConversationRow, ToolCall
from .training_contracts import ModelRecipe

RECIPE_ID = "qwen3-1.7b-4bit"
RECIPE_VERSION = 1
MODEL_REPO = "unsloth/Qwen3-1.7B-unsloth-bnb-4bit"
REVISION = "a972f4304f86a0a705d35b378d7a7675d58063a7"

_ASSISTANT_BRANCH = '{%- elif message.role == "assistant" %}'
_TOOL_BRANCH = '{%- elif message.role == "tool" %}'
_HEADER = "<|im_start|>assistant\n"
_EMPTY_THOUGHT = "<think>\n\n</think>\n\n"
_END = "<|im_end|>\n"
_CONTROL_TEXT = ("<|im_start|>", "<|im_end|>", "<think>", "</think>")
_TOOL_CALL = re.compile(r"<tool_call>\n(.*?)\n</tool_call>", re.DOTALL)


@dataclass(frozen=True)
class Qwen3TemplatePin:
    """The original template's digest and the digest of its instrumented form."""

    original_sha256: str
    instrumented_sha256: str


# The standalone chat_template.jinja that the locked Transformers 5.17.0 loader selects, and
# the instrumented template that the mask probe verified (docs/tasks/mf-003b-qwen3-mask-probe.md).
PINNED_QWEN3_TEMPLATE = Qwen3TemplatePin(
    original_sha256="96fd16d36fb085260f9eb1e717b2c4e6e8b9e75a5e6504f66c8d6b128d82784d",
    instrumented_sha256="d13f17d200999fb685042d3e09489ad5e5f0b890f42e6ce103882508716a04ca",
)


def _refuse(message: str) -> RecipeRefusedError:
    return RecipeRefusedError(message)


def _mismatch(message: str) -> RenderError:
    return RenderError("span_mismatch", message)


def check_qwen3_recipe(recipe: ModelRecipe, pin: Qwen3TemplatePin = PINNED_QWEN3_TEMPLATE) -> None:
    """Refuse any recipe that isn't exactly the pinned one. Selection and encoding both use this."""
    if (recipe.recipe_id, recipe.recipe_version) != (RECIPE_ID, RECIPE_VERSION):
        raise _refuse("This encoder only supports the pinned Qwen3 recipe.")
    if (recipe.base_model.repo_id, recipe.base_model.revision, recipe.tokenizer_revision) != (
        MODEL_REPO, REVISION, REVISION,
    ):
        raise _refuse("This encoder only supports the pinned Qwen3 revision.")
    if recipe.chat_template_sha256 != pin.original_sha256 or template_arguments(recipe) != {"enable_thinking": False}:
        raise _refuse("This encoder only supports the pinned Qwen3 template arguments.")


def _instrumented_template(tokenizer: Any, pin: Qwen3TemplatePin) -> str:
    template = getattr(tokenizer, "chat_template", None)
    if not isinstance(template, str) or template.count(_ASSISTANT_BRANCH) != 1 or template.count(_TOOL_BRANCH) != 1:
        raise _refuse("The tokenizer's chat template can't be instrumented for the Qwen3 mask.")
    instrumented = template.replace(_ASSISTANT_BRANCH, _ASSISTANT_BRANCH + "{%- generation %}").replace(
        _TOOL_BRANCH, "{%- endgeneration %}" + _TOOL_BRANCH,
    )
    if sha256(instrumented.encode("utf-8")).hexdigest() != pin.instrumented_sha256:
        raise _refuse("The instrumented Qwen3 chat template doesn't match the verified one.")
    return instrumented


def _check_assistant_text(row: ConversationRow) -> None:
    """Refuse text that the template rewrites or that could be read as a boundary."""
    for message in row.messages:
        if not isinstance(message, AssistantMessage):
            continue
        texts = [message.content or "", *(json.dumps(call.arguments, ensure_ascii=False) for call in message.tool_calls),
                 *(call.name for call in message.tool_calls)]
        if any(marker in text for text in texts for marker in _CONTROL_TEXT):
            raise _mismatch("An assistant message contains template control text, so its boundary is ambiguous.")
    previous_assistant = False
    for message in row.messages:
        is_assistant = isinstance(message, AssistantMessage)
        if is_assistant and previous_assistant:
            raise _mismatch("Adjacent assistant messages have an ambiguous boundary.")
        previous_assistant = is_assistant


def _offsets(raw: Any, count: int, length: int) -> list[tuple[int, int]]:
    try:
        offsets = [(int(start), int(end)) for start, end in raw]
    except Exception:
        raise _mismatch("The tokenizer's offsets are not usable.") from None
    if len(offsets) != count:
        raise _mismatch("The tokenizer's offsets don't match its tokens.")
    previous = 0
    for start, end in offsets:
        if not 0 <= start <= end <= length or start < previous:
            raise _mismatch("The tokenizer's offsets are out of order or outside the render.")
        previous = start
    return offsets


def _runs(mask: list[Any]) -> list[tuple[int, int]]:
    """Half-open token ranges of each run of ones."""
    runs: list[tuple[int, int]] = []
    for index, value in enumerate(mask):
        if value and (index == 0 or not mask[index - 1]):
            runs.append((index, index + 1))
        elif value:
            runs[-1] = (runs[-1][0], index + 1)
    return runs


def _check_calls(text: str, calls: tuple[ToolCall, ...]) -> None:
    payloads = _TOOL_CALL.findall(text)
    if len(payloads) != len(calls) or text.count("<tool_call>") != len(calls):
        raise RenderError("content_not_rendered", "The chat template leaves out or alters a tool call.")
    for payload, call in zip(payloads, calls, strict=True):
        try:
            parsed = json.loads(payload)
        except ValueError:
            raise RenderError("content_not_rendered", "A rendered tool call is not valid JSON.") from None
        if parsed != {"name": call.name, "arguments": call.arguments}:
            raise RenderError("content_not_rendered", "A rendered tool call differs from the row.")


def encode_qwen3_full_render_row(
    tokenizer: Any, recipe: ModelRecipe, row: ConversationRow, *, pin: Qwen3TemplatePin = PINNED_QWEN3_TEMPLATE,
) -> EncodedRow:
    """Tokenize the full original render and supervise only assistant answers and end tokens.

    Header tokens and the empty thinking prelude are not supervised. The end token and its
    newline are. Tool calls count as the assistant's answer, and tool results, user text,
    and system text never do. Any deviation from the verified layout is refused.
    """
    check_qwen3_recipe(recipe, pin)
    check_chat_template(tokenizer, recipe)
    instrumented = _instrumented_template(tokenizer, pin)
    _check_assistant_text(row)

    full = render_chat(tokenizer, recipe, row.messages, row.tools)
    messages = [_template_message(message) for message in row.messages]
    tools = [{"type": "function", "function": tool.model_dump(exclude_none=True)} for tool in row.tools] or None
    arguments = {"chat_template": instrumented, "add_generation_prompt": False, "tools": tools, **template_arguments(recipe)}
    try:
        again = tokenizer.apply_chat_template(messages, tokenize=False, **arguments)
        masked = tokenizer.apply_chat_template(
            messages, tokenize=True, return_dict=True, return_assistant_tokens_mask=True, **arguments,
        )
        masked_ids, mask = list(masked["input_ids"]), list(masked["assistant_masks"])
        original = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
        input_ids = tuple(original["input_ids"])
        raw_offsets = original["offset_mapping"]
        header = tuple(tokenizer.encode(_HEADER, add_special_tokens=False))
        thought = tuple(tokenizer.encode(_EMPTY_THOUGHT, add_special_tokens=False))
    except Exception:
        raise RenderError("template_error", "The tokenizer can't produce the Qwen3 assistant mask.") from None
    if again != full:
        raise RenderError("template_error", "The instrumented template renders different text.")
    if tuple(masked_ids) != input_ids or len(mask) != len(input_ids):
        raise _mismatch("The masked token IDs differ from the original render's token IDs.")
    if any(type(value) is not int or value not in (0, 1) for value in mask):
        raise _mismatch("The assistant mask has values other than 0 and 1.")
    offsets = _offsets(raw_offsets, len(input_ids), len(full))

    expected = [message for message in row.messages if isinstance(message, AssistantMessage)]
    runs = _runs(mask)
    if len(runs) != len(expected):
        raise _mismatch("The assistant mask doesn't have one run for each assistant message.")

    labels = [IGNORED_LABEL] * len(input_ids)
    for (first, last), message in zip(runs, expected, strict=True):
        if input_ids[first:first + len(header)] != header:
            raise _mismatch("An assistant run doesn't start with the assistant header.")
        begin = first + len(header)
        if input_ids[begin:begin + len(thought)] == thought:
            begin += len(thought)
        if begin >= last:
            raise _mismatch("An assistant run has no supervised tokens.")
        run_start, start, end = offsets[first][0], offsets[begin][0], offsets[last - 1][1]
        text = full[start:end]
        if not full.startswith(_HEADER, run_start) or (run_start and full[run_start - 1] != "\n"):
            raise _mismatch("An assistant run doesn't start at a turn boundary.")
        if end != len(full) and not full.startswith("<|im_start|>", end):
            raise _mismatch("An assistant run doesn't end at a turn boundary.")
        if not text.endswith(_END) or text.count("<|im_end|>") != 1 or "<|im_start|>" in text:
            raise _mismatch("An assistant run doesn't end with exactly one end token.")
        try:
            decoded = tokenizer.decode(list(input_ids[begin:last]))
        except Exception:
            raise _mismatch("The tokenizer can't decode the supervised tokens.") from None
        if decoded != text:
            raise _mismatch("The supervised tokens don't match the rendered assistant text.")
        content = (message.content or "").strip()
        if content and content not in text and json.dumps(content, ensure_ascii=False)[1:-1] not in text:
            raise RenderError("content_not_rendered", "The chat template leaves out assistant text.")
        _check_calls(text, message.tool_calls)
        for position in range(begin, last):
            labels[position] = input_ids[position]
    return EncodedRow(row_id=row.row_id, input_ids=input_ids, labels=tuple(labels))
