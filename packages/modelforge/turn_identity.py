"""Exact canonical conversation identities for held-out data checks.

These identities are recipe-independent, not embeddings or a tokenizer's rendered bytes.
They include preceding messages, tool definitions, and the supervised reply. They ignore row
provenance and consistently rename opaque tool-call IDs, without changing which result is
associated with which call. No hashes or example text are persisted or reported by the gate.
"""

from collections.abc import Iterator
from typing import Any

from .dataset_contracts import AssistantMessage, ConversationRow, Message, ToolResult
from .training_contracts import _canonical_sha256


def _message(message: Message, call_slots: dict[str, int]) -> dict[str, Any]:
    if isinstance(message, AssistantMessage):
        calls = []
        for call in message.tool_calls:
            slot = len(call_slots)
            call_slots[call.id] = slot
            calls.append({"slot": slot, "name": call.name, "arguments": call.arguments})
        # Canonical rendering substitutes "" for None on an assistant tool-call turn.
        return {"role": "assistant", "content": message.content or "", "tool_calls": calls}
    if isinstance(message, ToolResult):
        return {"role": "tool", "slot": call_slots[message.tool_call_id], "content": message.content}
    return {"role": message.role, "content": message.content}


def supervised_turn_identities(row: ConversationRow) -> Iterator[str]:
    """Yield one cumulative identity per assistant target, in conversation order."""
    state = _canonical_sha256(["modelforge.supervised-turn.v1", [
        tool.model_dump(mode="json") for tool in row.tools
    ]])
    call_slots: dict[str, int] = {}
    for message in row.messages:
        state = _canonical_sha256([state, _message(message, call_slots)])
        if isinstance(message, AssistantMessage):
            yield state


def conversation_cohort(row: ConversationRow) -> str:
    """Group every row that shares any exact supervised turn with its full preceding context.

    A matching later identity includes the earlier messages and therefore implies the same first
    assistant target and context too. Index only that first identity: this captures every exact
    shared turn cohort with one key per row, rather than storing a key per reply.
    """
    return next(supervised_turn_identities(row))  # ConversationRow guarantees an assistant turn.
