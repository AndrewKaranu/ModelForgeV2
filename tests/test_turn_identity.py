"""Exact supervised-turn identity uses model data, not transport call IDs or row metadata."""

import json
from unittest import TestCase

from modelforge.dataset_contracts import ConversationRow
from modelforge.turn_identity import conversation_cohort, supervised_turn_identities


def row(index, *messages, tools=()):
    return ConversationRow.model_validate_json(json.dumps({
        "row_id": f"row-{index}",
        "source": {"source_id": f"source-{index}", "line_number": index},
        "messages": messages, "tools": tools,
    }))


def user(content):
    return {"role": "user", "content": content}


def assistant(content):
    return {"role": "assistant", "content": content}


def tool_conversation(index, names=("first", "second"), *, reverse_refs=False, arg=1):
    first, second = names
    return row(
        index, user("Check two events."),
        {"role": "assistant", "content": None if index == 1 else "", "tool_calls": [
            {"id": first, "name": "lookup", "arguments": {"id": arg, "active": True}},
            {"id": second, "name": "lookup", "arguments": {"id": 2}},
        ]},
        {"role": "tool", "tool_call_id": second if reverse_refs else first, "content": "resolved"},
        {"role": "tool", "tool_call_id": first if reverse_refs else second, "content": "unknown"},
        assistant("One answer was available."),
        tools=[{"name": "lookup", "parameters": {"type": "object", "properties": {"id": {"type": "number"}}}}],
    )


class TurnIdentityTests(TestCase):
    def test_shorter_row_shares_exact_reply_with_longer_context_prefix(self):
        prefix = (user("First question"), assistant("First reply"))
        short = row(1, *prefix)
        long = row(2, *prefix, user("Second question"), assistant("Second reply"))
        self.assertEqual(conversation_cohort(short), conversation_cohort(long))
        self.assertEqual(tuple(supervised_turn_identities(short)), tuple(supervised_turn_identities(long))[:1])
        self.assertEqual(len(tuple(supervised_turn_identities(long))), 2)
        same_prompt = row(3, prefix[0], assistant("A different answer"))
        different_context = row(4, user("A different prompt"), prefix[1])
        self.assertNotEqual(conversation_cohort(short), conversation_cohort(same_prompt))
        self.assertNotEqual(conversation_cohort(short), conversation_cohort(different_context))

    def test_call_ids_renamed_in_calls_and_results_and_result_binding_preserved(self):
        original = tool_conversation(1)
        renumbered = tool_conversation(2, ("other-1", "other-2"))
        first, last = tuple(supervised_turn_identities(original))
        self.assertEqual((first, last), tuple(supervised_turn_identities(renumbered)))

        reversed_binding = tool_conversation(3, ("else-1", "else-2"), reverse_refs=True)
        changed_first, changed_last = tuple(supervised_turn_identities(reversed_binding))
        self.assertEqual(changed_first, first)
        self.assertNotEqual(changed_last, last)

    def test_roles_and_tool_values_keep_exact_semantics(self):
        original = tool_conversation(1)
        number_as_boolean = tool_conversation(2, arg=True)
        number_as_string = tool_conversation(3, arg="1")
        self.assertNotEqual(conversation_cohort(original), conversation_cohort(number_as_boolean))
        self.assertNotEqual(conversation_cohort(original), conversation_cohort(number_as_string))
        with_system = row(
            4, {"role": "system", "content": "System context"}, user("Question"), assistant("Reply"),
        )
        same_text_as_user = row(5, user("System context"), user("Question"), assistant("Reply"))
        self.assertNotEqual(conversation_cohort(with_system), conversation_cohort(same_text_as_user))
