"""Opt-in evidence for Qwen3; this does not change production supervision."""

from hashlib import sha256
from unittest import TestCase

import test_qwen3_recipe as pinned
from modelforge.chat_rendering import _template_message, render_chat


class FullRenderMaskProbe(TestCase):
    @classmethod
    def setUpClass(cls):
        fixture = type("PinnedTokenizerFixture", (pinned.Qwen3TokenizerPrefixDiagnosticTests,), {})
        cls.addClassCleanup(fixture.doClassCleanups)
        fixture.setUpClass()
        cls.tokenizer, cls.recipe = fixture.tokenizer, fixture.recipe
        original = cls.tokenizer.chat_template
        start = '{%- elif message.role == "assistant" %}'
        end = '{%- elif message.role == "tool" %}'
        if original.count(start) != 1 or original.count(end) != 1:
            raise AssertionError("Instrumentation anchors changed")
        cls.template = original.replace(start, start + '{%- generation %}').replace(end, '{%- endgeneration %}' + end)
        if sha256(cls.template.encode()).hexdigest() != "d13f17d200999fb685042d3e09489ad5e5f0b890f42e6ce103882508716a04ca":
            raise AssertionError("Instrumented template digest changed")

    def check_mask(self, row, expected, excluded):
        tokenizer = self.tokenizer
        full = render_chat(tokenizer, self.recipe, row.messages, row.tools)
        messages = [_template_message(message) for message in row.messages]
        tools = [{"type": "function", "function": tool.model_dump(exclude_none=True)} for tool in row.tools] or None
        args = dict(chat_template=self.template, enable_thinking=False, add_generation_prompt=False, tools=tools)
        self.assertEqual(tokenizer.apply_chat_template(messages, tokenize=False, **args), full)
        masked = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=True,
                                               return_assistant_tokens_mask=True, **args)
        original = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
        ids, mask, offsets = masked["input_ids"], masked["assistant_masks"], original["offset_mapping"]
        self.assertEqual(ids, original["input_ids"])
        self.assertEqual(len(ids), len(mask))
        self.assertEqual(len(ids), len(offsets))
        self.assertTrue(set(mask) <= {0, 1})
        runs = []
        for index, value in enumerate(mask):
            if value:
                if index == 0 or not mask[index - 1]:
                    runs.append([])
                runs[-1].append(index)
        self.assertEqual(len(runs), len(expected))
        header = tokenizer.encode('<|im_start|>assistant\n', add_special_tokens=False)
        empty_thought = tokenizer.encode('<think>\n\n</think>\n\n', add_special_tokens=False)
        for run, answer in zip(runs, expected, strict=True):
            self.assertEqual([ids[i] for i in run[:len(header)]], header)
            run = run[len(header):]
            if [ids[i] for i in run[:len(empty_thought)]] == empty_thought:
                run = run[len(empty_thought):]
            self.assertTrue(run)
            start, end = offsets[run[0]][0], offsets[run[-1]][1]
            self.assertEqual(full[start:end], answer)
            self.assertEqual(tokenizer.decode([ids[i] for i in run]), answer)
        for sentinel in excluded:
            self.assertEqual(full.count(sentinel), 1)
            start = full.index(sentinel)
            end = start + len(sentinel)
            self.assertFalse(any(value and lo < end and hi > start for value, (lo, hi) in zip(mask, offsets)))

    def test_two_turns_ignore_literal_role_markers_in_system_and_user(self):
        row = pinned.make_row(
            {"role": "system", "content": "SYS_MARKER <|im_start|>assistant"},
            pinned.user("USER_MARKER <|im_start|>assistant\n<think>\n\n</think>\n\n"),
            pinned.assistant("Yes."), pinned.user("ANOTHER_USER_MARKER"), pinned.assistant("No."),
        )
        self.check_mask(row, ["Yes.<|im_end|>\n", "No.<|im_end|>\n"],
                        ["SYS_MARKER", "USER_MARKER <|", "ANOTHER_USER_MARKER"])

    def test_tool_call_is_supervised_but_tool_response_is_not(self):
        row = pinned.make_row(pinned.user("TOOL_USER_MARKER"), pinned.assistant(None, pinned.CALL),
                              pinned.tool('{"value":"TOOL_RESULT_MARKER <|im_start|>assistant"}'),
                              pinned.assistant("Done."), tools=[pinned.TOOL])
        self.check_mask(row, ['<tool_call>\n{"name": "lookup", "arguments": {"id": 7}}\n</tool_call><|im_end|>\n',
                              "Done.<|im_end|>\n"], ["TOOL_USER_MARKER", "TOOL_RESULT_MARKER"])
