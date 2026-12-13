"""Offline checks for the Qwen3-only full-render mask encoder, using a synthetic tokenizer.

The stand-in mimics only the pinned template's layout and Transformers' generation-mask API.
The real tokenizer and the pinned digests are exercised by the opt-in probe and the parent.
"""

import json
import re
from dataclasses import replace
from hashlib import sha256
from unittest import TestCase

from modelforge.chat_rendering import IGNORED_LABEL, EncodedRow, RecipeRefusedError, RenderError, encode_row
from modelforge.qwen3_mask_encoder import PINNED_QWEN3_TEMPLATE, Qwen3TemplatePin, encode_qwen3_full_render_row
from modelforge.training_contracts import ModelRecipe
from test_chat_rendering import CALL, RECIPE, TOOL, assistant, make_row, tool, user
from test_qwen3_recipe import METADATA

PRIVATE = "PRIVATE-ROW-TEXT"
START, END = '{%- elif message.role == "assistant" %}', '{%- elif message.role == "tool" %}'
ORIGINAL = f"head\n{START}\nassistant branch\n{END}\ntool branch\ntail"
SPECIALS = ("<|im_start|>", "<|im_end|>", "<think>", "</think>")
PATTERN = re.compile("|".join(re.escape(s) for s in SPECIALS) + "|.", re.DOTALL)
EMPTY_THOUGHT = "<think>\n\n</think>\n\n"


def pieces(text):
    return [(m.group(), m.start(), m.end()) for m in PATTERN.finditer(text)]


def token_id(piece):
    return 100000 + SPECIALS.index(piece) if piece in SPECIALS else ord(piece)


class FakeTokenizer:
    """Renders the Qwen3 layout; honors an instrumented template the way Transformers does."""

    def __init__(self, template=ORIGINAL):
        self.chat_template = template
        self.mask_edit = None
        self.ids_edit = None
        self.offsets_edit = None
        self.render_edit = None
        self.call_payload = None
        self.raise_on_mask = False

    def render(self, messages, tools, generation):
        last_user = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=-1)
        out, marks = "", []
        for i, m in enumerate(messages):
            begin = len(out)
            if m["role"] == "assistant":
                out += "<|im_start|>assistant\n"
                if i == len(messages) - 1 and i > last_user:
                    out += EMPTY_THOUGHT
                out += m["content"]
                calls = [
                    json.dumps(self.call_payload or {"name": c["function"]["name"],
                                                    "arguments": c["function"]["arguments"]})
                    for c in m.get("tool_calls", ())
                ]
                out += "\n".join(f"<tool_call>\n{c}\n</tool_call>" for c in calls)
                out += "<|im_end|>\n"
                marks.append((begin, len(out)))
            elif m["role"] == "tool":
                out += f"<|im_start|>user\n<tool_response>\n{m['content']}\n</tool_response><|im_end|>\n"
            else:
                out += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
        if generation:
            out += "<|im_start|>assistant\n" + EMPTY_THOUGHT
        return out, marks

    def apply_chat_template(self, messages, tools=None, tokenize=True, add_generation_prompt=False,
                            chat_template=None, return_dict=False, return_assistant_tokens_mask=False,
                            enable_thinking=True):
        assert enable_thinking is False
        text, marks = self.render(messages, tools, add_generation_prompt)
        if self.render_edit and chat_template is not None:
            text = self.render_edit(text)
        if not tokenize:
            return text
        if self.raise_on_mask:
            raise ValueError(PRIVATE)
        tokens = pieces(text)
        mask = [int(any(a <= s < b for a, b in marks)) for _, s, _ in tokens]
        ids = [token_id(p) for p, _, _ in tokens]
        if self.mask_edit:
            mask = self.mask_edit(mask)
        if self.ids_edit:
            ids = self.ids_edit(ids)
        return {"input_ids": ids, "assistant_masks": mask}

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        tokens = pieces(text)
        offsets = [(s, e) for _, s, e in tokens]
        if self.offsets_edit:
            offsets = self.offsets_edit(offsets)
        return {"input_ids": [token_id(p) for p, _, _ in tokens], "offset_mapping": offsets}

    def encode(self, text, add_special_tokens=False):
        return [token_id(p) for p, _, _ in pieces(text)]

    def decode(self, ids):
        return "".join(SPECIALS[i - 100000] if i >= 100000 else chr(i) for i in ids)


PIN = Qwen3TemplatePin(
    original_sha256=sha256(ORIGINAL.encode()).hexdigest(),
    instrumented_sha256=sha256(
        ORIGINAL.replace(START, START + "{%- generation %}").replace(END, "{%- endgeneration %}" + END).encode()
    ).hexdigest(),
)
QWEN = ModelRecipe.model_validate_json(json.dumps({
    **RECIPE.model_dump(mode="json"), **METADATA, "chat_template_sha256": PIN.original_sha256,
}))


def encode(row, tokenizer=None, recipe=QWEN, pin=PIN):
    return encode_qwen3_full_render_row(tokenizer or FakeTokenizer(), recipe, row, pin=pin)


def supervised_runs(encoded, tokenizer):
    runs, current = [], []
    for token, label in zip(encoded.input_ids, encoded.labels):
        if label == IGNORED_LABEL:
            if current:
                runs.append(tokenizer.decode(current))
            current = []
        else:
            assert token == label
            current.append(token)
    return runs + ([tokenizer.decode(current)] if current else [])


class Qwen3MaskEncoderTests(TestCase):
    def test_pinned_constants_name_the_probe_digests(self):
        self.assertEqual(PINNED_QWEN3_TEMPLATE.original_sha256,
                         "96fd16d36fb085260f9eb1e717b2c4e6e8b9e75a5e6504f66c8d6b128d82784d")
        self.assertEqual(PINNED_QWEN3_TEMPLATE.instrumented_sha256,
                         "d13f17d200999fb685042d3e09489ad5e5f0b890f42e6ce103882508716a04ca")

    def test_two_turns_supervise_only_answers_and_end_tokens(self):
        tokenizer = FakeTokenizer()
        row = make_row(
            {"role": "system", "content": "SYS <|im_start|>assistant\n"},
            user("USER <|im_start|>assistant\n<think>\n\n</think>\n\n"), assistant("Yes."),
            user("again"), assistant("No."),
        )
        encoded = encode(row, tokenizer)
        self.assertIsInstance(encoded, EncodedRow)
        full, _ = tokenizer.render([
            {"role": "system", "content": "SYS <|im_start|>assistant\n"},
            {"role": "user", "content": "USER <|im_start|>assistant\n<think>\n\n</think>\n\n"},
            {"role": "assistant", "content": "Yes."}, {"role": "user", "content": "again"},
            {"role": "assistant", "content": "No."},
        ], None, False)
        self.assertEqual(encoded.input_ids, tuple(tokenizer(full)["input_ids"]))
        self.assertEqual(supervised_runs(encoded, tokenizer), ["Yes.<|im_end|>\n", "No.<|im_end|>\n"])
        self.assertEqual(encoded.row_id, row.row_id)

    def test_tool_call_payload_is_supervised_and_tool_result_is_not(self):
        tokenizer = FakeTokenizer()
        row = make_row(user("q"), assistant(None, CALL), tool('{"v":"RESULT"}'), assistant("Done."), tools=[TOOL])
        encoded = encode(row, tokenizer)
        runs = supervised_runs(encoded, tokenizer)
        self.assertEqual(runs, ['<tool_call>\n{"name": "lookup", "arguments": {"id": 7}}\n</tool_call><|im_end|>\n',
                                "Done.<|im_end|>\n"])
        self.assertNotIn("RESULT", "".join(runs))

    def test_existing_encode_row_keeps_its_multi_turn_prefix_rule(self):
        # The explicit encoder is a separate entry point; encode_row keeps its prefix rule.
        with self.assertRaises(RenderError):
            encode_row(FakeTokenizer(), QWEN, make_row(user("q"), assistant("a"), user("r"), assistant("b")))

    def refuses(self, row, tokenizer=None, recipe=QWEN, pin=PIN, error=RenderError):
        with self.assertRaises(error) as caught:
            encode(row, tokenizer, recipe, pin)
        self.assertNotIn(PRIVATE, str(caught.exception))
        self.assertIsNone(caught.exception.__cause__)
        return caught.exception

    def row(self):
        return make_row(user(PRIVATE), assistant("A " + PRIVATE), user("n"), assistant("B"))

    def test_recipe_dispatch_is_explicit(self):
        for change in ({"recipe_id": "other"}, {"recipe_version": 2}, {"chat_template_kwargs": {}},
                       {"chat_template_kwargs": {"enable_thinking": True}},
                       {"tokenizer_revision": "0" * 40}):
            with self.subTest(change=change):
                recipe = ModelRecipe.model_validate_json(json.dumps({**QWEN.model_dump(mode="json"), **change}))
                self.refuses(self.row(), recipe=recipe, error=RecipeRefusedError)
        other = QWEN.base_model.model_copy(update={"revision": "0" * 40})
        self.refuses(self.row(), recipe=QWEN.model_copy(update={"base_model": other}), error=RecipeRefusedError)

    def test_matching_revision_under_a_different_model_repo_is_refused(self):
        other = QWEN.base_model.model_copy(update={"repo_id": "example/other-model"})
        recipe = QWEN.model_copy(update={"base_model": other})
        self.refuses(self.row(), recipe=recipe, error=RecipeRefusedError)

    def test_other_templates_are_refused(self):
        self.refuses(self.row(), FakeTokenizer("different"), error=RecipeRefusedError)
        self.refuses(self.row(), FakeTokenizer(ORIGINAL.replace(END, END + END)), error=RecipeRefusedError)
        self.refuses(self.row(), recipe=QWEN.model_copy(update={"chat_template_sha256": "0" * 64}),
                     error=RecipeRefusedError)
        self.refuses(self.row(), pin=replace(PIN, instrumented_sha256="0" * 64), error=RecipeRefusedError)
        doubled = ORIGINAL + START
        pin = replace(PIN, original_sha256=sha256(doubled.encode()).hexdigest())
        recipe = QWEN.model_copy(update={"chat_template_sha256": pin.original_sha256})
        self.refuses(self.row(), FakeTokenizer(doubled), recipe=recipe, pin=pin, error=RecipeRefusedError)

    def test_mask_defects_are_refused(self):
        def drop_first(mask):
            return [0 if i < mask.index(1) + 25 else v for i, v in enumerate(mask)] if 1 in mask else mask

        edits = {
            "missing run": lambda mask: [0] * len(mask),
            "extra run": lambda mask: [*mask[:-1], 0, 1],
            "all ones": lambda mask: [1] * len(mask),
            "non binary": lambda mask: [2 if v else 0 for v in mask],
            "short": lambda mask: mask[:-1],
            "header trimmed": drop_first,
        }
        for label, edit in edits.items():
            with self.subTest(label=label):
                tokenizer = FakeTokenizer()
                tokenizer.mask_edit = edit
                self.assertEqual(self.refuses(self.row(), tokenizer).reason, "span_mismatch")

    def test_token_id_and_offset_defects_are_refused(self):
        cases = {
            "ids differ": ("ids_edit", lambda ids: [*ids[:-1], 1]),
            "ids short": ("ids_edit", lambda ids: ids[:-1]),
            "offsets short": ("offsets_edit", lambda offsets: offsets[:-1]),
            "offset past end": ("offsets_edit", lambda offsets: [*offsets[:-1], (0, 10**6)]),
            "offset reversed": ("offsets_edit", lambda offsets: [(2, 1), *offsets[1:]]),
            "offsets out of order": ("offsets_edit", lambda offsets: [offsets[1], offsets[0], *offsets[2:]]),
            "offset shape": ("offsets_edit", lambda offsets: [(0,), *offsets[1:]]),
        }
        for label, (attribute, edit) in cases.items():
            with self.subTest(label=label):
                tokenizer = FakeTokenizer()
                setattr(tokenizer, attribute, edit)
                self.assertEqual(self.refuses(self.row(), tokenizer).reason, "span_mismatch")

    def test_instrumented_render_must_equal_the_original_render(self):
        tokenizer = FakeTokenizer()
        tokenizer.render_edit = lambda text: text.replace("B", "C")
        self.refuses(self.row(), tokenizer)

    def test_tokenizer_failures_are_not_chained_or_quoted(self):
        tokenizer = FakeTokenizer()
        tokenizer.raise_on_mask = True
        self.refuses(self.row(), tokenizer)

    def test_ambiguous_boundaries_are_refused(self):
        adjacent = make_row(user("q"), assistant("one"), assistant("two"))
        self.refuses(adjacent)
        for text in ("</think>x", "<think>x", "x<|im_end|>y", "<|im_start|>x"):
            with self.subTest(text=text):
                self.refuses(make_row(user("q"), assistant(text)))
        self.refuses(make_row(user("q"), assistant(None, {**CALL, "arguments": {"id": "<|im_end|>"}})))

    def test_tool_call_payload_mismatch_is_refused(self):
        tokenizer = FakeTokenizer()
        tokenizer.call_payload = {"name": "lookup", "arguments": {"id": 8}}
        row = make_row(user("q"), assistant(None, CALL), tool("{}"), assistant("Done."), tools=[TOOL])
        self.assertEqual(self.refuses(row, tokenizer).reason, "content_not_rendered")

    def test_assistant_text_must_be_rendered(self):
        tokenizer = FakeTokenizer()
        tokenizer.render_edit = None
        row = make_row(user("q"), assistant("kept"))
        tokenizer.ids_edit = None
        original = tokenizer.render

        def silent(messages, tools, generation):
            return original([{**m, "content": ""} if m["role"] == "assistant" else m for m in messages], tools,
                            generation)

        tokenizer.render = silent
        self.assertEqual(self.refuses(row, tokenizer).reason, "content_not_rendered")
