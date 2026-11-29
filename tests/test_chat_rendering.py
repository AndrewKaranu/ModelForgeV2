"""Shared rendering, loss masks, and dataset preflight, using small stand-ins for a tokenizer."""

import importlib.util
import json
import re
import traceback
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from modelforge.chat_rendering import (
    IGNORED_LABEL,
    EncodedRow,
    RecipeRefusedError,
    RenderError,
    check_chat_template,
    encode_row,
    prompt_sha256,
    render_chat,
    template_arguments,
)
from modelforge.dataset_contracts import ConversationRow
from modelforge.sft_preflight import check_row_support, prepare_split
from modelforge.training_contracts import ModelRecipe, ResolvedSftConfig

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtimes" / "unsloth"
RECIPE = ModelRecipe.model_validate_json((RUNTIME / "recipes" / "llama-3.2-1b-instruct-qlora.json").read_text())
V1_RECIPE = ResolvedSftConfig.model_validate_json(
    (ROOT / "docs/tasks/evidence/mf-003a/resolved-config.json").read_text()).recipe
PRIVATE = "PRIVATE-ROW-TEXT"
CALL = {"id": "c1", "name": "lookup", "arguments": {"id": 7}}
TOOL = {"name": "lookup", "parameters": {"type": "object"}}


def load_spike():
    spec = importlib.util.spec_from_file_location("mf003a_spike", RUNTIME / "mf003a_spike.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_row(*messages, tools=(), row_id="row-1"):
    return ConversationRow.model_validate_json(json.dumps({
        "row_id": row_id, "source": {"source_id": "s", "line_number": 1}, "messages": messages, "tools": tools,
    }))


def user(content="Hello there"):
    return {"role": "user", "content": content}


def assistant(content=None, *calls):
    return {"role": "assistant", "content": content, "tool_calls": calls}


def tool(content, call_id="c1"):
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def faithful(messages, tools, arguments):
    """Render everything: trimmed text, then calls. Tool results are JSON-encoded, as Llama's are."""
    parts = [f"<|date|>{arguments.get('date_string', 'today')}"]
    parts += [f"<|tool|>{json.dumps(item)}" for item in tools or ()]
    for message in messages:
        text = json.dumps(message["content"]) if message["role"] == "tool" else message["content"].strip()
        calls = "".join(json.dumps(call["function"]) for call in message.get("tool_calls", ()))
        parts.append(f"<|{message['role']}|>{text}{calls}<|end|>")
    return "".join(parts)


def llama_like(messages, tools, arguments):
    """Share the pinned Llama template's two limits, without copying it."""
    kept = []
    for message in messages:
        calls = message.get("tool_calls", ())
        if len(calls) > 1:
            raise ValueError(f"Only one call is allowed: {messages[0]['content']}")
        kept.append({**message, "content": ""} if calls else message)
    return faithful(kept, tools, arguments)


class StandInTokenizer:
    """Splits text into markers, words, spaces, and punctuation, and records each render."""

    chat_template = "stand-in"
    generation_prompt = "<|assistant|>"
    pattern = re.compile(r"<\|\w+\|>|\w+|\s+|[^\w\s]")

    def __init__(self, template=faithful):
        self.template, self.renders, self.vocabulary, self.pieces = template, [], {}, []

    def apply_chat_template(self, messages, *, tools, tokenize, add_generation_prompt, **arguments):
        if tokenize or not messages:
            raise ValueError("Cannot render")
        self.renders.append((messages, tools, arguments))
        return self.template(messages, tools, arguments) + (self.generation_prompt if add_generation_prompt else "")

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping):
        assert not add_special_tokens and return_offsets_mapping
        found, ids = list(self.pattern.finditer(text)), []
        for match in found:
            if match[0] not in self.vocabulary:
                self.vocabulary[match[0]] = len(self.pieces)
                self.pieces.append(match[0])
            ids.append(self.vocabulary[match[0]])
        return {"input_ids": ids, "offset_mapping": [match.span() for match in found]}

    def decode(self, ids):
        return "".join(self.pieces[token] for token in ids)

    def supervised(self, row: EncodedRow):
        """Join each run of supervised tokens."""
        spans, current = [], []
        for label in (*row.labels, IGNORED_LABEL):
            if label != IGNORED_LABEL:
                current.append(label)
            elif current:
                spans.append(self.decode(current))
                current = []
        return spans


class PairTokenizer(StandInTokenizer):
    """Joins characters in pairs, so a token can cross into an assistant message."""

    pattern = re.compile(r"(?s)..?")


class TemplateArgumentTests(TestCase):
    def test_every_render_uses_exactly_the_recipe_arguments(self):
        tokenizer = StandInTokenizer()
        row = make_row(user(), assistant("One"), user("More"), assistant("Two"))
        encode_row(tokenizer, RECIPE, row)
        render_chat(tokenizer, RECIPE, row.messages[:1], add_generation_prompt=True)
        prepare_split(tokenizer, RECIPE, 1000, "validation", [row])
        # Each encoding has five renders for the masks, then one without each of the four messages' text.
        self.assertEqual(len(tokenizer.renders), 9 + 1 + 9)
        self.assertEqual([arguments for *_, arguments in tokenizer.renders], [{"date_string": "26 Jul 2024"}] * 19)

        other = RECIPE.model_copy(update={"recipe_id": "other", "chat_template_kwargs": {"enable_thinking": False}})
        tokenizer.renders.clear()
        render_chat(tokenizer, other, row.messages)
        self.assertEqual(tokenizer.renders[0][2], {"enable_thinking": False})

    def test_returned_arguments_cannot_change_the_recipe(self):
        template_arguments(RECIPE)["date_string"] = "changed"
        self.assertEqual(template_arguments(RECIPE), {"date_string": "26 Jul 2024"})

    def test_llama_version_1_is_refused_even_if_its_other_fields_change(self):
        self.assertEqual((V1_RECIPE.recipe_id, V1_RECIPE.recipe_version), ("llama-3.2-1b-instruct-qlora", 1))
        row = make_row(user(), assistant("Hi"))
        for changes in (
            {}, {"status": "verified"}, {"chat_template_kwargs": {"date_string": "26 Jul 2024"}},
            {"chat_template_sha256": "0" * 64}, {"tokenizer_revision": "0" * 40},
            {"base_model": RECIPE.base_model.model_copy(update={"revision": "0" * 40})},
        ):
            recipe, tokenizer = V1_RECIPE.model_copy(update=changes), StandInTokenizer()
            for use in (
                lambda: template_arguments(recipe),
                lambda: render_chat(tokenizer, recipe, row.messages),
                lambda: encode_row(tokenizer, recipe, row),
                lambda: prepare_split(tokenizer, recipe, 100, "train", [row]),
            ):
                with self.subTest(changes=changes), self.assertRaises(RecipeRefusedError) as refused:
                    use()
                self.assertEqual((refused.exception.error.code, refused.exception.error.retryable),
                                 ("config_invalid", False))
            self.assertEqual(tokenizer.renders, [])

    def test_the_template_must_match_the_recipe(self):
        tokenizer = StandInTokenizer()
        check_chat_template(tokenizer, RECIPE.model_copy(update={
            "chat_template_sha256": prompt_sha256(tokenizer.chat_template)}))
        for template in ("stand-in", "", None, {"default": "stand-in"}):
            tokenizer.chat_template = template
            with self.subTest(template=template), self.assertRaises(RecipeRefusedError):
                check_chat_template(tokenizer, RECIPE)


class MaskTests(TestCase):
    def test_every_spike_row_matches_the_spike(self):
        spike = load_spike()
        rows = 0
        for split in ("train", "validation"):
            for row in spike.load_rows(split):
                for template in (faithful, llama_like):
                    ours, theirs = StandInTokenizer(template), StandInTokenizer(template)
                    encoded = encode_row(ours, RECIPE, row)
                    expected = spike.encode_row(theirs, row, 100_000, template_arguments(RECIPE))
                    with self.subTest(row=row.row_id, template=template.__name__):
                        self.assertEqual(render_chat(ours, RECIPE, row.messages, row.tools), expected["text"])
                        self.assertEqual(list(encoded.input_ids), expected["input_ids"])
                        self.assertEqual(list(encoded.labels), expected["labels"])
                        self.assertEqual(ours.renders[:len(theirs.renders)], theirs.renders)
                rows += 1
        self.assertEqual(rows, 112)

    def test_only_assistant_text_calls_and_end_tokens_are_supervised(self):
        tokenizer = StandInTokenizer()
        row = make_row(
            {"role": "system", "content": "Be brief"}, user("Find it"), assistant("Looking", CALL),
            tool("assistant says no"), assistant("  Found  "), user("Thanks"), assistant("Bye"), tools=[TOOL],
        )
        encoded = encode_row(tokenizer, RECIPE, row)
        call = json.dumps({"name": "lookup", "arguments": {"id": 7}})
        self.assertEqual(tokenizer.supervised(encoded), [f"Looking{call}<|end|>", "Found<|end|>", "Bye<|end|>"])
        self.assertEqual(encoded.supervised_tokens, sum(label != IGNORED_LABEL for label in encoded.labels))
        self.assertTrue(all(label in (IGNORED_LABEL, token)
                            for token, label in zip(encoded.input_ids, encoded.labels, strict=True)))

    def test_tool_results_stay_strings_and_call_arguments_stay_objects(self):
        for content in ("Sunny, 21C", '{"b": 1.0, "a": 1e5, "a": 2}', "[1, 2]", "42", "null", "true", "", ' "x"\n'):
            tokenizer = StandInTokenizer()
            row = make_row(user(), assistant(None, CALL), tool(content), assistant("Done"), tools=[TOOL])
            encode_row(tokenizer, RECIPE, row)
            with self.subTest(content=content):
                messages, tools, _ = tokenizer.renders[0]
                self.assertIs(type(messages[2]["content"]), str)
                self.assertEqual(messages[2], {"role": "tool", "tool_call_id": "c1", "content": content})
                self.assertEqual(messages[1]["tool_calls"][0]["function"]["arguments"], {"id": 7})
                self.assertNotIn("tool_calls", messages[3])
                self.assertEqual(tools, [{"type": "function", "function": TOOL}])
                # The string is JSON-encoded again, as with the pinned Llama template.
                self.assertIn(f"<|tool|>{json.dumps(content)}<|end|>", tokenizer.template(*tokenizer.renders[0]))

    def assert_reason(self, tokenizer, row, reason):
        with self.assertRaises(RenderError) as refused:
            encode_row(tokenizer, RECIPE, row)
        self.assertEqual(refused.exception.reason, reason)
        self.assertNotIn(PRIVATE, "".join(traceback.format_exception(refused.exception)))

    def test_unstable_prefixes_are_refused(self):
        def counts_messages(messages, tools, arguments):
            return f"{len(messages)} messages" + faithful(messages, tools, arguments)

        def drops_old_replies(messages, tools, arguments):
            # Some templates remove earlier reasoning once a later message is added.
            last = len(messages) - 1
            return faithful([
                {**m, "content": "removed"} if m["role"] == "assistant" and i < last else m
                for i, m in enumerate(messages)
            ], tools, arguments)

        row = make_row(user(PRIVATE), assistant("One"), user("More"), assistant("Two"))
        for template in (counts_messages, drops_old_replies):
            with self.subTest(template=template.__name__):
                self.assert_reason(StandInTokenizer(template), row, "prefix_unstable")

    def test_a_generation_prompt_that_differs_from_the_reply_is_refused(self):
        # Some reasoning templates open a thinking block here, then leave it out of the saved reply.
        tokenizer = StandInTokenizer()
        tokenizer.generation_prompt = "<|assistant|><|think|>"
        self.assert_reason(tokenizer, make_row(user(PRIVATE), assistant("Hi")), "prefix_unstable")

    def test_tokens_that_cross_into_an_assistant_message_are_refused(self):
        # One extra character moves the boundary, so exactly one of these two rows must fail.
        failed = []
        for content in (PRIVATE, PRIVATE + "x"):
            try:
                encode_row(PairTokenizer(), RECIPE, make_row(user(content), assistant("Hi")))
            except RenderError as error:
                failed.append(error.reason)
        self.assertEqual(failed, ["span_mismatch"])

    def test_template_errors_never_repeat_row_text(self):
        two_calls = assistant(None, CALL, {**CALL, "id": "c2"})
        row = make_row(user(PRIVATE), two_calls, tools=[TOOL])
        self.assert_reason(StandInTokenizer(llama_like), row, "template_error")
        # No prompt can be rendered before an assistant message that comes first.
        self.assert_reason(StandInTokenizer(), make_row(assistant(PRIVATE), user()), "template_error")

    def test_dropped_text_calls_and_tools_are_refused(self):
        def without(role):
            return lambda messages, tools, arguments: faithful(
                [{**m, "content": "kept"} if m["role"] == role else m for m in messages], tools, arguments)

        def first_call_only(messages, tools, arguments):
            return faithful([{**m, **({"tool_calls": m["tool_calls"][:1]} if "tool_calls" in m else {})}
                             for m in messages], tools, arguments)

        def no_calls(messages, tools, arguments):
            return faithful([{k: v for k, v in m.items() if k != "tool_calls"} for m in messages], tools, arguments)

        def no_tools(messages, tools, arguments):
            return faithful(messages, None, arguments)

        both = make_row(user(), assistant(PRIVATE, CALL), tools=[TOOL])
        repeated = make_row(user(), assistant(None, CALL, {**CALL, "id": "c2"}), tools=[TOOL])
        # The dropped reply also appears in the user message, so checking the whole row would miss it.
        echoed = make_row(user(PRIVATE), assistant(PRIVATE), tools=[])
        result = make_row(user(), assistant(None, CALL), tool(PRIVATE), assistant("Done"), tools=[TOOL])
        system = make_row({"role": "system", "content": PRIVATE}, user(), assistant("Hi"))
        unused = make_row(user(PRIVATE), assistant("Hi"), tools=[TOOL])
        cases = (
            (llama_like, both), (without("assistant"), echoed), (without("user"), unused),
            (without("system"), system), (without("tool"), result), (first_call_only, repeated),
            (no_calls, both), (no_tools, unused),
        )
        for number, (template, row) in enumerate(cases):
            with self.subTest(case=number):
                self.assert_reason(StandInTokenizer(template), row, "content_not_rendered")

    def test_matching_text_elsewhere_cannot_hide_something_the_template_drops(self):
        def rendering(*roles, calls=True, tools=True):
            """Keep only these roles' text, and optionally drop all calls or tools."""
            def template(messages, available, arguments):
                return faithful([
                    {**{k: v for k, v in m.items() if calls or k != "tool_calls"},
                     "content": m["content"] if m["role"] in roles else "kept"} for m in messages
                ], available if tools else None, arguments)
            return template

        def last_call_only(messages, tools, arguments):
            return faithful([{**m, **({"tool_calls": m["tool_calls"][-1:]} if "tool_calls" in m else {})}
                             for m in messages], tools, arguments)

        everyone = ("system", "user", "assistant", "tool")
        except_for = lambda role: rendering(*(name for name in everyone if name != role))
        second = {**CALL, "id": "c2"}
        cases = {
            # Review finding: the Llama template drops this text, but the call has the same name.
            "text matches the call": (llama_like, make_row(user(), assistant("lookup", CALL), tools=[TOOL])),
            "text matches the call, before a result": (llama_like, make_row(
                user(), assistant("lookup", CALL), tool("Found"), assistant("Done"), tools=[TOOL])),
            "text matches an argument": (llama_like, make_row(user(), assistant("7", CALL), tools=[TOOL])),
            "text matches the end marker": (except_for("assistant"), make_row(user(), assistant("end"))),
            "call is named in the text": (
                rendering(*everyone, calls=False), make_row(user(), assistant("Using lookup", CALL), tools=[TOOL])),
            "identical calls": (last_call_only, make_row(user(), assistant(None, CALL, second), tools=[TOOL])),
            "call is named in another call": (last_call_only, make_row(
                user(), assistant(None, {**CALL, "name": "look"}, {**second, "name": "lookup"}), tools=[TOOL])),
            "tool is named by the user": (
                rendering(*everyone, tools=False), make_row(user("Use lookup"), assistant("Hi"), tools=[TOOL])),
            "reply repeats the user": (except_for("user"), make_row(user("Hi"), assistant("Hi"))),
            "reply repeats the system text": (
                except_for("system"), make_row({"role": "system", "content": "Hi"}, user(), assistant("Hi"))),
            "reply repeats the tool result": (
                except_for("tool"), make_row(user(), assistant(None, CALL), tool("Hi"), assistant("Hi"), tools=[TOOL])),
        }
        for name, (template, row) in cases.items():
            with self.subTest(name):
                # Everything the simple search looks for is in the rendered text.
                tokenizer = StandInTokenizer(template)
                full = render_chat(tokenizer, RECIPE, row.messages, row.tools)
                for message in row.messages:
                    self.assertIn((message.content or "").strip(), full)
                self.assert_reason(tokenizer, row, "content_not_rendered")
                encode_row(StandInTokenizer(), RECIPE, row)

    def test_a_template_that_needs_a_part_can_still_use_the_row(self):
        def strict(messages, tools, arguments):
            # Like templates that refuse empty messages, or results without a matching call.
            calls = [call["id"] for m in messages for call in m.get("tool_calls", ())]
            if not tools or any(not m["content"] and "tool_calls" not in m for m in messages) or any(
                    m["role"] == "tool" and m["tool_call_id"] not in calls for m in messages):
                raise ValueError(PRIVATE)
            return faithful(messages, tools, arguments)

        row = make_row(user(), assistant("Looking", CALL), tool("{}"), assistant("Done"), tools=[TOOL])
        self.assertEqual(encode_row(StandInTokenizer(strict), RECIPE, row),
                         encode_row(StandInTokenizer(), RECIPE, row))

    def test_templates_must_return_text(self):
        tokenizer = StandInTokenizer()
        with patch.object(tokenizer, "apply_chat_template", return_value=[1, 2]):
            self.assert_reason(tokenizer, make_row(user(), assistant("Hi")), "template_error")

    def test_trimmed_and_escaped_text_is_not_reported_as_dropped(self):
        def escaped(messages, tools, arguments):
            return "".join(f"<|{m['role']}|>{json.dumps(m['content'], ensure_ascii=False)}<|end|>" for m in messages)

        row = make_row(user('  Say "hi"\n\tcafé  '), assistant(' "hi"\ncafé \n'))
        for template in (faithful, escaped):
            with self.subTest(template=template.__name__):
                self.assertGreater(encode_row(StandInTokenizer(template), RECIPE, row).supervised_tokens, 0)

    def test_encoded_rows_hide_their_tokens_when_printed(self):
        encoded = encode_row(StandInTokenizer(), RECIPE, make_row(user(), assistant("Hi")))
        self.assertEqual(repr(encoded), "EncodedRow(row_id='row-1')")


class FailingTokenizer(StandInTokenizer):
    """Fails on private text the way a real tokenizer might, and quotes that text."""

    def __init__(self, failure):
        super().__init__()
        self.failure = failure

    def __call__(self, text, **options):
        encoded = super().__call__(text, **options)
        if PRIVATE in text:
            if self.failure == "encode":
                raise ValueError(f"Cannot encode {text}")
            if self.failure == "no tokens":
                del encoded["input_ids"]
            elif self.failure == "no positions":
                del encoded["offset_mapping"]
            elif self.failure == "too few positions":
                encoded["offset_mapping"].pop()
            elif self.failure == "bad positions":
                encoded["offset_mapping"][0] = None
        return encoded

    def decode(self, ids):
        text = super().decode(ids)
        if self.failure == "decode" and PRIVATE in text:
            raise ValueError(f"Cannot decode {text}")
        return text


class RowPreflightTests(TestCase):
    def reasons(self, issues):
        for issue in issues:
            self.assertEqual(issue.code, "dataset_incompatible")
            self.assertNotIn(PRIVATE, issue.model_dump_json())
        return [(issue.row.split, issue.row.row_id, issue.row.reason) for issue in issues]

    def test_every_bad_row_in_both_splits_is_reported_in_order(self):
        rows = [
            make_row(user(PRIVATE), assistant("Fine"), row_id="good-1"),
            make_row(user(), assistant(PRIVATE, CALL), tools=[TOOL], row_id="text-and-call"),
            make_row(user(PRIVATE), assistant(None, CALL, {**CALL, "id": "c2"}), tools=[TOOL], row_id="two-calls"),
            make_row(user(f"{PRIVATE} " * 100), assistant("Late"), row_id="long"),
            make_row(user(), assistant("Fine"), row_id="good-2"),
        ]
        for split in ("train", "validation"):
            prepared = prepare_split(StandInTokenizer(llama_like), RECIPE, 100, split, iter(rows))
            with self.subTest(split=split):
                self.assertEqual([row.row_id for row in prepared.rows], ["good-1", "good-2"])
                self.assertEqual(self.reasons(prepared.issues), [
                    (split, "text-and-call", "content_not_rendered"), (split, "two-calls", "template_error"),
                    (split, "long", "too_long"), (split, "long", "no_supervised_tokens"),
                ])

    def test_tokenizer_failures_are_reported_and_later_rows_are_still_checked(self):
        # Review finding: the first failure stopped the split and showed the row's text.
        rows = [
            make_row(user(), assistant(PRIVATE), row_id="bad-1"), make_row(user(), assistant("Hi"), row_id="good"),
            make_row(user(), assistant(PRIVATE), row_id="bad-2"),
        ]
        for failure in ("encode", "decode", "no tokens", "no positions", "too few positions", "bad positions"):
            with self.subTest(failure=failure):
                tokenizer = FailingTokenizer(failure)
                prepared = prepare_split(tokenizer, RECIPE, 1000, "train", rows)
                self.assertEqual(self.reasons(prepared.issues), [
                    ("train", "bad-1", "span_mismatch"), ("train", "bad-2", "span_mismatch")])
                self.assertIn("The tokenizer can't", prepared.issues[0].message)
                self.assertEqual([row.row_id for row in prepared.rows], ["good"])
                with self.assertRaises(RenderError) as refused:
                    encode_row(tokenizer, RECIPE, rows[0])
                self.assertNotIn(PRIVATE, "".join(traceback.format_exception(refused.exception)))

    def test_rows_are_never_truncated_and_the_limit_is_inclusive(self):
        row = make_row(user(), assistant("One two three four five"))
        full = encode_row(StandInTokenizer(), RECIPE, row)
        size = len(full.input_ids)
        for limit, reasons in ((size + 1, []), (size, []), (size - 1, ["too_long"])):
            prepared = prepare_split(StandInTokenizer(), RECIPE, limit, "train", [row])
            with self.subTest(limit=limit - size):
                self.assertEqual([reason for *_, reason in self.reasons(prepared.issues)], reasons)
                self.assertEqual(prepared.rows, () if reasons else (full,))
        self.assertIn(f"{size:,} tokens", prepared.issues[0].message)
        self.assertIn(f"limit is {size - 1:,}", prepared.issues[0].message)
        self.assertIn("leave some tokens that receive loss", prepared.issues[0].message)

        # One token either side of the first supervised token decides whether any would be left.
        first = next(i for i, label in enumerate(full.labels) if label != IGNORED_LABEL)
        for limit, reasons in ((first + 1, ["too_long"]), (first, ["too_long", "no_supervised_tokens"])):
            prepared = prepare_split(StandInTokenizer(), RECIPE, limit, "train", [row])
            with self.subTest(first_supervised=limit - first):
                self.assertEqual([reason for *_, reason in self.reasons(prepared.issues)], reasons)

    def test_a_short_row_without_supervised_tokens_is_reported(self):
        masked = EncodedRow(row_id="row-1", input_ids=(1, 2), labels=(IGNORED_LABEL,) * 2)
        with patch("modelforge.sft_preflight.encode_row", return_value=masked):
            prepared = prepare_split(StandInTokenizer(), RECIPE, 10, "train", [make_row(user(), assistant("Hi"))])
        self.assertEqual(self.reasons(prepared.issues), [("train", "row-1", "no_supervised_tokens")])
        self.assertEqual(prepared.rows, ())

    def test_unsupported_features_are_found_without_a_tokenizer(self):
        limited = RECIPE.model_copy(update={"supports_tools": False, "supports_system_role": False})
        system = {"role": "system", "content": PRIVATE}
        cases = (
            (make_row(user(), assistant("Hi")), []),
            (make_row(user(), assistant("Hi"), tools=[TOOL]), ["tools_unsupported"]),
            (make_row(user(), assistant(None, CALL)), ["tools_unsupported"]),
            (make_row(user(), assistant(None, CALL), tool(PRIVATE)), ["tools_unsupported"]),
            (make_row(system, user(), assistant("Hi")), ["system_role_unsupported"]),
            (make_row(system, user(), assistant("Hi"), tools=[TOOL]), ["tools_unsupported", "system_role_unsupported"]),
        )
        for row, expected in cases:
            with self.subTest(roles=[m.role for m in row.messages], tools=len(row.tools)):
                found = check_row_support(limited, "validation", row)
                self.assertEqual(self.reasons(found), [("validation", "row-1", reason) for reason in expected])
                self.assertEqual(check_row_support(RECIPE, "validation", row), ())
                tokenizer = StandInTokenizer()
                self.assertEqual(prepare_split(tokenizer, limited, 1000, "validation", [row]).issues, found)
                self.assertEqual(bool(tokenizer.renders), not expected)
