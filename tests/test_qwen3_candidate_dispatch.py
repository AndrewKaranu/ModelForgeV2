"""Preflight and trainer row preparation both select the pinned Qwen3 encoder explicitly.

The stand-in tokenizer has the pinned template's layout, so the digests are patched to its own.
The real tokenizer and the real digests are exercised by the opt-in probe and a real GPU job.
"""

import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from fake_stage import load_stage
from test_chat_rendering import CALL, RECIPE, TOOL, StandInTokenizer, assistant, make_row, tool, user
from test_qwen3_mask_encoder import PIN, QWEN, FakeTokenizer, supervised_runs

from modelforge import sft_preflight
from modelforge.chat_rendering import IGNORED_LABEL, RecipeRefusedError, encode_row
from modelforge.qwen3_mask_encoder import PINNED_QWEN3_TEMPLATE, encode_qwen3_full_render_row
from modelforge.sft_preflight import pinned_candidate_encoder, prepare_split
from modelforge.training_contracts import ModelRecipe

PRIVATE = "PRIVATE-ROW-TEXT"


def rows():
    return [
        make_row(user("q"), assistant("a"), user("r"), assistant("b"), row_id="multi"),
        make_row({"role": "system", "content": "SYS"}, user("q"), assistant(None, CALL), tool('{"v":1}'),
                 assistant("Done."), tools=[TOOL], row_id="tools"),
    ]


def changed(**update):
    return ModelRecipe.model_validate_json(json.dumps({**QWEN.model_dump(mode="json"), **update}))


class PinnedCandidateSelectionTests(TestCase):
    def setUp(self):
        self.enterContext(patch.object(sft_preflight, "PINNED_QWEN3_TEMPLATE", PIN))

    def test_the_real_pin_is_the_default_and_other_recipes_use_the_ordinary_path(self):
        self.assertIs(sft_preflight.PINNED_QWEN3_TEMPLATE, PIN)  # patched here only
        with patch.object(sft_preflight, "PINNED_QWEN3_TEMPLATE", PINNED_QWEN3_TEMPLATE):
            recipe = changed(chat_template_sha256=PINNED_QWEN3_TEMPLATE.original_sha256)
            self.assertIsNotNone(pinned_candidate_encoder(recipe))
        self.assertIsNone(pinned_candidate_encoder(RECIPE))

    def test_selection_refuses_every_unsupported_qwen3_pin_without_falling_back(self):
        base = QWEN.base_model
        cases = {
            "version": {"recipe_version": 2},
            "kwargs": {"chat_template_kwargs": {}},
            "thinking": {"chat_template_kwargs": {"enable_thinking": True}},
            "tokenizer revision": {"tokenizer_revision": "0" * 40},
            "revision": {"base_model": base.model_copy(update={"revision": "0" * 40}).model_dump()},
            "template": {"chat_template_sha256": "0" * 64},
            # Same repository and revision under another id must not use the ordinary encoder either.
            "other id": {"recipe_id": "qwen3-other"},
            "other repo": {"base_model": base.model_copy(update={"repo_id": "example/other"}).model_dump()},
        }
        for label, update in cases.items():
            with self.subTest(label=label), patch.object(sft_preflight, "encode_row") as ordinary:
                with self.assertRaises(RecipeRefusedError):
                    pinned_candidate_encoder(changed(**update))
                ordinary.assert_not_called()

    def test_a_refused_pin_stops_prepare_split_even_without_rows(self):
        with patch.object(sft_preflight, "encode_row") as ordinary:
            with self.assertRaises(RecipeRefusedError):
                prepare_split(FakeTokenizer(), changed(recipe_version=2), 1000, "train", [])
            ordinary.assert_not_called()

    def test_other_recipes_never_reach_the_qwen3_encoder(self):
        with patch.object(sft_preflight, "encode_qwen3_full_render_row") as qwen:
            prepared = prepare_split(StandInTokenizer(), RECIPE, 1000, "train", [make_row(user(), assistant("Hi"))])
        qwen.assert_not_called()
        self.assertEqual(prepared.issues, ())
        self.assertEqual(prepared.rows[0], encode_row(StandInTokenizer(), RECIPE, make_row(user(), assistant("Hi"))))


class PreflightAndTrainerSeeTheSameMasksTests(TestCase):
    def setUp(self):
        self.enterContext(patch.object(sft_preflight, "PINNED_QWEN3_TEMPLATE", PIN))
        self.stage = load_stage()
        self.tokenizer = FakeTokenizer()

    def spec(self, recipe=QWEN, validation=()):
        return SimpleNamespace(
            train=("train",), validation=validation,
            config=SimpleNamespace(recipe=recipe, settings=SimpleNamespace(max_seq_length=1000)),
        )

    def test_prepare_split_uses_the_pinned_encoder_for_multi_turn_and_tool_rows(self):
        prepared = prepare_split(self.tokenizer, QWEN, 1000, "train", rows())
        self.assertEqual(prepared.issues, ())
        self.assertEqual(
            prepared.rows,
            tuple(encode_qwen3_full_render_row(self.tokenizer, QWEN, row, pin=PIN) for row in rows()),
        )
        self.assertEqual(supervised_runs(prepared.rows[0], self.tokenizer), ["a<|im_end|>\n", "b<|im_end|>\n"])
        self.assertTrue(all(label == IGNORED_LABEL or label == token for token, label in
                            zip(prepared.rows[1].input_ids, prepared.rows[1].labels)))

    def test_the_trainer_stage_prepares_exactly_what_preflight_checks(self):
        spec = self.spec(validation=("validation",))
        with patch.object(self.stage, "read_rows", side_effect=lambda folder, files: rows()):
            encoded, issues = self.stage.encode_datasets(None, spec, self.tokenizer)
        self.assertEqual(issues, ())
        expected = prepare_split(self.tokenizer, QWEN, 1000, "train", rows()).rows
        self.assertEqual(encoded["train"], expected)
        self.assertEqual(encoded["validation"], expected)
        # Training repeats the same call after preflight, so a second pass is identical.
        with patch.object(self.stage, "read_rows", side_effect=lambda folder, files: rows()):
            self.assertEqual(self.stage.encode_datasets(None, spec, self.tokenizer)[0], encoded)

    def test_the_trainer_stage_refuses_an_unsupported_pin_instead_of_encoding(self):
        with patch.object(self.stage, "read_rows", return_value=rows()), \
                patch.object(sft_preflight, "encode_row") as ordinary:
            with self.assertRaises(RecipeRefusedError):
                self.stage.encode_datasets(None, self.spec(changed(recipe_version=2)), self.tokenizer)
        ordinary.assert_not_called()

    def test_a_tokenizer_with_another_template_is_refused_by_both_phases(self):
        other = FakeTokenizer("different")
        with self.assertRaises(RecipeRefusedError):
            prepare_split(other, QWEN, 1000, "train", rows())
        with patch.object(self.stage, "read_rows", return_value=rows()), self.assertRaises(RecipeRefusedError):
            self.stage.encode_datasets(None, self.spec(), other)

    def test_the_prompt_check_uses_the_same_encoder_and_agrees_with_inference(self):
        record = self.stage.trained_prompt(self.tokenizer, QWEN)
        served = self.stage.served_prompt(self.tokenizer, QWEN)
        self.assertEqual(self.tokenizer.decode(record["input_ids"]), served)
        self.assertEqual(record, self.stage.prompt_record(served, self.tokenizer(served)["input_ids"]))

    def test_the_prompt_check_refuses_an_unsupported_pin(self):
        with patch.object(self.stage, "encode_row") as ordinary:
            with self.assertRaises(RecipeRefusedError):
                self.stage.trained_prompt(self.tokenizer, changed(recipe_version=2))
        ordinary.assert_not_called()
