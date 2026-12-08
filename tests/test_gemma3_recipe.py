"""Offline checks for the Gemma 3 candidate and its pinned chat template."""

import json
import os
import shutil
import sys
import tempfile
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import SimpleNamespace
from unittest import SkipTest, TestCase
from unittest.mock import Mock, patch

from pydantic import ValidationError

from modelforge.chat_rendering import (
    IGNORED_LABEL, RecipeRefusedError, RenderError, check_chat_template, encode_row, render_chat,
)
from modelforge.sft_jobs import STAGE_FILE, load_training_setup
from modelforge.sft_preflight import prepare_split
from modelforge.training_contracts import ModelRecipe
from modelforge.unsloth_loading import load_tokenizer
from test_chat_rendering import CALL, RECIPE, RUNTIME, TOOL, assistant, make_row, tool, user


CANDIDATE = RUNTIME / "recipe_candidates" / "gemma-3-1b-it-4bit.json"
TEMPLATE = Path(__file__).with_name("fixtures") / "gemma-3-1b-it-chat-template.jinja"
METADATA = json.loads(CANDIDATE.read_bytes())
SYSTEM = {"role": "system", "content": "Answer briefly."}
PLAIN_PROMPT = "<bos><start_of_turn>user\nHello<end_of_turn>\n<start_of_turn>model\n"
FIRST_PROMPT = "<bos><start_of_turn>user\nAnswer briefly.\n\nFirst?<end_of_turn>\n<start_of_turn>model\n"
SECOND_TURN_PROMPT = "<start_of_turn>user\nSecond?<end_of_turn>\n<start_of_turn>model\n"
TURN_END = "<end_of_turn>\n"
TOKENIZER_DIR_ENV = "MODELFORGE_GEMMA3_TOKENIZER_DIR"
TRANSFORMERS_VERSION = "5.17.0"  # runtimes/unsloth/uv.lock

# Raw file digests from the archived candidate revision, independent of the caller's directory.
TOKENIZER_ASSET_DIGESTS = {
    "config.json": "91ad9db2500cf0bce892e8683170942999155dba2c460acb48eccbf05b2799e6",
    "tokenizer_config.json": "a622f3103725cffe1f19deed01e8675cea4443bc3eff27680f9484e5dc4acf7b",
    "tokenizer.json": "4667f2089529e8e7657cfb6d1c19910ae71ff5f28aa7ab2ff2763330affad795",
}

# Supply the remaining fields from a test recipe for calls into the shared renderer only.
RENDER_RECIPE = ModelRecipe.model_validate_json(json.dumps({**RECIPE.model_dump(mode="json"), **METADATA}))


def stage_tokenizer_assets(source: Path, destination: Path) -> None:
    for name, expected in TOKENIZER_ASSET_DIGESTS.items():
        try:
            data = (source / name).read_bytes()
        except OSError:
            raise AssertionError(f"Cannot read pinned Gemma asset {name}") from None
        actual = sha256(data).hexdigest()
        if actual != expected:
            raise AssertionError(f"SHA-256 mismatch for {name} (expected {expected}, got {actual})")
        (destination / name).write_bytes(data)


class Gemma3CandidateTests(TestCase):
    def test_candidate_pins_metadata_and_leaves_runtime_settings_open(self):
        self.assertEqual(METADATA["status"], "unverified")
        self.assertEqual(METADATA["base_model"], {
            "repo_id": "unsloth/gemma-3-1b-it-unsloth-bnb-4bit",
            "revision": "bfae90ad90f41a9be81bd68255d733bb80c97159",
        })
        self.assertEqual(METADATA["tokenizer_revision"], METADATA["base_model"]["revision"])
        self.assertEqual(METADATA["allowed_quantization"], ["4bit"])
        self.assertEqual(METADATA["chat_template_kwargs"], {})
        self.assertIs(METADATA["supports_system_role"], True)
        self.assertIs(METADATA["supports_tools"], False)
        check_chat_template(SimpleNamespace(chat_template=TEMPLATE.read_bytes().decode("utf-8")), RENDER_RECIPE)

        with self.assertRaises(ValidationError) as invalid:
            ModelRecipe.model_validate_json(CANDIDATE.read_bytes())
        self.assertEqual({error["loc"]: error["type"] for error in invalid.exception.errors()}, {
            (field,): "missing" for field in (
                "supports_packing", "lora_target_modules", "max_seq_length_limit", "runtime_id", "defaults",
            )
        })

    def test_candidate_is_outside_the_runtime_catalog(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = Path(folder)
            (runtime / ".venv/bin").mkdir(parents=True)
            (runtime / ".venv/bin/python").symlink_to(sys.executable)
            (runtime / STAGE_FILE).touch()
            (runtime / "uv.lock").touch()
            shutil.copytree(RUNTIME / "recipes", runtime / "recipes")
            (runtime / CANDIDATE.parent.name).mkdir()
            shutil.copy(CANDIDATE, runtime / CANDIDATE.parent.name)
            recipes = load_training_setup(runtime).recipes

        self.assertNotIn(METADATA["recipe_id"], recipes)
        self.assertEqual(recipes[RECIPE.recipe_id], RECIPE)

    def test_shared_renderer_forwards_roles_and_no_template_overrides_to_a_mock(self):
        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = "synthetic prompt"
        row = make_row(SYSTEM, user(), assistant("Hi"))

        self.assertEqual(render_chat(tokenizer, RENDER_RECIPE, row.messages[:-1], add_generation_prompt=True),
                         "synthetic prompt")
        tokenizer.apply_chat_template.assert_called_once_with(
            [SYSTEM, user()], tools=None, tokenize=False, add_generation_prompt=True,
        )

    def test_preflight_rejects_tool_definitions_and_calls_before_rendering(self):
        tokenizer = Mock()
        rows = (
            ("definition only", make_row(user(), assistant("Hi"), tools=[TOOL])),
            ("call with result", make_row(user(), assistant(None, CALL), tool("{}"), assistant("Done"))),
        )
        for case, row in rows:
            with self.subTest(case=case):
                prepared = prepare_split(tokenizer, RENDER_RECIPE, 100, "train", [row])
                self.assertEqual(prepared.rows, ())
                self.assertEqual([issue.row.reason for issue in prepared.issues], ["tools_unsupported"])
                tokenizer.apply_chat_template.assert_not_called()
                tokenizer.assert_not_called()


class Gemma3TemplateRenderTests(TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from jinja2.exceptions import TemplateError
            from jinja2.sandbox import ImmutableSandboxedEnvironment
        except ModuleNotFoundError as error:
            if error.name != "jinja2":
                raise
            raise SkipTest("Jinja2 is needed to render the pinned Gemma template offline") from None

        def raise_exception(message):
            raise TemplateError(message)

        source = TEMPLATE.read_bytes().decode("utf-8")
        environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        environment.globals["raise_exception"] = raise_exception
        compiled = environment.from_string(source)

        def apply_chat_template(messages, *, tokenize, **context):
            assert not tokenize
            return compiled.render(messages=messages, bos_token="<bos>", **context)

        cls.renderer = SimpleNamespace(chat_template=source, apply_chat_template=apply_chat_template)

    def test_plain_text_chat_uses_gemma_turn_markers(self):
        row = make_row(user("Hello"), assistant("  Hi  "))
        self.assertEqual(render_chat(self.renderer, RENDER_RECIPE, row.messages), PLAIN_PROMPT + "Hi" + TURN_END)

    def test_leading_system_is_folded_into_the_first_user_turn_and_prefixes_are_stable(self):
        row = make_row(SYSTEM, user("First?"), assistant("Yes."), user("Second?"), assistant("No."))
        full = render_chat(self.renderer, RENDER_RECIPE, row.messages)
        self.assertEqual(full, FIRST_PROMPT + "Yes." + TURN_END + SECOND_TURN_PROMPT + "No." + TURN_END)
        for index, reply in ((2, "Yes."), (4, "No.")):
            with self.subTest(index=index):
                prefix = render_chat(self.renderer, RENDER_RECIPE, row.messages[:index], add_generation_prompt=True)
                through = render_chat(self.renderer, RENDER_RECIPE, row.messages[:index + 1])
                self.assertTrue(prefix.endswith("<start_of_turn>model\n"))
                self.assertEqual(through, prefix + reply + TURN_END)
                self.assertTrue(full.startswith(through))

    def test_invalid_user_assistant_order_is_rejected(self):
        for messages in (
            (assistant("Hi"), user()),
            (user(), user("Again"), assistant("Hi")),
            (user(), assistant("Hi"), assistant("Again")),
            (user(), assistant("Hi"), SYSTEM),
        ):
            with self.subTest(roles=[message["role"] for message in messages]), self.assertRaises(RenderError) as error:
                render_chat(self.renderer, RENDER_RECIPE, make_row(*messages).messages)
            self.assertEqual(error.exception.reason, "template_error")

    def test_nonleading_system_in_a_non_user_slot_is_rendered_as_its_own_turn(self):
        row = make_row(user(), SYSTEM, user("Again"), assistant("Hi"))
        self.assertIn("<start_of_turn>system\nAnswer briefly.<end_of_turn>\n",
                      render_chat(self.renderer, RENDER_RECIPE, row.messages))

    def test_template_omits_tool_definitions_and_calls(self):
        with_tools = make_row(user(), assistant("Looking", CALL), tools=[TOOL])
        plain = make_row(user(), assistant("Looking"))
        self.assertEqual(render_chat(self.renderer, RENDER_RECIPE, with_tools.messages, with_tools.tools),
                         render_chat(self.renderer, RENDER_RECIPE, plain.messages))


class Gemma3TokenizerPreflightTests(TestCase):
    @classmethod
    def setUpClass(cls):
        source = os.environ.get(TOKENIZER_DIR_ENV)
        if source is None:
            raise SkipTest(f"set {TOKENIZER_DIR_ENV} to run the pinned Gemma tokenizer preflight")
        if not source:
            raise AssertionError(f"{TOKENIZER_DIR_ENV} must name the archived tokenizer directory")
        try:
            installed = version("transformers")
        except PackageNotFoundError:
            raise AssertionError(f"Gemma preflight requires Transformers {TRANSFORMERS_VERSION}") from None
        if installed != TRANSFORMERS_VERSION:
            raise AssertionError(f"Gemma preflight requires Transformers {TRANSFORMERS_VERSION}, found {installed}")

        folder = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        stage_tokenizer_assets(Path(source), folder)
        cls.enterClassContext(patch.dict(os.environ, {
            "HF_HUB_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "CUDA_VISIBLE_DEVICES": "",
        }))
        try:
            cls.tokenizer = load_tokenizer(folder, RENDER_RECIPE)
        except RecipeRefusedError:
            raise AssertionError(
                f"Loaded Gemma template must match SHA-256 {RENDER_RECIPE.chat_template_sha256}",
            ) from None
        except Exception:
            raise AssertionError("Transformers could not load the staged Gemma tokenizer offline") from None
        if not cls.tokenizer.is_fast:
            raise AssertionError("Gemma preflight requires a fast tokenizer for character offsets")

    def test_single_turn_masks_user_and_supervises_trimmed_reply(self):
        row = make_row(user("Hello"), assistant("  Hi  "))
        self.assert_encoded_turns(row, ((1, PLAIN_PROMPT, "Hi"),))

    def test_two_turns_mask_system_and_both_users(self):
        row = make_row(SYSTEM, user("First?"), assistant("Yes."), user("Second?"), assistant("No."))
        second_prompt = FIRST_PROMPT + "Yes." + TURN_END + SECOND_TURN_PROMPT
        self.assert_encoded_turns(row, ((2, FIRST_PROMPT, "Yes."), (4, second_prompt, "No.")))

    def assert_encoded_turns(self, row, turns):
        _, last_prompt, last_reply = turns[-1]
        full = last_prompt + last_reply + TURN_END
        self.assertTrue(render_chat(self.tokenizer, RENDER_RECIPE, row.messages) == full,
                        "full render differs from the pinned case")
        try:
            reference = self.tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
        except Exception:
            raise self.failureException("Could not tokenize the expected Gemma render with offsets") from None
        input_ids = tuple(reference["input_ids"])
        offsets = reference["offset_mapping"]
        self.assertEqual(len(offsets), len(input_ids), "one character offset span is required per token")
        self.assertTrue(all(0 <= start < end <= len(full) for start, end in offsets),
                        f"invalid character span among {len(offsets)} offsets")

        encoded = encode_row(self.tokenizer, RENDER_RECIPE, row)
        self.assertEqual(encoded.input_ids, input_ids, "encode_row IDs differ from direct tokenization")
        self.assertEqual(len(encoded.labels), len(input_ids), "one label is required per token")
        expected_labels = [IGNORED_LABEL] * len(input_ids)
        for index, expected_prompt, reply in turns:
            with self.subTest(assistant_message=index + 1):
                reply_span = reply + TURN_END
                expected_through = expected_prompt + reply_span
                prompt = render_chat(self.tokenizer, RENDER_RECIPE, row.messages[:index], add_generation_prompt=True)
                through = render_chat(self.tokenizer, RENDER_RECIPE, row.messages[:index + 1])
                self.assertTrue(prompt == expected_prompt, "generation prompt differs from the pinned prefix")
                self.assertTrue(through == expected_through and full.startswith(expected_through),
                                "completed assistant turn differs from the pinned prefix")

                start, end = len(expected_prompt), len(expected_through)
                positions = [position for position, (left, right) in enumerate(offsets) if left < end and start < right]
                self.assertTrue(positions, "no tokens overlap the assistant reply and turn end")
                self.assertEqual((offsets[positions[0]][0], offsets[positions[-1]][1]), (start, end),
                                 "token offsets must reach both boundaries of the assistant reply span")
                for position in positions:
                    left, right = offsets[position]
                    self.assertTrue(start <= left < right <= end, "token crosses the assistant reply boundary")
                    expected_labels[position] = input_ids[position]
                supervised_ids = [encoded.labels[position] for position in positions]
                self.assertEqual(supervised_ids, [input_ids[position] for position in positions],
                                 f"wrong supervised IDs for the {len(positions)} tokens in this reply")
                try:
                    decoded = self.tokenizer.decode(supervised_ids)
                except Exception:
                    raise self.failureException("Could not decode the supervised Gemma IDs") from None
                self.assertTrue(decoded == reply_span,
                                f"{len(supervised_ids)} supervised IDs must decode to the reply and turn end")

        self.assertEqual(encoded.labels, tuple(expected_labels), "every token outside the reply spans must be masked")
        self.assert_special_tokens(encoded, len(turns))
        self.assertEqual(encode_row(self.tokenizer, RENDER_RECIPE, row), encoded, "repeated encoding differs")

    def assert_special_tokens(self, encoded, replies):
        self.assertEqual((self.tokenizer.bos_token_id, self.tokenizer.pad_token_id, self.tokenizer.eos_token_id),
                         (2, 0, 106), "unexpected BOS, PAD, or EOS ID")
        self.assertEqual(encoded.input_ids[:1], (2,), "BOS must lead the row")
        self.assertEqual(encoded.input_ids.count(2), 1, "BOS must appear once")
        self.assertEqual(encoded.labels[0], IGNORED_LABEL, "BOS must be masked")
        self.assertNotIn(0, encoded.input_ids, "unpadded rows must exclude PAD")
        pairs = tuple(zip(encoded.input_ids, encoded.labels, strict=True))
        self.assertEqual([label for token, label in pairs if token == 105], [IGNORED_LABEL] * (2 * replies),
                         "each turn must have one masked start marker (105)")
        self.assertEqual([label for token, label in pairs if token == 106], [IGNORED_LABEL, 106] * replies,
                         "turn ends (106) must be masked for users and supervised for assistants")
