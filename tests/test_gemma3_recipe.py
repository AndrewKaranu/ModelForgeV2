"""Offline checks for the Gemma 3 candidate and its pinned chat template."""

import json
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import SkipTest, TestCase
from unittest.mock import Mock

from pydantic import ValidationError

from modelforge.chat_rendering import RenderError, check_chat_template, render_chat
from modelforge.sft_jobs import STAGE_FILE, load_training_setup
from modelforge.sft_preflight import prepare_split
from modelforge.training_contracts import ModelRecipe
from test_chat_rendering import CALL, RECIPE, RUNTIME, TOOL, assistant, make_row, tool, user


CANDIDATE = RUNTIME / "recipe_candidates" / "gemma-3-1b-it-4bit.json"
TEMPLATE = Path(__file__).with_name("fixtures") / "gemma-3-1b-it-chat-template.jinja"
METADATA = json.loads(CANDIDATE.read_bytes())
SYSTEM = {"role": "system", "content": "Answer briefly."}

# Supply the remaining fields from a test recipe for calls into the shared renderer only.
RENDER_RECIPE = ModelRecipe.model_validate_json(json.dumps({**RECIPE.model_dump(mode="json"), **METADATA}))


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
            make_row(user(), assistant("Hi"), tools=[TOOL]),
            make_row(user(), assistant(None, CALL), tool("{}"), assistant("Done")),
        )
        for row in rows:
            with self.subTest(tools=len(row.tools)):
                prepared = prepare_split(tokenizer, RENDER_RECIPE, 100, "train", [row])
                self.assertEqual(prepared.rows, ())
                self.assertEqual([issue.row.reason for issue in prepared.issues], ["tools_unsupported"])
        tokenizer.apply_chat_template.assert_not_called()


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
        self.assertEqual(render_chat(self.renderer, RENDER_RECIPE, row.messages),
                         "<bos><start_of_turn>user\nHello<end_of_turn>\n<start_of_turn>model\nHi<end_of_turn>\n")

    def test_leading_system_is_folded_into_the_first_user_turn_and_prefixes_are_stable(self):
        row = make_row(SYSTEM, user("First?"), assistant("Yes."), user("Second?"), assistant("No."))
        full = render_chat(self.renderer, RENDER_RECIPE, row.messages)
        self.assertEqual(full, "<bos><start_of_turn>user\nAnswer briefly.\n\nFirst?<end_of_turn>\n"
                         "<start_of_turn>model\nYes.<end_of_turn>\n<start_of_turn>user\nSecond?<end_of_turn>\n"
                         "<start_of_turn>model\nNo.<end_of_turn>\n")
        for index, reply in ((2, "Yes."), (4, "No.")):
            with self.subTest(index=index):
                prefix = render_chat(self.renderer, RENDER_RECIPE, row.messages[:index], add_generation_prompt=True)
                through = render_chat(self.renderer, RENDER_RECIPE, row.messages[:index + 1])
                self.assertTrue(prefix.endswith("<start_of_turn>model\n"))
                self.assertEqual(through, prefix + reply + "<end_of_turn>\n")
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
