"""Offline contract checks for the Qwen3 candidate metadata."""

import json
import shutil
import sys
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock

from pydantic import ValidationError

from modelforge.chat_rendering import prompt_sha256, render_chat
from modelforge.sft_jobs import STAGE_FILE, load_training_setup
from modelforge.training_contracts import ModelRecipe
from test_chat_rendering import CALL, RECIPE, RUNTIME, TOOL, assistant, make_row, tool, user


CANDIDATE = RUNTIME / "recipe_candidates" / "qwen3-1.7b-4bit.json"


class Qwen3CandidateTests(TestCase):
    def setUp(self):
        self.metadata = json.loads(CANDIDATE.read_bytes())

    def test_candidate_records_known_fields_but_requires_a_template_digest(self):
        self.assertEqual(self.metadata["status"], "unverified")
        self.assertEqual(self.metadata["base_model"], {
            "repo_id": "unsloth/Qwen3-1.7B-unsloth-bnb-4bit",
            "revision": "a972f4304f86a0a705d35b378d7a7675d58063a7",
        })
        self.assertEqual(self.metadata["tokenizer_revision"], self.metadata["base_model"]["revision"])
        self.assertEqual(self.metadata["allowed_quantization"], ["4bit"])
        with self.assertRaises(ValidationError) as invalid:
            ModelRecipe.model_validate_json(CANDIDATE.read_bytes())
        errors = {error["loc"]: error["type"] for error in invalid.exception.errors()}
        self.assertEqual(errors.get(("chat_template_sha256",)), "missing")
        self.assertEqual(set(errors.values()), {"missing"})

    def test_shared_renderer_passes_the_candidate_kwarg_and_tool_payload(self):
        # Fill the missing fields from an existing test recipe only for this stand-in.
        # This checks ModelForge's inputs to a tokenizer, independent of upstream rendering.
        tokenizer = Mock(chat_template="synthetic tokenizer template")
        tokenizer.apply_chat_template.return_value = "synthetic prompt"
        recipe = ModelRecipe.model_validate_json(json.dumps({
            **RECIPE.model_dump(mode="json"),
            **self.metadata,
            "chat_template_sha256": prompt_sha256(tokenizer.chat_template),
        }))
        system = {"role": "system", "content": "Answer briefly."}
        result_text = '{"ok":true}'
        row = make_row(system, user(), assistant(None, CALL), tool(result_text), assistant("Done"), tools=[TOOL])
        prompt = render_chat(tokenizer, recipe, row.messages[:-1], row.tools, add_generation_prompt=True)
        self.assertEqual(prompt, "synthetic prompt")
        expected_messages = [
            system, user(),
            {"role": "assistant", "content": "", "tool_calls": [{
                "type": "function", "id": CALL["id"],
                "function": {"name": CALL["name"], "arguments": CALL["arguments"]},
            }]},
            {"role": "tool", "tool_call_id": CALL["id"], "content": result_text},
        ]
        tokenizer.apply_chat_template.assert_called_once_with(
            expected_messages, tools=[{"type": "function", "function": TOOL}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        self.assertIs(tokenizer.apply_chat_template.call_args.kwargs["enable_thinking"], False)

    def test_runtime_catalog_loads_llama_with_the_candidate_present(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = Path(folder)
            (runtime / ".venv/bin").mkdir(parents=True)
            (runtime / ".venv/bin/python").symlink_to(sys.executable)
            (runtime / STAGE_FILE).touch()
            (runtime / "uv.lock").touch()
            shutil.copytree(RUNTIME / "recipes", runtime / "recipes")
            shutil.copytree(CANDIDATE.parent, runtime / CANDIDATE.parent.name)

            recipes = load_training_setup(runtime).recipes

        self.assertNotIn(self.metadata["recipe_id"], recipes)
        self.assertEqual(recipes[RECIPE.recipe_id], RECIPE)
