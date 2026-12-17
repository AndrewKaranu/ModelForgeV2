"""Local recipe lifecycle, exact token fallback, and browser safety without a live GPU."""

import json
import os
import sys
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from fastapi.testclient import TestClient

from modelforge.api import create_app
from modelforge.chat_rendering import IGNORED_LABEL, encode_row
from modelforge.eval_scoring import case_from_row, parse_qwen_tool_calls, score_case
from modelforge.local_recipe_api import BrowserLocalRecipes
from modelforge.local_attempt_host import LocalAttemptHost
from modelforge.local_recipes import (
    LocalRecipeError, LocalRecipeRecord, _draft, _gpu_inventory_sha256, _read, _save, _smoke, _smoke_rows, _tool_row,
    add_recipe, load_recipe_catalog, runtime_id, verify_recipe,
)
from modelforge.sft_jobs import TrainingSetup, load_training_setup
from modelforge.sft_preflight import prepare_split
from modelforge.training_contracts import RuntimeFingerprint
from modelforge.worker_preflight import STAGE_FILE, TRAINER_SOURCES, trainer_sha256, worker_sha256
from test_chat_rendering import CALL, RECIPE, TOOL, StandInTokenizer, assistant, faithful, make_row, tool, user


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtimes" / "unsloth"
CANDIDATE = RECIPE.model_copy(update={"recipe_id": "local-hf-" + "b" * 24, "status": "unverified"})


def rewritten_history(messages, tools, args):
    # A common template policy: format earlier replies differently when adding another user turn.
    messages = [{**message, "content": "Prior: " + message["content"]}
                if message["role"] == "assistant" and index < len(messages) - 1 else message
                for index, message in enumerate(messages)]
    return faithful(messages, tools, args)


class FallbackTests(TestCase):
    row = make_row(user("First"), assistant("Answer one"), user("Followup"), assistant("Answer two"))

    def test_keeps_fast_path_and_supervises_exact_reply_suffix_on_fallback(self):
        tokenizer = StandInTokenizer()
        normal = prepare_split(tokenizer, RECIPE, 1024, "validation", [self.row])
        self.assertEqual(normal.rows, (encode_row(tokenizer, RECIPE, self.row),))
        tokenizer = StandInTokenizer(rewritten_history)
        fallback = prepare_split(tokenizer, RECIPE, 1024, "validation", [self.row])
        self.assertEqual(fallback.issues, ())
        self.assertEqual([row.row_id for row in fallback.rows], [self.row.row_id] * 2)
        supervised = [tokenizer.decode([token for token, label in zip(row.input_ids, row.labels)
                                        if label != IGNORED_LABEL]) for row in fallback.rows]
        self.assertEqual(supervised, ["Answer one<|end|>", "Answer two<|end|>"])
        self.assertIn("Prior: Answer one", tokenizer.decode(fallback.rows[1].input_ids))
        self.assertEqual([issue.row.split for issue in
                          prepare_split(tokenizer, RECIPE, 2, "validation", [self.row]).issues],
                         ["validation"] * 3)

    def test_missing_history_is_refused_even_when_words_appear_elsewhere(self):
        def drops_prior_text(messages, tools, args):
            if len(messages) > 2:
                messages = [{**m, "content": ""} if i == 1 else m for i, m in enumerate(messages)]
            return faithful(messages, tools, args)

        row = make_row(user("First"), assistant("Answer one"), user("I saw Answer one"), assistant("Answer two"))
        result = prepare_split(StandInTokenizer(drops_prior_text), RECIPE, 1024, "train", [row])
        self.assertEqual(result.rows, ())
        self.assertEqual(result.issues[0].row.reason, "content_not_rendered")

    def test_history_must_keep_tool_calls_as_well_as_their_results(self):
        lookup = {**CALL, "arguments": {"id": 7, "city": "Montréal"}}
        row = make_row(user("lookup"), assistant(None, lookup), tool("Got 7"), assistant("Done"), tools=[TOOL])

        def history(messages, tools, args, *, omit):
            messages = [dict(m) for m in messages]
            if len(messages) > 2:
                earlier = messages[1]
                if omit == "call":
                    earlier.pop("tool_calls")
                elif omit in ("arguments", "one_argument"):
                    earlier["tool_calls"] = [
                        {**c, "function": {**c["function"], "arguments": {
                            k: v for k, v in c["function"]["arguments"].items()
                            if omit == "one_argument" and k != "city"
                        }}} for c in earlier["tool_calls"]
                    ]
                earlier["content"] = "Earlier:"
            return faithful(messages, tools, args)

        faithful_history = StandInTokenizer(lambda *args: history(*args, omit=None))
        kept = prepare_split(faithful_history, RECIPE, 1024, "train", [row])
        self.assertEqual(kept.issues, ())
        self.assertEqual(len(kept.rows), 2)
        for omit in ("call", "arguments", "one_argument"):
            with self.subTest(omit=omit):
                found = prepare_split(StandInTokenizer(lambda *args: history(*args, omit=omit)), RECIPE, 1024, "train", [row])
                self.assertEqual(found.rows, ())
                self.assertEqual(found.issues[0].row.reason, "content_not_rendered")

    def test_rejects_a_token_crossing_prompt_reply_boundary(self):
        class CrossingTokenizer(StandInTokenizer):
            def __call__(self, text, **kwargs):
                result = super().__call__(text, **kwargs)
                if "Answer one" in text:
                    boundary = text.index("Answer one")
                    result["offset_mapping"] = [(start - 1 if start == boundary else start, end)
                                                for start, end in result["offset_mapping"]]
                return result

        found = prepare_split(CrossingTokenizer(rewritten_history), RECIPE, 1024, "train", [self.row])
        self.assertEqual(found.rows, ())
        self.assertEqual(found.issues[0].row.reason, "span_mismatch")

    @skipUnless(os.environ.get("MODELFORGE_QWEN3_TOKENIZER_DIR"), "Exact pinned tokenizer assets not selected")
    def test_real_qwen_prefix_and_tool_format(self):
        from transformers import AutoTokenizer
        folder = Path(os.environ["MODELFORGE_QWEN3_TOKENIZER_DIR"])
        tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False, token=False)
        recipe = _draft("unsloth/Qwen3-1.7B-bnb-4bit", "a972f430f8411119a0b9f7ac922e98eddc382c75", folder, RUNTIME)
        self.assertEqual(recipe.tool_format, "qwen_json")
        for row, truth in (
            (self.row, ["Answer one<|im_end|>\n", "Answer two<|im_end|>\n"]),
            (make_row(user("Q1"), assistant("\nHello"), user("Q2"), assistant("Nairobi café 🌱")),
             ["Hello<|im_end|>\n", "Nairobi café 🌱<|im_end|>\n"]),
        ):
            found = prepare_split(tokenizer, recipe, 1024, "train", [row])
            self.assertEqual(found.issues, ())
            self.assertEqual([tokenizer.decode([t for t in result.labels if t != IGNORED_LABEL])
                              for result in found.rows], truth)
        self.assertEqual(len(_smoke_rows(recipe).splitlines()), 4)

    def test_qwen_parser_is_strict_and_opted_in(self):
        raw = '<tool_call>{"name":"mf_probe_lookup","arguments":{"item":583}}</tool_call>'
        self.assertIsNone(parse_qwen_tool_calls(raw + " explanation"))
        self.assertIsNone(parse_qwen_tool_calls(raw.replace('583', '583,"item":614')))
        self.assertIsNone(parse_qwen_tool_calls(raw.removesuffix("</tool_call>")))
        self.assertEqual(len(parse_qwen_tool_calls(raw + "\n" + raw)), 2)
        arguments = {"item": 'literal </tool_call> then <tool_call> with a quote: "'}
        embedded = "<tool_call> " + json.dumps({"name": "mf_probe_lookup", "arguments": arguments}) + " </tool_call>"
        self.assertEqual(parse_qwen_tool_calls(embedded + raw), [
            ("mf_probe_lookup", arguments), ("mf_probe_lookup", {"item": 583}),
        ])
        self.assertIsNone(parse_qwen_tool_calls(embedded.replace(' </tool_call>', ' {} </tool_call>')))
        self.assertIsNone(parse_qwen_tool_calls(raw.replace("583", "1e999")))
        case = case_from_row(_tool_row())
        result = score_case(case, raw, chat_template_sha256="3" * 64, tool_format="qwen_json",
                            prompt_sha256="2" * 64, prompt_tokens=5, output_tokens=10, finish="stop")
        self.assertTrue(result.correct)


class CatalogTests(TestCase):
    def setUp(self):
        self.temp = Path(self.enterContext(TemporaryDirectory()))
        self.runtime = self.temp / "runtime"
        for folder in ("recipes", ".venv/bin"):
            (self.runtime / folder).mkdir(parents=True)
        (self.runtime / ".venv/bin/python").touch()
        (self.runtime / "sft_stage.py").touch()
        (self.runtime / "uv.lock").write_text((RUNTIME / "uv.lock").read_text())
        (self.runtime / "recipes/good.json").write_text(RECIPE.model_dump_json())
        self.data = self.temp / "data"
        self.data.mkdir()
        self.machine = self.enterContext(patch("modelforge.local_recipes.machine_sha256", return_value="c" * 64))
        self.inventory = self.enterContext(patch("modelforge.local_recipes._gpu_inventory_sha256", return_value="d" * 64))
        self.trainer = trainer_sha256((*TRAINER_SOURCES, self.runtime / STAGE_FILE))

    def test_valid_recipes_survive_broken_peers(self):
        (self.runtime / "recipes/broken.json").write_text("{}")
        recipes, warnings = load_recipe_catalog(self.runtime, self.data)
        self.assertEqual(tuple(recipes), (RECIPE.recipe_id,))
        self.assertIn("broken.json", warnings[0])
        self.assertIn(RECIPE.recipe_id, load_training_setup(self.runtime, data_dir=self.data).recipes)

    def test_verification_binds_machine_and_runtime_and_needs_smoke(self):
        candidate = CANDIDATE.model_copy(update={"runtime_id": runtime_id(self.runtime)})
        _save(self.data, LocalRecipeRecord(recipe=candidate), replace=False)
        measured = RuntimeFingerprint(runtime_id=candidate.runtime_id,
                                      packages={"torch": "fake", "modelforge_trainer": self.trainer}, gpu_name="test")
        with (patch("modelforge.local_recipes.check_host", return_value=()),
              patch("modelforge.local_recipes.download_local_snapshot") as download,
              patch("modelforge.local_recipes._smoke", side_effect=LocalRecipeError("test failed"))):
            with self.assertRaisesRegex(LocalRecipeError, "test failed"):
                verify_recipe(candidate.recipe_id, self.runtime, self.data)
            self.assertIsNone(download.call_args.kwargs["hf_token"])
        self.assertEqual(load_recipe_catalog(self.runtime, self.data)[0][candidate.recipe_id].status, "unverified")
        with (patch("modelforge.local_recipes.check_host", return_value=()),
              patch("modelforge.local_recipes.download_local_snapshot"),
              patch("modelforge.local_recipes._smoke") as smoke):
            smoke.return_value.runtime = measured
            verified = verify_recipe(candidate.recipe_id, self.runtime, self.data)
        self.assertEqual(verified.local_worker_sha256, worker_sha256(measured, machine=self.machine.return_value))
        status = lambda: load_recipe_catalog(self.runtime, self.data)[0][candidate.recipe_id].status
        self.assertEqual(status(), "verified")
        for changed in (self.machine, self.inventory):
            previous = changed.return_value
            changed.return_value = "different"
            self.assertEqual(status(), "unverified")
            changed.return_value = previous
        with (patch("modelforge.local_recipes._metadata", return_value=("a" * 40, self.temp)),
              patch("modelforge.local_recipes._draft", return_value=candidate)):
            self.inventory.return_value = "other-gpu"
            self.assertEqual(add_recipe("owner/model", self.runtime, self.data).status, "unverified")
            self.inventory.return_value = "d" * 64
            self.assertEqual(add_recipe("owner/model", self.runtime, self.data).status, "verified")
        self.machine.side_effect = RuntimeError("Machine ID unavailable")
        self.assertEqual(status(), "unverified")
        self.machine.side_effect = None
        lockfile = self.runtime / "uv.lock"
        lock = lockfile.read_bytes()
        lockfile.write_bytes(lock + b"\n")
        self.assertEqual(status(), "unverified")
        lockfile.write_bytes(lock)
        stage = self.runtime / STAGE_FILE
        stage.write_text("# changed trainer")
        self.assertEqual(status(), "unverified")
        stage.write_bytes(b"")
        self.assertEqual(status(), "verified")
        with patch("modelforge.local_recipes.check_host", side_effect=LocalRecipeError("failed retest")):
            with self.assertRaisesRegex(LocalRecipeError, "failed retest"):
                verify_recipe(candidate.recipe_id, self.runtime, self.data)
        self.assertEqual(status(), "unverified")
        saved = _read(self.data, candidate.recipe_id)
        self.assertIsNone(saved.recipe.local_worker_sha256)
        self.assertIsNone(saved.runtime)
        self.assertIsNone(saved.tested_at)

    def test_verification_never_promotes_if_the_gpu_changes_during_smoke(self):
        candidate = CANDIDATE.model_copy(update={"runtime_id": runtime_id(self.runtime)})
        _save(self.data, LocalRecipeRecord(recipe=candidate), replace=False)
        self.inventory.side_effect = ("d" * 64, "e" * 64)
        with (patch("modelforge.local_recipes.check_host", return_value=()),
              patch("modelforge.local_recipes.download_local_snapshot"),
              patch("modelforge.local_recipes._smoke")):
            with self.assertRaisesRegex(LocalRecipeError, "changed during"):
                verify_recipe(candidate.recipe_id, self.runtime, self.data)
        self.assertIsNone(_read(self.data, candidate.recipe_id).runtime)

    def test_inventory_detects_gpu_driver_visibility_and_fails_closed_without_uuid(self):
        gpu_a = b"GPU-12345678-1234-abcd-abcd-000000000001"
        gpu_b = gpu_a[:-1] + b"2"
        # The directly imported function is real; its subprocess and environment are synthetic.
        with (patch("modelforge.local_recipes._nvidia_smi", return_value="/mock/nvidia-smi"),
              patch("modelforge.local_recipes.worker_environment", return_value={}) as env,
              patch("modelforge.local_recipes.subprocess.run") as run):
            def read(gpu=gpu_a, driver=b"610.88"):
                run.return_value = CompletedProcess([], 0, stdout=gpu + b", " + driver + b"\n", stderr=b"")
                return _gpu_inventory_sha256()
            first = read()
            self.assertNotEqual(first, read(gpu=gpu_b))
            self.assertNotEqual(first, read(driver=b"610.89"))
            env.return_value = {"CUDA_VISIBLE_DEVICES": "1"}
            self.assertNotEqual(first, read())
            with self.assertRaises(LocalRecipeError):
                read(gpu=b"[Not Supported]")

    @skipUnless(os.name == "posix", "the training supervisor needs POSIX process groups")
    def test_smoke_uses_the_supervisor_and_waits_for_clean_reload(self):
        control = self.temp / "control"
        control.mkdir()
        (control / "plan.json").write_text("{}")
        scratch = self.temp / "scratch"
        scratch.mkdir()
        command = (sys.executable, sys.executable, str(ROOT / "tests/sft_stage.py"), str(control))

        def host(root, args):
            self.assertIn(str(self.runtime / "sft_stage.py"), args)
            return LocalAttemptHost(root, command)

        with (patch("modelforge.local_recipes.LocalAttemptHost", side_effect=host),
              patch.dict(os.environ, {"XDG_STATE_HOME": str(self.temp / "state")})):
            # The actual supervisor checks the stage results and publishes the manifest.
            result = _smoke(CANDIDATE, self.runtime, scratch, 15)
            self.assertEqual(result.metrics.global_steps, 3)
            self.assertTrue(result.verification.passed)
            prior = [json.loads(line) for line in (control / "stages.jsonl").read_text().splitlines()]
            self.assertEqual([item["stage"] for item in prior], ["preflight", "train", "verify"])
            self.assertEqual(len({item["pid"] for item in prior}), 3)
            (control / "plan.json").write_text('{"verify":{"exit":1}}')
            with self.assertRaisesRegex(LocalRecipeError, "verify process stopped unexpectedly"):
                _smoke(CANDIDATE, self.runtime, scratch, 15)

    def test_browser_passes_only_public_model_inputs(self):
        setup = TrainingSetup(command=("/python", "unused"), recipes={}, runtime_dir=self.runtime)
        service = BrowserLocalRecipes(setup, self.data)
        client = TestClient(create_app(local_recipes=service), base_url="http://localhost")
        with (patch.dict(os.environ, {"HF_TOKEN": "private-key", "HF_TOKEN_PATH": "/tmp/private"}),
              patch("modelforge.local_recipe_api.subprocess.run") as spawn):
            spawn.return_value.returncode = 0
            spawn.return_value.stdout = f"{CANDIDATE.recipe_id}: untested (owner/model@{'a' * 40})\n"
            good = client.post("/api/local-recipes", json={"model_id": "owner/model"})
            self.assertEqual(good.status_code, 201)
            self.assertEqual(good.json()["status"], "untested")
            self.assertNotIn("HF_TOKEN", spawn.call_args.kwargs["env"])
            self.assertNotIn("--use-hf-token", spawn.call_args.args[0])
            self.assertEqual(client.post("/api/local-recipes", json={"model_id": "https://host/path"}).status_code, 422)
            self.assertEqual(client.post("/api/local-recipes", json={"model_id": "owner/model"},
                                         headers={"Origin": "https://example.com"}).status_code, 403)
            spawn.assert_called_once()
