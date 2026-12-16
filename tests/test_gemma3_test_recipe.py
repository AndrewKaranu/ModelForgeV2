"""CPU-only checks for the complete test-only Gemma 3 recipe and its recorded GPU evidence."""

import importlib.util
import json
import re
import shutil
import sys
import tempfile
from hashlib import sha256
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock

from pydantic import ValidationError

from modelforge.dataset_contracts import ArtifactRef
from modelforge.evaluation_contracts import SCORER_VERSION, EvalProtocol
from modelforge.sft_jobs import STAGE_FILE, load_training_setup
from modelforge.sft_preflight import check_row_support, prepare_split
from modelforge.training_contracts import (
    DatasetVersionRef,
    ModelRecipe,
    SftConfigError,
    finalize_precision,
    parse_sft_request,
    resolve_sft_request,
)
from test_chat_rendering import CALL, TOOL, assistant, make_row, tool, user
import test_gemma3_recipe as recipe_tests

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtimes" / "unsloth"
CANDIDATE = RUNTIME / "recipe_candidates" / "gemma-3-1b-it-4bit.json"
RECIPE_FILE = ROOT / "tests" / "fixtures" / "gemma3-isolated-browser" / "recipes" / "gemma-3-1b-it-4bit.json"
TEMPLATE = ROOT / "tests" / "fixtures" / "gemma-3-1b-it-chat-template.jinja"
GPU_TRIAL = ROOT / "docs" / "tasks" / "mf-003b-gemma3-gpu-trial.md"
QUALITY_FOLLOWUP = ROOT / "docs" / "tasks" / "mf-003b-gemma3-quality-followup.md"
EXPANDED_PROTOCOL_SHA256 = "92fecb67b547e68e8b98f00e7e057346d66ef8dd897c9a39c14bae4053d4642c"
SYSTEM = {"role": "system", "content": "Answer briefly."}


def load_harness():
    spec = importlib.util.spec_from_file_location("gemma3_trial_recipe_tests", RUNTIME / "gemma3_trial.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Gemma3TestRecipeTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = RECIPE_FILE.read_bytes()
        cls.metadata = json.loads(cls.raw)
        cls.recipe = ModelRecipe.model_validate_json(cls.raw)
        cls.candidate = json.loads(CANDIDATE.read_bytes())
        cls.trial = load_harness()

    def test_complete_recipe_round_trips_and_keeps_pins_and_proven_smoke_settings(self):
        self.assertEqual(self.recipe.model_dump_json(indent=2) + "\n", self.raw.decode("utf-8"))
        for field in (
            "schema_version", "recipe_id", "recipe_version", "status", "base_model",
            "tokenizer_revision", "chat_template_sha256", "chat_template_kwargs",
            "supports_tools", "allowed_quantization",
        ):
            with self.subTest(field=field):
                self.assertEqual(self.metadata[field], self.candidate[field])
        self.assertEqual(self.recipe.status, "unverified")
        self.assertEqual(self.recipe.recipe_id, "gemma-3-1b-it-4bit")
        self.assertEqual(self.recipe.recipe_version, 1)
        self.assertEqual(self.recipe.display_name, "Gemma 3 1B IT, 4-bit (test only)")

        # Narrow policy: Gemma 3 has no real system role, and tools were never shown to work.
        self.assertIs(self.recipe.supports_system_role, False)
        self.assertIs(self.recipe.supports_tools, False)
        self.assertIs(self.candidate["supports_system_role"], True)  # the candidate is broader; this fixture is safer
        self.assertIs(self.recipe.supports_packing, False)
        self.assertEqual(self.recipe.lora_target_modules, (
            "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
        ))
        self.assertEqual(self.recipe.allowed_quantization, ("4bit",))
        self.assertEqual(self.recipe.max_seq_length_limit, 1024)
        self.assertEqual(self.recipe.runtime_id, self.trial.runtime_id((RUNTIME / "uv.lock").read_bytes()))
        self.assertEqual(self.recipe.defaults.model_dump(mode="json"), {
            "epochs": None,
            "max_steps": 12,
            "learning_rate": 0.0002,
            "per_device_batch_size": 1,
            "gradient_accumulation_steps": 4,
            "warmup_steps": 3,
            "lora_r": 16,
            "lora_alpha": 16,
            "lora_dropout": 0.0,
            "quantization": "4bit",
            "max_seq_length": 256,
            "seed": 3407,
            "loss_target": "assistant_only",
            "packing": False,
            "eval_every_steps": 10,
            "save_every_steps": 10,
            "keep_checkpoints": 3,
        })

    def test_recipe_pins_match_the_template_and_tokenizer_preflight(self):
        self.assertEqual(sha256(TEMPLATE.read_bytes()).hexdigest(), self.recipe.chat_template_sha256)
        self.assertEqual(self.trial.TOKENIZER_DIGESTS, recipe_tests.TOKENIZER_ASSET_DIGESTS)
        self.assertEqual(self.trial._candidate(), self.candidate)
        self.assertEqual(self.recipe.chat_template_kwargs, {})

    def test_settings_and_protocol_match_the_recorded_gpu_evidence(self):
        smoke = GPU_TRIAL.read_text(encoding="utf-8")
        followup = QUALITY_FOLLOWUP.read_text(encoding="utf-8")
        match = re.search(
            r"Batch size (\d+), accumulation (\d+), sequence limit (\d+), (\d+) optimizer steps", smoke)
        self.assertIsNotNone(match, "The smoke GPU evidence no longer records its settings.")
        batch, accumulation, sequence_limit, steps = (int(value) for value in match.groups())
        defaults = self.recipe.defaults
        self.assertEqual(
            (batch, accumulation, sequence_limit, steps, defaults.per_device_batch_size,
             defaults.gradient_accumulation_steps, defaults.max_seq_length, defaults.max_steps),
            (1, 4, 256, 12, 1, 4, 256, 12),
        )
        context = re.search(
            r"`max_steps=3`, `per_device_batch_size=1`, `gradient_accumulation_steps=1`, "
            r"`max_seq_length=(\d+)`", smoke)
        self.assertIsNotNone(context, "The long-context GPU evidence no longer records its settings.")
        self.assertEqual(int(context.group(1)), self.recipe.max_seq_length_limit)
        for phrase in (
            "BF16, pinned Gemma 4-bit",
            "Peak Torch reserved memory was 1,156 MiB",
            "PyTorch peak reserved memory was 1,276 MiB",
            "GPU-wide sampling peaked at 2,341 MiB of 8,192 MiB",
        ):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, smoke)

        rows = self.trial.expanded_held_out_text_rows()
        shard, raw, manifest = self.trial._dataset_payload(
            rows, dataset_id=self.trial.EXPANDED_SUITE_ID, version_id=self.trial.EXPANDED_SUITE_VERSION,
            name="Gemma 3 expanded held-out text (synthetic, test only)",
            source_id="gemma-expanded", filename=self.trial.EXPANDED_FIXTURE.name,
        )
        suite = DatasetVersionRef(
            dataset_id=manifest.dataset_id, version_id=manifest.version_id,
            manifest=ArtifactRef.from_bytes(raw),
        )
        protocol = EvalProtocol(
            suite=suite, recipe=self.recipe.ref, base_model=self.recipe.base_model,
            tokenizer_revision=self.recipe.tokenizer_revision,
            chat_template_sha256=self.recipe.chat_template_sha256,
            chat_template_kwargs=self.recipe.chat_template_kwargs,
            quantization=self.recipe.defaults.quantization, precision="bf16",
            max_seq_length=self.recipe.max_seq_length_limit, max_new_tokens=64,
            scorer_version=SCORER_VERSION, runtime_id=self.recipe.runtime_id,
        )
        self.assertEqual(protocol.fingerprint(), EXPANDED_PROTOCOL_SHA256)
        self.assertIn(f"Protocol SHA-256: `{EXPANDED_PROTOCOL_SHA256}`", followup)
        self.assertEqual(
            (protocol.quantization, protocol.precision, protocol.max_seq_length, protocol.max_new_tokens),
            ("4bit", "bf16", 1024, 64),
        )

    def test_bf16_scope_and_finer_role_policy_cannot_be_represented_by_a_recipe(self):
        self.assertNotIn("precision", self.metadata)
        for extra in (
            {"precision": "bf16"},
            {"allowed_precision": ["bf16"]},
            {"role_policy": "leading_system_only"},
        ):
            with self.subTest(extra=extra), self.assertRaises(ValidationError) as invalid:
                ModelRecipe.model_validate_json(json.dumps({**self.metadata, **extra}))
            self.assertTrue(any(error["type"] == "extra_forbidden" for error in invalid.exception.errors()))

        config = self.resolve()
        self.assertIsNone(config.precision)  # chosen by worker preflight, never by the recipe
        fp16 = finalize_precision(config, "fp16")
        self.assertEqual((fp16.precision, fp16.resolutions[-1].source), ("fp16", "hardware"))
        # Only the scratch trial harness refuses fp16; the shared contract and browser do not.
        browser = (ROOT / "apps" / "web" / "src" / "runs" / "start-run.ts").read_text(encoding="utf-8")
        self.assertNotIn("precision", set(re.findall(r"\{ name: '([^']+)'", browser)))

    def test_conservative_role_policy_rejects_system_and_tool_rows_before_rendering(self):
        plain = make_row(user("Hello"), assistant("Hi"))
        system = make_row(SYSTEM, user("Hello"), assistant("Hi"))
        called = make_row(user("Hello"), assistant(None, CALL), tool("{}"), assistant("Done"), tools=[TOOL])
        self.assertEqual(check_row_support(self.recipe, "train", plain), ())
        self.assertEqual(
            [issue.row.reason for issue in check_row_support(self.recipe, "train", system)],
            ["system_role_unsupported"],
        )
        self.assertEqual(
            [issue.row.reason for issue in check_row_support(self.recipe, "train", called)],
            ["tools_unsupported"],
        )
        tokenizer = Mock()
        for row, reason in ((system, "system_role_unsupported"), (called, "tools_unsupported")):
            with self.subTest(reason=reason):
                prepared = prepare_split(tokenizer, self.recipe, 1024, "train", [row])
                self.assertEqual(prepared.rows, ())
                self.assertEqual([issue.row.reason for issue in prepared.issues], [reason])
                tokenizer.apply_chat_template.assert_not_called()
                tokenizer.assert_not_called()

    def test_unrepresented_gates_resolve_and_refuse_in_the_shared_request_path(self):
        config = self.resolve()
        self.assertEqual(config.settings, self.recipe.defaults)
        self.assertEqual((config.precision, config.effective_batch_size), (None, 4))
        no_validation = self.resolve(validation=False)
        self.assertIsNone(no_validation.settings.eval_every_steps)
        self.assertEqual(
            [item.source for item in no_validation.resolutions if item.field == "eval_every_steps"],
            ["not_applicable"],
        )
        with self.assertRaises(SftConfigError) as refused:
            self.resolve(acknowledge=False)
        self.assertEqual([issue.code for issue in refused.exception.issues], ["unverified_recipe_not_acknowledged"])
        for settings, field in (
            ({"quantization": "none"}, "quantization"),
            ({"max_seq_length": 1025}, "max_seq_length"),
            ({"packing": True}, "packing"),
        ):
            with self.subTest(field=field), self.assertRaises(SftConfigError) as refused:
                self.resolve(settings=settings)
            self.assertEqual(
                [(issue.code, issue.field_path) for issue in refused.exception.issues],
                [("unsupported_setting", ("settings", field))],
            )
        # The browser permits any combination inside the limit, including 1024 tokens with the
        # 1 x 4 smoke batch settings; the GPU proved 1024 only at batch 1 x accumulation 1, 3 steps.
        widest = self.resolve(settings={"max_seq_length": 1024})
        self.assertEqual(
            (widest.settings.max_seq_length, widest.settings.per_device_batch_size,
             widest.settings.gradient_accumulation_steps, widest.settings.max_steps),
            (1024, 1, 4, 12),
        )

    def resolve(self, *, settings=None, validation=True, acknowledge=True):
        manifest = ArtifactRef.from_bytes(b"dataset").model_dump()
        payload = {
            "schema_version": 1,
            "method": "sft_lora",
            "recipe": {"recipe_id": self.recipe.recipe_id, "recipe_version": self.recipe.recipe_version},
            "train_dataset": {"dataset_id": "d-train", "version_id": "v-train", "manifest": manifest},
            "settings": settings or {},
            "acknowledge_unverified_recipe": acknowledge,
        }
        if validation:
            payload["validation_dataset"] = {
                "dataset_id": "d-validation", "version_id": "v-validation", "manifest": manifest,
            }
        return resolve_sft_request(parse_sft_request(json.dumps(payload)), {self.recipe.recipe_id: self.recipe})

    def test_recipe_is_outside_the_default_catalog_and_loads_only_in_an_isolated_runtime(self):
        self.assertFalse(RECIPE_FILE.is_relative_to(RUNTIME / "recipes"))
        self.assertFalse(any((RUNTIME / "recipes").glob("*gemma*")))
        with tempfile.TemporaryDirectory() as folder:
            default_runtime = self.make_runtime(Path(folder) / "default")
            shutil.copytree(RUNTIME / "recipes", default_runtime / "recipes")
            self.assertEqual(set(load_training_setup(default_runtime).recipes), {"llama-3.2-1b-instruct-qlora"})

            isolated = self.make_runtime(Path(folder) / "isolated")
            (isolated / "recipes").mkdir()
            shutil.copy(RECIPE_FILE, isolated / "recipes" / RECIPE_FILE.name)
            loaded = load_training_setup(isolated).recipes
        self.assertEqual(loaded, {self.recipe.recipe_id: self.recipe})

    @staticmethod
    def make_runtime(runtime):
        (runtime / ".venv" / "bin").mkdir(parents=True)
        (runtime / ".venv" / "bin" / "python").symlink_to(sys.executable)
        (runtime / STAGE_FILE).touch()
        shutil.copy(RUNTIME / "uv.lock", runtime / "uv.lock")
        return runtime
