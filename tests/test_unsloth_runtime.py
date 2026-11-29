"""CPU checks for the MF-003a Unsloth runtime, recipe, fixtures, and recorded GPU evidence."""

import hashlib
import importlib.util
import json
import sys
import tempfile
from itertools import count
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, patch

from modelforge.dataset_contracts import ArtifactRef, ConversationRow, DatasetManifest
from modelforge.training_contracts import (
    CheckpointManifest,
    ModelArtifactManifest,
    ModelRecipe,
    ResolvedSftConfig,
    can_resume,
)

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtimes" / "unsloth"
EVIDENCE = ROOT / "docs" / "tasks" / "evidence" / "mf-003a"


def load_spike():
    spec = importlib.util.spec_from_file_location("mf003a_spike", RUNTIME / "mf003a_spike.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RuntimeRecipeTests(TestCase):
    def setUp(self):
        self.recipe = ModelRecipe.model_validate_json(
            (RUNTIME / "recipes" / "llama-3.2-1b-instruct-qlora.json").read_text())

    def test_recipe_is_pinned_and_verified(self):
        spike = load_spike()
        self.assertEqual(self.recipe.status, "verified")
        self.assertEqual(self.recipe.base_model.repo_id, spike.BASE_REPO)
        self.assertEqual(self.recipe.base_model.revision, spike.BASE_REVISION)
        self.assertEqual(self.recipe.tokenizer_revision, spike.BASE_REVISION)
        self.assertEqual(self.recipe.defaults.loss_target, "assistant_only")

    def test_runtime_id_tracks_the_lockfile(self):
        # Changing runtimes/unsloth/uv.lock must come with a re-verified recipe.
        lock_hash = hashlib.sha256((RUNTIME / "uv.lock").read_bytes()).hexdigest()[:12]
        self.assertTrue(self.recipe.runtime_id.endswith(f"-lock-{lock_hash}"), self.recipe.runtime_id)

    def test_recipe_matches_the_one_exercised_on_gpu(self):
        # The GPU run used recipe version 1 and passed these arguments from a constant in
        # the spike. Version 2 records them and changes nothing else that affects training.
        exercised = ResolvedSftConfig.model_validate_json((EVIDENCE / "resolved-config.json").read_text()).recipe
        self.assertEqual((exercised.recipe_version, exercised.chat_template_kwargs), (1, {}))
        rendered_with = json.loads((EVIDENCE / "inspect.json").read_text())["template_kwargs"]
        self.assertEqual(self.recipe.chat_template_kwargs, rendered_with)
        self.assertEqual(
            exercised.model_copy(update={
                "status": "verified", "recipe_version": 2, "chat_template_kwargs": rendered_with,
            }),
            self.recipe,
        )

    def test_spike_drafts_the_checked_in_recipe(self):
        spike = load_spike()
        template = "placeholder"
        draft = spike.recipe_draft(ClockTokenizer(template), self.recipe.runtime_id, status="verified")
        expected = self.recipe.model_copy(update={"chat_template_sha256": spike.sha256_text(template)})
        self.assertEqual(draft, expected)


class ClockTokenizer:
    """Stands in for a Llama 3.x tokenizer, whose template prints today's date by default.

    Its date changes on every render, so output is stable only if date_string is passed.
    """

    def __init__(self, chat_template=""):
        self.chat_template = chat_template
        self.days = count(1)

    def apply_chat_template(self, messages, *, tools, tokenize, add_generation_prompt, date_string=None):
        date = date_string or f"day {next(self.days)}"
        return json.dumps([date, messages, tools, add_generation_prompt])


class TemplateRenderingTests(TestCase):
    def test_recipe_arguments_make_rendering_independent_of_the_clock(self):
        spike = load_spike()
        recipe = ModelRecipe.model_validate_json(
            (RUNTIME / "recipes" / "llama-3.2-1b-instruct-qlora.json").read_text())
        tokenizer = ClockTokenizer()
        for row in spike.load_rows("train")[:4]:
            with self.subTest(row=row.row_id):
                first, second = (
                    spike.render(tokenizer, row, recipe.chat_template_kwargs).encode("utf-8") for _ in range(2)
                )
                self.assertEqual(first, second)
                self.assertIn(b"26 Jul 2024", first)
                # Without the arguments, this tokenizer's output changes on every render.
                self.assertNotEqual(spike.render(tokenizer, row, {}), spike.render(tokenizer, row, {}))


class PinnedRunTests(TestCase):
    """Runs the real run_training with stand-ins for the GPU parts."""

    def setUp(self):
        self.spike = load_spike()
        self.v1 = ResolvedSftConfig.model_validate_json((EVIDENCE / "resolved-config.json").read_text())
        self.v2 = ModelRecipe.model_validate_json(
            (RUNTIME / "recipes" / "llama-3.2-1b-instruct-qlora.json").read_text())
        self.worker = ModelArtifactManifest.model_validate_json(
            (EVIDENCE / "model-artifact.manifest.json").read_text()).runtime
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.evidence = self.out / "evidence"
        self.evidence.mkdir()
        self.built = []
        self.train = MagicMock(return_value=SimpleNamespace(global_step=30, training_loss=0.1))
        torch = MagicMock()
        torch.cuda.is_bf16_supported.return_value = True
        torch.cuda.max_memory_allocated.return_value = torch.cuda.max_memory_reserved.return_value = 2**20
        for patcher in (
            patch.dict(sys.modules, {"unsloth": ModuleType("unsloth"), "torch": torch}),
            patch.multiple(
                self.spike, OUT=self.out, EVIDENCE=self.evidence, build_trainer=self.build_trainer,
                applied_settings=lambda *args: {"mismatches": {}}, runtime_fingerprint=lambda: self.worker,
                make_recorder=lambda path: SimpleNamespace(rows=[]), print=lambda *args: None, create=True,
            ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def build_trainer(self, config, out_dir, recorder):
        self.built.append(config)
        model = MagicMock()
        model.parameters.return_value = []
        return SimpleNamespace(train=self.train), model, MagicMock(), {}

    def use_recipe(self, recipe):
        (self.out / "recipe.json").write_text(recipe.model_dump_json())

    def add_checkpoint(self, step=20):
        directory = self.out / "run_a" / f"checkpoint-{step}"
        directory.mkdir(parents=True)
        for file in CheckpointManifest.model_validate_json(
                (EVIDENCE / "checkpoint-20.manifest.json").read_text()).files:
            (directory / file.path).write_text("{}")
        (directory / "trainer_state.json").write_text('{"epoch": 1.0}')

    def add_v1_run(self, *runtime_files):
        """The MF-003a layout: one config in OUT, and the runtime in the evidence."""
        self.add_checkpoint()
        (self.out / "resolved-config.json").write_text((EVIDENCE / "resolved-config.json").read_text())
        for name in runtime_files or ("manifests.json",):
            (self.evidence / name).write_text((EVIDENCE / name).read_text())

    def resume(self):
        self.spike.run_training("run_b", resume_from=("run_a", 20))

    def assert_resume_refused(self, message):
        self.built.clear()
        self.train.reset_mock()
        with self.assertRaisesRegex(SystemExit, message):
            self.resume()
        self.assertEqual(self.built, [])
        self.train.assert_not_called()
        self.assertFalse((self.out / "run_b").exists())

    def test_resume_with_changed_arguments_stops_before_the_trainer_is_built(self):
        self.add_v1_run()
        self.use_recipe(self.v2)
        self.assert_resume_refused("Cannot resume run_a/checkpoint-20")

    def test_resume_on_another_runtime_is_refused(self):
        self.add_v1_run()
        self.use_recipe(self.v1.recipe)
        self.worker = self.worker.model_copy(update={"packages": {**self.worker.packages, "torch": "9"}})
        self.assert_resume_refused("Cannot resume run_a/checkpoint-20")

    def test_resume_needs_the_config_and_runtime_the_run_used(self):
        self.use_recipe(self.v2)
        self.add_checkpoint()
        self.assert_resume_refused("no saved config")
        (self.out / "run_a" / "resolved-config.json").write_text(self.v1.model_dump_json())
        self.assert_resume_refused("missing its saved config or runtime")

    def test_v1_resume_works_before_manifests_exist(self):
        self.add_v1_run("environment.json")
        self.use_recipe(self.v1.recipe)
        self.resume()
        self.train.assert_called_once_with(resume_from_checkpoint=str(self.out / "run_a" / "checkpoint-20"))

    def test_v1_resume_before_manifests_still_checks_the_saved_runtime(self):
        # The worker changes but environment.json does not, so this is not a self-comparison.
        self.add_v1_run("environment.json")
        self.use_recipe(self.v1.recipe)
        self.worker = self.worker.model_copy(update={"packages": {**self.worker.packages, "torch": "9"}})
        self.assert_resume_refused("Cannot resume run_a/checkpoint-20")

    def test_v1_resume_needs_a_saved_runtime(self):
        self.add_v1_run()
        (self.evidence / "manifests.json").unlink()
        self.use_recipe(self.v1.recipe)
        self.assert_resume_refused("no saved runtime")

    def test_v1_runtime_prefers_manifests_over_environment(self):
        self.add_v1_run("manifests.json", "environment.json")
        path = self.evidence / "environment.json"
        later = json.loads(path.read_text())
        later["runtime"]["packages"]["torch"] = "9"
        path.write_text(json.dumps(later))
        self.assertEqual(self.spike.pinned_runtime("run_a"), self.worker)

    def test_v1_manifests_can_be_generated_the_first_time(self):
        # Review finding: the command needed its own output file before it could create it.
        self.add_v1_run("environment.json")
        for step in (10, 30):
            self.add_checkpoint(step)
        adapter = self.out / "run_a" / "adapter"
        adapter.mkdir()
        artifact = ModelArtifactManifest.model_validate_json((EVIDENCE / "model-artifact.manifest.json").read_text())
        for file in artifact.files:
            (adapter / file.path).write_text("{}")
        for name in ("run_a-summary.json", "reload.json"):
            (self.evidence / name).write_text((EVIDENCE / name).read_text())
        self.assertFalse((self.evidence / "manifests.json").exists())
        self.spike.manifests(None)
        written = json.loads((self.evidence / "manifests.json").read_text())
        self.assertEqual(written["runtime"], json.loads(self.worker.model_dump_json()))
        self.assertTrue(all(written[f"checkpoint_{step}_can_resume"] for step in (10, 20, 30)))

    def test_v1_resume_keeps_its_fingerprint_and_original_date(self):
        # can_resume passes here because v1's arguments are empty and not hashed. Rendering
        # must still use the original date, or training would continue on different text.
        self.add_v1_run()
        self.use_recipe(self.v1.recipe)
        self.resume()
        self.assertEqual(self.built[0].config_sha256, self.v1.config_sha256)
        self.assertEqual(self.built[0].recipe.chat_template_kwargs, {})
        self.assertEqual(self.spike.template_arguments(self.built[0].recipe), {"date_string": "26 Jul 2024"})
        self.train.assert_called_once_with(resume_from_checkpoint=str(self.out / "run_a" / "checkpoint-20"))

    def test_each_run_keeps_its_own_config(self):
        # A single shared config let a later run relabel an earlier run's checkpoints.
        self.use_recipe(self.v2)
        self.spike.run_training("run_a")
        self.add_checkpoint()
        pinned = self.built[0]
        self.resume()
        changed = self.v2.model_copy(update={"chat_template_kwargs": {"date_string": "27 Jul 2024"}})
        self.use_recipe(changed)
        self.spike.run_training("run_c")
        self.assertNotEqual(self.built[-1].config_sha256, pinned.config_sha256)
        self.assertEqual(self.spike.pinned_config("run_a"), pinned)
        self.assertEqual(self.spike.pinned_runtime("run_a"), self.worker)
        self.assertEqual(self.spike.checkpoint_manifest("run_a", 20).config_sha256, pinned.config_sha256)
        self.assertFalse((self.out / "resolved-config.json").exists())

    def test_config_is_saved_before_training_starts(self):
        self.use_recipe(self.v2)
        self.train.side_effect = RuntimeError("crashed")
        with self.assertRaisesRegex(RuntimeError, "crashed"):
            self.spike.run_training("run_a")
        self.assertEqual(self.spike.pinned_config("run_a"), self.built[0])
        self.assertEqual(self.spike.pinned_runtime("run_a"), self.worker)

    def test_outputs_are_never_overwritten(self):
        self.add_v1_run()
        self.use_recipe(self.v1.recipe)
        (self.out / "run_b").mkdir()
        with self.assertRaisesRegex(SystemExit, "never overwritten"):
            self.resume()
        self.assertEqual(self.built, [])

    def test_only_the_exact_v1_recipe_gets_the_original_date(self):
        arguments = self.spike.template_arguments
        v1 = self.v1.recipe
        self.assertEqual(arguments(v1), {"date_string": "26 Jul 2024"})
        self.assertEqual(arguments(v1.model_copy(update={"status": "verified"})), arguments(v1))
        self.assertEqual(arguments(self.v2), self.v2.chat_template_kwargs)
        for change in (
            {"recipe_id": "another-recipe"}, {"recipe_version": 2}, {"chat_template_sha256": "0" * 64},
            {"tokenizer_revision": "0" * 40},
            {"base_model": v1.base_model.model_copy(update={"revision": "0" * 40})},
        ):
            with self.subTest(change=change):
                self.assertEqual(arguments(v1.model_copy(update=change)), {})
        explicit = v1.model_copy(update={"chat_template_kwargs": {"date_string": "27 Jul 2024"}})
        self.assertEqual(arguments(explicit), {"date_string": "27 Jul 2024"})


class TrainerDataTests(TestCase):
    def test_trainer_renders_training_and_evaluation_rows_with_the_run_arguments(self):
        # PinnedRunTests replaces build_trainer, so this runs the real one.
        spike = load_spike()
        config = ResolvedSftConfig.model_validate_json((EVIDENCE / "resolved-config.json").read_text())
        encoded = []

        def encode_split(tokenizer, name, max_len, template_kwargs):
            encoded.append((name, template_kwargs))
            return [], {}

        libraries = {name: MagicMock() for name in ("unsloth", "datasets", "transformers")}
        with patch.dict(sys.modules, libraries), patch.multiple(
            spike, encode_split=encode_split, load_model=lambda config: (MagicMock(), MagicMock()),
            sha256_text=lambda text: config.recipe.chat_template_sha256,
        ):
            spike.build_trainer(config, Path("unused"), None)
        date = {"date_string": "26 Jul 2024"}
        self.assertEqual(encoded, [("train", date), ("validation", date)])


class ReloadTests(TestCase):
    def test_v1_adapter_reloads_with_its_original_date(self):
        # Review findings: the saved v1 config has no arguments, so reload used today's date.
        # Reload also runs before `manifests`, so it must need only the config, not the runtime.
        spike = load_spike()
        seen = []

        def generate(model, tokenizer, row, template_kwargs):
            seen.append(template_kwargs)
            return row.messages[-1].content

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "evidence").mkdir()
            (out / "run_a" / "adapter").mkdir(parents=True)
            (out / "run_a" / "adapter" / "adapter_config.json").write_text("{}")
            (out / "resolved-config.json").write_text((EVIDENCE / "resolved-config.json").read_text())
            with patch.dict(sys.modules, {"unsloth": MagicMock(), "peft": MagicMock()}), patch.multiple(
                spike, OUT=out, EVIDENCE=out / "evidence", generate=generate,
                load_model=lambda config: (MagicMock(), ClockTokenizer()), print=lambda *args: None, create=True,
            ):
                spike.reload(None)
            report = json.loads((out / "evidence" / "reload.json").read_text())

        self.assertTrue(seen)
        self.assertTrue(all(arguments == {"date_string": "26 Jul 2024"} for arguments in seen))
        row = next(r for r in spike.load_rows("validation") if r.messages[-1].role == "assistant" and not r.tools)
        last_user = max(i for i, m in enumerate(row.messages) if m.role == "user")
        prompt = spike.render(
            ClockTokenizer(), row, {"date_string": "26 Jul 2024"}, last_user + 1, generation_prompt=True)
        self.assertEqual(report["verification"]["prompt_sha256"], spike.sha256_text(prompt))


class SpikeFixtureTests(TestCase):
    def test_fixtures_are_regenerated_byte_for_byte(self):
        spike = load_spike()
        used: set[int] = set()
        for name, seed, count in (("train", 3407, 96), ("validation", 7, 16)):
            source, shard, rows = spike.build_split(name, seed, count, used)
            with self.subTest(split=name):
                self.assertEqual(source, (spike.FIXTURES / f"spike-{name}.messages.jsonl").read_bytes())
                self.assertEqual(shard, (spike.FIXTURES / f"spike-{name}.rows.jsonl").read_bytes())
                manifest = DatasetManifest.model_validate_json(
                    (spike.FIXTURES / f"spike-{name}.manifest.json").read_text())
                self.assertEqual(manifest.shards[0].artifact, ArtifactRef.from_bytes(shard))
                self.assertEqual(manifest.sources[0].artifact, ArtifactRef.from_bytes(source))
                self.assertEqual(manifest.validation.accepted_rows, rows)

    def test_fixture_rows_cover_every_conversation_shape(self):
        spike = load_spike()
        rows = [ConversationRow.model_validate_json(line)
                for line in (spike.FIXTURES / "spike-train.rows.jsonl").read_text().splitlines()]
        roles = {tuple(m.role for m in row.messages) for row in rows}
        self.assertIn(("user", "assistant"), roles)
        self.assertIn(("system", "user", "assistant"), roles)
        self.assertIn(("user", "assistant", "user", "assistant"), roles)
        self.assertIn(("user", "assistant", "tool", "assistant"), roles)

    def test_train_and_validation_orders_do_not_overlap(self):
        spike = load_spike()
        orders = {}
        for name in ("train", "validation"):
            text = (spike.FIXTURES / f"spike-{name}.rows.jsonl").read_text()
            orders[name] = {int(word) for word in text.replace('"', " ").replace(",", " ").split() if word.isdigit()}
        self.assertFalse(orders["train"] & orders["validation"])


class GpuEvidenceTests(TestCase):
    """The recorded GPU run, checked against the contracts. It does not rerun training."""

    def load(self, name):
        return json.loads((EVIDENCE / name).read_text())

    def test_training_produced_finite_decreasing_loss_with_settings_applied(self):
        summary = self.load("run_a-summary.json")
        self.assertTrue(summary["all_losses_finite"])
        self.assertEqual(summary["global_step"], 30)
        self.assertLess(summary["last_logged_loss"], summary["first_logged_loss"])
        self.assertEqual(self.load("run_a-applied-settings.json")["mismatches"], {})
        self.assertEqual(self.load("run_b-applied-settings.json")["mismatches"], {})
        self.assertGreater(summary["train_dataset"]["supervised_tokens"], 0)
        self.assertLess(summary["train_dataset"]["supervised_tokens"], summary["train_dataset"]["tokens"])

    def test_resume_matched_the_uninterrupted_run(self):
        report = self.load("resume-comparison.json")
        self.assertEqual(report["resumed_at_step"], 20)
        self.assertEqual(report["max_loss_abs_diff"], 0.0)
        self.assertTrue(report["bitwise_identical_adapter"])

    def test_reload_generated_with_the_adapter(self):
        report = self.load("reload.json")
        self.assertTrue(report["verification"]["passed"])
        self.assertEqual(report["tuned_exact_match"], report["rows"])
        self.assertLess(report["base_exact_match"], report["rows"])

    def test_real_files_validate_as_contract_manifests(self):
        config = ResolvedSftConfig.model_validate_json((EVIDENCE / "resolved-config.json").read_text())
        artifact = ModelArtifactManifest.model_validate_json((EVIDENCE / "model-artifact.manifest.json").read_text())
        self.assertEqual(artifact.resolved_config, config)
        for step in (10, 20, 30):
            checkpoint = CheckpointManifest.model_validate_json(
                (EVIDENCE / f"checkpoint-{step}.manifest.json").read_text())
            self.assertTrue(can_resume(checkpoint, config, artifact.runtime))
