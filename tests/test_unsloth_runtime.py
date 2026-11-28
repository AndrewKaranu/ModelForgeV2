"""CPU checks for the MF-003a Unsloth runtime, recipe, fixtures, and recorded GPU evidence."""

import hashlib
import importlib.util
import json
from pathlib import Path
from unittest import TestCase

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
        exercised = ResolvedSftConfig.model_validate_json((EVIDENCE / "resolved-config.json").read_text()).recipe
        self.assertEqual(exercised.model_copy(update={"status": "verified"}), self.recipe)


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
