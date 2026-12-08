"""CPU checks for the opt-in Gemma 3 trial harness. They need no GPU, network, model, or real data."""

import importlib.util
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from modelforge.process_lock import gpu_lock_path, try_lock
from modelforge.training_contracts import ModelRecipe
from modelforge.worker_protocol import STAGE_MESSAGE, AttemptSpec, StageFailed
from modelforge.worker_preflight import _runtime_id

import test_gemma3_recipe as recipe_tests

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtimes" / "unsloth"


def load_harness():
    spec = importlib.util.spec_from_file_location("gemma3_trial", RUNTIME / "gemma3_trial.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


trial = load_harness()
FILES = {"config.json": b"c", "tokenizer_config.json": b"t", "tokenizer.json": b"j", "model.safetensors": b"weights",
         "tokenizer.model": b"m"}


def digest(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


class Scratch(TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.assets = self.root / "assets"
        self.assets.mkdir()
        for name, data in FILES.items():
            (self.assets / name).write_bytes(data)
        # The real pins are for the real files. Pin the stand-ins the same way.
        pins = patch.object(trial, "TOKENIZER_DIGESTS", {n: digest(FILES[n]) for n in trial.TOKENIZER_DIGESTS})
        pins.start()
        self.addCleanup(pins.stop)
        self.layout = trial.Layout(self.root / "scratch")
        self.layout.scratch.mkdir()


class PinTests(TestCase):
    def test_pins_match_the_candidate_and_the_tokenizer_preflight(self):
        self.assertEqual(trial.TOKENIZER_DIGESTS, recipe_tests.TOKENIZER_ASSET_DIGESTS)
        layout = trial.Layout(Path("/nonexistent/scratch"))
        self.assertEqual(layout.snapshot.parts[-3:], (
            "models--unsloth--gemma-3-1b-it-unsloth-bnb-4bit", "snapshots", "bfae90ad90f41a9be81bd68255d733bb80c97159"))

    def test_runtime_id_matches_worker_preflight(self):
        lock = (RUNTIME / "uv.lock").read_bytes()
        self.assertEqual(trial.runtime_id(lock), _runtime_id(lock, "2026.11.12"))

    def test_trial_recipe_keeps_the_candidate_unverified_and_out_of_the_catalog(self):
        recipe = trial.trial_recipe((RUNTIME / "uv.lock").read_bytes())
        candidate = json.loads((RUNTIME / "recipe_candidates" / "gemma-3-1b-it-4bit.json").read_bytes())
        self.assertEqual(recipe.status, "unverified")
        for field in ("base_model", "tokenizer_revision", "chat_template_sha256", "supports_tools", "supports_system_role"):
            self.assertEqual(json.loads(recipe.model_dump_json())[field], candidate[field])
        self.assertFalse(recipe.supports_tools)
        self.assertEqual(recipe.defaults.loss_target, "assistant_only")
        self.assertFalse(recipe.defaults.packing)
        # Neither the candidate nor the runtime's recipes folder gained the trial recipe.
        self.assertFalse(any((RUNTIME / "recipes").glob("*gemma*")))
        self.assertEqual(set(load_training_setup_recipes()), {"llama-3.2-1b-instruct-qlora"})
        with self.assertRaises(Exception):
            ModelRecipe.model_validate_json(trial.CANDIDATE.read_bytes())  # still incomplete on its own

    def test_synthetic_rows_are_text_only(self):
        for name in ("train", "validation"):
            rows = trial.text_only_rows(name)
            self.assertGreater(len(rows), 0)
            for row in rows:
                self.assertEqual(row.tools, ())
                self.assertTrue(all(m.role in ("system", "user", "assistant") and not getattr(m, "tool_calls", ()) for m in row.messages))


def load_training_setup_recipes():
    # load_training_setup needs an installed runtime. Read the folder the same way for the catalog check.
    return {
        ModelRecipe.model_validate_json(path.read_bytes()).recipe_id: path
        for path in (RUNTIME / "recipes").glob("*.json")
    }


class StageAssetTests(Scratch):
    def test_stages_a_hf_cache_layout_and_records_digests(self):
        record = trial.stage_assets(self.layout, self.assets, digest(FILES["model.safetensors"]))
        for name, data in FILES.items():
            self.assertEqual((self.layout.snapshot / name).read_bytes(), data)
            self.assertEqual(record["files"][name], digest(data))
        self.assertTrue(record["weights_sha256_verified"])
        self.assertEqual((self.layout.snapshot.parent.parent / "refs" / "main").read_text(), self.layout.snapshot.name)

    def test_unpinned_weights_are_recorded_but_not_called_verified(self):
        record = trial.stage_assets(self.layout, self.assets, None)
        self.assertFalse(record["weights_sha256_verified"])
        self.assertIn("measured, not verified", record["note"])

    def test_altered_tokenizer_file_is_refused_before_anything_is_copied(self):
        (self.assets / "tokenizer.json").write_bytes(b"altered")
        with self.assertRaisesRegex(SystemExit, "SHA-256 mismatch for tokenizer.json"):
            trial.stage_assets(self.layout, self.assets, None)
        self.assertFalse(os.path.lexists(self.layout.snapshot))

    def test_wrong_weights_digest_missing_file_link_and_existing_snapshot_are_refused(self):
        with self.assertRaisesRegex(SystemExit, "SHA-256 mismatch for model.safetensors"):
            trial.stage_assets(self.layout, self.assets, "0" * 64)
        (self.assets / "model.safetensors").unlink()
        with self.assertRaisesRegex(SystemExit, "missing model.safetensors"):
            trial.stage_assets(self.layout, self.assets, None)
        (self.assets / "model.safetensors").symlink_to(self.assets / "tokenizer.json")
        with self.assertRaisesRegex(SystemExit, "link or special file"):
            trial.stage_assets(self.layout, self.assets, None)
        (self.assets / "model.safetensors").unlink()
        (self.assets / "model.safetensors").write_bytes(FILES["model.safetensors"])
        trial.stage_assets(self.layout, self.assets, None)
        with self.assertRaisesRegex(SystemExit, "already has this snapshot"):
            trial.stage_assets(self.layout, self.assets, None)

    def test_only_snapshot_patterns_are_staged(self):
        (self.assets / "notes.md").write_bytes(b"x")
        (self.assets / "pytorch_model.bin").write_bytes(b"pickle")
        trial.stage_assets(self.layout, self.assets, None)
        self.assertEqual(sorted(p.name for p in self.layout.snapshot.iterdir()), sorted(FILES))


class PrepareTests(Scratch):
    def test_prepare_requires_staged_assets(self):
        with self.assertRaisesRegex(SystemExit, "Run stage-assets first"):
            trial.prepare(self.layout, None, None, None)

    def test_prepare_builds_an_unverified_text_only_attempt_and_never_overwrites(self):
        trial.stage_assets(self.layout, self.assets, None)
        plan = trial.prepare(self.layout, 12, 1, None)
        self.assertFalse(plan["in_catalog"])
        self.assertEqual(plan["recipe_status"], "unverified")
        self.assertEqual(plan["settings"]["max_steps"], 12)
        self.assertEqual(plan["settings"]["per_device_batch_size"], 1)
        self.assertEqual(plan["settings"]["max_seq_length"], 1024)
        sources = {r["field"]: r["source"] for r in plan["resolutions"]}
        self.assertEqual((sources["max_steps"], sources["lora_r"]), ("requested", "recipe_default"))
        spec = AttemptSpec.model_validate_json((self.layout.folder / "spec.json").read_bytes())
        self.assertIsNone(spec.config.precision)  # resolved only after preflight measures the worker
        self.assertEqual(spec.config.recipe.runtime_id, trial.runtime_id((RUNTIME / "uv.lock").read_bytes()))
        for file in (*spec.train, *spec.validation):
            self.assertEqual(trial.ArtifactRef.from_bytes((self.layout.folder / file.path).read_bytes()), file.artifact)
        self.assertTrue((self.layout.folder / "outbox" / "checkpoints").is_dir())
        self.assertEqual(plan["hf_hub_cache"], str(self.layout.hub))
        with self.assertRaisesRegex(SystemExit, "already has an attempt"):
            trial.prepare(self.layout, None, None, None)

    def test_a_request_the_recipe_cannot_honor_is_refused_not_clamped(self):
        trial.stage_assets(self.layout, self.assets, None)
        with self.assertRaises(Exception):
            trial.prepare(self.layout, None, None, 4096)  # above max_seq_length_limit


class EnvironmentTests(Scratch):
    def test_stage_environment_is_offline_scratch_scoped_and_credential_free(self):
        with patch.dict(os.environ, {"HF_TOKEN": "secret", "OPENROUTER_API_KEY": "secret", "HF_HUB_OFFLINE": "0"}):
            environment = trial.stage_environment(self.layout)
        self.assertEqual(environment["HF_HUB_OFFLINE"], "1")
        self.assertEqual(environment["TRANSFORMERS_OFFLINE"], "1")
        self.assertEqual(environment["HF_HUB_CACHE"], str(self.layout.hub))
        self.assertTrue(environment["TRITON_CACHE_DIR"].startswith(str(self.layout.scratch)))
        self.assertNotIn("HF_TOKEN", environment)
        self.assertNotIn("OPENROUTER_API_KEY", environment)

    def test_a_held_gpu_lock_refuses_before_any_process_starts(self):
        (self.layout.scratch / "attempts").mkdir()
        self.layout.folder.mkdir(parents=True)
        with patch.dict(os.environ, {"XDG_STATE_HOME": str(self.root / "state")}):
            held = try_lock(gpu_lock_path())
            self.addCleanup(os.close, held)
            with patch.object(trial.subprocess, "Popen") as popen:
                with self.assertRaisesRegex(SystemExit, "GPU lock is held"):
                    trial.run_stage(self.layout, Path("/usr/bin/python3"), "train", 1)
            popen.assert_not_called()


class VramTests(TestCase):
    def test_parses_gpu_and_process_memory(self):
        self.assertEqual(trial.parse_smi("1203, 8192\n"), (1203, 8192))
        self.assertIsNone(trial.parse_smi("No devices were found"))
        self.assertEqual(trial.parse_process_memory("10, 500\n11, 700\n12, 9\n", {10, 11}), 1200)
        self.assertIsNone(trial.parse_process_memory("", {10}))

    def test_sampler_reports_growth_over_baseline_and_says_when_processes_are_unlisted(self):
        # Each sample asks for GPU memory, then for per-process memory (empty on WSL2).
        readings = iter(["5200, 8192", "", "3000, 8192", ""] * 2)

        def run(arguments, **_):
            return SimpleNamespace(returncode=0, stdout=next(readings))

        sampler = trial.VramSampler(lambda: {1}, run=run)
        sampler.baseline_used_mib = 1000
        sampler.sample()
        sampler.sample()
        report = sampler.finish()  # stops the (unstarted) loop, then samples once more
        self.assertEqual(report["gpu_peak_used_mib"], 5200)
        self.assertEqual(report["gpu_peak_growth_mib"], 4200)
        self.assertEqual(report["gpu_total_mib"], 8192)
        self.assertIsNone(report["process_peak_mib"])
        self.assertIn("WSL2", report["process_peak_note"])


class PhaseGuardTests(Scratch):
    def prepared(self):
        trial.stage_assets(self.layout, self.assets, None)
        trial.prepare(self.layout, None, None, None)

    def test_train_refuses_without_a_passing_preflight_and_for_fp16(self):
        self.prepared()
        with self.assertRaisesRegex(SystemExit, "Run the earlier phase first"):
            trial.phase_train(self.layout, Path("/x"), 1)
        trial.write_json_new(self.layout.report("preflight"), {"passed": False, "precision": None, "runtime": None})
        with self.assertRaisesRegex(SystemExit, "Preflight didn't pass"):
            trial.phase_train(self.layout, Path("/x"), 1)

    def test_train_refuses_fp16_without_starting_a_stage(self):
        self.prepared()
        trial.write_json_new(self.layout.report("preflight"), {"passed": True, "precision": "fp16", "runtime": None})
        with patch.object(trial, "run_stage") as run:
            with self.assertRaisesRegex(SystemExit, "bf16 only"):
                trial.phase_train(self.layout, Path("/x"), 1)
        run.assert_not_called()
        self.assertFalse((self.layout.folder / "resolved-config.json").exists())

    def test_verify_refuses_when_training_didnt_pass(self):
        self.prepared()
        trial.write_json_new(self.layout.report("train"), {"passed": False})
        with self.assertRaisesRegex(SystemExit, "Training didn't pass"):
            trial.phase_verify(self.layout, Path("/x"), 1)

    def test_reports_are_never_overwritten(self):
        trial.write_json_new(self.layout.report("train"), {"passed": True})
        with self.assertRaisesRegex(SystemExit, "already exists"):
            trial.write_json_new(self.layout.report("train"), {"passed": False})

    def test_a_typed_stage_error_is_reported_before_the_exit_code(self):
        message = STAGE_MESSAGE.validate_json(StageFailed(error={
            "code": "out_of_memory", "message": "The GPU ran out of memory.", "retryable": False}).model_dump_json())
        failure = trial.failure_of({"messages": [message], "returncode": 1, "timed_out": False})
        self.assertEqual(failure["code"], "out_of_memory")
        self.assertEqual(trial.failure_of({"messages": [], "returncode": 0, "timed_out": False}), None)
        self.assertEqual(trial.failure_of({"messages": [], "returncode": 0, "timed_out": True})["code"], "timed_out")
        self.assertEqual(trial.failure_of({"messages": [], "returncode": -9, "timed_out": False})["code"], "stage_crashed")

    def test_report_marks_phases_that_have_not_run(self):
        self.prepared()
        summary = trial.phase_report(self.layout)
        self.assertEqual((summary["preflight"], summary["train"], summary["verify"]), ("not run",) * 3)
        self.assertEqual(summary["headline"]["adapter_reload"], "not run")
