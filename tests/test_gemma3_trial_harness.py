"""CPU checks for the opt-in Gemma 3 trial harness. They need no GPU, network, model, or real data."""

import hashlib
import importlib.util
import io
import json
import os
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from modelforge.dataset_contracts import ConversationRow
from modelforge.eval_scoring import case_from_row
from modelforge.process_lock import gpu_lock_path, try_lock
from modelforge.training_contracts import ModelRecipe, TrainingMetrics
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
CONTEXT_TEMPLATE = "<gemma-context-test-template>"


def digest(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def context_recipe():
    """The trial recipe with a stand-in template digest so the fake tokenizer can render it."""
    recipe = trial.trial_recipe((RUNTIME / "uv.lock").read_bytes())
    return recipe.model_copy(update={"chat_template_sha256": digest(CONTEXT_TEMPLATE.encode("utf-8"))})


class ContextTokenizer:
    """A deterministic stand-in with the renderer and per-character offsets the probe needs."""

    chat_template = CONTEXT_TEMPLATE
    bos_token_id, pad_token_id, eos_token_id = 2, 0, 106

    def apply_chat_template(self, messages, *, tools=None, tokenize=False, add_generation_prompt=False):
        assert not tokenize
        parts = ["<bos>"]
        for message in messages:
            content = message.get("content") or ""
            parts.append(f"<{message['role']}>\n{content}<end>\n")
        if add_generation_prompt:
            parts.append("<assistant>\n")
        return "".join(parts)

    def __call__(self, text, *, add_special_tokens=False, return_offsets_mapping=False):
        result = {"input_ids": [ord(character) for character in text]}
        if return_offsets_mapping:
            result["offset_mapping"] = [(index, index + 1) for index in range(len(text))]
        return result

    def decode(self, ids):
        return "".join(chr(token) for token in ids)


def synthetic_context(*, seed: int = 7):
    """Rows, shard bytes, and a complete probe report for CPU-only prepare/guard tests."""
    rows, report = trial.build_context_rows(
        ContextTokenizer(), context_recipe(), max_seq_length=1024, min_tokens=960, row_count=3, seed=seed)
    shard = ("\n".join(row.model_dump_json() for row in rows) + "\n").encode("utf-8")
    report.update({
        "dataset_sha256": trial.ArtifactRef.from_bytes(shard).sha256,
        "dataset_bytes": len(shard),
        "row_count": len(rows),
        "tokenizer": {"pins_match": True},
    })
    return rows, shard, report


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


class HeldOutTextTests(TestCase):
    def test_held_out_text_selection_reports_the_tool_only_test_fixture(self):
        test_rows = [ConversationRow.model_validate_json(line) for line in
                     (trial.FIXTURES / "spike-test.rows.jsonl").read_text(encoding="utf-8").splitlines()]
        text_cases = [case_from_row(row) for row in test_rows if case_from_row(row).kind == "text"]
        self.assertEqual(len(text_cases), 10)
        self.assertTrue(all(case.tools for case in text_cases))
        self.assertEqual([row for row in trial.text_only_rows("test") if case_from_row(row).kind == "text"], [])
        rows = trial.held_out_text_rows()
        self.assertEqual(len(rows), 8)
        self.assertEqual(rows, trial.held_out_text_rows())
        self.assertTrue(all(case_from_row(row).kind == "text" and not row.tools for row in rows))
        self.assertTrue(all(row.row_id.startswith("gemma-heldout:") for row in rows))

    def test_held_out_suite_pins_the_eight_rows_and_reuses_the_same_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            layout = trial.Layout(Path(temporary) / "scratch")
            layout.scratch.mkdir()
            ref, shard, raw = trial.held_out_suite(layout)
            self.assertEqual(trial.held_out_suite(layout), (ref, shard, raw))
            manifest = trial.DatasetManifest.model_validate_json(raw)
            self.assertEqual((manifest.dataset_id, manifest.version_id),
                             (trial.EVAL_SUITE_ID, trial.EVAL_SUITE_VERSION))
            self.assertEqual((manifest.validation.total_rows, manifest.validation.accepted_rows), (8, 8))
            self.assertEqual(manifest.shards[0].artifact, trial.ArtifactRef.from_bytes(shard))
            self.assertEqual(ref.manifest, trial.ArtifactRef.from_bytes(raw))


class CompareTests(Scratch):
    def attempt(self):
        trial.stage_assets(self.layout, self.assets, None)
        trial.prepare(self.layout, None, None, None)

    def prepared(self):
        self.attempt()
        spec = trial.load_spec(self.layout)
        config = trial.finalize_precision(spec.config, "bf16")
        runtime = trial.RuntimeFingerprint(runtime_id=config.recipe.runtime_id, packages={"torch": "test"})
        trial.write_new(self.layout.folder / trial.CONFIG, config.model_dump_json().encode("utf-8"))
        trial.write_new(self.layout.folder / trial.RUNTIME, runtime.model_dump_json().encode("utf-8"))
        model = self.layout.folder / trial.OUTBOX / trial.MODEL
        model.mkdir(mode=0o700, parents=True)
        (model / "adapter_config.json").write_bytes(b'{"base": "pinned"}\n')
        (model / "adapter_model.safetensors").write_bytes(b"adapter weights")
        files = trial.measure_files(self.layout.folder, f"{trial.OUTBOX}/{trial.MODEL}")
        manifest = trial.ModelArtifactManifest(
            schema_version=1, artifact_id=f"model_{trial.ATTEMPT_ID}", kind="lora_adapter",
            run_id=trial.RUN_ID, attempt_id=trial.ATTEMPT_ID, created_at=datetime.now(UTC),
            resolved_config=config, runtime=runtime,
            metrics={"global_steps": 1, "supervised_tokens": 2, "final_train_loss": 0.5,
                     "final_eval_loss": 0.4, "peak_vram_mib": 1},
            verification={"verified_at": datetime.now(UTC), "method": "clean_reload_generate", "passed": True,
                          "prompt_sha256": "a" * 64, "output_sha256": "b" * 64},
            files=files,
        )
        manifest_raw = manifest.model_dump_json().encode("utf-8")
        trial.write_new(self.layout.folder / trial.OUTBOX / trial.MODEL_MANIFEST, manifest_raw)
        trial.write_json_new(self.layout.report("train"), {
            "passed": True, "model_files": {file.path: file.artifact.sha256 for file in files},
        })
        trial.write_json_new(self.layout.report("verify"), {
            "passed": True, "manifest": f"{trial.OUTBOX}/{trial.MODEL_MANIFEST}",
        })
        return config, runtime, manifest, manifest_raw

    def fake_evaluation(self, layout, python, name, timeout, *, folder=None, stage_file=None):
        self.assertEqual(name, "evaluate")
        self.assertEqual(stage_file, trial.EVAL_STAGE_FILE)
        spec = trial.EvalAttemptSpec.model_validate_json((folder / trial.SPEC).read_bytes())
        protocol = trial.EvalProtocol.model_validate_json((folder / trial.CONFIG).read_bytes())
        self.assertEqual(protocol, spec.config.protocol(protocol.precision))
        rows = trial.held_out_text_rows()
        wrong = spec.config.model.kind == "base"
        lines = []
        for row in rows:
            expected = row.messages[-1].content
            raw = trial.EvalRawCase(
                row_id=row.row_id, prompt_sha256=hashlib.sha256(row.row_id.encode("utf-8")).hexdigest(),
                prompt_tokens=5, output_tokens=3, output="wrong" if wrong else expected, finish="stop",
            )
            lines.append(raw.model_dump_json())
        data = ("\n".join(lines) + "\n").encode("utf-8")
        self.assertTrue((folder / trial.OUTBOX).is_dir())
        (folder / trial.OUTBOX / trial.EVAL_OUTPUT).write_bytes(data)
        return {
            "messages": [trial.EvaluationDone(output=trial.ArtifactFile(
                path=trial.EVAL_OUTPUT, artifact=trial.ArtifactRef.from_bytes(data)))],
            "returncode": 0, "timed_out": False, "elapsed_seconds": 0.1, "vram_nvidia_smi": {},
        }

    def test_compare_uses_one_protocol_for_the_base_and_independently_reloaded_adapter(self):
        config, runtime, manifest, manifest_raw = self.prepared()
        specs = []

        def run(layout, python, name, timeout, *, folder=None, stage_file=None):
            specs.append((folder.name, trial.EvalAttemptSpec.model_validate_json(
                (folder / trial.SPEC).read_bytes())))
            return self.fake_evaluation(layout, python, name, timeout, folder=folder, stage_file=stage_file)

        with patch.object(trial, "run_stage", side_effect=run):
            summary = trial.phase_compare(self.layout, Path("/usr/bin/python3"), 1, 16)

        self.assertEqual([name for name, _ in specs], ["base", "adapter"])
        base_spec, adapter_spec = specs[0][1], specs[1][1]
        self.assertEqual(base_spec.config.model.kind, "base")
        self.assertEqual(adapter_spec.config.model.kind, "adapter")
        self.assertFalse(base_spec.adapter_files)
        self.assertEqual(len(adapter_spec.adapter_files), len(manifest.files))
        self.assertEqual(base_spec.config.protocol(config.precision).fingerprint(),
                         adapter_spec.config.protocol(config.precision).fingerprint())
        self.assertEqual((base_spec.config.case_count, adapter_spec.config.case_count), (8, 8))
        self.assertEqual(adapter_spec.config.overlap, 0)

        base = json.loads(self.layout.report("eval-base").read_bytes())
        adapter = json.loads(self.layout.report("eval-adapter").read_bytes())
        self.assertEqual((base["model"]["kind"], adapter["model"]["kind"]), ("base", "adapter"))
        self.assertEqual(base["protocol_sha256"], adapter["protocol_sha256"])
        self.assertEqual(base["request"]["suite"], adapter["request"]["suite"])
        self.assertEqual(len(base["results"]), 8)
        self.assertEqual((base["metrics"]["overall"]["correct"], adapter["metrics"]["overall"]["correct"]), (0, 8))
        self.assertEqual(adapter["model"]["manifest"], trial.ArtifactRef.from_bytes(manifest_raw).model_dump(mode="json"))
        self.assertTrue(summary["passed"])
        self.assertEqual(summary["protocol_sha256"], base["protocol_sha256"])
        self.assertEqual(summary["suite"]["version_id"], trial.EVAL_SUITE_VERSION)
        self.assertEqual({row["change"] for row in summary["comparison"]["rows"]}, {"fixed"})
        self.assertTrue(summary["adapter_files_unchanged"])
        self.assertEqual(summary["adapter"]["files"], {file.path: file.artifact.sha256 for file in manifest.files})

    def test_compare_scores_a_reply_limited_case_as_incorrect(self):
        self.prepared()

        def run(layout, python, name, timeout, *, folder=None, stage_file=None):
            result = self.fake_evaluation(layout, python, name, timeout, folder=folder, stage_file=stage_file)
            spec = trial.EvalAttemptSpec.model_validate_json((folder / trial.SPEC).read_bytes())
            if spec.config.model.kind == "base":
                rows = trial.held_out_text_rows()
                raw = (folder / trial.OUTBOX / trial.EVAL_OUTPUT).read_text(encoding="utf-8").splitlines()
                for index, row in enumerate(rows):
                    item = json.loads(raw[index])
                    item["output"] = row.messages[-1].content
                    raw[index] = json.dumps(item)
                first = json.loads(raw[0])
                first.update(output_tokens=16, finish="length")
                raw[0] = json.dumps(first)
                data = ("\n".join(raw) + "\n").encode("utf-8")
                (folder / trial.OUTBOX / trial.EVAL_OUTPUT).write_bytes(data)
                result["messages"] = [trial.EvaluationDone(output=trial.ArtifactFile(
                    path=trial.EVAL_OUTPUT, artifact=trial.ArtifactRef.from_bytes(data)))]
            return result

        with patch.object(trial, "run_stage", side_effect=run):
            trial.phase_compare(self.layout, Path("/usr/bin/python3"), 1, 16)
        base = json.loads(self.layout.report("eval-base").read_bytes())
        overall = base["metrics"]["overall"]
        self.assertEqual((overall["correct"], overall["incorrect"], overall["truncated"]), (7, 1, 1))
        self.assertEqual(base["results"][0]["finish"], "length")
        self.assertFalse(base["results"][0]["correct"])

    def test_compare_requires_a_passed_verification_before_launching_anything(self):
        self.attempt()
        with patch.object(trial, "run_stage") as run:
            with self.assertRaisesRegex(SystemExit, "Run the earlier phase first"):
                trial.phase_compare(self.layout, Path("/usr/bin/python3"), 1, 16)
        run.assert_not_called()

    def test_compare_refuses_an_adapter_that_no_longer_matches_the_manifest(self):
        self.prepared()
        (self.layout.folder / trial.OUTBOX / trial.MODEL / "adapter_model.safetensors").write_bytes(b"changed")
        with patch.object(trial, "run_stage") as run:
            with self.assertRaisesRegex(SystemExit, "verified manifest"):
                trial.phase_compare(self.layout, Path("/usr/bin/python3"), 1, 16)
        run.assert_not_called()

    def test_compare_reports_are_never_overwritten(self):
        self.prepared()
        trial.write_json_new(self.layout.report("compare"), {"passed": True})
        with patch.object(trial, "run_stage") as run:
            with self.assertRaisesRegex(SystemExit, "already exists"):
                trial.phase_compare(self.layout, Path("/usr/bin/python3"), 1, 16)
        run.assert_not_called()

    def fake_expanded_evaluation(self, layout, python, name, timeout, *, folder=None, stage_file=None):
        self.assertEqual(name, "evaluate")
        self.assertEqual(stage_file, trial.EVAL_STAGE_FILE)
        spec = trial.EvalAttemptSpec.model_validate_json((folder / trial.SPEC).read_bytes())
        protocol = trial.EvalProtocol.model_validate_json((folder / trial.CONFIG).read_bytes())
        self.assertEqual(protocol, spec.config.protocol(protocol.precision))
        rows = trial.expanded_held_out_text_rows()
        wrong = spec.config.model.kind == "base"
        lines = []
        for row in rows:
            expected = row.messages[-1].content
            raw = trial.EvalRawCase(
                row_id=row.row_id, prompt_sha256=hashlib.sha256(row.row_id.encode("utf-8")).hexdigest(),
                prompt_tokens=5, output_tokens=3, output="wrong" if wrong else expected, finish="stop",
            )
            lines.append(raw.model_dump_json())
        data = ("\n".join(lines) + "\n").encode("utf-8")
        self.assertTrue((folder / trial.OUTBOX).is_dir())
        (folder / trial.OUTBOX / trial.EVAL_OUTPUT).write_bytes(data)
        return {
            "messages": [trial.EvaluationDone(output=trial.ArtifactFile(
                path=trial.EVAL_OUTPUT, artifact=trial.ArtifactRef.from_bytes(data)))],
            "returncode": 0, "timed_out": False, "elapsed_seconds": 0.1, "vram_nvidia_smi": {},
        }

    def test_compare_expanded_scores_all_32_in_a_fresh_result_location(self):
        config, runtime, manifest, manifest_raw = self.prepared()
        original_train = self.layout.report("train").read_bytes()
        specs = []

        def run(layout, python, name, timeout, *, folder=None, stage_file=None):
            specs.append((folder, trial.EvalAttemptSpec.model_validate_json(
                (folder / trial.SPEC).read_bytes())))
            return self.fake_expanded_evaluation(layout, python, name, timeout, folder=folder, stage_file=stage_file)

        with patch.object(trial, "run_stage", side_effect=run):
            summary = trial.phase_compare_expanded(self.layout, Path("/usr/bin/python3"), 1, 64)

        self.assertEqual([folder for folder, _ in specs], [
            self.layout.expanded_eval_folder("base"), self.layout.expanded_eval_folder("adapter")])
        base_spec, adapter_spec = specs[0][1], specs[1][1]
        self.assertEqual((base_spec.config.model.kind, adapter_spec.config.model.kind), ("base", "adapter"))
        self.assertFalse(base_spec.adapter_files)
        self.assertEqual(len(adapter_spec.adapter_files), len(manifest.files))
        self.assertEqual(base_spec.config.protocol(config.precision).fingerprint(),
                         adapter_spec.config.protocol(config.precision).fingerprint())
        self.assertEqual((base_spec.config.case_count, adapter_spec.config.case_count), (32, 32))
        self.assertEqual((base_spec.config.request.suite.dataset_id, base_spec.config.request.suite.version_id),
                         (trial.EXPANDED_SUITE_ID, trial.EXPANDED_SUITE_VERSION))
        self.assertEqual((base_spec.config.protocol(config.precision).decoding,
                          base_spec.config.protocol(config.precision).max_new_tokens), ("greedy", 64))
        self.assertEqual(adapter_spec.config.overlap, 0)

        base = json.loads(self.layout.expanded_report("eval-base").read_bytes())
        adapter = json.loads(self.layout.expanded_report("eval-adapter").read_bytes())
        self.assertEqual(len(base["results"]), 32)
        self.assertEqual((base["metrics"]["overall"]["correct"], adapter["metrics"]["overall"]["correct"]), (0, 32))
        self.assertEqual(base["protocol_sha256"], adapter["protocol_sha256"])
        self.assertEqual(summary["phase"], "compare-expanded")
        self.assertEqual(summary["held_out_rows"], 32)
        self.assertEqual(summary["result_location"], "expanded/reports")
        self.assertEqual(summary["suite"]["version_id"], trial.EXPANDED_SUITE_VERSION)
        self.assertTrue(summary["adapter_files_unchanged"])
        self.assertEqual(summary["adapter"]["files"], {file.path: file.artifact.sha256 for file in manifest.files})
        self.assertEqual([group["group"] for group in summary["groups"]], list(trial.EXPANDED_GROUP_NAMES))
        self.assertEqual([len(group["rows"]) for group in summary["groups"]], [8, 8, 8, 8])
        self.assertEqual([group["paired"]["fixed"] for group in summary["groups"]], [8, 8, 8, 8])
        self.assertEqual([row["change"] for row in summary["comparison"]["rows"]][:3], ["fixed"] * 3)
        self.assertEqual(summary["errors"], [])
        self.assertEqual(summary["truncation"], [])

        # The eight-case evidence and result folders are untouched.
        self.assertEqual(self.layout.report("train").read_bytes(), original_train)
        self.assertFalse(self.layout.report("eval-base").exists())
        self.assertFalse(self.layout.report("eval-adapter").exists())
        self.assertFalse(self.layout.report("compare").exists())
        self.assertFalse(self.layout.eval_folder("base").exists())
        self.assertFalse(self.layout.eval_folder("adapter").exists())

    def test_compare_expanded_keeps_the_existing_eight_case_comparison_and_adapter_unchanged(self):
        self.prepared()
        with patch.object(trial, "run_stage", side_effect=self.fake_evaluation):
            trial.phase_compare(self.layout, Path("/usr/bin/python3"), 1, 16)
        paths = [self.layout.report(name) for name in ("eval-base", "eval-adapter", "compare")]
        before = {path: path.read_bytes() for path in paths}
        attempt_before = trial.attempt_sha256(self.layout.folder)

        with patch.object(trial, "run_stage", side_effect=self.fake_expanded_evaluation):
            summary = trial.phase_compare_expanded(self.layout, Path("/usr/bin/python3"), 1, 64)

        self.assertEqual({path: path.read_bytes() for path in paths}, before)
        self.assertEqual(trial.attempt_sha256(self.layout.folder), attempt_before)
        self.assertTrue(summary["adapter_files_unchanged"])
        self.assertEqual(summary["held_out_rows"], 32)

    def test_compare_expanded_records_per_group_errors_and_truncation(self):
        self.prepared()

        def run(layout, python, name, timeout, *, folder=None, stage_file=None):
            result = self.fake_expanded_evaluation(layout, python, name, timeout, folder=folder, stage_file=stage_file)
            spec = trial.EvalAttemptSpec.model_validate_json((folder / trial.SPEC).read_bytes())
            raw = [json.loads(line) for line in
                   (folder / trial.OUTBOX / trial.EVAL_OUTPUT).read_text(encoding="utf-8").splitlines()]
            if spec.config.model.kind == "base":
                raw[0].update(output_tokens=64, finish="length")
                raw[9].update(output="", output_tokens=0, finish="error", error_code="generation_failed")
            else:
                raw[17].update(output_tokens=64, finish="length")
            data = ("\n".join(json.dumps(item) for item in raw) + "\n").encode("utf-8")
            (folder / trial.OUTBOX / trial.EVAL_OUTPUT).write_bytes(data)
            result["messages"] = [trial.EvaluationDone(output=trial.ArtifactFile(
                path=trial.EVAL_OUTPUT, artifact=trial.ArtifactRef.from_bytes(data)))]
            return result

        with patch.object(trial, "run_stage", side_effect=run):
            summary = trial.phase_compare_expanded(self.layout, Path("/usr/bin/python3"), 1, 64)

        base, adapter = summary["groups"][0]["base"], summary["groups"][0]["adapter"]
        self.assertEqual((base["truncated"], base["failed"], adapter["truncated"]), (1, 0, 0))
        groups = summary["groups"]
        self.assertEqual([group["paired_total"] for group in groups], [8, 7, 8, 8])
        self.assertEqual([group["not_paired"] for group in groups], [0, 1, 0, 0])
        for group in groups:
            self.assertEqual(set(group["paired"]), {"fixed", "regressed", "still_correct", "still_wrong"})
            self.assertEqual(sum(group["paired"].values()), group["paired_total"])
        self.assertEqual([row["row_id"] for group in groups for row in group["rows"]
                          if row["change"] == "not_paired"], ["gemma-expanded:10"])
        self.assertEqual(summary["groups"][1]["base"]["failed"], 1)
        self.assertEqual(summary["groups"][2]["adapter"]["truncated"], 1)
        self.assertEqual(summary["groups"][1]["errors"]["base"], [
            {"row_id": "gemma-expanded:10", "finish": "error", "error_code": "generation_failed"}])
        self.assertEqual(summary["groups"][0]["truncation"]["base"], [
            {"row_id": "gemma-expanded:1", "output_tokens": 64}])
        self.assertEqual(summary["groups"][2]["truncation"]["adapter"], [
            {"row_id": "gemma-expanded:18", "output_tokens": 64}])
        self.assertEqual({item["target"] for item in summary["errors"]}, {"base"})
        self.assertEqual({(item["target"], item["row_id"]) for item in summary["truncation"]},
                         {("base", "gemma-expanded:1"), ("adapter", "gemma-expanded:18")})

    def test_compare_expanded_refuses_a_changed_frozen_fixture_before_writing(self):
        self.prepared()
        with tempfile.TemporaryDirectory() as temporary:
            changed = Path(temporary) / "gemma3-expanded-heldout-text.rows.jsonl"
            changed.write_bytes(b'{"row_id":"gemma-expanded:1"}\n')
            with patch.object(trial, "EXPANDED_FIXTURE", changed):
                with patch.object(trial, "run_stage") as run:
                    with self.assertRaisesRegex(SystemExit, "pinned"):
                        trial.phase_compare_expanded(self.layout, Path("/usr/bin/python3"), 1, 64)
            run.assert_not_called()
        self.assertFalse(self.layout.expanded.exists())

    def test_compare_expanded_reports_are_never_overwritten(self):
        self.prepared()
        trial.write_json_new(self.layout.expanded_report("compare"), {"passed": True})
        with patch.object(trial, "run_stage") as run:
            with self.assertRaisesRegex(SystemExit, "already exists"):
                trial.phase_compare_expanded(self.layout, Path("/usr/bin/python3"), 1, 64)
        run.assert_not_called()


class CompareInvocationTests(TestCase):
    def test_compare_is_an_opt_in_cli_command_with_a_deterministic_reply_limit(self):
        with tempfile.TemporaryDirectory() as temporary:
            scratch = Path(temporary) / "scratch"
            scratch.mkdir()
            seen = {}

            def compare(layout, python, timeout, max_new_tokens):
                seen.update(scratch=layout.scratch, python=python, timeout=timeout, max_new_tokens=max_new_tokens)
                return {"passed": True}

            with patch.object(trial, "phase_compare", side_effect=compare):
                with redirect_stdout(io.StringIO()):
                    status = trial.main([
                        "compare", "--scratch", str(scratch), "--python", sys.executable,
                        "--timeout", "12", "--max-new-tokens", "32",
                    ])
            self.assertEqual(status, 0)
            self.assertEqual(seen, {
                "scratch": scratch, "python": Path(sys.executable), "timeout": 12.0, "max_new_tokens": 32,
            })

    def test_compare_expanded_is_an_opt_in_cli_command_with_no_suite_selector(self):
        with tempfile.TemporaryDirectory() as temporary:
            scratch = Path(temporary) / "scratch"
            scratch.mkdir()
            seen = {}

            def compare_expanded(layout, python, timeout, max_new_tokens):
                seen.update(scratch=layout.scratch, python=python, timeout=timeout, max_new_tokens=max_new_tokens)
                return {"passed": True}

            with patch.object(trial, "phase_compare_expanded", side_effect=compare_expanded):
                with redirect_stdout(io.StringIO()):
                    status = trial.main([
                        "compare-expanded", "--scratch", str(scratch), "--python", sys.executable,
                        "--timeout", "12", "--max-new-tokens", "64",
                    ])
            self.assertEqual(status, 0)
            self.assertEqual(seen, {
                "scratch": scratch, "python": Path(sys.executable), "timeout": 12.0, "max_new_tokens": 64,
            })
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    trial.main([
                        "compare-expanded", "--scratch", str(scratch), "--python", sys.executable,
                        "--suite", str(scratch / "suite.jsonl"),
                    ])


class ResumeTests(Scratch):
    CHECKPOINT_FILES = {
        "adapter_config.json": b'{"base": "pinned"}\n',
        "adapter_model.safetensors": b"checkpoint weights\n",
        "optimizer.pt": b"optimizer state\n",
        "scheduler.pt": b"scheduler state\n",
        "rng_state.pth": b"rng state\n",
        "trainer_state.json": b'{"global_step": 10, "epoch": 0.5}\n',
    }

    def original(self, *, steps=12, checkpoint_step=10):
        """A passed 12-step attempt with a saved, resumable checkpoint at step 10."""
        trial.stage_assets(self.layout, self.assets, None)
        trial.prepare(self.layout, steps, 1, 256)
        spec = trial.load_spec(self.layout)
        config = trial.finalize_precision(spec.config, "bf16")
        runtime = trial.RuntimeFingerprint(runtime_id=config.recipe.runtime_id, packages={"torch": "test"})
        trial.write_new(self.layout.folder / trial.CONFIG, config.model_dump_json().encode("utf-8"))
        trial.write_new(self.layout.folder / trial.RUNTIME, runtime.model_dump_json().encode("utf-8"))
        folder = self.layout.folder / trial.OUTBOX / trial.CHECKPOINTS / str(checkpoint_step)
        folder.mkdir(mode=0o700, parents=True)
        files = dict(self.CHECKPOINT_FILES)
        if checkpoint_step != 10:
            files["trainer_state.json"] = json.dumps({"global_step": checkpoint_step, "epoch": 0.5}).encode()
        for name, data in files.items():
            (folder / name).write_bytes(data)
        checkpoints = trial.checkpoint_manifests(self.layout, config, runtime)
        trial.write_json_new(self.layout.report("train"), {
            "passed": True, "checkpoints": checkpoints,
        })
        trial.write_json_new(self.layout.report("preflight"), {
            "passed": True, "precision": "bf16", "runtime": json.loads(runtime.model_dump_json()),
        })
        return spec, config, runtime

    def test_prepare_resume_copies_the_verified_checkpoint_into_a_fresh_attempt(self):
        source, config, _ = self.original()
        before = trial.attempt_sha256(self.layout.folder)
        prepared, provenance = trial.prepare_resume(self.layout, 10)

        self.assertEqual(trial.attempt_sha256(self.layout.folder), before)
        self.assertEqual(prepared.attempt_id, trial.RESUME_ATTEMPT_ID)
        self.assertNotEqual(prepared.attempt_id, source.attempt_id)
        self.assertEqual(prepared.run_id, source.run_id)
        self.assertEqual(prepared.config, config)
        self.assertEqual(prepared.start_checkpoint.global_step, 10)
        self.assertEqual(prepared.start_checkpoint.attempt_id, trial.ATTEMPT_ID)
        self.assertEqual(prepared.start_checkpoint.checkpoint_id, trial.checkpoint_id(trial.ATTEMPT_ID, 10))
        self.assertEqual(provenance["checkpoint_step"], 10)
        self.assertEqual(provenance["source_attempt_id"], trial.ATTEMPT_ID)
        self.assertEqual(provenance["resumed_attempt_id"], trial.RESUME_ATTEMPT_ID)
        self.assertEqual(provenance["source_attempt_sha256"], before)
        self.assertEqual(provenance["checkpoint_manifest_sha256"],
                         trial.ArtifactRef.from_bytes(
                             (self.layout.folder / trial.OUTBOX / trial.CHECKPOINTS / "10.manifest.json").read_bytes()
                         ).sha256)
        for file in prepared.start_checkpoint.files:
            copied = self.layout.resume_folder / trial.START_CHECKPOINT / file.path
            self.assertEqual(trial.ArtifactRef.from_bytes(copied.read_bytes()), file.artifact)
        for file in (*source.train, *source.validation):
            copied = self.layout.resume_folder / file.path
            self.assertEqual(trial.ArtifactRef.from_bytes(copied.read_bytes()), file.artifact)

    def test_prepare_resume_refuses_a_changed_checkpoint_before_creating_outputs(self):
        self.original()
        checkpoint = self.layout.folder / trial.OUTBOX / trial.CHECKPOINTS / "10"
        (checkpoint / "adapter_model.safetensors").write_bytes(b"changed")
        changed = trial.attempt_sha256(self.layout.folder)
        with self.assertRaisesRegex(SystemExit, "files don't match"):
            trial.prepare_resume(self.layout, 10)
        self.assertFalse(os.path.lexists(self.layout.resume_folder))
        self.assertFalse(os.path.lexists(self.layout.report("resume")))
        self.assertEqual(trial.attempt_sha256(self.layout.folder), changed)

    def test_prepare_resume_refuses_a_report_that_does_not_record_the_step(self):
        self.original()
        (self.layout.report("train")).write_bytes(json.dumps({"passed": True, "checkpoints": []}).encode())
        with self.assertRaisesRegex(SystemExit, "doesn't record a resumable checkpoint at step 10"):
            trial.prepare_resume(self.layout, 10)
        self.assertFalse(os.path.lexists(self.layout.resume_folder))

    def test_phase_resume_runs_preflight_and_train_only_in_the_fresh_attempt(self):
        source, config, runtime = self.original()
        source_report = self.layout.report("train").read_bytes()
        before = trial.attempt_sha256(self.layout.folder)
        seen = []

        def run(layout, python, name, timeout, *, folder=None, stage_file=None):
            seen.append((name, folder))
            if name == "preflight":
                return {
                    "messages": [trial.PreflightOutcome(runtime=runtime, precision="bf16")],
                    "returncode": 0, "timed_out": False, "elapsed_seconds": 0.1, "vram_nvidia_smi": {},
                }
            self.assertEqual(name, "train")
            spec = trial.load_spec(layout, folder)
            self.assertEqual(spec.start_checkpoint.global_step, 10)
            model = folder / trial.OUTBOX / trial.MODEL
            model.mkdir(mode=0o700, parents=True)
            (model / "adapter_config.json").write_bytes(b'{"base": "pinned"}\n')
            (model / "adapter_model.safetensors").write_bytes(b"resumed weights\n")
            return {
                "messages": [
                    trial.MetricPoint(type="metric", step=11, epoch=1.0, loss=0.2),
                    trial.MetricPoint(type="metric", step=12, epoch=1.0, loss=0.1),
                    trial.TrainingDone(metrics=TrainingMetrics(
                        global_steps=12, supervised_tokens=100, final_train_loss=0.1,
                        final_eval_loss=None, peak_vram_mib=1)),
                ],
                "returncode": 0, "timed_out": False, "elapsed_seconds": 0.1, "vram_nvidia_smi": {},
            }

        with patch.object(trial, "run_stage", side_effect=run):
            summary = trial.phase_resume(self.layout, Path("/usr/bin/python3"), 1, 10)

        self.assertTrue(summary["passed"])
        self.assertEqual([name for name, _ in seen], ["preflight", "train"])
        self.assertTrue(all(folder == self.layout.resume_folder for _, folder in seen))
        self.assertEqual(summary["source"]["checkpoint_step"], 10)
        self.assertEqual(summary["source"]["checkpoint_id"], trial.checkpoint_id(trial.ATTEMPT_ID, 10))
        self.assertEqual(summary["resumed"], {"start_step": 10, "target_steps": 12, "steps": [11, 12]})
        self.assertTrue(summary["source_attempt_unchanged"])
        self.assertIn("doesn't compare", summary["scope"])
        self.assertEqual(self.layout.report("train").read_bytes(), source_report)
        self.assertEqual(trial.attempt_sha256(self.layout.folder), before)
        self.assertTrue(self.layout.report("resume-preflight").exists())
        resumed = json.loads(self.layout.report("resume-train").read_bytes())
        self.assertTrue(resumed["passed"])
        self.assertEqual(resumed["start_checkpoint"], {
            "checkpoint_id": trial.checkpoint_id(trial.ATTEMPT_ID, 10), "global_step": 10,
            "run_id": trial.RUN_ID, "attempt_id": trial.ATTEMPT_ID,
        })
        self.assertEqual([point["step"] for point in resumed["train"]["losses"]], [11, 12])
        self.assertEqual(resumed["config_sha256"], config.config_sha256)

    def test_phase_resume_refuses_a_worker_runtime_the_checkpoint_cannot_resume_on(self):
        _, _, runtime = self.original()
        other = runtime.model_copy(update={"packages": {"torch": "different"}})
        seen = []

        def run(layout, python, name, timeout, *, folder=None, stage_file=None):
            seen.append(name)
            return {
                "messages": [trial.PreflightOutcome(runtime=other, precision="bf16")],
                "returncode": 0, "timed_out": False, "elapsed_seconds": 0.1, "vram_nvidia_smi": {},
            }

        with patch.object(trial, "run_stage", side_effect=run):
            summary = trial.phase_resume(self.layout, Path("/usr/bin/python3"), 1, 10)
        self.assertFalse(summary["passed"])
        self.assertEqual(summary["failure"]["code"], "checkpoint_incompatible")
        self.assertEqual(seen, ["preflight"])
        self.assertFalse(self.layout.report("resume-train").exists())

    def test_resume_outputs_are_never_overwritten(self):
        self.original()
        trial.write_json_new(self.layout.report("resume"), {"passed": True})
        with patch.object(trial, "run_stage") as run:
            with self.assertRaisesRegex(SystemExit, "already exists"):
                trial.phase_resume(self.layout, Path("/usr/bin/python3"), 1, 10)
        run.assert_not_called()


class ResumeInvocationTests(TestCase):
    def test_resume_is_an_opt_in_cli_command_with_a_checkpoint_step(self):
        with tempfile.TemporaryDirectory() as temporary:
            scratch = Path(temporary) / "scratch"
            scratch.mkdir()
            seen = {}

            def resume(layout, python, timeout, step):
                seen.update(scratch=layout.scratch, python=python, timeout=timeout, step=step)
                return {"passed": True}

            with patch.object(trial, "phase_resume", side_effect=resume):
                with redirect_stdout(io.StringIO()):
                    status = trial.main([
                        "resume", "--scratch", str(scratch), "--python", sys.executable,
                        "--timeout", "12", "--checkpoint-step", "10",
                    ])
            self.assertEqual(status, 0)
            self.assertEqual(seen, {
                "scratch": scratch, "python": Path(sys.executable), "timeout": 12.0, "step": 10,
            })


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


class ContextRowsTests(TestCase):
    def test_rows_are_deterministic_near_the_limit_and_independent_of_every_fixture(self):
        rows, report = trial.build_context_rows(ContextTokenizer(), context_recipe(), seed=11)
        self.assertEqual(len(rows), trial.CONTEXT_TRAIN_ROWS)
        self.assertEqual([row.row_id for row in rows],
                         [f"gemma-context-train-{index}" for index in range(1, len(rows) + 1)])
        self.assertTrue(report["passed"])
        self.assertTrue(report["no_truncation"])
        self.assertTrue(report["all_within_limit"])
        self.assertGreaterEqual(report["min_input_tokens"], trial.CONTEXT_MIN_TOKENS)
        self.assertLessEqual(report["max_input_tokens"], trial.CONTEXT_MAX_SEQ_LENGTH)
        self.assertGreater(report["min_supervised_tokens"], 0)
        self.assertTrue(all(record["within_limit"] and record["truncated"] is False for record in report["rows"]))
        self.assertTrue(all(record["labels_match_inputs"] for record in report["rows"]))
        self.assertTrue(all(record["direct_tokenization_matches"] for record in report["rows"]))
        self.assertEqual(report["independence"], {
            "overlap": 0, "compared_fixture_rows": len(trial._context_fixture_rows()), "row_ids_unique": True,
        })
        self.assertEqual(trial.count_overlap([trial.case_from_row(row) for row in rows],
                                             trial._context_fixture_rows()), 0)

        again, again_report = trial.build_context_rows(ContextTokenizer(), context_recipe(), seed=11)
        self.assertEqual(again, rows)
        self.assertEqual(again_report, report)
        self.assertTrue(all(not row.tools and case_from_row(row).kind == "text" for row in rows))

    def test_generation_refuses_an_impossible_token_target(self):
        with self.assertRaisesRegex(SystemExit, "token target"):
            trial.build_context_rows(ContextTokenizer(), context_recipe(), max_seq_length=200, min_tokens=960)

    def test_a_report_that_admits_truncation_or_changed_bytes_is_refused(self):
        rows, shard, report = synthetic_context()
        self.assertEqual(trial.check_context_probe(report, shard), rows)
        truncated = json.loads(json.dumps(report))
        truncated["rows"][0]["truncated"] = True
        with self.assertRaisesRegex(SystemExit, "truncated"):
            trial.check_context_probe(truncated, shard)
        changed = json.loads(json.dumps(report))
        changed["dataset_sha256"] = "0" * 64
        with self.assertRaisesRegex(SystemExit, "changed after they were measured"):
            trial.check_context_probe(changed, shard)


class ContextPrepareTests(Scratch):
    def prepared(self):
        rows, shard, report = synthetic_context()
        recipe = trial.trial_recipe((RUNTIME / "uv.lock").read_bytes())
        return rows, shard, recipe, trial.prepare_context(self.layout, recipe, rows, shard, report)

    def test_prepare_context_uses_a_separate_batch_one_three_step_attempt(self):
        trial.stage_assets(self.layout, self.assets, None)
        rows, shard, recipe, plan = self.prepared()
        self.assertEqual(plan["settings"]["max_steps"], 3)
        self.assertEqual(plan["settings"]["per_device_batch_size"], 1)
        self.assertEqual(plan["settings"]["gradient_accumulation_steps"], 1)
        self.assertEqual(plan["settings"]["max_seq_length"], 1024)
        self.assertEqual(plan["train_rows"], len(rows))
        self.assertEqual(plan["validation_rows"], 0)
        self.assertTrue(plan["ordinary_smoke_unchanged"])
        self.assertFalse(os.path.lexists(self.layout.folder))
        self.assertFalse(os.path.lexists(self.layout.plan))
        self.assertTrue(self.layout.context_folder.is_dir())
        spec = trial.load_spec(self.layout, self.layout.context_folder)
        self.assertEqual((spec.run_id, spec.attempt_id), (trial.CONTEXT_RUN_ID, trial.CONTEXT_ATTEMPT_ID))
        self.assertEqual(spec.validation, ())
        self.assertIsNone(spec.config.validation_dataset)
        self.assertEqual(spec.config.effective_batch_size, 1)
        self.assertEqual((self.layout.context_folder / spec.train[0].path).read_bytes(), shard)
        manifest = json.loads((self.layout.context_datasets / "train" / "manifest.json").read_bytes())
        self.assertEqual((manifest["validation"]["total_rows"], manifest["shards"][0]["row_count"]),
                         (len(rows), len(rows)))
        self.assertEqual(manifest["sources"][0]["artifact"]["sha256"], trial.ArtifactRef.from_bytes(shard).sha256)
        self.assertEqual(json.loads(self.layout.context_plan.read_bytes()), plan)
        with self.assertRaisesRegex(SystemExit, "already has a long-context attempt"):
            trial.prepare_context(self.layout, recipe, rows, shard, {"min_input_tokens": 960,
                                                                     "max_input_tokens": 1024})

    def test_context_reports_and_outputs_are_never_overwritten(self):
        trial.stage_assets(self.layout, self.assets, None)
        _, _, recipe, _ = self.prepared()
        with self.assertRaisesRegex(SystemExit, "already has a long-context attempt"):
            trial.prepare_context(self.layout, recipe, (), b"", {"min_input_tokens": 1, "max_input_tokens": 1})


class ContextGuardTests(Scratch):
    def test_context_refuses_a_scratch_that_already_holds_the_ordinary_smoke(self):
        trial.stage_assets(self.layout, self.assets, None)
        trial.prepare(self.layout, None, None, None)
        with patch.object(trial, "run_context_probe") as probe:
            with self.assertRaisesRegex(SystemExit, "separate fresh scratch"):
                trial.phase_context(self.layout, Path("/usr/bin/python3"), 1)
        probe.assert_not_called()

    def test_context_requires_staged_assets_before_the_probe(self):
        with patch.object(trial, "run_context_probe") as probe:
            with self.assertRaisesRegex(SystemExit, "Run stage-assets first"):
                trial.phase_context(self.layout, Path("/usr/bin/python3"), 1)
        probe.assert_not_called()

    def test_context_runs_preflight_and_train_only_in_the_separate_attempt(self):
        trial.stage_assets(self.layout, self.assets, None)
        rows, shard, report = synthetic_context()
        seen = []

        def probe(layout, python, recipe, timeout):
            layout.context_shard.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            trial.write_new(layout.context_shard, shard)
            trial.write_json_new(layout.report("context-tokenize"), report)
            return report

        def preflight(layout, python, timeout, *, folder=None, report_name="preflight"):
            seen.append(("preflight", folder, report_name))
            return {"passed": True, "failure": None, "precision": "bf16"}

        def train(layout, python, timeout, *, folder=None, report_name="train", preflight_report="preflight"):
            seen.append(("train", folder, report_name, preflight_report))
            return {
                "passed": True, "failure": None, "config_sha256": "c" * 64, "precision": "bf16",
                "elapsed_seconds": 1.0,
                "train": {"global_steps": 3, "supervised_tokens": sum(r["supervised_tokens"] for r in report["rows"]),
                          "final_train_loss": 0.1,
                          "all_finite": True},
                "vram": {"torch_peak_reserved_mib": 3000, "gpu_peak_growth_mib": 3200},
            }

        with patch.object(trial, "run_context_probe", side_effect=probe), \
                patch.object(trial, "phase_preflight", side_effect=preflight), \
                patch.object(trial, "phase_train", side_effect=train):
            summary = trial.phase_context(self.layout, Path("/usr/bin/python3"), 1)

        self.assertTrue(summary["passed"])
        self.assertEqual([(name, folder) for name, folder, *_ in seen],
                         [("preflight", self.layout.context_folder), ("train", self.layout.context_folder)])
        self.assertEqual(seen[0][2], "context-preflight")
        self.assertEqual(seen[1][2:], ("context-train", "context-preflight"))
        self.assertEqual(summary["plan"]["settings"]["max_steps"], 3)
        self.assertEqual(summary["plan"]["settings"]["per_device_batch_size"], 1)
        self.assertEqual(summary["tokenize"]["max_input_tokens"], report["max_input_tokens"])
        self.assertEqual(summary["train"]["global_steps"], 3)
        self.assertTrue(self.layout.report("context").exists())
        self.assertFalse(self.layout.report("train").exists())
        self.assertFalse(os.path.lexists(self.layout.folder))

    def test_context_success_requires_steps_finite_loss_matching_tokens_and_memory(self):
        metrics = {"global_steps": 3, "supervised_tokens": 1196, "all_finite": True}
        report = {"passed": True, "train": metrics, "vram": {"torch_peak_reserved_mib": 1276}}
        self.assertIsNone(trial.context_training_failure(report, 1196))
        for changed in ({"global_steps": 2}, {"all_finite": None}, {"supervised_tokens": 1195}):
            with self.subTest(changed=changed):
                self.assertEqual(trial.context_training_failure(
                    {**report, "train": metrics | changed}, 1196)["code"], "incomplete_context_evidence")
        self.assertEqual(trial.context_training_failure(
            {**report, "vram": {}}, 1196)["code"], "incomplete_context_evidence")

    def test_context_refuses_a_probe_that_did_not_prove_untruncated_rows(self):
        trial.stage_assets(self.layout, self.assets, None)
        rows, shard, report = synthetic_context()
        bad = json.loads(json.dumps(report))
        bad["no_truncation"] = False

        def probe(layout, python, recipe, timeout):
            layout.context_shard.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            trial.write_new(layout.context_shard, shard)
            trial.write_json_new(layout.report("context-tokenize"), bad)
            return bad

        with patch.object(trial, "run_context_probe", side_effect=probe), \
                patch.object(trial, "phase_preflight") as preflight:
            with self.assertRaisesRegex(SystemExit, "didn't prove an untruncated"):
                trial.phase_context(self.layout, Path("/usr/bin/python3"), 1)
        preflight.assert_not_called()
        self.assertFalse(self.layout.report("context").exists())


class ContextProbeInvocationTests(TestCase):
    def test_probe_uses_the_locked_python_offline_and_with_no_cuda(self):
        with tempfile.TemporaryDirectory() as temporary:
            layout = trial.Layout(Path(temporary) / "scratch")
            layout.scratch.mkdir()
            recipe = trial.trial_recipe((RUNTIME / "uv.lock").read_bytes())
            seen = {}

            def run(command, **kwargs):
                seen.update(command=command, **kwargs)
                trial.write_json_new(layout.report("context-tokenize"), {"passed": True})
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with patch.object(trial.subprocess, "run", side_effect=run):
                report = trial.run_context_probe(layout, Path("/usr/bin/python3"), recipe, 12)

            self.assertEqual(report, {"passed": True})
            self.assertEqual(seen["command"][:3], ["/usr/bin/python3", "-P", str(trial.CONTEXT_PROBE_FILE)])
            self.assertIn("--snapshot", seen["command"])
            self.assertEqual(seen["env"]["CUDA_VISIBLE_DEVICES"], "")
            self.assertEqual(seen["env"]["HF_HUB_OFFLINE"], "1")
            self.assertEqual(seen["env"]["HF_HUB_CACHE"], str(layout.hub))
            self.assertTrue(seen["env"]["PYTHONPATH"].startswith(str(trial.HERE)))
            self.assertEqual(seen["cwd"], layout.scratch)
            self.assertEqual(seen["timeout"], 12)


class ContextInvocationTests(TestCase):
    def test_context_is_an_opt_in_cli_command(self):
        with tempfile.TemporaryDirectory() as temporary:
            scratch = Path(temporary) / "scratch"
            scratch.mkdir()
            seen = {}

            def context(layout, python, timeout):
                seen.update(scratch=layout.scratch, python=python, timeout=timeout)
                return {"passed": True}

            with patch.object(trial, "phase_context", side_effect=context):
                with redirect_stdout(io.StringIO()):
                    status = trial.main([
                        "context", "--scratch", str(scratch), "--python", sys.executable, "--timeout", "12",
                    ])
            self.assertEqual(status, 0)
            self.assertEqual(seen, {"scratch": scratch, "python": Path(sys.executable), "timeout": 12.0})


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
