"""The real training stages, with stand-ins only for the ML libraries, hardware, and download."""

import importlib
import io
import json
import math
import os
import signal
import sys
from contextlib import chdir
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

from fake_stage import load_stage
from local_client import TestClient
from run_controls import retry
from sft_controller import RECIPE, ROOT
from test_sft_checkpoints import CheckpointTestCase
from test_sft_jobs import FIXTURES

from modelforge.api import local_app
from modelforge.base_snapshot import BaseModelUnavailableError
from modelforge.chat_rendering import RecipeRefusedError, RenderError
from modelforge.dataset_contracts import DatasetManifest
from modelforge.local_attempt_host import LocalAttemptHost
from modelforge.sft_jobs import SftCoordinator, load_training_setup
from modelforge.training_contracts import (
    SETTING_FIELDS,
    ModelArtifactManifest,
    ResolvedSftConfig,
    finalize_precision,
    resolve_sft_request,
)
from modelforge.unsloth_loading import (
    AdapterError,
    load_adapter,
    load_adapter_weights,
    load_base_model,
    load_tokenizer,
    pin_adapter_base,
)
from modelforge.worker_preflight import STAGE_FILE

TESTS = Path(__file__).resolve().parent
TEMPLATE = "stand-in template"
BASE = RECIPE.base_model
TEST_RECIPE = RECIPE.model_copy(update={"chat_template_sha256": sha256(TEMPLATE.encode()).hexdigest()})
SNAPSHOT = f"hub/models--{BASE.repo_id.replace('/', '--')}/snapshots/{BASE.revision}"
V1_CONFIG = ResolvedSftConfig.model_validate_json(
    (ROOT / "docs/tasks/evidence/mf-003a/resolved-config.json").read_text())
MODEL_FILES = {
    "adapter_config.json", "adapter_model.safetensors", "chat_template.jinja", "tokenizer.json", "tokenizer_config.json",
}
STATE_FILES = {"optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json"}


def make_snapshot(control):
    folder = control / SNAPSHOT
    folder.mkdir(parents=True)
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"):
        (folder / name).write_text("{}")
    (folder / "chat_template.jinja").write_text(TEMPLATE)
    return folder


class WorkerTestCase(CheckpointTestCase):
    def setUp(self):
        super().setUp()
        self.snapshot = make_snapshot(self.control)
        self.ml()

    def ml(self, **plan):
        draft = self.control / "ml.draft"
        draft.write_text(json.dumps({"snapshot": SNAPSHOT, **plan}))
        draft.replace(self.control / "ml.json")

    def new_coordinator(self, root=None):
        command = (sys.executable, sys.executable, str(TESTS / "fake_stage.py"), str(self.control))
        host = LocalAttemptHost(root or self.root, command)
        return SftCoordinator(self.ledger, self.store, host, {RECIPE.recipe_id: TEST_RECIPE})

    def logged(self, event, **values):
        path = self.control / "ml.jsonl"
        found = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        return [item for item in found if item["event"] == event and values.items() <= item.items()]

    def clear_log(self):
        (self.control / "ml.jsonl").unlink(missing_ok=True)

    def settings(self, **changes):
        sft = self.request.sft
        self.request = self.request.model_copy(update={"sft": sft.model_copy(update={
            "settings": sft.settings.model_copy(update=changes)})})

    def without_validation(self):
        self.request = self.request.model_copy(update={
            "sft": self.request.sft.model_copy(update={"validation_dataset": None})})

    def use_shortest_rows(self, count):
        """Train on only the shortest fixture rows, without validation."""
        lines = (FIXTURES / "spike-train.rows.jsonl").read_bytes().splitlines(keepends=True)
        content = b"".join(sorted(lines, key=len)[:count])
        manifest = json.loads((FIXTURES / "spike-train.manifest.json").read_bytes())
        manifest.update(
            dataset_id="ds_short", version_id="dsv_short_1",
            shards=[{"artifact": self.store.artifacts.put(io.BytesIO(content)).model_dump(), "row_count": count}],
            validation={"total_rows": count, "accepted_rows": count, "rejected_rows": 0})
        reference = self.store.publish(DatasetManifest.model_validate_json(json.dumps(manifest)))
        self.without_validation()
        dataset = self.request.sft.train_dataset.model_copy(update={
            "dataset_id": "ds_short", "version_id": "dsv_short_1", "manifest": reference})
        self.request = self.request.model_copy(update={
            "sft": self.request.sft.model_copy(update={"train_dataset": dataset})})

    def losses(self, run, name="loss"):
        """The latest value reported for each step."""
        return {event.payload.step: getattr(event.payload, name) for event in self.events(run)
                if event.payload.type == "metric" and getattr(event.payload, name) is not None}

    def adapter(self, run):
        (file,) = [item for item in self.ledger.artifact(run.run_id).files if item.path == "adapter_model.safetensors"]
        with self.store.artifacts.open(file.artifact) as stream:
            return stream.read()

    def assert_succeeded(self, run):
        output = self.folder(run) / "worker.log"
        self.assertEqual(self.outcome(run), ("succeeded", None), (run.error, output.exists() and output.read_text()))
        return self.ledger.artifact(run.run_id)

    def fails_with(self, expected, *, key=None, **plan):
        self.ml(**plan)
        run = self.finish(self.submit(key or json.dumps(plan)))
        self.assertEqual(self.outcome(run), expected, run.error)
        self.assertNotIn("private details", "".join(event.model_dump_json() for event in self.events(run)))
        self.assertIsNone(run.artifact)
        return run


class TrainingTests(WorkerTestCase):
    def test_a_whole_run_uses_the_pinned_model_and_publishes_no_local_paths(self):
        run = self.finish(self.submit())
        artifact = self.assert_succeeded(run)
        self.assertEqual(sorted(self.losses(run)), list(range(1, 31)))
        self.assertEqual(sorted(self.losses(run, "eval_loss")), [10, 20, 30])
        self.assertEqual(self.steps(run, "checkpoint_saved"), [[10, 20, 30]])
        self.assertEqual((artifact.metrics.global_steps, artifact.metrics.peak_vram_mib), (30, 100))
        self.assertEqual((artifact.metrics.final_train_loss, artifact.metrics.final_eval_loss),
                         (self.losses(run)[30], self.losses(run, "eval_loss")[30]))
        self.assertEqual(artifact.metrics.supervised_tokens, self.assistant_characters())
        metrics = [event.payload for event in self.events(run) if event.payload.type == "metric"]
        # An infinite gradient norm is left out. It's normal while an fp16 scaler adjusts.
        self.assertEqual([metrics[0].grad_norm, metrics[1].grad_norm], [None, 1.0])

        # Only preflight can download anything. Every load uses the pinned folder.
        self.assertEqual([(item["stage"], item["local_files_only"]) for item in self.logged("snapshot")],
                         [("preflight", False), ("train", True), ("verify", True)])
        self.assertEqual({item["revision"] for item in self.logged("snapshot")}, {BASE.revision})
        loads = self.logged("load_model")
        self.assertEqual([(item["name"], item["offline"], item["gpus"], item["dtype"], item["load_in_4bit"])
                          for item in loads], [(str(self.snapshot), "1", "0", "bfloat16", True)] * 2)
        for item in loads:
            self.assertEqual(item["options"], {
                "token": False, "trust_remote_code": False, "use_exact_model_name": True, "local_files_only": True,
            })
        tokenizers = self.logged("load_tokenizer")
        self.assertEqual({item["folder"] for item in tokenizers},
                         {str(self.snapshot), str(self.folder(run) / "outbox/model")})
        for item in tokenizers:
            self.assertEqual(item["options"], {
                "local_files_only": True, "trust_remote_code": False, "token": False, "padding_side": "right"})
        # Unsloth is imported before the libraries it changes, and preflight doesn't need it.
        imports = self.logged("import")
        self.assertEqual([item["after"] for item in imports if item["name"] == "unsloth"], [[], []])
        self.assertEqual(len({item["pid"] for item in self.logged("stage")}), 3)

        self.assertEqual({file.path for file in artifact.files}, MODEL_FILES)
        for checkpoint in self.checkpoints(run):
            self.assertEqual({file.path for file in self.manifest(checkpoint).files}, MODEL_FILES | STATE_FILES)
        folders = [self.stored(checkpoint) for checkpoint in self.checkpoints(run)]
        content = {str(path): path.read_bytes() for folder in folders for path in folder.iterdir()}
        for file in artifact.files:
            with self.store.artifacts.open(file.artifact) as stream:
                content[f"model/{file.path}"] = stream.read()
        for name, data in content.items():
            self.assertNotIn(str(self.temporary).encode(), data, name)
            if name.endswith("adapter_config.json"):
                saved = json.loads(data)
                self.assertEqual((saved["base_model_name_or_path"], saved["revision"], saved["r"]),
                                 (BASE.repo_id, BASE.revision, 16))

    def assistant_characters(self):
        """Each character is a token. Only assistant text, calls, and the end marker receive loss."""
        total = 0
        for line in (ROOT / "runtimes/unsloth/fixtures/spike-train.rows.jsonl").read_text().splitlines():
            for message in json.loads(line)["messages"]:
                if message["role"] == "assistant":
                    calls = "".join(json.dumps({"name": call["name"], "arguments": call["arguments"]})
                                    for call in message.get("tool_calls", ()))
                    total += len(f"{(message.get('content') or '').strip()}{calls}<end>")
        return total

    def test_a_resumed_run_matches_an_uninterrupted_one(self):
        reference = self.finish(self.submit("reference"))
        self.assert_succeeded(reference)
        self.ml(kill_at=17)
        run = self.finish(self.submit("resumed"))
        self.assertEqual(self.outcome(run), ("interrupted", "runtime_error"))
        self.ml()
        retry(self.ledger, run.run_id, run.attempt_id)
        self.clear_log()
        run = self.finish(run)
        self.assert_succeeded(run)
        self.assertEqual(self.steps(run, "checkpoint_saved"), [[10], [20, 30]])
        self.assertEqual(self.starts(run)[-1][1], 10)
        for name in ("loss", "eval_loss"):
            self.assertEqual(self.losses(run, name), self.losses(reference, name))
        self.assertEqual(self.adapter(run), self.adapter(reference))
        checkpoint = str(self.folder(run) / "inputs/checkpoint")
        self.assertEqual([item["checkpoint"] for item in self.logged("train")], [checkpoint])
        # The strict check comes before Trainer's own load, which only warns.
        self.assertEqual([item["strict"] for item in self.logged("load_adapter", folder=checkpoint)], ["error", "warn"])
        self.assertIn("Resuming from step 10 of 30.", [
            event.payload.text for event in self.events(run) if event.payload.type == "log"])

    def test_resuming_after_the_last_step_never_trains_another_one(self):
        # Trainer would train step 31, because step 30 is partway through an epoch.
        cases = {
            "with evaluations": lambda: None,
            "evaluated only at the end": lambda: self.settings(eval_every_steps=None),
            "without validation": self.without_validation,
            "at the end of an epoch": lambda: self.settings(max_steps=24),
            "counted in epochs": lambda: self.settings(epochs=2),
        }
        original = self.request
        for name, change in cases.items():
            with self.subTest(name):
                self.request = original
                change()
                if name == "evaluated only at the end":
                    # The recipe has a default, so its recipe must change too.
                    defaults = TEST_RECIPE.defaults.model_copy(update={"eval_every_steps": None})
                    self.training.recipes = {
                        RECIPE.recipe_id: TEST_RECIPE.model_copy(update={"defaults": defaults})}
                else:
                    self.training.recipes = {RECIPE.recipe_id: TEST_RECIPE}
                self.ml()
                reference = self.finish(self.submit(f"{name} reference"))
                expected = self.assert_succeeded(reference).metrics
                self.ml(kill_verify=True)
                run = self.finish(self.submit(name))
                self.assertEqual(self.outcome(run), ("interrupted", "runtime_error"))
                self.clear_log()
                self.ml()
                retry(self.ledger, run.run_id, run.attempt_id)
                run = self.finish(run)
                artifact = self.assert_succeeded(run)
                self.assertEqual(self.logged("train"), [])
                self.assertEqual(len(self.logged("evaluate")), int(name == "evaluated only at the end"))
                self.assertEqual((artifact.metrics, self.adapter(run)), (expected, self.adapter(reference)))
                self.assertEqual(max(self.losses(run)), expected.global_steps)
                self.assertEqual(self.starts(run)[-1][1], expected.global_steps)

    def test_training_length_matches_trainer(self):
        for changes, steps in (
            ({"epochs": 1}, 12), ({"epochs": 2, "gradient_accumulation_steps": 5}, 10),
            ({"epochs": 1, "per_device_batch_size": 96}, 1), ({"max_steps": 7}, 7),
            ({"epochs": 1, "per_device_batch_size": 7, "gradient_accumulation_steps": 4}, 4),
        ):
            with self.subTest(changes):
                self.setUpRequest()
                self.settings(**changes)
                artifact = self.assert_succeeded(self.finish(self.submit(json.dumps(changes))))
                self.assertEqual(artifact.metrics.global_steps, steps)

    def setUpRequest(self):
        if not hasattr(self, "original_request"):
            self.original_request = self.request
        self.request = self.original_request

    def test_every_batch_keeps_its_labels_at_a_limit_that_is_not_a_multiple_of_eight(self):
        # Review finding: padding went past the limit. Unsloth cut the inputs, but not the labels.
        limit = 489
        self.assertNotEqual(limit % 8, 0)
        self.settings(max_steps=12, max_seq_length=limit - 1)
        self.fails_with(("failed", "dataset_incompatible"), key="too short")
        # The longest row has exactly this many tokens.
        self.settings(max_seq_length=limit)
        self.ml(kill_at=11)
        run = self.finish(self.submit("at the limit"))
        self.ml()
        retry(self.ledger, run.run_id, run.attempt_id)
        self.assert_succeeded(self.finish(run))
        self.assertEqual(len(self.logged("train")), 2)
        self.assertEqual(self.logged("wrong_labels"), [])

    def test_training_must_end_at_the_expected_step(self):
        run = self.fails_with(("interrupted", "runtime_error"), stop_at=5)
        self.assertIn("ended at step 5 instead of step 30", run.error.message)

    def test_bad_losses_fail_before_their_checkpoint_is_saved(self):
        # Without the stage's setting, Trainer would replace this loss with an average.
        for plan, step in (({"bad_loss_at": 10}, 10), ({"bad_eval_at": 20}, 20)):
            with self.subTest(plan):
                run = self.fails_with(("failed", "non_finite_loss"), **plan)
                self.assertIn(f"step {step}", run.error.message)
                self.assertEqual(self.steps(run, "checkpoint_saved"), [[10]] if step == 20 else [])

    def test_running_out_of_memory_fails_without_library_details(self):
        self.fails_with(("failed", "out_of_memory"), out_of_memory=True)
        self.ml(kill_at=17)
        run = self.finish(self.submit())
        self.ml(adapter_out_of_memory=True)
        retry(self.ledger, run.run_id, run.attempt_id)
        self.assertEqual(self.outcome(self.finish(run)), ("failed", "out_of_memory"))

    def test_no_other_model_is_ever_loaded(self):
        for plan in ({"other_model": "unsloth/other"}, {"silent_model": True}):
            with self.subTest(plan):
                self.clear_log()
                self.fails_with(("interrupted", "base_model_unavailable"), **plan)
                if "other_model" in plan:
                    self.assertEqual(self.logged("loaded"), [])
        # An adapter config in the base model's folder would make Unsloth load an unpinned model.
        (self.snapshot / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "unsloth/other"}))
        self.clear_log()
        self.fails_with(("interrupted", "base_model_unavailable"), key="adapter")
        self.assertEqual(self.logged("loaded"), [])

    def test_another_revision_or_template_never_reaches_the_loader(self):
        other = self.control / SNAPSHOT.replace(BASE.revision, "0" * 40)
        self.snapshot.rename(other)
        self.fails_with(("interrupted", "base_model_unavailable"), snapshot=str(other.relative_to(self.control)))
        other.rename(self.snapshot)
        (self.snapshot / "chat_template.jinja").write_text("changed")
        self.fails_with(("failed", "config_invalid"), key="template")
        self.assertEqual(self.logged("load_model"), [])

    def test_changed_settings_stop_training(self):
        run = self.fails_with(("failed", "settings_not_applied"), arguments={"learning_rate": 1.0, "n_gpu": 2})
        self.assertIn("effective_batch_size, learning_rate.", run.error.message)
        self.assertEqual(self.logged("train"), [])

    def test_a_resume_must_load_every_tensor_and_start_at_the_right_step(self):
        self.ml(kill_at=17, extra_saved_tensors={"unexpected": 1.0})
        run = self.finish(self.submit("tensors"))
        self.clear_log()
        self.ml()
        retry(self.ledger, run.run_id, run.attempt_id)
        run = self.finish(run)
        self.assertEqual(self.outcome(run), ("interrupted", "checkpoint_incompatible"))
        self.assertEqual(self.logged("train"), [])

        self.ml(kill_at=17)
        run = self.finish(self.submit("step"))
        self.ml(resume_at=0)
        retry(self.ledger, run.run_id, run.attempt_id)
        run = self.finish(run)
        self.assertEqual(self.outcome(run), ("interrupted", "checkpoint_incompatible"))
        self.assertIn("step 0 instead of step 10", run.error.message)
        self.assertEqual(max(self.losses(run)), 17)

    def test_fp16_checkpoints_need_their_gradient_scaler(self):
        run = self.fails_with(("interrupted", "checkpoint_invalid"), precision="fp16", no_scaler=True)
        self.assertEqual(self.checkpoints(run), [])
        self.ml(precision="fp16", kill_at=17)
        run = self.finish(self.submit("fp16"))
        (checkpoint,) = self.checkpoints(run)
        self.assertIn("scaler.pt", {file.path for file in self.manifest(checkpoint).files})
        self.ml(precision="fp16")
        retry(self.ledger, run.run_id, run.attempt_id)
        self.assert_succeeded(self.finish(run))

    def test_saved_checkpoints_are_separate_from_trainers_own(self):
        self.ml(change_after_save=True)
        run = self.finish(self.submit())
        self.assert_succeeded(run)
        self.assertEqual(len(self.checkpoints(run)), 3)
        for checkpoint in self.checkpoints(run):
            self.training.checkpoints.check(self.manifest(checkpoint))
            # The supervisor may read the copy after this change, so checksums alone can't show a link.
            self.assertNotEqual((self.stored(checkpoint) / "optimizer.pt").read_text(), "changed")

    def test_a_killed_controller_and_worker_do_not_change_the_result(self):
        self.ml()
        reference = self.finish(self.submit("reference"))
        self.ml(wait_at=15)
        run = self.submit("interrupted")
        self.drive((self.control / "step.waiting").exists)
        restarted = self.new_coordinator()
        restarted.tick()
        self.assertEqual(self.ledger.get(run.run_id).state, "running")
        os.killpg(json.loads((self.folder(run) / "started.json").read_text())["pid"], signal.SIGKILL)
        self.assertEqual(self.outcome(self.finish(run, training=restarted)), ("interrupted", "worker_disconnected"))
        self.ml()
        retry(self.ledger, run.run_id, run.attempt_id)
        run = self.finish(run, training=restarted)
        self.assert_succeeded(run)
        self.assertEqual(self.adapter(run), self.adapter(reference))


class PreflightTests(WorkerTestCase):
    ISSUE = {"code": "compiler_missing", "message": "Install a compiler."}

    def too_long(self):
        self.settings(max_seq_length=100)

    def report(self, run):
        return self.ledger.preflight(run.run_id, run.attempt_id)

    def test_worker_and_dataset_problems_are_reported_together(self):
        self.too_long()
        for plan in ({"host_issues": [self.ISSUE]}, {"runtime_issues": [self.ISSUE]}):
            with self.subTest(plan):
                run = self.fails_with(("failed", "dataset_incompatible"), **plan)
                report = self.report(run)
                self.assertEqual([issue.code for issue in report.worker_issues], ["compiler_missing"])
                self.assertEqual({issue.row.split for issue in report.dataset_issues}, {"train", "validation"})
                self.assertGreater(len(report.dataset_issues), 100)
        self.assertEqual(self.logged("load_model"), [])

    def test_a_failed_download_is_reported_after_worker_problems(self):
        run = self.fails_with(("interrupted", "base_model_unavailable"), no_download=True)
        # Training's offline lookup would give the same error, so this shows that preflight didn't pass.
        self.assertEqual([item["name"] for item in self.logged("stage")], ["preflight"])
        self.assertIsNone(self.ledger.attempt(run.run_id, run.attempt_id).resolved_config)
        for name in ("host_issues", "runtime_issues"):
            run = self.fails_with(("interrupted", "worker_incompatible"), no_download=True, **{name: [self.ISSUE]})
            self.assertEqual([issue.code for issue in self.report(run).worker_issues], ["compiler_missing"])

    def test_nothing_else_is_checked_on_an_unsupported_platform(self):
        run = self.fails_with(("interrupted", "worker_incompatible"), host_issues=[
            {"code": "unsupported_platform", "message": "Use Linux."}])
        self.assertEqual([issue.code for issue in self.report(run).worker_issues], ["unsupported_platform"])
        self.assertEqual((self.logged("import"), self.logged("snapshot")), ([], []))

    def test_torch_is_imported_only_after_the_host_passes(self):
        self.fails_with(("interrupted", "worker_incompatible"), host_issues=[self.ISSUE])
        self.assertNotIn("torch", [item["name"] for item in self.logged("import")])

    def test_damaged_dataset_copies_are_never_read(self):
        for stage, name in (("preflight", "train"), ("preflight", "validation"), ("train", "train")):
            for damage in ("changed", "missing", "linked"):
                with self.subTest(stage=stage, name=name, damage=damage):
                    for path in ("go", f"{stage}.waiting"):
                        (self.control / path).unlink(missing_ok=True)
                    self.ml(**{f"wait_before_{stage}": "go"})
                    run = self.submit(f"{stage} {name} {damage}")
                    self.drive((self.control / f"{stage}.waiting").exists)
                    path = self.folder(run) / "inputs" / name / "0.jsonl"
                    content = path.read_bytes()
                    path.unlink()
                    if damage == "changed":
                        path.write_bytes(content.replace(b"Order", b"order", 1))
                    elif damage == "linked":
                        (self.control / "copy").write_bytes(content)
                        path.symlink_to(self.control / "copy")
                    self.release("go")
                    run = self.finish(run)
                    self.assertEqual(self.outcome(run), ("interrupted", "dataset_checksum_mismatch"))
                    self.assertEqual(self.logged("train"), [])

    def test_a_worker_that_changes_after_preflight_stops(self):
        for stage in ("train", "verify"):
            for plan in ({f"packages_{stage}": {"stand-in": "2"}}, {f"precision_{stage}": "fp16"}):
                with self.subTest(plan):
                    self.clear_log()
                    self.fails_with(("interrupted", "worker_incompatible"), **plan)
                    self.assertEqual(len(self.logged("load_model")), int(stage == "verify"))


class VerificationTests(WorkerTestCase):
    def test_the_saved_files_must_load_and_generate_in_a_new_process(self):
        run = self.finish(self.submit())
        artifact = self.assert_succeeded(run)
        saved = str(self.folder(run) / "outbox/model")
        (load,) = self.logged("load_adapter", folder=saved)
        (generated,) = self.logged("generate")
        self.assertEqual(load["strict"], "error")
        self.assertEqual(generated["weight"], json.loads(self.adapter(run))["lora"])
        self.assertNotEqual(generated["pid"], self.logged("train")[0]["pid"])
        text = f"Hi {generated['weight']:.3f}"[:16]
        self.assertEqual(artifact.verification.output_sha256, sha256(text.encode()).hexdigest())

    def prompt_checks(self, run):
        found = {}
        for event in self.events(run):
            if event.payload.type == "log" and event.payload.text.startswith("Prompt check ("):
                stage, _, record = event.payload.text.removeprefix("Prompt check (").partition("): ")
                self.assertNotIn(stage, found)
                found[stage] = json.loads(record)
        return found

    def test_training_and_the_reloaded_model_use_the_same_tool_result_prompt(self):
        # Review finding: only a plain greeting was compared, and training didn't record a prompt.
        run = self.finish(self.submit())
        artifact = self.assert_succeeded(run)
        checks = self.prompt_checks(run)
        self.assertEqual(set(checks), {"train", "verify"})
        self.assertEqual(checks["train"], checks["verify"])
        prompt = "".join(map(chr, checks["train"]["input_ids"]))
        self.assertTrue(prompt.startswith(f"<{RECIPE.chat_template_kwargs['date_string']}>"))
        # The prompt ends after the tool result, which is still the stored string.
        self.assertTrue(prompt.endswith('<tool>{"status": "in transit", "city": "Oslo"}<end><assistant>'), prompt)
        self.assertIn('{"name": "lookup_order", "arguments": {"order_id": 7}}', prompt)
        digest = sha256(prompt.encode()).hexdigest()
        self.assertEqual({digest}, {checks["train"]["prompt_sha256"], artifact.verification.prompt_sha256})
        # The reloaded model generated from exactly the tokens that training recorded.
        (generated,) = self.logged("generate")
        self.assertEqual(generated["input_ids"], checks["train"]["input_ids"])

    def test_verification_reads_the_whole_prompt_when_the_training_limit_is_shorter(self):
        # Review finding: verification used the training limit, so Unsloth cut the tool result off.
        limit = 200
        self.use_shortest_rows(2)
        self.settings(max_steps=2, eval_every_steps=None, max_seq_length=limit)
        run = self.finish(self.submit())
        self.assert_succeeded(run)
        checks = self.prompt_checks(run)
        prompt = checks["train"]["input_ids"]
        self.assertGreater(len(prompt), limit)
        self.assertEqual(checks["verify"], checks["train"])
        (generated,) = self.logged("generate")
        self.assertEqual(generated["input_ids"], prompt)
        # There's room for the reply too, but training still used the requested limit.
        needed = len(prompt) + generated["max_new_tokens"]
        self.assertEqual([item["max_seq_length"] for item in self.logged("load_model")], [limit, needed])
        self.assertEqual(self.ledger.artifact(run.run_id).resolved_config.settings.max_seq_length, limit)

    def test_verification_keeps_a_training_limit_that_is_long_enough(self):
        self.settings(max_steps=2)
        self.assert_succeeded(self.finish(self.submit()))
        self.assertEqual([item["max_seq_length"] for item in self.logged("load_model")], [2048, 2048])

    def test_nothing_is_generated_if_the_loaded_model_has_too_little_room(self):
        self.settings(max_steps=2)
        reply = load_stage()._VERIFY_TOKENS
        for short in (False, True):
            with self.subTest(short=short):
                for path in ("go", "verify.waiting"):
                    (self.control / path).unlink(missing_ok=True)
                self.clear_log()
                self.ml(wait_before_verify="go")
                run = self.submit(str(short))
                self.drive((self.control / "verify.waiting").exists)
                prompt = json.loads((self.folder(run) / "outbox/prompt-check.json").read_text())["input_ids"]
                # The prompt fits in both cases. One token less leaves too little room for the reply.
                self.ml(max_seq_length=len(prompt) + reply - short)
                self.release("go")
                run = self.finish(run)
                if short:
                    self.assertEqual(self.outcome(run), ("failed", "settings_not_applied"), run.error)
                    self.assertEqual((self.logged("generate"), run.artifact), ([], None))
                else:
                    self.assert_succeeded(run)

    def test_different_training_and_inference_prompts_stop_before_the_model_loads(self):
        run = self.fails_with(("failed", "config_invalid"), different_prompts=True)
        self.assertIn("training and inference", run.error.message)
        self.assertEqual((self.logged("load_model"), self.prompt_checks(run)), ([], {}))

    def test_verification_needs_the_prompt_that_training_recorded(self):
        self.settings(max_steps=2)
        for damage in ("changed", "missing"):
            with self.subTest(damage):
                for path in ("go", "verify.waiting"):
                    (self.control / path).unlink(missing_ok=True)
                self.ml(wait_before_verify="go")
                run = self.submit(damage)
                self.drive((self.control / "verify.waiting").exists)
                path = self.folder(run) / "outbox/prompt-check.json"
                record = json.loads(path.read_text())
                path.unlink()
                if damage == "changed":
                    path.write_text(json.dumps({**record, "input_ids": record["input_ids"][:-1]}))
                self.release("go")
                run = self.finish(run)
                self.assertEqual(self.outcome(run), ("failed", "artifact_invalid"))
                self.assertIn("same way as training", run.error.message)
                self.assertEqual(self.logged("generate"), [])

    def test_problems_with_the_saved_files_fail_the_run(self):
        self.settings(max_steps=2)
        for plan, message in (
            ({"extra_saved_tensors": {"unexpected": 1.0}}, "doesn't load completely"),
            ({"saved_template": "changed"}, "template changed"), ({"saved_shift": 1}, "same way as training"),
            ({"generated": ""}, "didn't generate"), ({"bad_output": True}, "aren't finite"),
        ):
            with self.subTest(plan):
                run = self.fails_with(("failed", "artifact_invalid"), **plan)
                self.assertIn(message, run.error.message)


class StageUnitTests(TestCase):
    """Small rules that don't need a whole run. The stand-in libraries are loaded in this process."""

    def test_regex_lora_targets_require_every_expected_attachment_and_no_extras(self):
        names = ("layers.0.q_proj", "layers.1.q_proj", "layers.0.k_proj", "layers.1.k_proj", "layers.0.v_proj")
        model = SimpleNamespace(named_modules=lambda: [
            (name, SimpleNamespace(lora_A={"default": object()} if name in attached else {})) for name in names
        ])
        attached: set[str] = set(names[:-1])
        requested = ("q_proj", "k_proj")
        observed = self.stage._observed_lora_targets
        self.assertEqual(observed(model, "scoped regex", requested), ["k_proj", "q_proj"])
        attached.remove(names[0])
        self.assertEqual(observed(model, "scoped regex", requested), [])
        attached.update((names[0], names[-1]))
        self.assertEqual(observed(model, "scoped regex", requested), [])
        self.assertEqual(observed(model, {"q_proj", "k_proj"}, requested), ["k_proj", "q_proj"])

    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.snapshot = make_snapshot(self.folder)
        self.ml()
        names = ("_fake", "torch", "unsloth", "transformers", "peft", "datasets")
        self.enterContext(patch.dict(sys.modules))
        for name in names:
            sys.modules.pop(name, None)
        self.enterContext(patch.object(sys, "path", [str(TESTS / "fake_ml"), *sys.path]))
        self.enterContext(patch.dict(os.environ, {"MODELFORGE_FAKE_ML": str(self.folder), "HF_HUB_OFFLINE": "1"}))
        self.stage = load_stage()
        fixtures = ROOT / "contracts/fixtures/training"
        self.config = ModelArtifactManifest.model_validate_json(
            (fixtures / "model-artifact.json").read_bytes()).resolved_config

    def ml(self, **plan):
        (self.folder / "ml.json").write_text(json.dumps(plan))

    def trainer(self, config=None):
        config = config or self.config
        row = lambda number: self.stage.EncodedRow(
            row_id=str(number), input_ids=(1, 2, number), labels=(-100, -100, number))
        rows = {"train": [row(3), row(4)], "validation": [row(5)]}
        model = load_base_model(config, self.snapshot, max_seq_length=config.settings.max_seq_length)
        return self.stage.build_trainer(config, model, None, rows, self.folder / "out", None), rows

    def test_every_setting_is_read_back_and_a_change_to_any_is_found(self):
        trainer, rows = self.trainer()
        self.assertEqual(self.stage.changed_settings(self.config, trainer, rows), [])
        self.assertFalse(trainer.args.logging_nan_inf_filter)
        arguments, lora, model = trainer.args, trainer.model.peft_config["default"], trainer.model
        changes = {
            "max_steps": (arguments, "max_steps", 99), "learning_rate": (arguments, "learning_rate", 1.0),
            "per_device_batch_size": (arguments, "per_device_train_batch_size", 99),
            "gradient_accumulation_steps": (arguments, "gradient_accumulation_steps", 99),
            "warmup_steps": (arguments, "warmup_steps", 99), "seed": (arguments, "data_seed", 99),
            "eval_every_steps": (arguments, "eval_steps", 99), "save_every_steps": (arguments, "save_steps", 99),
            "keep_checkpoints": (arguments, "save_total_limit", 99), "precision": (arguments, "bf16", False),
            "logging_nan_inf_filter": (arguments, "logging_nan_inf_filter", True),
            "effective_batch_size": (arguments, "n_gpu", 2), "lora_r": (lora, "r", 99),
            "lora_alpha": (lora, "lora_alpha", 99), "lora_dropout": (lora, "lora_dropout", 0.9),
            "lora_target_modules": (lora, "target_modules", {"q_proj"}),
            "quantization": (model, "is_loaded_in_4bit", False), "max_seq_length": (model, "max_seq_length", 99),
        }
        for name, (target, attribute, value) in changes.items():
            with self.subTest(name), patch.object(target, attribute, value):
                self.assertIn(name, self.stage.changed_settings(self.config, trainer, rows))
        for attribute, name in (("eval_strategy", "eval_every_steps"), ("save_strategy", "save_every_steps")):
            with self.subTest(attribute), patch.object(arguments, attribute, "epoch"):
                self.assertEqual(self.stage.changed_settings(self.config, trainer, rows), [name])
        with patch.object(arguments, "max_steps", -1):
            self.assertEqual(self.stage.changed_settings(self.config, trainer, rows), ["epochs", "max_steps"])
        # These two come from the encoded rows.
        for split in ("train_dataset", "eval_dataset"):
            original = getattr(trainer, split)
            for changed in (original[:-1], [{**item, "labels": item["input_ids"]} for item in original]):
                with self.subTest(split), patch.object(trainer, split, changed):
                    self.assertEqual(self.stage.changed_settings(self.config, trainer, rows), ["loss_target", "packing"])
        settings = self.config.settings.model_copy(update={"max_steps": None, "epochs": 2})
        by_epoch = self.config.model_copy(update={"settings": settings})
        trainer, rows = self.trainer(by_epoch)
        self.assertEqual(self.stage.changed_settings(by_epoch, trainer, rows), [])
        with patch.object(trainer.args, "num_train_epochs", 3):
            self.assertEqual(self.stage.changed_settings(by_epoch, trainer, rows), ["epochs"])
        checked = {*changes, "epochs", "loss_target", "packing"}
        self.assertEqual(set(SETTING_FIELDS) - checked, set())

    def long_rows(self, limit, length=129):
        """A trainer with two training rows of this length. Only their second halves receive loss."""
        settings = self.config.settings.model_copy(update={"max_seq_length": limit})
        config = self.config.model_copy(update={"settings": settings})

        def row(first, size):
            ids = tuple(range(first, first + size))
            return self.stage.EncodedRow(
                row_id=str(first), input_ids=ids, labels=(-100,) * (size // 2) + ids[size // 2:])

        rows = {"train": [row(1, length), row(1000, length)], "validation": [row(5, 5)]}
        model = load_base_model(config, self.snapshot, max_seq_length=config.settings.max_seq_length)
        trainer = self.stage.build_trainer(config, model, None, rows, self.folder / "out", None)
        return config, trainer, rows

    def test_padding_never_goes_past_the_sequence_limit(self):
        for limit, length, expected in (
            (129, 129, 129), (135, 129, 129), (136, 129, 136), (136, 136, 136), (2048, 129, 136), (7, 5, 5), (8, 5, 8),
        ):
            with self.subTest(limit=limit, length=length):
                config, trainer, rows = self.long_rows(limit, length)
                batch = trainer.data_collator(trainer.train_dataset)
                for name in ("input_ids", "attention_mask", "labels"):
                    self.assertEqual(batch[name].shape, (2, expected))
                self.assertEqual(trainer.model.forward(batch, 1), 0)
                self.assertEqual(self.stage.changed_settings(config, trainer, rows), [])

    def test_batches_that_do_not_fit_stop_training(self):
        config, trainer, rows = self.long_rows(129)
        collate = trainer.data_collator
        # This is what the stage used to do. It gives the wrong labels without an error.
        with patch.object(collate, "pad_to_multiple_of", 8):
            self.assertEqual(collate(trainer.train_dataset)["input_ids"].shape, (2, 136))
            self.assertEqual(trainer.model.forward(collate(trainer.train_dataset), 1), 65)
            self.assertEqual(self.stage.changed_settings(config, trainer, rows), ["max_seq_length"])

        def uneven(name):
            def changed(items):
                batch = collate(items)
                batch[name] = type(batch[name])([row[:-1] for row in batch[name].values])
                return batch
            return changed

        for name in ("labels", "attention_mask"):
            with self.subTest(name), patch.object(trainer, "data_collator", uneven(name)):
                self.assertEqual(self.stage.changed_settings(config, trainer, rows), ["max_seq_length"])
        # The validation dataset is checked too, even if only one of its rows is too long.
        long = [*trainer.eval_dataset, {name: [1] * 130 for name in ("input_ids", "attention_mask", "labels")}]
        with patch.object(trainer, "eval_dataset", long):
            self.assertIn("max_seq_length", self.stage.changed_settings(config, trainer, rows))

    def test_the_prompt_example_matches_what_the_recipe_supports(self):
        with_tools = self.stage.example_row(RECIPE)
        self.assertEqual([message.role for message in with_tools.messages], ["user", "assistant", "tool", "assistant"])
        self.assertIsInstance(with_tools.messages[2].content, str)
        plain = self.stage.example_row(RECIPE.model_copy(update={"supports_tools": False}))
        self.assertEqual(([message.role for message in plain.messages], plain.tools), (["user", "assistant"], ()))
        tokenizer = load_tokenizer(self.snapshot, TEST_RECIPE)
        for supports_tools in (True, False):
            recipe = TEST_RECIPE.model_copy(update={"supports_tools": supports_tools})
            record = self.stage.trained_prompt(tokenizer, recipe)
            self.assertEqual("".join(map(chr, record["input_ids"])), self.stage.served_prompt(tokenizer, recipe))
        with patch.object(self.stage, "encode_row", side_effect=RenderError("template_error", "Private")):
            with self.assertRaises(self.stage.StageError) as refused:
                self.stage.trained_prompt(tokenizer, TEST_RECIPE)
        self.assertEqual(refused.exception.error.code, "config_invalid")
        self.assertNotIn("Private", refused.exception.error.message)

    def test_the_stand_ins_have_the_problems_that_the_stage_avoids(self):
        # Without these, other tests could pass even if the stage's protections were removed.
        class Callback:
            def __init__(self):
                self.logs = []

            def on_log(self, args, state, control, logs):
                self.logs.append({**logs, "step": state.global_step})

            def on_train_begin(self, *args): ...
            def on_save(self, *args): ...

        def trained(checkpoint=None, **arguments):
            trainer, _ = self.trainer()
            for name, value in {"max_steps": 3, "num_train_epochs": 1, "save_steps": 1, "save_total_limit": 5,
                                "eval_strategy": "no", "per_device_train_batch_size": 1,
                                "gradient_accumulation_steps": 1, **arguments}.items():
                setattr(trainer.args, name, value)
            trainer.tokenizer = importlib.import_module("transformers").Tokenizer(self.snapshot)
            trainer.callback = Callback()
            trainer.train(resume_from_checkpoint=checkpoint)
            return trainer

        # Two rows make two steps per epoch, so step 3 is partway through the second epoch.
        first = trained()
        self.assertEqual(first.state.global_step, 3)
        last = self.folder / "out/checkpoint-3"
        self.assertEqual(trained(str(last)).state.global_step, 4)
        self.assertIn(str(self.snapshot), (last / "README.md").read_text())
        self.assertIn(str(self.folder), (last / "training_args.bin").read_text())
        self.assertEqual(json.loads((last / "adapter_config.json").read_text())["base_model_name_or_path"],
                         str(self.snapshot))

        self.ml(bad_loss_at=2)
        for hidden in (True, False):
            losses = [item["loss"] for item in trained(logging_nan_inf_filter=hidden).callback.logs if "loss" in item]
            self.assertEqual(all(map(math.isfinite, losses)), hidden)
        arguments = importlib.import_module("transformers").TrainingArguments()
        self.assertTrue(arguments.logging_nan_inf_filter)

        # PEFT only warns by default, and leaves missing tensors at their initial values.
        (last / "adapter_model.safetensors").write_text("{}")
        model = first.model
        model.load_adapter(last, "default")
        self.assertEqual(model.weight, 0.0)
        with self.assertRaises(RuntimeError):
            model.load_adapter(last, "default", strict_adapter_check="error")

    def test_a_setting_that_is_not_read_back_counts_as_changed(self):
        trainer, rows = self.trainer()
        settings = SimpleNamespace(**self.config.settings.model_dump(), new_setting=1)
        config = SimpleNamespace(
            settings=settings, precision=self.config.precision, recipe=self.config.recipe,
            effective_batch_size=self.config.effective_batch_size)
        with patch.object(self.stage, "SETTING_FIELDS", (*SETTING_FIELDS, "new_setting")):
            self.assertEqual(self.stage.changed_settings(config, trainer, rows), ["new_setting"])

    def test_models_load_only_offline(self):
        for value in (None, "", "0", "true"):
            with self.subTest(value), patch.dict(os.environ, clear=False):
                os.environ.pop("HF_HUB_OFFLINE")
                if value is not None:
                    os.environ["HF_HUB_OFFLINE"] = value
                with self.assertRaisesRegex(RuntimeError, "HF_HUB_OFFLINE"):
                    load_base_model(self.config, self.snapshot, max_seq_length=2048)

    def test_loader_errors_are_typed_and_show_no_paths(self):
        self.ml(other_model="/private/other")
        with self.assertRaises(BaseModelUnavailableError) as refused:
            load_base_model(self.config, self.snapshot, max_seq_length=2048)
        self.assertNotIn("/private", refused.exception.error.message)
        self.ml()
        model = load_base_model(self.config, self.snapshot, max_seq_length=2048)
        for load in (load_adapter, load_adapter_weights):
            with self.assertRaises(AdapterError) as broken:
                load(model, self.folder / "missing")
            self.assertNotIn(str(self.folder), str(broken.exception))
        with self.assertRaises(RecipeRefusedError):
            load_tokenizer(self.snapshot, RECIPE)

    def test_pinning_an_adapter_keeps_its_other_values(self):
        path = self.folder / "adapter_config.json"
        path.write_text(json.dumps({"base_model_name_or_path": "/private/path", "revision": None, "r": 16}))
        pin_adapter_base(self.folder, BASE)
        self.assertEqual(json.loads(path.read_text()), {
            "base_model_name_or_path": BASE.repo_id, "revision": BASE.revision, "r": 16})

    def test_version_1_is_refused_in_every_stage(self):
        config = V1_CONFIG if V1_CONFIG.precision else finalize_precision(V1_CONFIG, "bf16")
        (self.folder / "resolved-config.json").write_text(config.model_dump_json())
        spec = SimpleNamespace(config=config)
        for stage in self.stage.STAGES.values():
            with self.subTest(stage.__name__), self.assertRaises(RecipeRefusedError), \
                    patch.object(self.stage, "check_host", self.fail), \
                    patch.object(self.stage, "check_runtime", self.fail):
                stage(self.folder, spec, None)

    def test_total_steps_counts_partial_batches(self):
        def steps(rows, **changes):
            settings = SimpleNamespace(**{
                "max_steps": None, "epochs": 1, "per_device_batch_size": 4, "gradient_accumulation_steps": 2, **changes})
            return self.stage.total_steps(settings, rows)

        self.assertEqual([steps(rows) for rows in (1, 8, 9, 96, 97)], [1, 1, 2, 12, 13])
        self.assertEqual((steps(97, epochs=3), steps(97, epochs=None, max_steps=5)), (39, 5))

    def test_the_latest_value_for_the_step_is_used(self):
        history = [{"step": 1, "loss": 3.0}, {"step": 2, "loss": 2.0}, {"step": 2, "eval_loss": 4.0},
                   {"step": 2, "loss": 1.0}, {"step": 2, "train_loss": 9.0}]
        self.assertEqual(self.stage.last_value(history, 2, "loss"), 1.0)
        self.assertEqual(self.stage.last_value(history, 2, "eval_loss"), 4.0)
        self.assertIsNone(self.stage.last_value(history, 3, "loss"))
        self.assertIsNone(self.stage.last_value(history, 1, "eval_loss"))
        self.assertTrue(math.isfinite(self.stage.last_value(history, 1, "loss")))

    def test_bad_arguments_are_refused(self):
        with patch("sys.stderr"):
            for arguments in ([], ["train"], ["other", "folder"], ["train", "folder", "extra"]):
                self.assertEqual(self.stage.main(arguments), 2)


@skipUnless(os.name == "posix", "training needs POSIX")
class SetupTests(TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.runtime = self.folder / "runtime"
        (self.runtime / ".venv/bin").mkdir(parents=True)
        (self.runtime / "recipes").mkdir()
        (self.runtime / ".venv/bin/python").symlink_to(sys.executable)
        for name in (STAGE_FILE, "uv.lock"):
            (self.runtime / name).touch()
        (self.runtime / "recipes/recipe.json").write_text(RECIPE.model_dump_json())

    def test_the_runtimes_own_python_runs_the_stage(self):
        setup = load_training_setup(self.runtime)
        python = str(self.runtime / ".venv/bin/python")
        # Following this link would lose the runtime's packages.
        self.assertEqual(setup.command, (python, python, "-P", str(self.runtime / STAGE_FILE)))
        self.assertEqual(setup.recipes, {RECIPE.recipe_id: RECIPE})

    def test_a_relative_runtime_folder_works_from_any_folder(self):
        with chdir(self.folder):
            setup = load_training_setup(Path("runtime"))
        self.assertEqual(setup, load_training_setup(self.runtime))

    def test_the_real_runtime_has_a_stage_and_a_readable_recipe(self):
        real = ROOT / "runtimes/unsloth"
        self.assertTrue((real / STAGE_FILE).is_file())
        (self.runtime / "recipes/recipe.json").unlink()
        for path in (real / "recipes").glob("*.json"):
            (self.runtime / "recipes" / path.name).write_bytes(path.read_bytes())
        self.assertEqual(load_training_setup(self.runtime).recipes, {RECIPE.recipe_id: RECIPE})

    def test_incomplete_runtimes_are_refused_clearly(self):
        recipe = self.runtime / "recipes/recipe.json"
        for change, message in (
            (lambda: (self.runtime / "recipes/second.json").write_text(RECIPE.model_dump_json()), "More than one"),
            (lambda: ((self.runtime / "recipes/second.json").unlink(), recipe.unlink()), "any training recipes"),
            (lambda: (self.runtime / ".venv/bin/python").unlink(), "uv sync --locked"),
            (lambda: (self.runtime / "uv.lock").unlink(), "isn't a ModelForge training runtime"),
        ):
            change()
            with self.subTest(message), self.assertRaisesRegex(RuntimeError, message):
                load_training_setup(self.runtime)

    def test_a_malformed_recipe_is_logged_and_does_not_disable_other_recipes(self):
        (self.runtime / "recipes/second.json").write_text("{}")
        with self.assertLogs("modelforge.sft_jobs", "WARNING") as logs:
            self.assertEqual(load_training_setup(self.runtime).recipes, {RECIPE.recipe_id: RECIPE})
        self.assertIn("second.json can't be read", logs.output[0])

    def test_training_is_available_only_when_a_runtime_is_configured(self):
        environment = {"MODELFORGE_DATA_DIR": str(self.folder / "data"), "MODELFORGE_WEB_DIST": ""}
        for runtime, available in (("", False), (str(self.runtime), True)):
            with self.subTest(available=available), \
                    patch.dict(os.environ, {**environment, "MODELFORGE_SFT_RUNTIME": runtime}):
                app = local_app()
                self.assertEqual(app.state.training.available, available)
                with TestClient(app) as client:
                    self.assertEqual(client.get("/api/health").status_code, 200)
        with patch.dict(os.environ, {**environment, "MODELFORGE_SFT_RUNTIME": str(self.folder / "missing")}):
            with self.assertRaisesRegex(RuntimeError, "MODELFORGE_SFT_RUNTIME"):
                local_app()
