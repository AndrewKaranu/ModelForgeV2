"""Exercise evaluation jobs through the same durable GPU supervisor with CPU stand-ins."""

import io
import json
import os
import sqlite3
import sys
from contextlib import closing, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from eval_stage import PRIVATE_OUTPUT
from local_client import TestClient
from run_controls import confirmed
from sft_controller import RECIPE, setup
from test_evaluation import rows
from test_sft_jobs import TrainingTestCase, publish

from modelforge.api import build_local_app
from modelforge.eval_jobs import EvalConfigError
from modelforge.eval_scoring import case_from_row
from modelforge.evaluation_contracts import EvalReport, EvalRequest, ResolvedEvalConfig
from modelforge.job_ledger import JobError
from modelforge.local_attempt_host import LocalAttemptHost
from modelforge.run_contracts import CancelRunRequest, RetryRunRequest
from modelforge.sft_jobs import SftCoordinator
from modelforge.training_contracts import ModelArtifactManifest, validate_run_events
from modelforge.worker_protocol import EVAL_DIAGNOSTICS, SPEC, StageFailed
from runtimes.unsloth import eval_stage as runtime_stage
from scripts.generate_training_fixtures import evaluation_example


class EvaluationJobTests(TrainingTestCase):
    def setUp(self):
        super().setUp()
        self.suite = publish(self.store, "test")

    def new_coordinator(self, root=None):
        worker = setup(self.control)
        host = LocalAttemptHost(root or self.root, worker.command, evaluation_command=worker.evaluation_command)
        return SftCoordinator(self.ledger, self.store, host, worker.recipes)

    def request_for(self, *, suite=None, adapter=None):
        target = ({"kind": "adapter", "run_id": adapter} if adapter else
                  {"kind": "base", "recipe": RECIPE.ref.model_dump()})
        return EvalRequest.model_validate_json(json.dumps({
            "kind": "eval", "suite": suite or self.suite, "target": target,
        }))

    def baseline(self, key="baseline"):
        return self.training.submit_evaluation(self.request_for(), key)

    def history(self, run_id):
        history = self.ledger.events(run_id, 0, 100).events
        self.assertEqual(validate_run_events(history, run_kind="eval"), self.ledger.get(run_id).state)
        return history

    def test_api_publishes_comparable_reports_and_rejects_training_and_validation_versions(self):
        self.plan(evaluate={"wrap_call": True})
        with TestClient(build_local_app(setup(self.control))) as client:
            def submit(request, key):
                return client.post("/api/runs", json=request.model_dump(mode="json"),
                                   headers={"Idempotency-Key": key})

            def complete(response):
                self.assertEqual(response.status_code, 201, response.text)
                run_id = response.json()["run_id"]

                def succeeded():
                    run = self.ledger.get(run_id)
                    if run.state in ("failed", "interrupted", "cancelled"):
                        self.fail(f"Run ended unexpectedly with {run.error}")
                    return run if run.state == "succeeded" and not run.worker_active else None

                return self.wait(succeeded, seconds=25)

            base_request = self.request_for()
            base = complete(submit(base_request, "base"))
            self.assertEqual(submit(base_request, "base").json()["run_id"], base.run_id)
            self.assertEqual(submit(base_request.model_copy(update={"max_new_tokens": 100}), "base").status_code, 409)
            trained = complete(submit(self.request, "training"))
            for suite in (self.request.sft.train_dataset, self.request.sft.validation_dataset):
                refused = submit(self.request_for(suite=suite.model_dump(), adapter=trained.run_id), suite.dataset_id)
                self.assertEqual(refused.status_code, 422, refused.text)
                self.assertEqual(refused.json()["issues"][0]["field_path"], ["suite"])
            tuned = complete(submit(self.request_for(adapter=trained.run_id), "tuned"))
            baseline = client.get(f"/api/runs/{base.run_id}/artifact").json()
            adapted = client.get(f"/api/runs/{tuned.run_id}/artifact").json()
            self.assertEqual(baseline["kind"], "eval_report")
            self.assertEqual((baseline["schema_version"], baseline["protocol"]["scorer_version"]), (2, 2))
            base_call = next(result for result in baseline["results"] if result["kind"] == "tool_call")
            tuned_call = next(result for result in adapted["results"] if result["kind"] == "tool_call")
            self.assertEqual((base_call["correct"], base_call["parse"]), (False, "unparsed"))
            self.assertEqual(base_call["tool_diagnostics"], {
                "format": "other_known_format", "names_match": True, "argument_names_match": True,
                "relaxed_argument_values_match": True,
            })
            self.assertTrue(tuned_call["correct"])
            self.assertEqual(tuned_call["tool_diagnostics"]["format"], "exact")
            self.assertEqual(adapted["model"]["manifest"], trained.artifact.model_dump())
            self.assertEqual(adapted["protocol_sha256"], baseline["protocol_sha256"])
            self.assertEqual(adapted["overlap"], 0)
            self.assertEqual(baseline["results"][0]["output"], PRIVATE_OUTPUT)
            counts = client.get(f"/api/evaluations/compare?base={base.run_id}&tuned={tuned.run_id}").json()
            self.assertTrue(counts["comparable"], counts)
            self.assertEqual(counts["counts"][0]["delta_correct"], 2)
            backwards = client.get(f"/api/evaluations/compare?base={tuned.run_id}&tuned={base.run_id}").json()
            self.assertFalse(backwards["comparable"], backwards)
            events = client.get(f"/api/runs/{base.run_id}/events?limit=100").text
            self.assertNotIn(PRIVATE_OUTPUT, events)
            output = client.get(f"/api/runs/{base.run_id}/attempts/{base.attempt_id}/output").json()
            self.assertNotIn(PRIVATE_OUTPUT, output["text"])
            self.assertEqual(client.get(f"/api/runs/{base.run_id}/checkpoints").json()["checkpoints"], [])

            # Replay historical bytes through the committed artifact and comparison endpoints.
            for overlap in ({}, {"overlap": None}):
                with self.subTest(overlap=overlap):
                    historical = dict(adapted)
                    del historical["overlap"]
                    raw = json.dumps({**historical, **overlap}).encode()
                    with self.assertRaises(ValueError):
                        EvalReport.model_validate_json(raw)  # New publication stays strict.
                    ref = self.store.artifacts.put(io.BytesIO(raw))
                    with closing(sqlite3.connect(self.ledger.database_path)) as db, db:
                        db.execute("UPDATE runs SET artifact_json = ? WHERE run_id = ?",
                                   (ref.model_dump_json(), tuned.run_id))
                    restored = client.get(f"/api/runs/{tuned.run_id}/artifact").json()
                    self.assertEqual(restored, {**adapted, "overlap": None})
                    comparison = client.get(f"/api/evaluations/compare?base={base.run_id}&tuned={tuned.run_id}")
                    self.assertEqual(comparison.json(), {**counts, "tuned_overlap": None})

    def test_older_local_adapter_uses_current_compatible_evidence_without_rewriting_lineage(self):
        recipe_id = "local-hf-" + "a" * 24
        original = RECIPE.model_copy(update={"recipe_id": recipe_id, "local_worker_sha256": "1" * 64})
        newer = original.model_copy(update={"runtime_id": "updated-local-lock", "local_worker_sha256": "2" * 64})
        active = {recipe_id: original}
        self.training.recipes = active
        self.training.recipe_catalog = lambda: (active, ())
        sft = self.request.sft.model_copy(update={"recipe": original.ref})
        trained = self.finish(self.training.submit(self.request.model_copy(update={"sft": sft}), "original-local"))
        self.assertEqual(trained.state, "succeeded")
        with self.ledger.artifacts.open(trained.artifact) as stream:
            before = stream.read()
        manifest = ModelArtifactManifest.model_validate_json(before)
        self.assertEqual(manifest.resolved_config.recipe, original)
        evaluate = self.request_for(adapter=trained.run_id)

        def refuse(candidate, text):
            active[recipe_id] = candidate
            with self.assertRaises(EvalConfigError) as found:
                self.training.submit_evaluation(evaluate, "local-eval")
            self.assertIn(text, str(found.exception))

        refuse(newer.model_copy(update={"status": "unverified", "local_worker_sha256": None}), "smoke test")
        for changed in ({"tokenizer_revision": "3" * 40}, {"chat_template_sha256": "4" * 64},
                        {"recipe_version": original.recipe_version + 1}):
            with self.subTest(changed=changed):
                refuse(newer.model_copy(update=changed), "not compatible")
        active[recipe_id] = newer
        tuned = self.finish(self.training.submit_evaluation(evaluate, "local-eval"))
        self.assertEqual(tuned.state, "succeeded")
        with self.ledger.artifacts.open(tuned.artifact) as stream:
            report = EvalReport.model_validate_json(stream.read())
        self.assertEqual(report.model.manifest, trained.artifact)
        self.assertEqual(report.model.recipe, original.ref)
        self.assertEqual(report.protocol.runtime_id, newer.runtime_id)
        self.assertEqual(report.runtime.runtime_id, newer.runtime_id)
        with self.ledger.artifacts.open(trained.artifact) as stream:
            self.assertEqual(stream.read(), before)

        queued = self.training.submit_evaluation(evaluate, "queued-before-retest")
        activity = len(self.stages())
        self.assertTrue(self.training.tick())
        active[recipe_id] = newer.model_copy(update={"status": "unverified", "local_worker_sha256": None})
        ended = self.finish(queued)
        self.assertEqual(ended.state, "failed")
        self.assertEqual(ended.error.code, "config_invalid")
        self.assertEqual(len(self.stages()), activity)

    def test_a_queued_legacy_evaluation_retries_with_its_original_scorer(self):
        serialize = ResolvedEvalConfig.model_dump_json

        def serialize_legacy(config):
            return serialize(config, exclude={"scorer_version"})

        with patch.object(ResolvedEvalConfig, "model_dump_json", serialize_legacy):
            evaluation = self.baseline()
        self.plan(evaluate={"scorer_version": 1, "kill": True})
        stopped = self.finish(evaluation)
        self.assertEqual(stopped.state, "interrupted")
        self.plan(evaluate={"scorer_version": 1, "wrap_call": True})
        retry = self.training.retry(stopped.run_id, RetryRunRequest(**confirmed(self.ledger, stopped.run_id)))
        done = self.finish(retry)
        self.assertEqual(done.state, "succeeded")
        with self.ledger.artifacts.open(done.artifact) as stream:
            report = json.load(stream)
        self.assertEqual((report["schema_version"], report["protocol"]["scorer_version"]), (1, 1))
        base_call = next(result for result in report["results"] if result["kind"] == "tool_call")
        self.assertEqual((base_call["correct"], base_call["parse"]), (False, "unparsed"))
        self.assertNotIn("tool_diagnostics", base_call)

    def test_shared_queue_and_restart_keep_one_active_gpu_attempt(self):
        evaluation = self.baseline()
        training = self.submit()
        self.start_until_waiting("evaluate", evaluation)
        self.assertEqual(self.ledger.get(evaluation.run_id).state, "running")
        self.assertEqual(self.ledger.get(training.run_id).state, "queued")
        resumed_controller = self.new_coordinator()
        self.release("go")
        result = self.finish(evaluation, training=resumed_controller)
        self.assertEqual((result.state, result.attempt_id), ("succeeded", evaluation.attempt_id))
        trained = self.finish(training, training=resumed_controller)
        self.assertEqual(trained.state, "succeeded")
        progress = [event.payload.done for event in self.history(evaluation.run_id)
                    if event.payload.type == "eval_progress"]
        self.assertEqual(progress, list(range(1, 33)))
        worker_log = (self.folder(evaluation) / "worker.log").read_text()
        self.assertNotIn(PRIVATE_OUTPUT, worker_log)

    def test_worker_death_allows_retry_from_case_one_only(self):
        self.plan(evaluate={"kill": True})
        failed = self.finish(self.baseline())
        self.assertEqual(failed.state, "interrupted")
        shown = confirmed(self.ledger, failed.run_id)
        with self.assertRaises(JobError) as error:
            self.training.retry(failed.run_id, RetryRunRequest(
                **shown, start_from="checkpoint", checkpoint_id="unavailable",
            ))
        self.assertEqual(error.exception.code, "checkpoint_not_found")
        self.plan()
        retried = self.training.retry(failed.run_id, RetryRunRequest(**shown))
        done = self.finish(retried)
        self.assertEqual((done.state, done.attempt_number), ("succeeded", 2))
        new = [event.payload.done for event in self.history(done.run_id)
               if event.attempt_id == done.attempt_id and event.payload.type == "eval_progress"]
        self.assertEqual(new, list(range(1, 33)))

    def test_runtime_fault_after_progress_keeps_only_private_diagnostics_and_no_report(self):
        self.plan(evaluate={"runtime_fault": True})
        stopped = self.finish(self.baseline())
        self.assertEqual((stopped.state, stopped.error.code, stopped.error.retryable),
                         ("interrupted", "runtime_error", True))
        self.assertIsNone(stopped.artifact)
        history = self.ledger.events(stopped.run_id, 0, 100).model_dump_json()
        self.assertNotIn(PRIVATE_OUTPUT, history)
        self.assertNotIn("RuntimeError in evaluation worker", history)
        log = self.training.output(stopped.run_id, stopped.attempt_id, 0).text
        self.assertIn("RuntimeError in evaluation worker", log)
        self.assertNotIn(PRIVATE_OUTPUT, log)
        self.plan()
        retried = self.training.retry(stopped.run_id, RetryRunRequest(**confirmed(self.ledger, stopped.run_id)))
        self.assertEqual(self.finish(retried).state, "succeeded")

    def test_cancel_and_incomplete_output_never_publish_a_report(self):
        active = self.start_until_waiting("evaluate", self.baseline())
        self.ledger.cancel(active.run_id, CancelRunRequest(**confirmed(self.ledger, active.run_id)))
        stopped = self.finish(active)
        self.assertEqual(stopped.state, "cancelled")
        self.assertIsNone(stopped.artifact)

        self.plan(evaluate={"missing": True})
        incomplete = self.finish(self.baseline("incomplete"))
        self.assertEqual((incomplete.state, incomplete.error.code), ("interrupted", "artifact_invalid"))
        self.assertIsNone(incomplete.artifact)

    def test_a_tool_suite_requires_a_supported_template_parser_before_queueing(self):
        unknown = RECIPE.model_copy(update={"chat_template_sha256": "a" * 64})
        worker = setup(self.control)
        with TestClient(build_local_app(type(worker)(worker.command, {unknown.recipe_id: unknown},
                                                     worker.evaluation_command))) as client:
            response = client.post("/api/runs", json=self.request_for().model_dump(mode="json"),
                                   headers={"Idempotency-Key": "unknown-parser"})
            self.assertEqual(response.status_code, 422, response.text)
            self.assertIn("no supported parser", response.json()["issues"][0]["message"])
            self.assertEqual(client.get("/api/runs").json()["runs"], [])

    def test_mismatched_saved_manifest_identities_are_field_errors_before_queueing(self):
        trained = self.finish(self.submit())
        with self.ledger.artifacts.open(trained.artifact) as stream:
            adapter = ModelArtifactManifest.model_validate_json(stream.read())

        def set_adapter(manifest):
            ref = self.ledger.artifacts.put(io.BytesIO(manifest.model_dump_json().encode()))
            with sqlite3.connect(self.ledger.database_path) as database:
                database.execute("UPDATE runs SET artifact_json=? WHERE run_id=?",
                                 (ref.model_dump_json(), trained.run_id))

        def point_test_suite_at_training_manifest():
            ref = self.request.sft.train_dataset.manifest
            with self.store.connection() as database, database:
                database.execute("""UPDATE dataset_versions SET manifest_sha256=?, manifest_size_bytes=?
                    WHERE dataset_id=? AND version_id=?""",
                    (ref.sha256, ref.size_bytes, self.suite["dataset_id"], self.suite["version_id"]))
            return {**self.suite, "manifest": ref.model_dump()}

        with TestClient(build_local_app(setup(self.control))) as client:
            def assert_refused(request, key, field):
                response = client.post("/api/runs", json=request.model_dump(mode="json"),
                                       headers={"Idempotency-Key": key})
                self.assertEqual(response.status_code, 422, response.text)
                self.assertEqual(response.json()["code"], "config_invalid")
                self.assertEqual(response.json()["issues"][0]["field_path"], field)

            set_adapter(adapter.model_copy(update={"run_id": "another-run"}))
            assert_refused(self.request_for(adapter=trained.run_id), "other-run", ["target", "run_id"])
            set_adapter(adapter.model_copy(update={"attempt_id": "another-attempt", "artifact_id": "model_another-attempt"}))
            assert_refused(self.request_for(adapter=trained.run_id), "other-attempt", ["target", "run_id"])
            assert_refused(self.request_for(suite=point_test_suite_at_training_manifest()), "other-suite", ["suite"])
            self.assertEqual([run["kind"] for run in client.get("/api/runs").json()["runs"]], ["sft"])


class GenerationTests(TestCase):
    def test_uses_greedy_settings_and_reports_eos_truncation_and_failure(self):
        class Batch(dict):
            def to(self, device):
                return self

        protocol = evaluation_example().protocol.model_copy(update={"max_new_tokens": 2})
        case = case_from_row(rows("test")[0])
        tokenizer = Mock(return_value=Batch(input_ids=SimpleNamespace(shape=(1, 3))))
        tokenizer.pad_token_id = 0
        tokenizer.decode.return_value = "Example"
        model = Mock()
        model.generation_config.eos_token_id = [7, 8]
        torch = SimpleNamespace(no_grad=nullcontext)

        def generate():
            return runtime_stage._generate(model, tokenizer, torch, protocol, case, "Pinned prompt", 3)

        for generated, finish in (([11, 7], "stop"), ([11, 13], "length")):
            with self.subTest(finish=finish):
                sequences = Mock()
                sequences.__getitem__ = Mock(return_value=generated)
                model.generate.return_value = SimpleNamespace(sequences=sequences)
                result = generate()
                self.assertEqual((result.finish, result.output, result.output_tokens), (finish, "Example", 2))
                self.assertFalse(model.generate.call_args.kwargs["do_sample"])
                self.assertEqual(model.generate.call_args.kwargs["num_beams"], 1)
                self.assertEqual(model.generate.call_args.kwargs["max_new_tokens"], 2)
        sequences.__getitem__.return_value = []
        result = generate()
        self.assertEqual((result.finish, result.error_code, result.output), ("error", "generation_failed", ""))

        class OutOfMemoryError(RuntimeError):
            pass

        def fail(_folder, _spec, channel):
            channel.send(generate())

        torch.OutOfMemoryError = OutOfMemoryError
        faults = ((RuntimeError(PRIVATE_OUTPUT), "runtime_error"), (OutOfMemoryError(PRIVATE_OUTPUT), "out_of_memory"))
        folder = Path(self.enterContext(TemporaryDirectory()))
        (folder / SPEC).write_text("{}")
        for error, code in faults:
            with self.subTest(code=code), TemporaryFile(mode="w+") as log:
                model.generate.side_effect = error
                channel = Mock()
                with (patch.dict(os.environ, {EVAL_DIAGNOSTICS: str(log.fileno())}),
                      patch.dict(sys.modules, {"torch": torch}), patch.object(runtime_stage, "evaluate", fail),
                      patch.object(runtime_stage, "EvalAttemptSpec"),
                      patch.object(runtime_stage, "StageChannel", return_value=channel)):
                    self.assertEqual(runtime_stage.main(["evaluate", str(folder)]), 1)
                channel.send.assert_called_once()
                message = channel.send.call_args.args[0]
                self.assertIsInstance(message, StageFailed)
                self.assertEqual((message.error.code, message.error.retryable), (code, True))
                self.assertNotIn(PRIVATE_OUTPUT, message.model_dump_json())
                log.seek(0)
                details = log.read()
                self.assertIn(f"{type(error).__name__} in evaluation worker", details)
                self.assertIn("in _generate", details)
                self.assertNotIn(PRIVATE_OUTPUT, details)

        model.generate.reset_mock(side_effect=True)
        tokenizer.return_value["input_ids"].shape = (1, 4)
        with self.assertRaises(runtime_stage.EvalStageError) as mismatch:
            generate()
        self.assertTrue(mismatch.exception.error.retryable)
        model.generate.assert_not_called()
