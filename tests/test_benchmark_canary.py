"""Offline contracts, protocol gates and stand-in harness; no GPU or packages beyond CPU tests."""

import io
import json
import os
import runpy
import socket
import warnings
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from modelforge import benchmark_canary as canary
from modelforge import benchmark_canary_worker as worker


ARC = canary.Case("arc_challenge", 0, "ARC-1", {
    "id": "ARC-1", "question": "Which option is true?", "choices": {"text": ["long answer", "yes"], "label": ["A", "B"]},
    "answerKey": "B",
})
IFEVAL = canary.Case("ifeval", 0, "13", {
    "key": 13, "prompt": "Use one line and no comma.",
    "instruction_id_list": ["length", "punctuation"], "kwargs": [{}, {}],
})
CASES = (ARC, IFEVAL)
IDS = {"arc_challenge": ((0, "ARC-1"),), "ifeval": ((0, "13"),)}


class StandIn:
    def __init__(self, max_length=2048):
        self.max_length = max_length
        self.read = []

    def _encode_pair(self, before, after):
        return self.tok_encode(before), self.tok_encode(after)

    def tok_encode(self, text):
        return str(text).split()

    def loglikelihood(self, queries, *, disable_tqdm):
        self.read.extend(queries)
        return [(-2.0, True), (-1.0, True)]

    def generate_until(self, queries, *, disable_tqdm):
        self.read.extend(queries)
        return ["one line"]


def score(_case, _output):
    return {
        "inst_level_strict_acc": [True, False], "inst_level_loose_acc": [True, True],
        "prompt_level_strict_acc": False, "prompt_level_loose_acc": True,
    }


def instance(kind, doc, arguments, idx, metadata):
    return {"kind": kind, "arguments": arguments, "choice_position": idx, "source": metadata}


class CaseProtocolTests(TestCase):
    def test_production_frozen_ids_and_source_split(self):
        self.assertEqual(canary.ARC.split, "test")
        self.assertEqual(canary.ARC.config, "ARC-Challenge")
        self.assertEqual(canary.IFEVAL.split, "train")
        for task in canary.TASKS:
            pairs = canary.FROZEN_CASES[task]
            self.assertEqual(len(pairs), 32)
            self.assertEqual(len({key for _, key in pairs}), 32)
            self.assertEqual(pairs, tuple(sorted(pairs)))

    def test_arc_punctuation_is_preserved_as_source_identity(self):
        self.assertEqual(canary._source_id("arc_challenge", {"id": "Corpus_RC&EA_1+2"}), "Corpus_RC&EA_1+2")
        for key in ("id/path", "id\nwith_break", "id with whitespace", "id:other", "id?query"):
            with self.subTest(key=key), self.assertRaises(canary.CanaryRefused):
                canary._source_id("arc_challenge", {"id": key})

    def test_deterministic_freeze_order_and_duplicate_refusal(self):
        rows = [{"key": x} for x in range(36)]
        chosen = sorted(sorted(range(36), key=lambda n: canary._rank("ifeval", str(n)))[:32])
        expected = [(i, str(i)) for i in chosen]
        self.assertEqual([case.position for case in canary._freeze("ifeval", rows, 36, expected)], chosen)
        with self.assertRaisesRegex(canary.CanaryRefused, "original|freeze|frozen"):
            canary._freeze("ifeval", rows, 36, expected[::-1])
        rows[-1] = rows[0]
        with self.assertRaisesRegex(canary.CanaryRefused, "duplicate"):
            canary._freeze("ifeval", rows, 36, expected)

    def test_checksum_before_parsing_and_output_never_overwritten(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        wrong = root / "wrong"
        wrong.write_bytes(b"not benchmark input")
        never = Mock()
        with self.assertRaisesRegex(canary.CanaryRefused, "checksum"):
            canary.load_cases(wrong, wrong, arc_reader=never)
        never.assert_not_called()
        output = root / "report.json"
        canary._publish(output, {"test": True})
        with self.assertRaises(FileExistsError):
            canary._publish(output, {"test": False})
        self.assertEqual(json.loads(output.read_bytes()), {"test": True})

    def test_cli_reports_frozen_inputs_without_loading_model(self):
        stream = io.StringIO()
        with patch.object(canary, "load_cases", return_value=CASES), patch.object(canary, "FROZEN_CASES", IDS), redirect_stdout(stream):
            self.assertEqual(canary.main(["check-inputs", "--arc", "unused", "--ifeval", "unused"]), 0)
        facts = json.loads(stream.getvalue())
        self.assertEqual(facts["label"], "Diagnostic subset")
        self.assertEqual(facts["ifeval"]["max_new_tokens"], 1280)
        self.assertNotIn(IFEVAL.doc["prompt"], stream.getvalue())


    def _command(self, action, output=None):
        args = [action, "--arc", "unused", "--ifeval", "unused", "--adapter", "unused", "--runtime-lock", "unused"]
        if output is not None:
            args += ["--output", str(output)]
        return args

    def test_output_destination_is_tested_without_loading_worker(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        output = root / "report.json"
        stderr = io.StringIO()
        with patch.object(canary.os, "link", side_effect=OSError("unavailable")), \
                patch.object(canary, "load_cases") as load, patch.object(worker, "worker") as run, redirect_stderr(stderr):
            self.assertEqual(canary.main(self._command("run", output)), 1)
        load.assert_not_called()
        run.assert_not_called()
        self.assertIn("output directory", stderr.getvalue())
        self.assertEqual(list(root.iterdir()), [])

    def test_report_late_collision_leaves_existing_file_intact(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        output = root / "report.json"

        def collide(*args, **kwargs):
            output.write_bytes(b"existing")
            return {}

        stderr = io.StringIO()
        with patch.object(canary, "load_cases", return_value=CASES), patch.object(worker, "worker", side_effect=collide), redirect_stderr(stderr):
            self.assertEqual(canary.main(self._command("run", output)), 1)
        self.assertIn("appeared during the run", stderr.getvalue())
        self.assertEqual(output.read_bytes(), b"existing")
        self.assertEqual(list(root.iterdir()), [output])

    def test_check_worker_has_json_only_stdout(self):
        def noisy(*args, **kwargs):
            print("dependency banner")
            return {"ready_for_attempt": True}

        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.object(canary, "load_cases", return_value=CASES), patch.object(worker, "worker", side_effect=noisy), \
                redirect_stdout(stdout), redirect_stderr(stderr):
            self.assertEqual(canary.main(self._command("check-worker")), 0)
        self.assertEqual(json.loads(stdout.getvalue()), {"ready_for_attempt": True})
        self.assertIn("dependency banner", stderr.getvalue())

    def test_second_cli_module_instance_keeps_specific_worker_refusal(self):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning, message=r".*found in sys.modules.*")
            namespace = runpy.run_module("modelforge.benchmark_canary", run_name="modelforge.benchmark_canary_cli_test", alter_sys=True)
        entry = namespace["main"]
        stderr = io.StringIO()
        with patch.dict(entry.__globals__, {"load_cases": lambda *a: CASES}), \
                patch.object(worker, "worker", side_effect=worker.CanaryRefused("specific worker refusal")), redirect_stderr(stderr):
            self.assertEqual(entry(self._command("check-worker")), 1)
        self.assertIn("specific worker refusal", stderr.getvalue())


class PairTests(TestCase):
    def setUp(self):
        self.enterContext(patch.object(canary, "FROZEN_CASES", IDS))

    def protocol(self):
        return {"benchmark": canary.protocol_facts(CASES), "worker": {"dummy": "local"}}

    def leg(self, target, *, cases=CASES, backend=None):
        body = self.protocol()
        return canary.Leg(target=target, protocol_sha256=canary.digest(body), execution_sha256=canary.digest(body["worker"]),
                          cases=worker.score_cases(cases, backend or StandIn(), instance, score))

    def test_builds_pinned_likelihood_requests_and_greedy_ifeval_no_template(self):
        backend = StandIn()
        output = self.leg("base", backend=backend)
        self.assertEqual(backend.read[0]["arguments"], ("Question: Which option is true?\nAnswer:", " long answer"))
        self.assertEqual(backend.read[1]["arguments"][1], " yes")
        self.assertEqual([q["kind"] for q in backend.read], ["loglikelihood", "loglikelihood", "generate_until"])
        self.assertEqual(backend.read[2]["arguments"], (
            IFEVAL.doc["prompt"], {"until": [], "do_sample": False, "temperature": 0.0, "max_gen_toks": 1280}))
        self.assertEqual(output.cases[0].likelihoods, (-2.0, -1.0))

    def test_publishes_distinct_metrics_with_exact_denominators_and_no_input_text(self):
        report = canary.paired_report(self.protocol(), CASES, self.leg("base"), self.leg("adapter"))
        self.assertFalse(report["leaderboard_score"])
        self.assertEqual(report["summaries"]["base"]["arc_challenge"]["scores"], {"acc": 1.0, "acc_norm": 0.0})
        self.assertEqual(report["summaries"]["base"]["ifeval"]["planned"], {"prompts": 1, "instructions": 2})
        self.assertEqual(report["summaries"]["base"]["ifeval"]["scores"], {
            "inst_level_loose_acc": 1, "inst_level_strict_acc": 0.5, "prompt_level_loose_acc": 1, "prompt_level_strict_acc": 0,
        })
        self.assertEqual(report["adapter_minus_base"]["arc_challenge"], {"acc": 0, "acc_norm": 0})
        self.assertNotIn("Which option is true?", json.dumps(report))

    def test_a_runtime_failure_is_not_a_wrong_answer_and_suppresses_incomplete_scores(self):
        broken = StandIn()
        broken.loglikelihood = Mock(side_effect=RuntimeError("do not include raw errors"))
        tuned = self.leg("adapter", backend=broken)
        self.assertEqual([x.state for x in tuned.cases], ["failed", "not_attempted"])
        report = canary.paired_report(self.protocol(), CASES, self.leg("base"), tuned)
        self.assertIsNone(report["summaries"]["adapter"]["arc_challenge"]["scores"])
        self.assertIsNone(report["adapter_minus_base"]["ifeval"])
        self.assertNotIn("do not include", json.dumps(report))

    def test_refuses_mismatched_execution_omitted_and_reordered_cases(self):
        base, tuned = self.leg("base"), self.leg("adapter")
        for changed in (
            tuned.model_copy(update={"execution_sha256": "0" * 64}),
            tuned.model_copy(update={"cases": tuned.cases[:1]}),
            tuned.model_copy(update={"cases": tuned.cases[::-1]}),
        ):
            with self.assertRaises(canary.CanaryRefused):
                canary.paired_report(self.protocol(), CASES, base, changed)
        with self.assertRaises(canary.CanaryRefused):
            canary.protocol_facts(CASES[::-1])

    def test_refuses_token_truncation_before_any_model_score(self):
        backend = StandIn(max_length=1280)
        with self.assertRaisesRegex(canary.CanaryRefused, "truncate"):
            self.leg("base", backend=backend)
        self.assertFalse(backend.read)


class WorkerPreflightTests(TestCase):
    def test_strict_harness_pin_and_module_location(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        expected = root / "lm_eval" / "__init__.py"
        expected.parent.mkdir()
        expected.touch()
        dist = Mock(version=canary.HARNESS_VERSION)
        dist.locate_file.return_value = expected
        data = {"url": canary.HARNESS_REPO + ".git", "vcs_info": {"vcs": "git", "commit_id": canary.HARNESS_COMMIT}}
        dist.read_text.return_value = json.dumps(data)
        with patch.object(worker.metadata, "distribution", return_value=dist), \
                patch.object(worker.importlib.util, "find_spec", return_value=SimpleNamespace(origin=str(expected))):
            worker.check_harness()
            data["vcs_info"]["commit_id"] = "0" * 40
            dist.read_text.return_value = json.dumps(data)
            with self.assertRaisesRegex(canary.CanaryRefused, "pinned"):
                worker.check_harness()

    def test_dependency_overlay_cannot_change_locked_versions(self):
        worker._verify_overlay({"torch": "2.0"}, {"torch": "2.0", "lm-eval": "0.4.13"})
        with self.assertRaisesRegex(canary.CanaryRefused, "locked training packages"):
            worker._verify_overlay({"torch": "2.0"}, {"torch": "2.1"})

    def test_offline_worker_strips_tokens_and_refuses_network(self):
        with patch.dict(os.environ, {"HF_TOKEN": "not-a-real-token", "OPENROUTER_API_KEY": "fake"}):
            with worker._offline():
                self.assertNotIn("HF_TOKEN", os.environ)
                self.assertNotIn("OPENROUTER_API_KEY", os.environ)
                self.assertEqual(os.environ["HF_DATASETS_OFFLINE"], "1")
                with self.assertRaisesRegex(canary.CanaryRefused, "network"):
                    socket.create_connection(("unused.invalid", 1))


    def test_gpu_lock_precedes_harness_import_and_releases_on_refusal(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        adapter = root / "adapter"
        adapter.write_bytes(b"synthetic")
        manifest = SimpleNamespace(resolved_config=SimpleNamespace(precision="fp16", recipe=object()))
        with ExitStack() as stack:
            for name, value in {
                "unpack_export": manifest, "_check_recipe": None, "_check_lock": ("test-lock", {}),
                "_packages": {}, "_verify_overlay": None, "check_host": (), "gpu_lock_path": root / "gpu-lock",
            }.items():
                stack.enter_context(patch.object(worker, name, return_value=value))
            lock = stack.enter_context(patch.object(worker, "try_lock", return_value=None))
            load = stack.enter_context(patch.object(worker, "_load_harness"))
            with self.assertRaisesRegex(canary.CanaryRefused, "GPU is busy"):
                worker.worker(CASES, adapter, root / "uv.lock", run=True)
            load.assert_not_called()
            fd = os.open(root / "fake-lock", os.O_CREAT | os.O_RDWR, 0o600)
            lock.return_value = fd
            load.side_effect = worker.CanaryRefused("specific refusal")
            with self.assertRaisesRegex(canary.CanaryRefused, "specific refusal"):
                worker.worker(CASES, adapter, root / "uv.lock", run=False)
            load.assert_called_once()
            with self.assertRaises(OSError):
                os.fstat(fd)
