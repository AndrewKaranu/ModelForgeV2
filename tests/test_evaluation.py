"""Known answers and artifact integrity for the CPU-only evaluation slice."""

import json
import re
from collections import Counter
from datetime import UTC, datetime
from unittest import TestCase

from pydantic import TypeAdapter, ValidationError

from modelforge.dataset_contracts import ArtifactRef, ConversationRow, DatasetManifest
from modelforge.eval_scoring import case_from_row, compare_reports, count_overlap, score_case, validate_report_suite
from modelforge.evaluation_contracts import (
    EvalAdapterModel,
    EvalBaseModel,
    EvalComparison,
    EvalMetrics,
    EvalProtocol,
    EvalReport,
    EvalRequest,
)
from modelforge.run_contracts import RUN_ARTIFACT, RUN_REQUEST
from modelforge.training_contracts import (
    DatasetVersionRef,
    EvalProgress,
    ModelRecipe,
    RunEvent,
    RunEventSequenceError,
    RuntimeFingerprint,
    StateChanged,
    validate_run_events,
)
from scripts.generate_eval_fixture import build_fixture
from runtimes.unsloth.mf003a_spike import FIXTURES, build_split

RECIPE = ModelRecipe.model_validate_json(
    (FIXTURES.parent / "recipes/llama-3.2-1b-instruct-qlora.json").read_bytes()
)
TEMPLATE = RECIPE.chat_template_sha256
PROMPT_HASH = "a" * 64


def rows(split):
    return [ConversationRow.model_validate_json(line)
            for line in (FIXTURES / f"spike-{split}.rows.jsonl").read_bytes().splitlines()]


def row(expected, *, before=None, after=()):
    return ConversationRow.model_validate_json(json.dumps({
        "row_id": "row", "source": {"source_id": "example", "line_number": 1},
        "messages": [
            *(before or [{"role": "user", "content": "Example input"}]),
            {"role": "assistant", **expected},
            *after,
        ],
    }))


def score(case, output, **changes):
    return score_case(case, output, **{
        "chat_template_sha256": TEMPLATE, "prompt_sha256": PROMPT_HASH,
        "prompt_tokens": 12, "output_tokens": 6, "finish": "stop", **changes,
    })


def expected_output(case):
    if case.kind == "tool_call":
        call, = case.expected.tool_calls
        return json.dumps({"name": call.name, "parameters": call.arguments})
    return case.expected.content


class ScoringTests(TestCase):
    def test_json_requires_one_object_and_compares_exact_value_types(self):
        case = case_from_row(row({"content": '{"order": 5405, "info": {"resolved": true}}'}))
        examples = (
            ('\u2003 {"info":{"resolved":true},"order":5405} \n', True, "parsed", [True, True]),
            ('{"order":"5405","info":{"resolved":true}}', False, "parsed", [False, True]),
            ('{"order":5405,"info":{"resolved":1}}', False, "parsed", [True, False]),
            ('{"order":5405.0,"info":{"resolved":true}}', False, "parsed", [False, True]),
            ('{"order":5405}', False, "parsed", [True, False]),
            ('{"order":5405,"info":{"resolved":true},"extra":null}', False, "parsed", [True, True]),
            ('{"order":5405,"order":5405,"info":{"resolved":true}}', False, "unparsed", []),
            ('{"order": NaN}', False, "unparsed", []),
            ('{"order": 1e999}', False, "unparsed", []),
            ('{"order":5405} trailing prose', False, "unparsed", []),
            ('prelude {"order":5405}', False, "unparsed", []),
            ('[{"order":5405}]', False, "unparsed", []),
            ('{"order":}', False, "unparsed", []),
            ("", False, "unparsed", []),
        )
        fenced = chr(96) * 3 + '\n{"order":5405}\n' + chr(96) * 3
        for output, correct, parse, fields in (*examples, (fenced, False, "unparsed", [])):
            with self.subTest(output=output):
                result = score(case, output)
                self.assertEqual((result.kind, result.correct, result.parse), ("json", correct, parse))
                self.assertEqual([item.correct for item in result.fields], fields)
                self.assertEqual(result.output, output)

    def test_tool_calls_match_names_arguments_and_order_without_running_anything(self):
        calls = [{"name": "lookup", "arguments": {"id": 42}}, {"name": "status", "arguments": {"active": True}}]
        one = case_from_row(row({"tool_calls": [{"id": "one", **calls[0]}]}))
        both = case_from_row(row({"tool_calls": [
            {"id": str(index), **call} for index, call in enumerate(calls)
        ]}))
        first = '{"name":"lookup","parameters":{"id":42}}'
        second = '{"name":"status","parameters":{"active":true}}'
        for case, output, correct, parse in (
            (one, first, True, "parsed"),
            (one, ' \n<|python_tag|>\n' + first + ' ', True, "parsed"),
            (one, first.replace('42', '"42"'), False, "parsed"),
            (one, first.replace('lookup', 'another'), False, "parsed"),
            (one, '[]', False, "parsed"),
            (one, first.replace('{"id":42}', '[]'), False, "unparsed"),
            (one, 'lookup(id=42)', False, "unparsed"),
            (one, "", False, "unparsed"),
            (one, first + second, False, "unparsed"),
            (one, '[' + first + ',' + second + ']', False, "parsed"),
            (both, '[' + first + ',' + second + ']', True, "parsed"),
            (both, '[' + second + ',' + first + ']', False, "parsed"),
            (both, first, False, "parsed"),
        ):
            with self.subTest(output=output):
                result = score(case, output)
                self.assertEqual((result.correct, result.parse), (correct, parse))
        with self.assertRaisesRegex(ValueError, "no supported tool-call parser"):
            score(one, first, chat_template_sha256="b" * 64)

    def test_final_assistant_and_exact_text(self):
        before = [
            {"role": "user", "content": "First"}, {"role": "assistant", "content": "Earlier answer"},
            {"role": "user", "content": "Again"},
        ]
        case = case_from_row(row({"content": "First line\nSecond line"}, before=before))
        self.assertEqual([message.content for message in case.messages], [message["content"] for message in before])
        self.assertTrue(score(case, " First line\r\nSecond line \n").correct)
        self.assertFalse(score(case, "first line\nSecond line").correct)
        self.assertFalse(score(case, "First line\n Second line").correct)

    def test_suite_case_refuses_trailing_user_and_tool_turns(self):
        trailing_user = row({"content": "Answer"}, after=[{"role": "user", "content": "Follow-up"}])
        trailing_tool = row(
            {"tool_calls": [{"id": "one", "name": "lookup", "arguments": {"id": 42}}]},
            after=[{"role": "tool", "tool_call_id": "one", "content": "Result"}],
        )
        for item in (trailing_user, trailing_tool):
            with self.subTest(role=item.messages[-1].role):
                with self.assertRaisesRegex(ValueError, "must end with an assistant"):
                    case_from_row(item)

    def test_overlap_counts_earlier_turns_and_deduplicates_reference_matches(self):
        suite = case_from_row(row({"content": "First answer"}))
        longer = row({"content": "Second answer"}, before=[
            {"role": "user", "content": "Example input"},
            {"role": "assistant", "content": "First answer"},
            {"role": "user", "content": "Follow-up"},
        ])
        different_context = row({"content": "First answer"}, before=[
            {"role": "user", "content": "Different input"},
        ])
        self.assertEqual(count_overlap([suite], [different_context]), 0)
        self.assertEqual(count_overlap([suite], [longer, longer]), 1)
        self.assertEqual(count_overlap([suite, suite.model_copy(update={"row_id": "other"})], [longer]), 2)

    def test_decimal_values_do_not_match_through_binary_rounding(self):
        case = case_from_row(row({"content": '{"value": 0.1}'}))
        self.assertTrue(score(case, '{"value": 1e-1}').correct)
        self.assertFalse(score(case, '{"value": 0.100000000000000001}').correct)

        tool = case_from_row(row({"tool_calls": [
            {"id": "one", "name": "score", "arguments": {"value": 0.1}},
        ]}))
        self.assertTrue(score(tool, '{"name":"score","parameters":{"value":0.1}}').correct)
        self.assertFalse(score(tool, '{"name":"score","parameters":{"value":0.100000000000000001}}').correct)

    def test_failures_and_truncation_keep_full_denominators(self):
        case = case_from_row(row({"content": '{"order":5405}'}))
        complete = score(case, '{"order":5405}')
        bad = score(case, 'no object')
        truncated = score(case, '{"order":5405}', finish="length")
        failed = score(case, "", output_tokens=0, finish="error", error_code="generation_failed")
        self.assertEqual((truncated.correct, truncated.parse), (False, "not_applicable"))
        self.assertEqual((failed.correct, failed.parse), (None, "not_applicable"))
        metrics = EvalMetrics.from_results((complete, bad, truncated, failed))
        self.assertEqual(metrics.overall.model_dump(), {
            "total": 4, "correct": 1, "incorrect": 2, "unparsed": 1, "truncated": 1, "failed": 1,
        })
        self.assertEqual(metrics.json_cases, metrics.overall)
        self.assertEqual(metrics.text.total, 0)


class ReportTests(TestCase):
    def setUp(self):
        self.manifest = (FIXTURES / "spike-test.manifest.json").read_bytes()
        manifest = DatasetManifest.model_validate_json(self.manifest)
        self.suite = DatasetVersionRef(dataset_id=manifest.dataset_id, version_id=manifest.version_id,
                                       manifest=ArtifactRef.from_bytes(self.manifest))
        self.rows = rows("test")
        self.cases = [case_from_row(item) for item in self.rows]
        self.protocol = EvalProtocol(
            suite=self.suite, recipe=RECIPE.ref, base_model=RECIPE.base_model,
            tokenizer_revision=RECIPE.tokenizer_revision, chat_template_sha256=TEMPLATE,
            chat_template_kwargs=RECIPE.chat_template_kwargs, quantization=RECIPE.defaults.quantization,
            precision="fp16", max_seq_length=RECIPE.max_seq_length_limit, max_new_tokens=256,
            runtime_id=RECIPE.runtime_id,
        )

    def report(self, *, adapter=False, protocol=None, wrong=(), results=None):
        protocol = protocol or self.protocol
        model = (EvalAdapterModel(
            kind="adapter", run_id="training", manifest=ArtifactRef.from_bytes(b"adapter"),
            base_model=protocol.base_model, recipe=protocol.recipe,
            quantization=protocol.quantization, precision=protocol.precision,
            tokenizer_revision=protocol.tokenizer_revision, chat_template_sha256=protocol.chat_template_sha256,
            chat_template_kwargs=protocol.chat_template_kwargs,
        ) if adapter else EvalBaseModel.from_recipe(RECIPE))
        request = EvalRequest.model_validate({
            "kind": "eval", "suite": protocol.suite, "max_new_tokens": protocol.max_new_tokens,
            "target": {"kind": "adapter", "run_id": "training"} if adapter else {
                "kind": "base", "recipe": protocol.recipe,
            },
        })
        if results is None:
            results = tuple(score(case, "wrong" if index in wrong else expected_output(case))
                            for index, case in enumerate(self.cases))
        return EvalReport(
            kind="eval_report", run_id="eval-tuned" if adapter else "eval-base", attempt_id="attempt", request=request,
            protocol=protocol, protocol_sha256=protocol.fingerprint(), model=model,
            runtime=RuntimeFingerprint(runtime_id=protocol.runtime_id, packages={"torch": "test"}),
            results=results, metrics=EvalMetrics.from_results(results), overlap=0 if adapter else None,
        )

    def test_fingerprint_pins_settings_but_not_the_target(self):
        base, tuned = self.report(), self.report(adapter=True)
        self.assertEqual(base.protocol_sha256, tuned.protocol_sha256)
        for change in (
            {"max_new_tokens": 255}, {"precision": "bf16"}, {"quantization": "none"},
            {"chat_template_sha256": "e" * 64}, {"chat_template_kwargs": {"date_string": "another"}},
            {"suite": self.suite.model_copy(update={"version_id": "different"})},
            {"max_seq_length": 512}, {"runtime_id": "changed"},
            {"tokenizer_revision": "e" * 40}, {"base_model": RECIPE.base_model.model_copy(update={"revision": "d" * 40})},
            {"recipe": RECIPE.ref.model_copy(update={"recipe_version": 99})},
        ):
            with self.subTest(change=change):
                values = {**self.protocol.model_dump(mode="json"), **{
                    name: value.model_dump(mode="json") if hasattr(value, "model_dump") else value
                    for name, value in change.items()
                }}
                other = EvalProtocol.model_validate_json(json.dumps(values))
                self.assertNotEqual(other.fingerprint(), base.protocol_sha256)
        first = self.protocol.model_dump(mode="json")
        first["chat_template_kwargs"] = {"date_string": "a", "enable_tools": True}
        second = {**first, "chat_template_kwargs": {"enable_tools": True, "date_string": "a"}}
        self.assertEqual(EvalProtocol.model_validate_json(json.dumps(first)).fingerprint(),
                         EvalProtocol.model_validate_json(json.dumps(second)).fingerprint())

    def test_report_validates_exact_suite_and_the_published_artifact_union(self):
        report = self.report()
        self.assertEqual(RUN_ARTIFACT.validate_json(report.model_dump_json()), report)
        validate_report_suite(report, self.manifest, self.rows)
        with self.assertRaisesRegex(ValueError, "pinned bytes"):
            validate_report_suite(report, self.manifest + b"\n", self.rows)
        with self.assertRaisesRegex(ValueError, "exactly one result"):
            validate_report_suite(self.report(results=report.results[:-1]), self.manifest, self.rows)
        trailing = row({"content": "Incomplete dialogue"}, after=[{"role": "user", "content": "Follow-up"}])
        with self.assertRaisesRegex(ValueError, "must end with an assistant"):
            validate_report_suite(report, self.manifest, [*self.rows[:-1], trailing])
        wrong_row = report.results[-1].model_copy(update={"row_id": "other"})
        with self.assertRaisesRegex(ValueError, "exactly one result"):
            validate_report_suite(self.report(results=(*report.results[:-1], wrong_row)), self.manifest, self.rows)
        with self.assertRaisesRegex(ValidationError, "exactly once"):
            self.report(results=(*report.results[:-1], report.results[0]))
        with self.assertRaisesRegex(ValidationError, "Report metrics"):
            EvalReport.model_validate({**dict(report), "metrics": self.report(wrong=(0,)).metrics})
        with self.assertRaisesRegex(ValidationError, "Protocol fingerprint"):
            EvalReport.model_validate({**dict(report), "protocol_sha256": "f" * 64})
        # Publishing the contract does not enable job submission until the worker path exists.
        with self.assertRaises(ValidationError):
            RUN_REQUEST.validate_json(report.request.model_dump_json())

    def test_adapter_identity_is_from_exact_manifest_bytes(self):
        source = FIXTURES.parents[2] / "contracts/fixtures/training/model-artifact.json"
        raw = source.read_bytes()
        stored = EvalAdapterModel.from_manifest(raw)
        self.assertEqual(stored.manifest, ArtifactRef.from_bytes(raw))
        payload = json.loads(raw)
        self.assertEqual(stored.run_id, payload["run_id"])
        config = payload["resolved_config"]
        recipe = config["recipe"]
        self.assertEqual(stored.recipe.recipe_id, recipe["recipe_id"])
        self.assertEqual(stored.quantization, config["settings"]["quantization"])
        self.assertEqual(stored.precision, config["precision"])
        self.assertEqual(stored.tokenizer_revision, recipe["tokenizer_revision"])
        self.assertEqual(stored.chat_template_sha256, recipe["chat_template_sha256"])
        self.assertEqual(dict(stored.chat_template_kwargs), recipe.get("chat_template_kwargs", {}))

    def test_adapter_report_rejects_drift_from_saved_inference_settings(self):
        protocol = EvalProtocol.model_validate({
            **dict(self.protocol), "chat_template_kwargs": {"enable_tools": True},
        })
        tuned = self.report(adapter=True, protocol=protocol)
        for change in (
            {"quantization": "none"}, {"precision": "bf16"}, {"tokenizer_revision": "e" * 40},
            {"chat_template_sha256": "e" * 64}, {"chat_template_kwargs": {"enable_tools": 1}},
        ):
            with self.subTest(change=change):
                changed = EvalProtocol.model_validate({**dict(protocol), **change})
                with self.assertRaisesRegex(ValidationError, "adapter's saved inference settings"):
                    EvalReport.model_validate({
                        **dict(tuned), "protocol": changed, "protocol_sha256": changed.fingerprint(),
                    })

    def test_base_protocol_requires_explicit_quantization_or_recipe_default(self):
        report = self.report()
        self.assertIsNone(report.request.target.quantization)
        protocol = self.protocol.model_copy(update={"quantization": "none"})
        changed = {**dict(report), "protocol": protocol, "protocol_sha256": protocol.fingerprint()}
        with self.assertRaisesRegex(ValidationError, "requested or default quantization"):
            EvalReport.model_validate(changed)
        target = report.request.target.model_copy(update={"quantization": "none"})
        explicit = EvalReport.model_validate({**changed, "request": report.request.model_copy(update={"target": target})})
        self.assertEqual(explicit.protocol.quantization, "none")

    def test_compare_outputs_for_same_cases_and_prompt_hashes(self):
        base = self.report(wrong=(0, 1))
        tuned = self.report(adapter=True, wrong=(1, 2))
        good = compare_reports(base, tuned)
        self.assertTrue(good.comparable)
        self.assertEqual([item.change for item in good.rows[:4]], ["fixed", "still_wrong", "regressed", "still_correct"])
        self.assertEqual([(count.kind, count.base.total, count.delta_correct) for count in good.counts],
                         [("overall", 32, 0), ("json", 12, 0), ("tool_call", 10, 0), ("text", 10, 0)])
        changed = compare_reports(self.report(wrong=(0, 12)), self.report(adapter=True, wrong=(13, 15, 17)))
        self.assertEqual([(count.kind, count.delta_correct) for count in changed.counts],
                         [("overall", -1), ("json", 1), ("tool_call", 1), ("text", -3)])
        self.assertEqual(TypeAdapter(EvalComparison).validate_json(good.model_dump_json()), good)
        changed_prompt = tuned.results[-1].model_copy(update={"prompt_sha256": "e" * 64})
        for report in (
            self.report(), self.report(adapter=True, protocol=self.protocol.model_copy(update={"max_new_tokens": 255})),
            self.report(adapter=True, protocol=self.protocol.model_copy(update={"suite": self.suite.model_copy(
                update={"version_id": "other"}
            )})),
            self.report(adapter=True, protocol=self.protocol.model_copy(update={
                "base_model": RECIPE.base_model.model_copy(update={"revision": "b" * 40}),
            })),
            self.report(adapter=True, protocol=self.protocol.model_copy(update={
                "recipe": RECIPE.ref.model_copy(update={"recipe_version": 12}),
            })),
            self.report(adapter=True, results=(*tuned.results[:-1], changed_prompt)),
        ):
            with self.subTest(protocol=report.protocol_sha256, target=report.model.kind):
                refused = compare_reports(base, report)
                self.assertFalse(refused.comparable)
                self.assertTrue(refused.reasons)
                self.assertNotIn("counts", refused.model_dump())
        with self.assertRaisesRegex(ValidationError, "adapter lineage"):
            EvalReport.model_validate({**dict(tuned), "model": tuned.model.model_copy(update={
                "recipe": RECIPE.ref.model_copy(update={"recipe_version": 999}),
            })})


class FixtureAndEventTests(TestCase):
    def test_held_out_fixture_is_reproducible_and_disjoint(self):
        for name, generated in build_fixture().items():
            self.assertEqual((FIXTURES / name).read_bytes(), generated, name)
        used = set()
        for split, seed, size in (("train", 3407, 96), ("validation", 7, 16)):
            source, canonical, _ = build_split(split, seed, size, used)
            self.assertEqual((FIXTURES / f"spike-{split}.messages.jsonl").read_bytes(), source)
            self.assertEqual((FIXTURES / f"spike-{split}.rows.jsonl").read_bytes(), canonical)
        test_orders = {
            int(order) for line in (FIXTURES / "spike-test.messages.jsonl").read_text().splitlines()
            for order in re.findall(r"\b[Oo]rder (\d+)\b", line)
        }
        self.assertEqual(len(test_orders), 36)
        self.assertTrue(test_orders.isdisjoint(used))
        cases = [case_from_row(row) for row in rows("test")]
        self.assertEqual(Counter(case.kind for case in cases), {"json": 12, "tool_call": 10, "text": 10})
        prior = [item for split in ("train", "validation") for item in rows(split)]
        self.assertEqual(count_overlap(cases, prior), 0)
        self.assertEqual(count_overlap(cases, [rows("test")[0].model_copy(update={"row_id": "different-dataset"})]), 1)

    def test_progress_requires_a_running_eval_and_cannot_exceed_total(self):
        def event(seq, payload):
            return RunEvent(schema_version=1, run_id="run", attempt_id="attempt", sequence=seq,
                            at=datetime(2026, 12, 1, tzinfo=UTC), payload=payload)

        states = [
            StateChanged(type="state_changed", from_state=old, to_state=new)
            for old, new in ((None, "queued"), ("queued", "validating"), ("validating", "running"))
        ]
        history = [event(i, payload) for i, payload in enumerate(states, 1)]
        progress = EvalProgress(type="eval_progress", done=1, total=32)
        full = [*history, event(4, progress)]
        self.assertEqual(validate_run_events(full, run_kind="eval"), "running")
        for kind in (None, "cpu_test", "sft"):
            with self.assertRaisesRegex(RunEventSequenceError, "Only evaluation runs"):
                validate_run_events(full, run_kind=kind)
        with self.assertRaisesRegex(RunEventSequenceError, "validating"):
            validate_run_events([*history[:2], event(3, progress)], run_kind="eval")
        with self.assertRaises(ValidationError):
            EvalProgress(type="eval_progress", done=33, total=32)
