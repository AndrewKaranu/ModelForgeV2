import json
import operator
import pickle
import runpy
from copy import deepcopy
from itertools import product
from pathlib import Path
from unittest import TestCase

from pydantic import ValidationError

from modelforge.dataset_contracts import ArtifactRef
from modelforge.training_contracts import (
    ALLOWED_TRANSITIONS,
    MAX_LISTED_ISSUES,
    TERMINAL_STATES,
    CheckpointManifest,
    ConfigIssue,
    FrozenMapping,
    ModelArtifactManifest,
    ModelRecipe,
    RESERVED_TEMPLATE_ARGUMENTS,
    ResolvedSftConfig,
    RunEvent,
    RunEventSequenceError,
    SETTING_FIELDS,
    SftConfigError,
    SftRequest,
    can_resume,
    check_transition,
    finalize_precision,
    parse_sft_request,
    resolve_sft_request,
    validate_run_events,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "contracts" / "fixtures" / "training"
STATES = [s for s in ALLOWED_TRANSITIONS if s is not None]


def text(name):
    return (FIXTURES / name).read_text(encoding="utf-8")


def load(name):
    return json.loads(text(name))


def events(name):
    return [RunEvent.model_validate_json(line) for line in text(name).splitlines()]


class TrainingFixtureTests(TestCase):
    def test_fixtures_match_the_generator(self):
        generated = runpy.run_path(str(ROOT / "scripts" / "generate_training_fixtures.py"))["build_fixtures"]()
        self.assertEqual(sorted(generated), sorted(p.name for p in FIXTURES.iterdir()))
        for name, expected in generated.items():
            with self.subTest(fixture=name):
                self.assertEqual(text(name), expected)

    def test_documents_round_trip_byte_for_byte(self):
        models = {
            "recipe-llama32-1b-qlora.json": ModelRecipe,
            "resolved-config.json": ResolvedSftConfig,
            "checkpoint-resumable.json": CheckpointManifest,
            "checkpoint-weights-only.json": CheckpointManifest,
            "model-artifact.json": ModelArtifactManifest,
        }
        for name, model in models.items():
            with self.subTest(fixture=name):
                parsed = model.model_validate_json(text(name))
                self.assertEqual(parsed.model_dump_json(indent=2) + "\n", text(name))
                self.assertEqual(model.model_validate_json(parsed.model_dump_json()), parsed)

    def test_run_event_logs_round_trip_and_reach_their_states(self):
        expected = {
            "run-events-succeeded.jsonl": "succeeded",
            "run-events-oom.jsonl": "failed",
            "run-events-interrupted.jsonl": "running",
            "run-events-preflight-failed.jsonl": "failed",
            "run-events-resumed.jsonl": "running",
        }
        for name, state in expected.items():
            with self.subTest(fixture=name):
                log = events(name)
                self.assertEqual("".join(e.model_dump_json() + "\n" for e in log), text(name))
                self.assertEqual(validate_run_events(log), state)

    def test_event_references_match_the_manifest_bytes(self):
        ready = [e.payload for e in events("run-events-succeeded.jsonl") if e.payload.type == "artifact_ready"]
        self.assertEqual(ready[0].manifest, ArtifactRef.from_bytes(text("model-artifact.json").encode()))
        saved = [e.payload for e in events("run-events-interrupted.jsonl") if e.payload.type == "checkpoint_saved"]
        self.assertEqual(saved[0].manifest, ArtifactRef.from_bytes(text("checkpoint-resumable.json").encode()))

    def test_failure_and_interruption_carry_typed_errors(self):
        failed = events("run-events-oom.jsonl")[-1].payload
        self.assertEqual((failed.to_state, failed.error.code, failed.error.retryable),
                         ("failed", "out_of_memory", False))
        log = events("run-events-interrupted.jsonl")
        cut = next(e.payload for e in log if e.payload.type == "state_changed" and e.payload.to_state == "interrupted")
        self.assertEqual((cut.error.code, cut.error.retryable), ("worker_disconnected", True))
        self.assertEqual(sorted({e.attempt_id for e in log}), ["att_b1", "att_b2"])


class ResolutionTests(TestCase):
    def setUp(self):
        self.recipe = ModelRecipe.model_validate_json(text("recipe-llama32-1b-qlora.json"))
        self.recipes = {self.recipe.recipe_id: self.recipe}

    def resolve(self, payload):
        return resolve_sft_request(parse_sft_request(json.dumps(payload)), self.recipes)

    def issues(self, payload):
        with self.assertRaises(SftConfigError) as raised:
            self.resolve(payload)
        return [(i.code, i.field_path) for i in raised.exception.issues]

    def test_minimal_request_takes_every_value_from_the_recipe(self):
        config = self.resolve(load("sft-request-minimal.json"))
        # Without a validation dataset the recipe's evaluation cadence does not apply.
        self.assertEqual(config.settings, self.recipe.defaults.model_copy(update={"eval_every_steps": None}))
        sources = {r.field: r.source for r in config.resolutions}
        self.assertEqual(sources.pop("eval_every_steps"), "not_applicable")
        self.assertEqual(set(sources.values()), {"recipe_default"})
        self.assertIsNone(config.settings.eval_every_steps)
        self.assertIsNone(config.precision)
        self.assertEqual(config.effective_batch_size, 8)

    def test_full_request_records_requested_values_and_hardware_precision(self):
        config = finalize_precision(self.resolve(load("sft-request-full.json")), "bf16")
        self.assertEqual(config, ResolvedSftConfig.model_validate_json(text("resolved-config.json")))
        by_field = {r.field: r for r in config.resolutions}
        self.assertEqual([r.field for r in config.resolutions], [*SETTING_FIELDS, "precision"])
        self.assertEqual((by_field["max_steps"].source, by_field["max_steps"].resolved), ("requested", 96))
        self.assertEqual(by_field["epochs"].source, "not_applicable")
        self.assertEqual(by_field["precision"].source, "hardware")
        with self.assertRaises(ValueError):
            finalize_precision(config, "fp16")

    def test_fingerprint_ignores_key_order_and_default_vs_explicit(self):
        minimal = load("sft-request-minimal.json")
        reordered = dict(reversed(list(minimal.items())))
        explicit = {**minimal, "settings": {"lora_r": self.recipe.defaults.lora_r}}
        hashes = {self.resolve(p).config_sha256 for p in (minimal, reordered, explicit)}
        self.assertEqual(len(hashes), 1)
        changed = {**minimal, "settings": {"lora_r": 64}}
        self.assertNotIn(self.resolve(changed).config_sha256, hashes)

    def test_precision_changes_the_fingerprint(self):
        config = self.resolve(load("sft-request-minimal.json"))
        self.assertNotEqual(finalize_precision(config, "bf16").config_sha256, config.config_sha256)

    def resolve_with_template_arguments(self, arguments):
        raw = {**load("recipe-llama32-1b-qlora.json"), "chat_template_kwargs": arguments}
        recipe = ModelRecipe.model_validate_json(json.dumps(raw))
        request = parse_sft_request(json.dumps(load("sft-request-minimal.json")))
        return finalize_precision(resolve_sft_request(request, {recipe.recipe_id: recipe}), "bf16")

    def test_template_arguments_change_the_fingerprint_unless_empty(self):
        variants = (
            {}, {"date_string": "26 Jul 2024"}, {"date_string": "27 Jul 2024"},
            {"flag": True}, {"flag": 1}, {"flag": 1.0}, {"flag": "1"},
        )
        configs = [self.resolve_with_template_arguments(arguments) for arguments in variants]
        self.assertEqual(len({config.config_sha256 for config in configs}), len(variants))
        for config in configs:
            with self.subTest(arguments=config.recipe.chat_template_kwargs):
                self.assertEqual(ResolvedSftConfig.model_validate_json(config.model_dump_json()), config)

        ordered = self.resolve_with_template_arguments({"a": 1, "b": 2})
        self.assertEqual(ordered.config_sha256, self.resolve_with_template_arguments({"b": 2, "a": 1}).config_sha256)

        # A config saved before the field existed has no such key and keeps its fingerprint.
        saved = json.loads(configs[0].model_dump_json())
        del saved["recipe"]["chat_template_kwargs"]
        self.assertEqual(ResolvedSftConfig.model_validate_json(json.dumps(saved)), configs[0])

    def test_template_arguments_cannot_be_edited_after_resolution(self):
        raw = load("resolved-config.json")
        for arguments in ({}, {"date_string": "27 Jul 2024"}):
            edited = {**raw, "recipe": {**raw["recipe"], "chat_template_kwargs": arguments}}
            with self.subTest(arguments=arguments), self.assertRaises(ValidationError):
                ResolvedSftConfig.model_validate_json(json.dumps(edited))

    def test_template_arguments_are_read_only(self):
        # Review finding: an in-place edit left config_sha256 stale, and can_resume still passed.
        config = self.resolve_with_template_arguments({"date_string": "26 Jul 2024"})
        empty = self.resolve_with_template_arguments({})
        edits = {
            "set": lambda d: operator.setitem(d, "date_string", "x"),
            "delete": lambda d: operator.delitem(d, "date_string"),
            "merge": lambda d: operator.ior(d, {"date_string": "x"}),
            "update": lambda d: d.update(date_string="x"),
            "setdefault": lambda d: d.setdefault("other", "x"),
            "pop": lambda d: d.pop("date_string", None),
            "popitem": lambda d: d.popitem(),
            "clear": lambda d: d.clear(),
            # Review finding: dict's own methods could still edit a dict subclass.
            "dict.__init__": lambda d: dict.__init__(d, date_string="x"),
            "dict.__setitem__": lambda d: dict.__setitem__(d, "date_string", "x"),
            "dict.update": lambda d: dict.update(d, date_string="x"),
            "replace data": lambda d: setattr(d, "_data", {"date_string": "x"}),
            "remove data": lambda d: delattr(d, "_data"),
        }
        for target in (config, empty):
            arguments = target.recipe.chat_template_kwargs
            before = dict(arguments)
            for name, change in edits.items():
                with self.subTest(edit=name, arguments=before):
                    with self.assertRaises((TypeError, AttributeError)):
                        change(arguments)
                    self.assertEqual(dict(arguments), before)
            # Review finding: calling __init__ again replaced the contents.
            arguments.__init__({"date_string": "x"})
            self.assertEqual(dict(arguments), before)
            self.assertEqual(target.fingerprint(), target.config_sha256)

    def test_template_arguments_do_not_share_the_callers_dict(self):
        recipe = ModelRecipe.model_validate_json(json.dumps(load("recipe-llama32-1b-qlora.json")))
        arguments = {"date_string": "26 Jul 2024"}
        recipe = ModelRecipe.model_validate({**dict(recipe), "chat_template_kwargs": arguments})
        arguments["date_string"] = "27 Jul 2024"
        self.assertEqual(recipe.chat_template_kwargs, {"date_string": "26 Jul 2024"})

        # Validation copies the dict first, so check the mapping's own copy as well.
        source = {"date_string": "26 Jul 2024"}
        mapping = FrozenMapping(source)
        source["date_string"] = "27 Jul 2024"
        self.assertEqual(mapping, {"date_string": "26 Jul 2024"})

    def test_template_arguments_survive_validation_and_serialization(self):
        recipe = self.resolve_with_template_arguments({"date_string": "26 Jul 2024", "flag": True}).recipe
        arguments = recipe.chat_template_kwargs
        self.assertEqual(dict(**arguments), {"date_string": "26 Jul 2024", "flag": True})
        self.assertIs(type(recipe.model_dump()["chat_template_kwargs"]), dict)
        self.assertEqual(json.loads(recipe.model_dump_json())["chat_template_kwargs"], dict(arguments))
        for rebuilt in (
            ModelRecipe.model_validate_json(recipe.model_dump_json()),
            ModelRecipe.model_validate(recipe.model_dump()),
            ModelRecipe.model_validate(dict(recipe)),
        ):
            self.assertEqual(rebuilt, recipe)
            self.assertIs(type(rebuilt.chat_template_kwargs), type(arguments))
        self.assertEqual(hash(recipe), hash(ModelRecipe.model_validate_json(recipe.model_dump_json())))
        for copied in (deepcopy(recipe), recipe.model_copy(deep=True), pickle.loads(pickle.dumps(recipe))):
            self.assertEqual(copied, recipe)
            with self.assertRaises(TypeError):
                copied.chat_template_kwargs["flag"] = False

    def test_template_arguments_are_named_scalars(self):
        raw = load("recipe-llama32-1b-qlora.json")
        for value in (None, [], ["a"], {}, {"nested": True}, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                ModelRecipe.model_validate_json(json.dumps({**raw, "chat_template_kwargs": {"option": value}}))
        for name in ("", " ", "two words", "1st", "with-dash", "option\n"):
            with self.subTest(name=name), self.assertRaises(ValidationError):
                ModelRecipe.model_validate_json(json.dumps({**raw, "chat_template_kwargs": {name: True}}))

    def test_template_arguments_cannot_replace_pinned_or_renderer_inputs(self):
        raw = load("recipe-llama32-1b-qlora.json")
        # "self" is named here because a bound method's signature leaves it out.
        self.assertLessEqual(
            {"self", "chat_template", "messages", "add_generation_prompt", "bos_token"}, RESERVED_TEMPLATE_ARGUMENTS)
        for name in sorted(RESERVED_TEMPLATE_ARGUMENTS):
            with self.subTest(name=name), self.assertRaises(ValidationError) as raised:
                ModelRecipe.model_validate_json(json.dumps({**raw, "chat_template_kwargs": {name: "x"}}))
            self.assertEqual(raised.exception.errors()[0]["type"], "reserved_template_argument")

    def test_rejected_fixtures_report_their_expected_issues(self):
        for name in ("sft-request-unknown-field.json", "sft-request-unsupported.json"):
            with self.subTest(fixture=name):
                fixture = load(name)
                expected = [(i["code"], tuple(i["field_path"])) for i in fixture["expected_issues"]]
                self.assertEqual(self.issues(fixture["request"]), expected)

    def test_unknown_fields_are_rejected_at_every_level(self):
        minimal = load("sft-request-minimal.json")
        cases = {
            "top": ({**minimal, "use_qlora": True}, ("use_qlora",)),
            "settings": ({**minimal, "settings": {"target_modules": ["q_proj"]}}, ("settings", "target_modules")),
            "nested": ({**minimal, "recipe": {**minimal["recipe"], "branch": "main"}}, ("recipe", "branch")),
        }
        for label, (payload, path) in cases.items():
            with self.subTest(level=label):
                self.assertEqual(self.issues(payload), [("unknown_setting", path)])

    def test_invalid_values_and_combinations(self):
        minimal = load("sft-request-minimal.json")
        cases = [
            ({"epochs": 1, "max_steps": 10}, ("settings", "max_steps")),
            ({"eval_every_steps": 10}, ("settings", "eval_every_steps")),
            ({"learning_rate": 0}, ("settings", "learning_rate")),
            ({"lora_dropout": 1.0}, ("settings", "lora_dropout")),
            ({"keep_checkpoints": 0}, ("settings", "keep_checkpoints")),
            ({"loss_target": "all_tokens"}, ("settings", "loss_target")),
        ]
        for settings, path in cases:
            with self.subTest(settings=settings):
                self.assertEqual(self.issues({**minimal, "settings": settings}), [("invalid_value", path)])

    def test_unsupported_values_are_reported_together_and_never_clamped(self):
        minimal = load("sft-request-minimal.json")
        issues = self.issues({**minimal, "settings": {"max_seq_length": 4097, "packing": True}})
        self.assertEqual(issues, [
            ("unsupported_setting", ("settings", "max_seq_length")),
            ("unsupported_setting", ("settings", "packing")),
        ])
        at_limit = self.resolve({**minimal, "settings": {"max_seq_length": 4096}})
        self.assertEqual(at_limit.settings.max_seq_length, 4096)

    def test_recipe_lookup_and_acknowledgement(self):
        minimal = load("sft-request-minimal.json")
        self.assertEqual(self.issues({**minimal, "recipe": {"recipe_id": "nope", "recipe_version": 1}}),
                         [("recipe_not_found", ("recipe", "recipe_id"))])
        self.assertEqual(self.issues({**minimal, "recipe": {**minimal["recipe"], "recipe_version": 2}}),
                         [("recipe_version_mismatch", ("recipe", "recipe_version"))])
        self.assertEqual(self.issues({**minimal, "acknowledge_unverified_recipe": False}),
                         [("unverified_recipe_not_acknowledged", ("acknowledge_unverified_recipe",))])
        verified = self.recipe.model_copy(update={"status": "verified"})
        config = resolve_sft_request(
            parse_sft_request(json.dumps({**minimal, "acknowledge_unverified_recipe": False})),
            {verified.recipe_id: verified},
        )
        self.assertEqual(config.recipe.status, "verified")

    def test_validation_dataset_cannot_be_the_training_version(self):
        minimal = load("sft-request-minimal.json")
        with self.assertRaises(ValidationError) as raised:
            SftRequest.model_validate_json(json.dumps({**minimal, "validation_dataset": minimal["train_dataset"]}))
        self.assertEqual(raised.exception.errors()[0]["type"], "validation_overlaps_training")

    def test_base_model_needs_an_exact_commit(self):
        raw = load("recipe-llama32-1b-qlora.json")
        for revision in ("main", "v1.0", "0" * 39, "A" * 40):
            with self.subTest(revision=revision), self.assertRaises(ValidationError):
                ModelRecipe.model_validate_json(json.dumps({**raw, "base_model": {**raw["base_model"], "revision": revision}}))

    def test_recipe_defaults_must_fit_the_recipe(self):
        raw = load("recipe-llama32-1b-qlora.json")
        for change in ({"quantization": "none"}, {"max_seq_length": 8192}, {"packing": True}, {"max_steps": 10}):
            with self.subTest(change=change), self.assertRaises(ValidationError):
                ModelRecipe.model_validate_json(json.dumps({**raw, "defaults": {**raw["defaults"], **change}}))

    def test_hand_edited_resolved_config_is_rejected(self):
        raw = load("resolved-config.json")
        edits = [
            {"settings": {**raw["settings"], "lora_r": 8}},
            {"effective_batch_size": 16},
            {"resolutions": raw["resolutions"][:-1]},
            {"validation_dataset": None},
        ]
        for edit in edits:
            with self.subTest(edit=list(edit)), self.assertRaises(ValidationError):
                ResolvedSftConfig.model_validate_json(json.dumps({**raw, **edit}))

    def test_resolution_notes_must_match_applied_settings(self):
        # Review finding: a note could claim lora_r=1 from hardware while 32 was applied,
        # because notes are excluded from the fingerprint.
        raw = load("resolved-config.json")
        default = load("recipe-llama32-1b-qlora.json")["defaults"]

        def with_note(field, **changes):
            notes = [{**r, **changes} if r["field"] == field else r for r in raw["resolutions"]]
            return {**raw, "resolutions": notes}

        bad = {
            "wrong value and source": with_note("lora_r", source="hardware", resolved=1),
            "wrong value": with_note("lora_r", resolved=1),
            "hardware source": with_note("lora_r", source="hardware"),
            "requested mismatch": with_note("lora_r", requested=64),
            "fake default": with_note("lora_r", source="recipe_default", requested=None),
            "not applicable with value": with_note("lora_r", source="not_applicable"),
            "not applicable with requested value": with_note("epochs", requested=30),
            "requested value missing": with_note("epochs", source="requested"),
            "precision requested": with_note("precision", requested="fp16"),
            "precision not from hardware": with_note("precision", source="requested", requested="bf16"),
            "int for float": with_note("learning_rate", requested=1, resolved=1),
        }
        for label, payload in bad.items():
            with self.subTest(case=label), self.assertRaises(ValidationError):
                ResolvedSftConfig.model_validate_json(json.dumps(payload))
        self.assertNotEqual(raw["settings"]["lora_r"], default["lora_r"])


class RunStateTests(TestCase):
    def test_transition_table(self):
        for from_state, to_state in product([None, *STATES], STATES):
            allowed = to_state in ALLOWED_TRANSITIONS[from_state]
            with self.subTest(change=(from_state, to_state)):
                if allowed:
                    check_transition(from_state, to_state)
                else:
                    with self.assertRaises(ValueError):
                        check_transition(from_state, to_state)
        for terminal in TERMINAL_STATES:
            self.assertEqual(ALLOWED_TRANSITIONS[terminal], frozenset())
        self.assertEqual(ALLOWED_TRANSITIONS["interrupted"], frozenset({"queued", "failed", "cancelled"}))

    def payload(self, **change):
        return {"schema_version": 1, "run_id": "r", "attempt_id": "a", "sequence": 1,
                "at": "2026-11-28T10:00:00+00:00", "payload": change}

    def test_state_change_errors_are_required_or_forbidden(self):
        error = {"code": "runtime_error", "message": "boom", "retryable": False}
        bad = [
            {"type": "state_changed", "from_state": "running", "to_state": "failed"},
            {"type": "state_changed", "from_state": "running", "to_state": "interrupted"},
            {"type": "state_changed", "from_state": "finalizing", "to_state": "succeeded", "error": error},
            {"type": "state_changed", "from_state": "interrupted", "to_state": "succeeded"},
            {"type": "metric", "step": 1, "epoch": 0.1},
            {"type": "heartbeat"},
        ]
        for change in bad:
            with self.subTest(change=change), self.assertRaises(ValidationError):
                RunEvent.model_validate_json(json.dumps(self.payload(**change)))
        cancelled = {"type": "state_changed", "from_state": "running", "to_state": "cancelled"}
        RunEvent.model_validate_json(json.dumps(self.payload(**cancelled)))

    def test_event_log_ordering_rules(self):
        log = events("run-events-interrupted.jsonl")
        requeue = next(i for i, e in enumerate(log) if e.payload.type == "state_changed"
                       and e.payload.from_state == "interrupted")
        cases = {
            "sequence_gap": log[:3] + [log[3].model_copy(update={"sequence": 5})],
            "run_id_mismatch": log[:2] + [log[2].model_copy(update={"run_id": "other"})],
            "attempt_not_renewed": log[:requeue] + [log[requeue].model_copy(update={"attempt_id": "att_b1"})],
            "attempt_changed": log[:2] + [log[2].model_copy(update={"attempt_id": "att_x"})],
            "invalid_transition": [log[0], log[2].model_copy(update={"sequence": 2})],
        }
        for code, sequence in cases.items():
            with self.subTest(code=code), self.assertRaises(RunEventSequenceError) as raised:
                validate_run_events(sequence)
            self.assertEqual(raised.exception.code, code)
        done = events("run-events-succeeded.jsonl")
        extra = done[3].model_copy(update={"sequence": len(done) + 1})
        with self.assertRaises(RunEventSequenceError) as raised:
            validate_run_events(done + [extra])
        self.assertEqual(raised.exception.code, "event_after_terminal")
        with self.assertRaises(RunEventSequenceError):
            validate_run_events(log[3:])

    @staticmethod
    def renumber(log):
        return [e.model_copy(update={"sequence": i + 1}) for i, e in enumerate(log)]

    def expect_code(self, log, code):
        with self.assertRaises(RunEventSequenceError) as raised:
            validate_run_events(log)
        self.assertEqual(raised.exception.code, code)

    def test_success_requires_an_artifact_committed_while_finalizing(self):
        # Review finding: a run reached succeeded with no artifact, and an artifact was
        # accepted while the run was still queued.
        done = events("run-events-succeeded.jsonl")
        ready = next(i for i, e in enumerate(done) if e.payload.type == "artifact_ready")
        self.expect_code(self.renumber(done[:ready] + done[ready + 1:]), "success_without_artifact")
        self.expect_code(self.renumber([done[0], done[ready]]), "payload_not_allowed")
        running = next(i for i, e in enumerate(done) if e.payload.type == "state_changed"
                       and e.payload.to_state == "running")
        self.expect_code(self.renumber(done[:running + 1] + [done[ready]]), "payload_not_allowed")
        self.expect_code(self.renumber(done[:ready + 1] + [done[ready]] + done[ready + 1:]), "duplicate_artifact")
        checkpoint = next(e for e in done if e.payload.type == "checkpoint_saved")
        self.expect_code(self.renumber(done[:2] + [checkpoint]), "payload_not_allowed")

    def test_artifact_from_an_earlier_attempt_does_not_count(self):
        done = events("run-events-succeeded.jsonl")
        ready = next(i for i, e in enumerate(done) if e.payload.type == "artifact_ready")
        err = {"code": "worker_disconnected", "message": "lost", "retryable": True}
        change = lambda attempt, f, t, **extra: RunEvent.model_validate_json(json.dumps({
            "schema_version": 1, "run_id": "run_a", "attempt_id": attempt, "sequence": 1,
            "at": "2026-11-28T11:00:00+00:00",
            "payload": {"type": "state_changed", "from_state": f, "to_state": t, **extra},
        }))
        retry = [
            change("att_a1", "finalizing", "interrupted", error=err),
            change("att_a2", "interrupted", "queued"),
            change("att_a2", "queued", "validating"),
            change("att_a2", "validating", "running"),
            change("att_a2", "running", "finalizing"),
            change("att_a2", "finalizing", "succeeded"),
        ]
        self.expect_code(self.renumber(done[:ready + 1] + retry), "success_without_artifact")

    def test_preflight_and_saved_values_come_once_before_training(self):
        log = events("run-events-resumed.jsonl")
        self.assertEqual(validate_run_events(log), "running")
        kinds = [e.payload.type for e in log]
        for kind, code in (("preflight_completed", "duplicate_preflight"), ("attempt_pinned", "duplicate_pin")):
            with self.subTest(kind=kind):
                self.assertEqual(kinds.count(kind), 2)  # Once for each attempt.
                at = kinds.index(kind)
                self.expect_code(self.renumber(log[:at + 1] + [log[at]] + log[at + 1:]), code)
                self.expect_code(self.renumber([log[0], log[at]]), "payload_not_allowed")
                running = next(i for i, e in enumerate(log) if e.payload.type == "state_changed"
                               and e.payload.to_state == "running")
                self.expect_code(self.renumber(log[:at] + log[at + 1:running + 1] + [log[at]]), "payload_not_allowed")

    def test_preflight_outcome_matches_its_issues(self):
        row = {"split": "train", "row_id": "row-1", "reason": "too_long"}
        issue = {"code": "dataset_incompatible", "message": "Too long.", "row": row}
        worker = {"code": "compiler_missing", "message": "Install a compiler."}
        event = lambda **changes: RunEvent.model_validate_json(json.dumps(self.payload(**{
            "type": "preflight_completed", "passed": False,
            "report": ArtifactRef.from_bytes(b"report").model_dump(), **changes,
        })))
        event(passed=True)
        event(worker_issues=[worker])
        event(dataset_issues=[issue], total_dataset_issues=1)
        event(dataset_issues=[issue] * MAX_LISTED_ISSUES, total_dataset_issues=MAX_LISTED_ISSUES + 100)
        for changes in (
            {}, {"passed": True, "worker_issues": [worker]},
            {"passed": True, "dataset_issues": [issue], "total_dataset_issues": 1},
            {"dataset_issues": [issue], "total_dataset_issues": 2}, {"dataset_issues": [issue]},
            {"dataset_issues": [issue] * (MAX_LISTED_ISSUES + 1), "total_dataset_issues": MAX_LISTED_ISSUES + 1},
            {"dataset_issues": [{"code": "invalid_value", "message": "Bad."}], "total_dataset_issues": 1},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValidationError):
                event(**changes)
        with self.assertRaises(ValidationError):
            ConfigIssue.model_validate_json(json.dumps({**issue, "code": "invalid_value"}))

    def test_saved_start_has_a_checkpoint_exactly_when_it_is_past_step_0(self):
        event = lambda **start: RunEvent.model_validate_json(json.dumps(self.payload(**{
            "type": "attempt_pinned", "config_sha256": "a" * 64, "runtime_id": "runtime", **start,
        })))
        event()
        event(start_checkpoint_id="ckpt", start_step=20)
        for start in ({"start_checkpoint_id": "ckpt"}, {"start_step": 20}):
            with self.subTest(start=start), self.assertRaises(ValidationError):
                event(**start)

    def test_attempt_ids_are_never_reused(self):
        # Review finding: requeueing A -> B -> A passed because only the previous ID was checked.
        err = {"code": "worker_disconnected", "message": "lost", "retryable": True}
        change = lambda attempt, f, t, **extra: RunEvent.model_validate_json(json.dumps({
            "schema_version": 1, "run_id": "r", "attempt_id": attempt, "sequence": 1,
            "at": "2026-11-28T10:00:00+00:00",
            "payload": {"type": "state_changed", "from_state": f, "to_state": t, **extra},
        }))
        cycle = lambda attempt, first: [
            change(attempt, None if first else "interrupted", "queued"),
            change(attempt, "queued", "validating"),
            change(attempt, "validating", "interrupted", error=err),
        ]
        self.assertEqual(validate_run_events(self.renumber(cycle("A", True) + cycle("B", False))), "interrupted")
        self.expect_code(self.renumber(cycle("A", True) + cycle("B", False) + cycle("A", False)),
                         "attempt_not_renewed")


class CheckpointAndArtifactTests(TestCase):
    def setUp(self):
        self.config = ResolvedSftConfig.model_validate_json(text("resolved-config.json"))
        self.resumable = CheckpointManifest.model_validate_json(text("checkpoint-resumable.json"))

    def test_resume_requires_an_exact_match(self):
        worker = self.resumable.runtime
        self.assertTrue(can_resume(self.resumable, self.config, worker))
        weights = CheckpointManifest.model_validate_json(text("checkpoint-weights-only.json"))
        self.assertFalse(can_resume(weights, self.config, worker))
        other_config = self.resumable.model_copy(update={"config_sha256": "f" * 64})
        self.assertFalse(can_resume(other_config, self.config, worker))
        other_data = self.resumable.model_copy(update={
            "train_dataset": self.resumable.train_dataset.model_copy(update={"version_id": "dsv_support_2"})
        })
        self.assertFalse(can_resume(other_data, self.config, worker))

    def test_resume_requires_the_same_template_arguments(self):
        recipe = self.config.recipe.model_copy(update={"chat_template_kwargs": {"date_string": "27 Jul 2024"}})
        request = parse_sft_request(text("sft-request-full.json"))
        changed = finalize_precision(resolve_sft_request(request, {recipe.recipe_id: recipe}), self.config.precision)
        self.assertEqual(changed.settings, self.config.settings)
        self.assertFalse(can_resume(self.resumable, changed, self.resumable.runtime))

    def test_resume_rejects_a_config_that_no_longer_matches_its_fingerprint(self):
        # model_copy skips validation, so it can leave config_sha256 stale.
        recipe = self.config.recipe.model_copy(update={"chat_template_kwargs": {"date_string": "27 Jul 2024"}})
        stale = self.config.model_copy(update={"recipe": recipe})
        self.assertEqual(stale.config_sha256, self.resumable.config_sha256)
        self.assertNotEqual(stale.fingerprint(), stale.config_sha256)
        self.assertTrue(can_resume(self.resumable, self.config, self.resumable.runtime))
        self.assertFalse(can_resume(self.resumable, stale, self.resumable.runtime))

    def test_resume_requires_finalized_precision(self):
        recipe = self.config.recipe
        request = parse_sft_request(text("sft-request-full.json"))
        draft = resolve_sft_request(request, {recipe.recipe_id: recipe})
        raw = load("checkpoint-resumable.json")
        raw["config_sha256"] = draft.config_sha256
        checkpoint = CheckpointManifest.model_validate_json(json.dumps(raw))
        self.assertIsNone(draft.precision)
        self.assertFalse(can_resume(checkpoint, draft, checkpoint.runtime))

    def test_resume_requires_the_pinned_runtime(self):
        # Review finding: a checkpoint written by another runtime passed on config and dataset alone.
        worker = self.resumable.runtime
        other = worker.model_copy(update={"runtime_id": "other-runtime", "packages": {**worker.packages, "torch": "9"}})
        written_elsewhere = self.resumable.model_copy(update={"runtime": other})
        self.assertFalse(can_resume(written_elsewhere, self.config, other))
        self.assertFalse(can_resume(written_elsewhere, self.config, worker))
        newer_torch = worker.model_copy(update={"packages": {**worker.packages, "torch": "9"}})
        self.assertFalse(can_resume(self.resumable, self.config, newer_torch))
        other_image = worker.model_copy(update={"image_digest": "a" * 64})
        pinned = self.resumable.model_copy(update={"runtime": worker.model_copy(update={"image_digest": "b" * 64})})
        self.assertFalse(can_resume(pinned, self.config, other_image))
        other_gpu = worker.model_copy(update={"gpu_name": "NVIDIA GeForce RTX 4090", "gpu_memory_mib": 24576})
        self.assertTrue(can_resume(self.resumable, self.config, other_gpu))

    def test_checkpoint_files_are_complete_and_contained(self):
        raw = load("checkpoint-resumable.json")
        drop = lambda name: [f for f in raw["files"] if f["path"] != name]
        first = raw["files"][0]
        rng = next(f for f in raw["files"] if f["path"] == "rng_state.pth")
        bad = [
            drop("optimizer.pt"),
            drop("rng_state.pth"),
            # Review finding: any rng_state-prefixed path used to satisfy the requirement.
            drop("rng_state.pth") + [{**rng, "path": "rng_state-notes.txt"}],
            drop("rng_state.pth") + [{**rng, "path": "rng_state.pth.bak"}],
            drop("rng_state.pth") + [{**rng, "path": "sub/rng_state.pth"}],
            drop("adapter_model.safetensors"),
            raw["files"] + [first],
            raw["files"] + [{**first, "path": "../secrets.env"}],
            raw["files"] + [{**first, "path": "/etc/passwd"}],
            raw["files"] + [{**first, "path": "sub\\file.bin"}],
            raw["files"] + [{**first, "path": "a//b"}],
        ]
        for files in bad:
            with self.subTest(files=[f["path"] for f in files][-1:]), self.assertRaises(ValidationError):
                CheckpointManifest.model_validate_json(json.dumps({**raw, "files": files}))
        weights_only = {**raw, "kind": "weights_only", "files": drop("optimizer.pt")}
        CheckpointManifest.model_validate_json(json.dumps(weights_only))

    def test_resumable_checkpoint_requires_exact_single_process_rng_file(self):
        raw = load("checkpoint-resumable.json")
        rng = next(file for file in raw["files"] if file["path"] == "rng_state.pth")
        rest = [file for file in raw["files"] if file["path"] != "rng_state.pth"]
        for names in (("rng_state_1.pth",), ("rng_state_0.pth", "rng_state_1.pth"), ("rng_state.pth\n",)):
            with self.subTest(names=names), self.assertRaisesRegex(ValidationError, r"missing:.*rng_state\.pth"):
                files = rest + [{**rng, "path": name} for name in names]
                CheckpointManifest.model_validate_json(json.dumps({**raw, "files": files}))

    def test_artifact_requires_reload_evidence_and_clean_contents(self):
        raw = load("model-artifact.json")
        first = raw["files"][0]
        bad = [
            {"verification": None},
            {"verification": {**raw["verification"], "passed": False}},
            {"files": raw["files"] + [{**first, "path": "checkpoint-96/optimizer.pt"}]},
            # Review finding: checkpoint folders were only detected at the start of the path.
            {"files": raw["files"] + [{**first, "path": "sub/checkpoint-10/adapter_model.safetensors"}]},
            {"files": raw["files"] + [{**first, "path": "a/b/checkpoint-1/x.bin"}]},
            {"files": raw["files"] + [{**first, "path": "trainer_state.json"}]},
            {"files": [f for f in raw["files"] if f["path"] != "adapter_config.json"]},
            {"metrics": {**raw["metrics"], "final_eval_loss": None}},
            {"runtime": {**raw["runtime"], "runtime_id": "something-else"}},
            {"resolved_config": {**raw["resolved_config"], "precision": None}},
            {"kind": "merged_model"},
        ]
        for edit in bad:
            with self.subTest(edit=list(edit)), self.assertRaises(ValidationError):
                ModelArtifactManifest.model_validate_json(json.dumps({**raw, **edit}))
        artifact = ModelArtifactManifest.model_validate_json(text("model-artifact.json"))
        self.assertEqual(artifact.base_model, self.config.recipe.base_model)
        self.assertEqual(artifact.resolved_config, self.config)

    def test_contracts_are_frozen(self):
        with self.assertRaises(ValidationError):
            self.resumable.global_step = 1
        with self.assertRaises(ValidationError):
            self.config.settings.lora_r = 1
