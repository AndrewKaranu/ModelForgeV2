"""CPU-only checks for the expanded Gemma 3 held-out benchmark.

The benchmark is test data, not a runtime suite. These checks build it deterministically, show that it
is separate from the current eight-case evidence, prove it has no training or validation overlap, and
exercise the fixed exact-match scoring contract. No GPU, model, tokenizer, network, or real data is used.
"""

import hashlib
import importlib.util
import re
from pathlib import Path
from unittest import TestCase

from modelforge.dataset_contracts import ArtifactRef, ConversationRow
from modelforge.eval_scoring import case_from_row, count_overlap, score_case
from modelforge.evaluation_contracts import (
    SCORER_VERSION,
    EvalBaseModel,
    EvalBaseTarget,
    EvalProtocol,
    EvalRequest,
)
from modelforge.training_contracts import DatasetVersionRef

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtimes" / "unsloth"
FIXTURES = RUNTIME / "fixtures"
CURRENT_HELDOUT = FIXTURES / "gemma3-held-out-text.rows.jsonl"
CURRENT_HELDOUT_SHA256 = "5ebf2d0569e65793bcccf851db9af4195e965e5b3d17d80141779fd8a98894b9"
BENCHMARK = ROOT / "tests" / "fixtures" / "gemma3-expanded-heldout-text.rows.jsonl"
BENCHMARK_ID = "ds_gemma3_expanded_heldout_text"
BENCHMARK_VERSION = "dsv_gemma3_expanded_heldout_text_1"
BENCHMARK_SIZE = 32

CITIES = ("Reykjavik", "Valparaiso", "Windhoek", "Sapporo", "Ljubljana", "Cusco", "Dakar", "Tallinn")
TICKETS = tuple(range(610001, 610001 + BENCHMARK_SIZE))
SYSTEM = "Reply with only the requested value and no punctuation."
SYSTEM_CITIES = (
    "Answer with the city only.",
    "Return only the destination.",
    "Give one word.",
    "Reply with only the requested field.",
    "No punctuation.",
    "Use one word only.",
    "Reply with the city only.",
    "Return just the value.",
)
CITY_PROMPTS = (
    "A support note for token {ticket} says the parcel bound for {city} was crushed in transit. "
    "Reply with only the destination city.",
    "The buyer in {city} received the wrong item under reference {ticket}. Reply with only the city.",
    "Tracking for consignment {ticket} ends at {city}, where the box was found open. "
    "Reply with only the destination.",
    "The delivery report for {ticket} names {city} as the final stop. Reply with just that city.",
    "A parcel addressed to {city} was returned to sender (case {ticket}). Reply with only the destination city.",
    "Case {ticket}: the customer in {city} reports a missing delivery. Reply with only the city.",
    "The carrier's scan for {ticket} shows the item reached {city} damaged. Reply with only the destination.",
    "For case {ticket}, the buyer in {city} received someone else's parcel. Reply with only the city.",
)
NUMBER_PROMPTS = (
    "The parcel sent to {city} was damaged. Support reference {ticket}. Reply with only the reference number.",
    "A wrong item reached {city}. Use ticket {ticket}. Reply with only the ticket number.",
    "Case {ticket} concerns a missing parcel for {city}. Reply with only the case number.",
    "A customer in {city} opened a damaged box from shipment {ticket}. Reply with only the shipment number.",
    "For the missing delivery to {city}, quote reference {ticket}. Reply with only the reference.",
    "The damaged parcel for {city} is logged as {ticket}. Reply with only the log number.",
    "A buyer in {city} received the wrong item (record {ticket}). Reply with only the record number.",
    "Ticket {ticket} covers a crushed delivery to {city}. Reply with only the ticket number.",
)
LABEL_PROMPTS = (
    ("Case {ticket}: the parcel for {city} never arrived.", "missing"),
    ("The box for {city} (case {ticket}) was found crushed.", "damaged"),
    ("A customer in {city} opened case {ticket} and found a different product.", "wrong_item"),
    ("Tracking for {ticket} to {city} has no delivery scan.", "missing"),
    ("The item sent to {city} under {ticket} arrived broken.", "damaged"),
    ("For {ticket}, the {city} customer received the wrong size.", "wrong_item"),
    ("No parcel reached {city} for case {ticket}.", "missing"),
    ("Case {ticket} records a shattered item delivered to {city}.", "damaged"),
)
SYSTEM_PROMPTS = (
    "A replacement for case {ticket} was sent to {city} and then lost. Which city was it sent to?",
    "The parcel in case {ticket} is stuck before {city}. Name its destination.",
    "For case {ticket}, the label shows {city} as the destination. What city is on the label?",
    "A damaged parcel from case {ticket} was addressed to {city}. Give the destination city.",
    "Case {ticket}: the buyer in {city} sent photos of a broken item. Which city is the buyer in?",
    "The missing delivery in case {ticket} was meant for {city}. What city was it meant for?",
    "A wrong item arrived in {city} under case {ticket}. Identify the city.",
    "Case {ticket}: tracking shows the parcel reached {city} and stopped. Give the destination city.",
)
LABELS = ("damaged", "wrong_item", "missing")


def load_harness():
    spec = importlib.util.spec_from_file_location("gemma3_trial_quality", RUNTIME / "gemma3_trial.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


trial = load_harness()


def row(row_id: str, number: int, messages: tuple[dict, ...]) -> ConversationRow:
    return ConversationRow.model_validate({
        "row_id": row_id,
        "source": {"source_id": "gemma-expanded-heldout", "line_number": number},
        "messages": messages,
    })


def build_expanded_rows() -> tuple[ConversationRow, ...]:
    """The fixed benchmark. Ticket and city values are new, so nothing is a copy of an existing turn."""
    rows = []
    for index in range(8):
        ticket, city = TICKETS[index], CITIES[index]
        rows.append(row(f"gemma-expanded:{len(rows) + 1}", len(rows) + 1, (
            {"role": "user", "content": CITY_PROMPTS[index].format(ticket=ticket, city=city)},
            {"role": "assistant", "content": city},
        )))
    for index in range(8):
        ticket, city = TICKETS[8 + index], CITIES[index]
        rows.append(row(f"gemma-expanded:{len(rows) + 1}", len(rows) + 1, (
            {"role": "user", "content": NUMBER_PROMPTS[index].format(ticket=ticket, city=city)},
            {"role": "assistant", "content": str(ticket)},
        )))
    for index in range(8):
        ticket, city = TICKETS[16 + index], CITIES[index]
        prompt, label = LABEL_PROMPTS[index]
        rows.append(row(f"gemma-expanded:{len(rows) + 1}", len(rows) + 1, (
            {"role": "user", "content": prompt.format(ticket=ticket, city=city)
             + " Choose one label: damaged, wrong_item, or missing. Reply with only the label."},
            {"role": "assistant", "content": label},
        )))
    for index in range(8):
        ticket, city = TICKETS[24 + index], CITIES[index]
        rows.append(row(f"gemma-expanded:{len(rows) + 1}", len(rows) + 1, (
            {"role": "system", "content": SYSTEM if index == 0 else SYSTEM_CITIES[index]},
            {"role": "user", "content": SYSTEM_PROMPTS[index].format(ticket=ticket, city=city)},
            {"role": "assistant", "content": city},
        )))
    return tuple(rows)


def shard_bytes(rows: tuple[ConversationRow, ...]) -> bytes:
    return ("\n".join(item.model_dump_json() for item in rows) + "\n").encode("utf-8")


def rows_in(path: Path) -> list[ConversationRow]:
    return [ConversationRow.model_validate_json(line) for line in path.read_bytes().splitlines()]


def exact_base_protocol(suite: DatasetVersionRef, recipe) -> EvalProtocol:
    return EvalProtocol(
        suite=suite, recipe=recipe.ref, base_model=recipe.base_model,
        tokenizer_revision=recipe.tokenizer_revision, chat_template_sha256=recipe.chat_template_sha256,
        chat_template_kwargs=recipe.chat_template_kwargs, quantization=recipe.defaults.quantization,
        precision="bf16", max_seq_length=recipe.max_seq_length_limit, max_new_tokens=64,
        scorer_version=SCORER_VERSION, runtime_id=recipe.runtime_id,
    )


def score(case, output: str, *, finish: str = "stop"):
    return score_case(
        case, output, chat_template_sha256="0" * 64, prompt_sha256="1" * 64,
        prompt_tokens=8, output_tokens=max(1, len(output.split())), finish=finish,
    )


class ExpandedBenchmarkTests(TestCase):
    def test_checked_in_benchmark_matches_its_deterministic_builder(self):
        rows = build_expanded_rows()
        self.assertEqual(BENCHMARK.read_bytes(), shard_bytes(rows))
        self.assertEqual(BENCHMARK.read_bytes(), shard_bytes(build_expanded_rows()))
        self.assertEqual(hashlib.sha256(BENCHMARK.read_bytes()).hexdigest(),
                         hashlib.sha256(shard_bytes(rows)).hexdigest())

    def test_benchmark_is_larger_and_balanced_without_becoming_a_runtime_suite(self):
        rows = build_expanded_rows()
        cases = [case_from_row(item) for item in rows]
        self.assertEqual(len(rows), BENCHMARK_SIZE)
        self.assertGreater(len(rows), len(trial.held_out_text_rows()))
        self.assertEqual(len({item.row_id for item in rows}), len(rows))
        self.assertTrue(all(case.kind == "text" and not case.tools for case in cases))
        self.assertTrue(all(
            message.role in ("system", "user", "assistant") and not getattr(message, "tool_calls", ())
            for item in rows for message in item.messages
        ))
        self.assertEqual(sum(item.messages[0].role == "system" for item in rows), 8)
        self.assertEqual(sum(case.expected.content in CITIES for case in cases), 16)
        self.assertEqual(sum(case.expected.content.isdigit() for case in cases), 8)
        self.assertEqual(sum(case.expected.content in LABELS for case in cases), 8)

    def test_benchmark_has_no_training_validation_or_existing_suite_overlap(self):
        rows = build_expanded_rows()
        prior = [item for name in ("train", "validation", "test")
                 for item in rows_in(FIXTURES / f"spike-{name}.rows.jsonl")]
        prior.extend(trial.held_out_text_rows())
        self.assertEqual(count_overlap([case_from_row(item) for item in rows], prior), 0)
        self.assertTrue({case.row_id for case in map(case_from_row, rows)}.isdisjoint({item.row_id for item in prior}))

        number = re.compile(r"(?<!\d)\d{6}(?!\d)")
        used = set()
        for item in prior:
            used.update(number.findall(item.model_dump_json(exclude={"row_id", "source"})))
        found = set()
        for item in rows:
            values = set(number.findall(item.model_dump_json(exclude={"row_id", "source"})))
            self.assertTrue(values)
            self.assertTrue(values.isdisjoint(used | found), item.row_id)
            found.update(values)
        self.assertEqual(len(found), BENCHMARK_SIZE)

        prior_text = "\n".join(item.model_dump_json() for item in prior)
        self.assertTrue(all(city not in prior_text for city in CITIES))

    def test_exact_scoring_accepts_the_fixed_answer_and_rejects_a_changed_one(self):
        for item in build_expanded_rows():
            case = case_from_row(item)
            answer = case.expected.content
            with self.subTest(row_id=case.row_id):
                exact = score(case, answer)
                self.assertTrue(exact.correct)
                self.assertEqual((exact.finish, exact.parse), ("stop", "not_applicable"))
                self.assertEqual(exact.model_dump(), score(case, answer).model_dump())
                self.assertTrue(score(case, f"  {answer}\n").correct, "outer whitespace is normalized")
                for changed_output in (f"{answer}!", answer.swapcase() if not answer.isdigit() else f"{answer}0"):
                    changed = score(case, changed_output)
                    self.assertFalse(changed.correct)
                    self.assertEqual(changed.model_dump(), score(case, changed_output).model_dump())
                self.assertFalse(score(case, answer, finish="length").correct, "a reply at the limit is incorrect")

    def test_fixed_exact_base_protocol_is_deterministic_and_has_no_adapter(self):
        rows = build_expanded_rows()
        shard, raw, manifest = trial._dataset_payload(
            rows, dataset_id=BENCHMARK_ID, version_id=BENCHMARK_VERSION,
            name="Gemma 3 expanded held-out text (synthetic, test only)",
            source_id="gemma-expanded", filename=BENCHMARK.name,
        )
        self.assertEqual(shard, shard_bytes(rows))
        self.assertEqual((manifest.dataset_id, manifest.version_id, manifest.validation.accepted_rows),
                         (BENCHMARK_ID, BENCHMARK_VERSION, BENCHMARK_SIZE))
        suite = DatasetVersionRef(dataset_id=manifest.dataset_id, version_id=manifest.version_id,
                                  manifest=ArtifactRef.from_bytes(raw))
        recipe = trial.trial_recipe((RUNTIME / "uv.lock").read_bytes())
        protocol = exact_base_protocol(suite, recipe)
        self.assertEqual(protocol, exact_base_protocol(suite, recipe))
        self.assertEqual(protocol.fingerprint(), exact_base_protocol(suite, recipe).fingerprint())
        self.assertEqual((protocol.decoding, protocol.batch_size, protocol.max_new_tokens),
                         ("greedy", 1, 64))
        self.assertEqual((protocol.base_model, protocol.recipe), (recipe.base_model, recipe.ref))
        self.assertEqual(protocol.scorer_version, SCORER_VERSION)

        base_model = EvalBaseModel.from_recipe(recipe)
        base_request = EvalRequest(kind="eval", suite=suite, target=EvalBaseTarget(kind="base", recipe=recipe.ref),
                                   max_new_tokens=64)
        self.assertEqual((base_model.kind, base_request.target.kind), ("base", "base"))
        self.assertEqual(base_model.base_model, protocol.base_model)
        self.assertFalse(hasattr(base_request.target, "run_id"))

    def test_current_eight_case_evidence_and_catalog_are_unchanged(self):
        current = trial.held_out_text_rows()
        self.assertEqual(len(current), 8)
        self.assertEqual(hashlib.sha256(CURRENT_HELDOUT.read_bytes()).hexdigest(), CURRENT_HELDOUT_SHA256)
        self.assertEqual(current, tuple(rows_in(CURRENT_HELDOUT)))
        self.assertTrue(all(item.row_id.startswith("gemma-heldout:") for item in current))
        self.assertEqual((trial.EVAL_SUITE_ID, trial.EVAL_SUITE_VERSION, trial.EVAL_MAX_NEW_TOKENS),
                         ("ds_gemma3_heldout_text", "dsv_gemma3_heldout_text_1", 64))
        self.assertEqual(trial._candidate()["status"], "unverified")
        self.assertFalse(any((RUNTIME / "recipes").glob("*gemma*")))
        self.assertFalse(BENCHMARK.is_relative_to(RUNTIME))
