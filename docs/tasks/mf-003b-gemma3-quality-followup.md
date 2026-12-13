# MF-003b Gemma 3 catalog decision and expanded held-out benchmark

Status: Review. The CPU check is implemented; the expanded benchmark has not run on a GPU.
[Issue #28](https://github.com/AndrewKaranu/ModelForgeV2/issues/28)

Implementation: OpenCode. Verification: locked offline test suite.
Milestone: second and third model family verification.
Dependencies: [scored trial](mf-003b-gemma3-gpu-trial.md), [resume and long-context evidence](mf-003b-gemma3-gpu-trial.md#checkpoint-resume-opt-in).
Base commit: `5948cdaa8829c28d468c1f19baf58509c78cb282`.
Branch: `gemma-quality-followup`.

## Outcome

The Gemma 3 candidate stays `unverified` and outside the selectable catalog. This change records how to read
the eight-case score without overclaiming, adds a larger deterministic synthetic held-out benchmark that is
test-only for now, and makes the CPU-side benchmark and exact-score checks repeatable. It changes no recipe,
lock, runtime stage, catalog entry, or existing score artifact.

## Current evidence and what the 5/8 vs 4/8 result means

The opt-in comparison evaluated the exact pinned base and the independently reloaded adapter under one greedy,
64-token protocol. All eight cases were scored for both targets: base **5/8**, adapter **4/8**. One case
(`gemma-heldout:6`) changed from correct to incorrect, and no case changed from incorrect to correct.

The adapter scored one case worse on this suite; one differing pair is too little to infer a general regression.
Repeating the same eight rows with the same model, tokenizer, template, decoding, limits, and scorer can
check reproducibility, but cannot show robustness to new wording, other limits, or other tasks.
Do not promote or reject the candidate from this comparison alone.

The existing eight rows, suite IDs, protocol hash, and report evidence remain as recorded in the
[scored trial](mf-003b-gemma3-gpu-trial.md#scored-held-out-comparison). This change does not replace them.

## Expanded held-out benchmark

The benchmark is `tests/fixtures/gemma3-expanded-heldout-text.rows.jsonl`: 32 synthetic text-only cases,
four times the current suite. It is test data, not a runtime suite, and the opt-in harness does not read it.
Wiring it into the existing comparison would change the recorded eight-case protocol, so a future GPU run
needs a separate suite reference and a fresh scratch folder.

| Group | Rows | What is scored |
| --- | --- | --- |
| Destination city, no system turn | 8 | Exact destination name |
| Numeric reference, no system turn | 8 | Exact six-digit ticket/reference |
| Issue label, no system turn | 8 | One of `damaged`, `wrong_item`, or `missing` |
| Destination city with a system turn | 8 | Exact destination name under eight system instructions |

Every case ends with one assistant answer and carries no tools or tool calls. The builder in
`tests/test_gemma3_quality_benchmark.py` is deterministic. The checked-in fixture must match its bytes exactly,
so regeneration cannot silently change the benchmark.

Independence is checked in two ways:

- Exact conversation-turn fingerprints against the train, validation, test, and current eight-case held-out
  fixtures produce zero overlap.
- The benchmark uses eight new city names and the disjoint six-digit ticket range `610001`-`610032`; no numeric
  identifier in the benchmark appears in an existing fixture.

Fixed exact-base scoring is defined as follows. The base target is the exact pinned revision
`bfae90ad90f41a9be81bd68255d733bb80c97159` with no adapter, one greedy completion at a time, the recipe's
sequence limit, a fixed 64-token reply limit, and `SCORER_VERSION` exact scoring. The protocol fingerprint pins
the suite, recipe, base model, tokenizer revision, template and arguments, quantization, precision, limits,
decoding, scorer, and runtime. Scoring trims outer whitespace only; a changed answer or a reply that reaches the
limit is incorrect. The CPU check builds the protocol twice and asserts the same fingerprint and a base-only
request, but it does not claim a model score.

## Catalog promotion gate

The candidate remains outside `runtimes/unsloth/recipes` and keeps `status: unverified`.

1. **Existing evidence:** smoke training, fresh-process reload, checkpoint resume, and long-context memory
   passed on WSL. The eight-case comparison verified scoring but did not show an improvement.
2. **Benchmark construction and scoring:** the CPU check in this change must pass. This is necessary but not
   sufficient.
3. **Expanded GPU evidence:** run the exact base and adapter on the 32-case benchmark in a fresh scratch folder
   under one pinned protocol. Record per-group counts, paired changes, failures, truncation, and the protocol
   fingerprint. A single better or worse count still does not promote the candidate.
4. **Issue #28 acceptance:** template, tools, special tokens, architecture, measurements, artifacts, and
   generation-config items must be recorded as supported or explicitly unsupported, then independently
   reviewed. Only that gate can change the catalog, and this change does not open it.

## Acceptance evidence

Run from the repository root:

```sh
uv run --locked --offline python -m unittest discover -s tests -p 'test_gemma3_quality_benchmark.py' -v
uv run --locked --offline python -m unittest discover -s tests -p 'test_gemma3_trial_harness.py' -v
```

The first command runs six CPU-only checks: fixture reproducibility, size and balance, zero training overlap,
exact scoring, fixed base protocol construction, and preservation of the current eight-case evidence and
catalog state. The second confirms the ordinary trial harness tests still pass. Neither command loads a model,
tokenizer, GPU, network, or remote host, and neither writes outside a temporary folder.

Observed on this macOS checkout with the locked offline environment: the new file passed 6 tests, the trial
harness passed 49 tests, and the Gemma recipe file passed 4 tests with its two opt-in classes skipped. Before
the fixture was written, the reproducibility test failed on the missing file; after it was written, every
check passed.

## Implementation handoff

Changed files:

- `tests/test_gemma3_quality_benchmark.py` builds and checks the expanded benchmark and exact scoring.
- `tests/fixtures/gemma3-expanded-heldout-text.rows.jsonl` is the checked-in 32-case benchmark.
- `docs/tasks/mf-003b-gemma3-quality-followup.md` records the interpretation and gate.
- `docs/tasks/mf-003b-gemma3-gpu-trial.md` links here without changing its recorded scores.

No GPU, SSH, asset download, recipe, lock, or catalog change was made.

## Remaining uncertainty and next action

The expanded benchmark has not been rendered by the pinned tokenizer or run on the GPU. Prompt length, reply
limit behavior, and model scores on it are still unknown. The next step is a reviewed follow-up that adds an
opt-in harness path for a separate suite and fresh scratch folder, then runs it on an idle GPU against the
exact base and adapter. Until that evidence and the issue #28 checklist are reviewed, the catalog decision
stays closed.
