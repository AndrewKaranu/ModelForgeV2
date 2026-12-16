# MF-003b Gemma 3 catalog decision and expanded held-out benchmark

Status: Review. The CPU check and the opt-in expanded comparison path are implemented; the expanded benchmark has not run on a GPU.
[Issue #28](https://github.com/AndrewKaranu/ModelForgeV2/issues/28)

Implementation: OpenCode. Verification: locked offline test suite.
Milestone: second and third model family verification.
Dependencies: [scored trial](mf-003b-gemma3-gpu-trial.md), [resume and long-context evidence](mf-003b-gemma3-gpu-trial.md#checkpoint-resume-opt-in).
Base commit: `160df0bf7b09fd8040c9184e8a6ddd0442f5c976`.
Branch: `gemma-expanded-gpu-harness`.

## Outcome

The Gemma 3 candidate stays `unverified` and outside the selectable catalog. This change records how to read
the eight-case score without overclaiming, adds a larger deterministic synthetic held-out benchmark, and makes
the CPU-side benchmark, exact-score, and separate expanded comparison checks repeatable. It changes no recipe,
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
four times the current suite. Its SHA-256 is pinned in the runtime harness. There is no command-line suite
path: the opt-in `compare-expanded` command reads only this fixture, pins it under
`$SCRATCH/expanded/datasets`, and leaves the eight-case suite and protocol untouched.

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

## Opt-in expanded comparison

`compare-expanded` runs after `verify` in a scratch folder that already has the published adapter. It
reuses the same exact pinned base, the same independently reloaded and manifest-checked adapter, the same
greedy decoding, the same 64-token reply limit, and the same `SCORER_VERSION` scorer as `compare`. It
scores every one of the 32 frozen cases and writes nothing to the eight-case paths:

- `$SCRATCH/expanded/datasets/held-out-expanded/` pins the 32-case shard and manifest.
- `$SCRATCH/expanded/evals/base/` and `$SCRATCH/expanded/evals/adapter/` hold the two evaluation attempts.
- `$SCRATCH/expanded/reports/eval-base.json`, `eval-adapter.json`, and `compare.json` hold the reports.

From `runtimes/unsloth`, after `verify` passed in the same scratch folder:

```sh
uv run --locked --offline python gemma3_trial.py compare-expanded \
  --scratch "$SCRATCH" --python .venv/bin/python --max-new-tokens 64
```

The command refuses a fixture whose bytes differ from the pinned SHA-256, a missing or changed adapter
manifest, any overlap with the fixtures, an out-of-order or token-inconsistent evaluation, and an existing
expanded result. It never writes to the source attempt or to `reports/`, `evals/`, or `datasets/` used by
the eight-case comparison. The compact report records the protocol hash, per-group counts for both targets,
paired changes (`fixed`, `regressed`, `still_correct`, `still_wrong`), and the row IDs and output-token counts
for errors and truncation. The four groups are the destination, numeric-reference, and issue-label suites
without a system turn, then the destination suite with eight system instructions.

## Catalog promotion gate

The candidate remains outside `runtimes/unsloth/recipes` and keeps `status: unverified`.

1. **Existing evidence:** smoke training, fresh-process reload, checkpoint resume, and long-context memory
   passed on WSL. The eight-case comparison verified scoring but did not show an improvement.
2. **Benchmark construction and scoring:** the CPU check in this change must pass. This is necessary but not
   sufficient.
3. **Expanded GPU evidence:** run the exact base and adapter on the 32-case benchmark through
   `compare-expanded` in a fresh expanded result location under one pinned protocol. Record per-group counts,
   paired changes, failures, truncation, and the protocol fingerprint. A single better or worse count still
   does not promote the candidate.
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
catalog state. The second confirms the ordinary trial harness tests, including the expanded comparison path,
still pass. Neither command loads a model, tokenizer, GPU, network, or remote host, and neither writes outside
a temporary folder.

Observed on this macOS checkout with the locked offline environment: the new file passed 6 tests, the trial
harness passed 55 tests, and the Gemma recipe file passed 4 tests with its two opt-in classes skipped. Before
the expanded path was written, its six new harness checks failed on the missing fixture constant, report
location, and command; after the implementation they passed. Before the fixture was written, the
reproducibility test failed on the missing file; after it was written, every check passed.

## Implementation handoff

Changed files:

- `runtimes/unsloth/gemma3_trial.py` adds the fixed-fixture `compare-expanded` path and its separate result
  location; the existing `compare` behavior is unchanged.
- `tests/test_gemma3_trial_harness.py` adds the six CPU checks for the expanded path, including the frozen
  fixture, fresh paths, per-group pairing, errors, truncation, overwrite refusal, and CLI suite restriction.
- `tests/test_gemma3_quality_benchmark.py` builds and checks the expanded benchmark and exact scoring.
- `tests/fixtures/gemma3-expanded-heldout-text.rows.jsonl` is the checked-in 32-case benchmark.
- `docs/tasks/mf-003b-gemma3-quality-followup.md` records the interpretation, path, and gate.
- `docs/tasks/mf-003b-gemma3-gpu-trial.md` links here without changing its recorded scores.

No GPU, SSH, asset download, recipe, lock, or catalog change was made.

## Expanded WSL GPU result

The RTX 3070 Ti run at `5d05fc9a2e6f2282bc8a329890dc3607e0a6fe17` completed all 32 matched cases. The exact
base scored **26/32** and the verified adapter scored **27/32**. Two issue-label cases improved (`:17`, `:21`)
and one destination case with a system instruction regressed (`:31`). Neither target had failures or
truncations. The adapter files were unchanged, and the original eight-case report matched its scratch copy.

| Group | Base | Adapter |
| --- | ---: | ---: |
| Destination, no system turn | 8/8 | 8/8 |
| Numeric reference | 8/8 | 8/8 |
| Issue label | 4/8 | 6/8 |
| Destination, with system turn | 6/8 | 5/8 |

Protocol SHA-256: `92fecb67b547e68e8b98f00e7e057346d66ef8dd897c9a39c14bae4053d4642c`. The one-case net
gain is specific to this synthetic suite, not a general quality claim. Catalog selection remains gated on
review of the supported capabilities and the issue #28 checklist.
