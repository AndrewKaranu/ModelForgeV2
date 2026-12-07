# MF-008a First complete experiment

Status: Scoring and fixture ready for review. [ModelForgeV2 #16](https://github.com/AndrewKaranu/ModelForgeV2/issues/16)

Base `26a3235`. Branch `mf008a-scoring`. Evidence refers to the uncommitted worktree diff.

## Revised release order

1. Establish credible evidence with scorer v2 and a held-out order-support suite with independently written prompts. The [MF-004a results](mf-004a-evaluation.md#reading-the-scores) establish performance on the earlier fixture's shared wording and motivate the additional format and argument diagnostics.
2. Implement the first local experiment from pinned dataset splits through base evaluation, Unsloth training, tuned evaluation, and comparison. Evaluate both models with the same v2 protocol on each suite.
3. Integrate local launch and verify experiment lineage, interrupted-run recovery, and export reload before releasing the local workflow. Define the experiment, split, and export contracts in the slices that implement them.
4. Follow with repaired legacy parity and broader workflows. Keep the Streamlit entry point available through the parity transition. [Delivery phases](../overhaul-plan.md#11-delivery-phases-and-exit-criteria)

## Scoring and fixture

New jobs pin scorer v2 at submission and publish report schema v2. The headline score still requires the template's native call format, ordered calls, and exact argument types and values. Completed tool-call results also record `exact`, `other_known_format`, or `unparsed` and report matches for ordered tool names, top-level argument names, and relaxed values. Values may match a numeric JSON string to an expected number using decimal comparison. Argument keys, list order, booleans, and expected strings retain their exact comparisons. The OpenAI `type`/`function` wrapper supports `parameters` or `arguments`, with `arguments` also accepting an encoded JSON object. Saved v1 reports retain their serialized shape and compare with other compatible v1 reports. The scorer version participates in protocol fingerprinting.

The [Messages JSONL fixture](../../runtimes/unsloth/fixtures/mf008a-new-wording.messages.jsonl) imports as 32 valid rows. It contains 12 JSON extractions, 10 expected calls, six replies after a tool result, and four direct replies with the lookup tool available. Tests check exact turn overlap, near-matching user templates after replacing variable values, and disjoint order identifiers against all three previous splits. Regenerate with `uv run --locked python -m scripts.generate_new_wording_fixture` and verify with `--check`.

## Verification and handoff

- Red before implementation. The three targeted scoring, report, and fixture tests failed with 18 errors across subtests and test setup. The separate submission-to-publication test failed when the worker received v1 for a new run.
- Green on CPU. `PYTHONPATH=tests uv run --locked --offline --no-sync python -m unittest -v test_evaluation test_eval_jobs test_mf004a_evidence test_run_contracts` passed all 44 tests in 16.054 seconds. The worker subprocess and controller published comparable v2 reports with the wrapped base call still incorrect. A legacy queued job interrupted and retried using v1. The worker-death test passed and emitted a subprocess `ResourceWarning`.
- Both fixture generator checks, the generated run schema and types, and the TypeScript check passed. The v2 stand-in evidence verifies scoring and publication. Base and tuned scores on the new wording await a real GPU run in the experiment slice.
