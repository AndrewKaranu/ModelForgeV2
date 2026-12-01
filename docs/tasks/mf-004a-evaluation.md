# MF-004a Compare the exact base model with a tuned adapter

Status: PRs 1 and 2 merged. PR 3 adds the browser evaluation workflow. GPU acceptance is pending.

- Owner: Codex. Reviewer: Claude Code.
- Milestone: first complete experiment.
- Dependencies: MF-003a, MF-006a, MF-006b, and MF-007c.
- Issue: [ModelForgeV2 #15](https://github.com/AndrewKaranu/ModelForgeV2/issues/15).
- PR 1 base: `c25f976`, the merge of [PR #54](https://github.com/AndrewKaranu/ModelForgeV2/pull/54). Branch: `mf-004a-evaluation-contracts`.
- PR 2 base: `696f961`, the merge of [PR #55](https://github.com/AndrewKaranu/ModelForgeV2/pull/55). Branch: `mf-004a-evaluation-jobs`.
- PR 3 base: `54cfc02`, the merge of [PR #56](https://github.com/AndrewKaranu/ModelForgeV2/pull/56). Branch: `mf-004a-evaluation-web`.

## Outcome

Compare the committed adapter with the exact base revision on a pinned, held-out order-support suite. Each report keeps the resolved inference protocol, raw completion and score for every example, and counts that include unparsed, truncated, and failed cases.

## PR 1 scope

- [Evaluation contracts](../../packages/modelforge/evaluation_contracts.py) describe the request, shared protocol, target lineage, report, and comparison. The protocol hash covers the exact suite reference, recipe, base and tokenizer revisions, template and arguments, quantization, precision, limits, decoding, scorer version, and runtime ID. Adapter reports must match the quantization, precision, tokenizer revision, template hash, and template arguments in the exact adapter manifest. Base reports use the requested quantization or the pinned recipe's default. The model target belongs to the report, outside the protocol hash.
- [Scoring and comparison](../../packages/modelforge/eval_scoring.py) take supplied outputs. JSON must be one complete object with type-sensitive exact values. Tool-call parsing is keyed by the pinned chat-template hash and compares ordered names and arguments. It reads JSON objects, an optional leading `<|python_tag|>`, and arrays of call objects. The parser never executes the calls. Array parsing supports ordered scoring and detection of extra calls. Worker preflight still has to establish which expected calls the template can render. Text uses trimmed, line-ending-normalized exact match.
- Report validation checks outcome consistency, duplicate row IDs, totals, and lineage. Before publication, the job must call `validate_report_suite` with the verified manifest bytes and all rows read from its pinned shards. It refuses missing or substituted rows and suite conversations that end without an assistant answer. The overlap check compares each suite case against every assistant turn in the training and validation conversations, including earlier turns. Comparisons require equal protocol hashes, base and adapter lineage that agrees, and equal row IDs, kinds, and rendered prompt hashes. Failed cases remain in the comparison denominator and count as not correct for row-change categories.
- The [held-out fixture generator](../../scripts/generate_eval_fixture.py) reuses the MF-003a conversation builders and normal importer. The synthetic suite has 32 rows, with 12 JSON extractions, 10 expected tool calls, and 10 text answers after tool results. The generator reserves order numbers from both older splits and writes only the three test fixture files.
- The shared run schema and generated web types recognize evaluation progress and reports. PR 3 adds evaluation run recognition and labels to the workbench along with the comparison and Results screens.

## PR 2 execution

- `POST /api/runs` accepts an `eval` request with the existing idempotency key. The controller pins the accepted suite, recipe, and adapter manifest at submission. It refuses the adapter's training and validation versions before queueing, and computes overlap against the exact saved inputs.
- Training and evaluation share the SQLite queue, worker guard, GPU lock, and durable journal. Recovery continues a live attempt after a controller restart. An interrupted evaluation can retry from case one and reuses the pinned protocol precision. Evaluation has no checkpoints.
- Worker preflight validates the template, adapter files, and prompt plus reply token limits. Evaluation loads the pinned base in its own process, optionally attaches the saved adapter, and generates one greedy completion at a time. The worker keeps raw completions in its private outbox and reports case counts. The controller verifies and scores the complete set, then publishes the report and success state together.
- Worker faults interrupt the evaluation and allow a retry from the beginning. The private attempt log records exception types and code locations. The run journal carries a safe error message. A saved manifest that belongs to a different suite version or adapter attempt returns a typed field error before queueing.
- `GET /api/runs/{run_id}/artifact` returns the saved report. `GET /api/evaluations/compare?base=…&tuned=…` compares saved reports and returns reasons if the pair is incompatible. The web browser can use these routes in PR 3.
- Andrew approved the shared Unsloth loader split. It preserves the training call signature and changes the trainer fingerprint. Checkpoints saved before this change are incompatible with the new trainer. GPU verification will retrain before checking the evaluation workflow.

## PR 3 browser workflow

- [Start an evaluation](../../apps/web/src/evaluation/start-evaluation.tsx) lets the user pick any saved suite version and either a base recipe or a completed training run. The Model tab preselects its adapter. The browser stores the request and idempotency key for a lost submission response, and sends both again unchanged. The browser flags the adapter’s training and validation versions and the controller checks the actual pinned versions.
- [Results](../../apps/web/src/evaluation/results.tsx) show scores, denominators, failure counts, and the protocol. Opening a case fetches its prompt and expected answer from the exact saved suite. The output is plain text. Evaluation reports load on Results, with no prompts or outputs in browser storage or routes.
- [Comparison](../../apps/web/src/evaluation/comparison-page.tsx) offers baselines approved by the same comparison API that supplies the metrics and row changes. It shows only incompatibility reasons for a refused comparison. Improved and regressed cases open with the same input and both completions.

## Acceptance evidence

- [Known-case tests](../../tests/test_evaluation.py) cover scoring, invalid syntax, numeric and nested type differences, tool order, truncation, failed cases, fingerprint sensitivity, exact suite coverage, comparison refusals, and evaluation-only progress.
- The chat template in the pinned [Unsloth tokenizer config](https://huggingface.co/unsloth/Llama-3.2-1B-Instruct-bnb-4bit/blob/fcecd050a91025151bbf518e41a5577c356efdce/tokenizer_config.json) matches the recipe SHA. It renders a single custom tool invocation as a JSON object with `name` and `parameters`.
- Regenerate or check the test fixture with `uv run --locked python -m scripts.generate_eval_fixture` or `uv run --locked python -m scripts.generate_eval_fixture --check`. The tests verify the old train and validation source and canonical rows against the original generators, and check the test split for overlap.
- Use the [development guide](../development.md#cpu-verification) for the Python, web, and browser checks. The exported schemas and generated client must reproduce exactly when run twice.

PR 1 passed 477 Python tests, 121 Node tests, TypeScript, the production build, and repeatable schema and fixture generation on macOS. Local Chromium could not launch because macOS denied its process bootstrap. The Linux workflow provides browser verification.

PR 2 passed 487 Python tests and 121 Node tests, plus TypeScript, the production build, and repeatable schema, client, and fixture generation. The CPU stand-in exercises the shared queue, controller restart, retry, cancellation, report publication, and base-to-adapter comparison. Both GitHub verification checks passed on the review-fix commit.

PR 3 passed 489 Python tests, 127 Node tests, TypeScript, the production build, and repeatable API and fixture generation. With CPU stand-ins, the in-app browser showed 31/32 for the base and 32/32 for the adapter, one improved case, and no scores for an incompatible comparison. It also blocked use of the adapter’s training split. The macOS sandbox blocked headless Chromium, so the automated browser test still needs Linux CI.

## Next review and implementation

Claude Code reviews the web flow. The separately approved GPU session must verify PR 3’s final code before merge.

### E3 validation diagnostic

Andrew decided on 2026-12-01 to run E3 as a standalone local script once the GPU session is approved. E3 compares the pinned base and adapter on the 12 validation rows from MF-006b G11 and records any differences from that check. [G11 diagnostic](evidence/mf-006b/session/model_checks.py)

Product preflight must reject the adapter’s training and validation dataset versions before loading a model. E1 uses the held-out test suite for the product comparison.
