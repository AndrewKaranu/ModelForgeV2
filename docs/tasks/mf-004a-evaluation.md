# MF-004a Compare the exact base model with a tuned adapter

Status: PR 1 implementation. Evaluation execution and GPU verification follow in separate changes.

- Owner: Codex. Reviewer: Claude Code.
- Milestone: first complete experiment.
- Dependencies: MF-003a, MF-006a, MF-006b, and MF-007c.
- Issue: [ModelForgeV2 #15](https://github.com/AndrewKaranu/ModelForgeV2/issues/15).
- PR 1 base: `c25f976`, the merge of [PR #54](https://github.com/AndrewKaranu/ModelForgeV2/pull/54). Branch: `mf-004a-evaluation-contracts`.

## Outcome

Compare the committed adapter with the exact base revision on a pinned, held-out order-support suite. Each report keeps the resolved inference protocol, raw completion and score for every example, and counts that include unparsed, truncated, and failed cases.

## PR 1 scope

- [Evaluation contracts](../../packages/modelforge/evaluation_contracts.py) describe the request, shared protocol, target lineage, report, and comparison. The protocol hash covers the exact suite reference, recipe, base and tokenizer revisions, template and arguments, quantization, precision, limits, decoding, scorer version, and runtime ID. Adapter reports must match the quantization, precision, tokenizer revision, template hash, and template arguments in the exact adapter manifest. Base reports use the requested quantization or the pinned recipe's default. The model target belongs to the report, outside the protocol hash.
- [Scoring and comparison](../../packages/modelforge/eval_scoring.py) take supplied outputs. JSON must be one complete object with type-sensitive exact values. Tool-call parsing is keyed by the pinned chat-template hash and compares ordered names and arguments. It reads JSON objects, an optional leading `<|python_tag|>`, and arrays of call objects. The parser never executes the calls. Array parsing supports ordered scoring and detection of extra calls. Worker preflight still has to establish which expected calls the template can render. Text uses trimmed, line-ending-normalized exact match.
- Report validation checks outcome consistency, duplicate row IDs, totals, and lineage. Before publication, the job must call `validate_report_suite` with the verified manifest bytes and all rows read from its pinned shards. It refuses missing or substituted rows and suite conversations that end without an assistant answer. The overlap check compares each suite case against every assistant turn in the training and validation conversations, including earlier turns. Comparisons require equal protocol hashes, base and adapter lineage that agrees, and equal row IDs, kinds, and rendered prompt hashes. Failed cases remain in the comparison denominator and count as not correct for row-change categories.
- The [held-out fixture generator](../../scripts/generate_eval_fixture.py) reuses the MF-003a conversation builders and normal importer. The synthetic suite has 32 rows, with 12 JSON extractions, 10 expected tool calls, and 10 text answers after tool results. The generator reserves order numbers from both older splits and writes only the three test fixture files.
- The shared run schema and generated web types recognize evaluation progress and reports. Evaluation submission, route wiring, and report publication need the job implementation in PR 2. PR 3 adds evaluation run recognition and labels to the workbench along with the comparison and Results screens.

## Acceptance evidence

- [Known-case tests](../../tests/test_evaluation.py) cover scoring, invalid syntax, numeric and nested type differences, tool order, truncation, failed cases, fingerprint sensitivity, exact suite coverage, comparison refusals, and evaluation-only progress.
- The chat template in the pinned [Unsloth tokenizer config](https://huggingface.co/unsloth/Llama-3.2-1B-Instruct-bnb-4bit/blob/fcecd050a91025151bbf518e41a5577c356efdce/tokenizer_config.json) matches the recipe SHA. It renders a single custom tool invocation as a JSON object with `name` and `parameters`.
- Regenerate or check the test fixture with `uv run --locked python -m scripts.generate_eval_fixture` or `uv run --locked python -m scripts.generate_eval_fixture --check`. The tests verify the old train and validation source and canonical rows against the original generators, and check the test split for overlap.
- Use the [development guide](../development.md#cpu-verification) for the Python, web, and browser checks. The exported schemas and generated client must reproduce exactly when run twice.

PR 1 passed 477 Python tests, 121 Node tests, TypeScript, the production build, and repeatable schema and fixture generation on macOS. Local Chromium could not launch because macOS denied its process bootstrap. The Linux workflow provides browser verification.

## Next review and implementation

Claude Code reviews the contracts and scoring before PR 2 consumes them. PR 2 will add jobs, publication, and the comparison API. PR 3 will add the web flow and need real-GPU acceptance on its final code. The loader signature change in PR 2 needs separate approval because it changes the trainer fingerprint used by resumable checkpoints.

The draft GPU plan contains conflicting requirements for E3. Product preflight would refuse the adapter’s training or validation dataset versions, while E3 proposes evaluating that adapter on its validation split. Decide before PR 2 whether E3 should remain a separate diagnostic or whether the product policy should explicitly support diagnostic runs. The held-out suite for the main experiment is already separate.
