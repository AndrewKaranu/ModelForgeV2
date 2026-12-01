# MF-004a Compare the exact base model with a tuned adapter

Status: PRs 1 and 2 merged. PR 3 adds the browser evaluation workflow. Its GPU session passed on `c2b57da` on 2026-12-01.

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

Claude Code reviewed the web flow, and the GPU session passed on PR 3's final app code. Andrew decides whether to merge PR 3 and whether issue 15 is complete. See [how to read the tool-call score](#reading-the-scores) before using these results in MF-008a.

## GPU session

Andrew approved the session on condition that CI passed. It ran on his PC on 2026-12-01, using PR 57's head `c2b57da`, checked out unchanged in `~/mf-004a/c2b57da-1/`. [The session plan](mf-004a-gpu-session-plan.md) has the setup and pass conditions. A Playwright script on the Mac drove the real page through an SSH tunnel.

| Check | Conditions | What it showed |
|---|---|---|
| E1 | 26 of 26 | A new adapter was trained from the page. Its losses, evaluation losses and weights match MF-006b's G3. The base model and that adapter were evaluated on the 32-row suite under one protocol, with the exact pinned base and no overlap with the training data. The pages and API agree. |
| E2 | 5 of 5 | A second base evaluation gave identical outputs for all 32 rows. |
| E4 | 9 of 9 | The worker was killed partway through. The retry ran all 32 cases from the first one, and its outputs match E1's base evaluation. |
| E5 | 10 of 10 | The controller was killed and restarted during an adapter evaluation. The same attempt finished, each case was counted once, and its outputs match E1's adapter evaluation. |
| E6 | 5 of 5 | An evaluation waited while training ran, and launched only after the training worker was released. |
| E7 | 7 of 7 | A cancelled evaluation saved no report. The page and the controller both refused the adapter's own training data. |
| E8 | 13 of 13 | Results match the reports. A sample output wasn't on the run list, Overview or Settings pages, in browser storage or in the address. The controller listened only on loopback. |
| After | 2 of 2 | No worker was active, and no session process was left. |

The base evaluation took 30 seconds and the adapter's took 23 seconds, from the start of evaluation to the saved report. Both used bf16 and 4-bit.

### The first attempt

**The first attempt failed on E1's first page load**, with `ERR_EMPTY_RESPONSE`, before anything was imported or run. WSL had stopped the idle Ubuntu distro, which ended the controller:
- The WSL virtual machine had been up since 17:14:46, but Ubuntu's first process was newer, and the controller's log ended without a shutdown.
- No out-of-memory kill was found.

I kept [that result](evidence/mf-004a/results-attempt-1.json). I then held one WSL connection open with a `sleep` limited to three hours, and changed no settings. The controller survived 60 seconds with no new WSL commands or requests. There were no runs or datasets, and the code and the three scripts hadn't changed, so I reran every check from the start in the same folder. All 77 conditions passed. **Anyone running the controller in WSL needs to keep the distro running.** The development guide doesn't cover this yet.

### Reading the scores

| Case type | Base correct | Adapter correct |
|---|---|---|
| JSON extraction | 2 of 12 | 12 of 12 |
| Tool calls | 0 of 10 | 10 of 10 |
| Text answers | 0 of 10 | 10 of 10 |
| **Overall** | **2 of 32** | **32 of 32** |

Of the base model's 30 incorrect cases, 13 were unparsed and 5 reached the 256-token limit. None failed to generate.

**The tool-call score doesn't show that the base model can't choose a tool.** I read its 10 tool-call outputs in the private report. In all 10, it chose `lookup_order` and the right order number, but it differed from the expected call in two ways:
- It nested the call inside `{"type": "function", "function": {…}}`. The parser accepts only the chat template's `{"name": …, "parameters": …}`, so all 10 are unparsed.
- It wrote the order number as a string. The tool's schema asks for an integer, so these calls would still be incorrect if the parser accepted the nested format.

The strict rules worked as designed, and the total would still be 2 of 32 if only the nested format were accepted. For these 10 cases, the adapter's gain is in the call's format and value type, not in choosing the tool or finding the order number. **Before MF-008a presents these scores, decide whether to report format, tool choice and arguments separately.** That would need a new scorer version, and both models would have to be evaluated again.

The suite also uses the same templates as the training data, with different order numbers. It shows that the adapter learned this fixture's format. It doesn't measure general quality, or how well the adapter handles new wording.

### Evidence

[`evidence/mf-004a/`](evidence/mf-004a/) has both attempts' results, the session scripts, E3's results, and all nine runs exported through the API. Every model output is replaced by its SHA-256. The full reports, weights and databases stayed on the PC. [`tests/test_mf004a_evidence.py`](../../tests/test_mf004a_evidence.py) rechecks the main claims from these files:
- **Identity:** the tested commit, the scripts, the event order and the attempts
- **Adapter:** its match with G3, and that it's the one evaluated
- **Coverage:** every suite row and case kind, and one protocol for every report
- **Repeats:** identical output hashes after the repeat, the retry, the restart and the queue wait
- **Comparison:** the scores, and training and evaluation taking turns
- **E3:** its match with G11, and the effect of the reply limit
- **Privacy:** no private paths, tokens or fixture text

The full Python suite passes with the 10 new tests: 499 in all, on macOS. The tests caught all six faults I added to the loaded data. They can't rescore outputs, recheck a full report's checksum, confirm what the base tool calls contained, or show that the GPU runs happened. Those need the private folder.

**On the PC afterwards:** `~/mf-003a` was identical before and after, with 40,233 entries. No file in the four kept MF-006b and MF-007c folders had changed since the session began. There was no GPU work or ModelForge process, and port 8010 was free. The WSL connection and the tunnel were closed. `C:` had 127.2 GB free. The session folder uses 14 GB, and stays until Andrew decides to remove it.

**Not tested:** Windows browsers, Safari, Firefox, screen readers, other GPUs, precisions or recipes, and other reply limits through the product.

### E3 validation diagnostic

Andrew decided on 2026-12-01 to run E3 as a standalone local script once the GPU session is approved. E3 compares the pinned base and adapter on the 12 validation rows from MF-006b G11 and records any differences from that check. [G11 diagnostic](evidence/mf-006b/session/model_checks.py)

**Result:** E3 ran on E1's adapter with the controller stopped. It used [e3_diagnostic.py](evidence/mf-004a/session/e3_diagnostic.py).
- **Scores:** with the product's settings, the adapter got 12 of 12 and the base model got 2 of 12, the same as G11.
- **G11's method:** all 12 outputs match MF-006b's saved hashes, both with and without the adapter.
- **The difference:** the base model's product-style outputs matched G11's on only 4 of 12 rows. The product allows 256 new tokens instead of 64, and generates before the adapter is attached. [e3_limit.py](evidence/mf-004a/session/e3_limit.py) reran the unchanged script with only the limit changed to 64, and then all 12 matched. The reply limit explains every difference, and generating before the adapter is attached gives the same output as turning it off. I added this second run during the session, because the plan says to explain any difference.

Product preflight must reject the adapter’s training and validation dataset versions before loading a model. E1 uses the held-out test suite for the product comparison.
