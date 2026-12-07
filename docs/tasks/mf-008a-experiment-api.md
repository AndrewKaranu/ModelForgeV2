# MF-008a Experiment API and controller loop

Status: Review. Uncommitted diff on `mf008a-experiment-api`, stacked on `4ffdf8b` (the [durable experiments](mf-008a-durable-experiments.md) storage slice, PR 65). [ModelForgeV2 #16](https://github.com/AndrewKaranu/ModelForgeV2/issues/16)

Owner/tool: Claude Code (Opus 5.5)
Reviewer: not yet assigned
Dependencies: PR 65 (migration 3, `ExperimentService`)
Branch and worktree: `mf008a-experiment-api`, a scratch worktree. The parent handles publication.

## Outcome

The controller now advances experiments by itself, and a local client can drive them over HTTP. An automatic experiment created over the API runs its baselines, training, and tuned evaluations with no browser open, including across a controller restart. Each suite's base and tuned reports can be compared. The comparison is only shown when their evaluation protocols match, setting by setting.

## What changed

- **Controller loop.** [`ExperimentRunner`](../../packages/modelforge/experiments.py) runs in `build_local_app`'s lifespan next to the CPU and training coordinators. It starts after training and stops first.
  - Each pass calls `ExperimentService.tick(limit=16)`. A pass advances at most 16 active revisions and continues from where the last one stopped, so every revision is reached and a pass stays short.
  - `tick` returns how many runs it queued. When that isn't zero, the loop wakes training at once.
  - Otherwise it checks again every second, because runs finish in the training coordinator. Routes that change what is eligible (create, approve, retry, cancel, revise) wake both the loop and training.
  - Each revision is advanced inside its own `try`, so one experiment's storage error doesn't stop the others. Only the exception type is logged. The loop itself also outlives any failure.
  - No duplicate submissions: dispatch already rechecks the plan in the queue transaction (`BEGIN IMMEDIATE`) and binds by key. Overlapping passes from the loop, from route handlers, or from two services queue each step once. There's a test for this.
  - When a step can't be queued, its error is written once. Later attempts that fail the same way don't write it again.
  - **Retry delay after a failed dispatch.** Resolving a training step reads every training row, so a step that keeps failing isn't tried on every pass. After each failure, scheduled passes skip the step for 5 seconds, then 10, 20, and so on, up to 5 minutes. A successful queue, or a step the plan no longer offers, clears the delay. Controls (create, approve, revise) dispatch at once regardless. Delays are kept only in memory, for at most 1,024 steps; when that's exceeded, the step that failed longest ago is dropped and is tried again on the next pass. A restarted controller therefore tries every step once straight away, which is the recovery path.
  - **Saved step errors are safe and capped.** `FileNotFoundError` and damaged-file errors already had fixed messages. Any other `OSError` while resolving a step's inputs, such as `PermissionError`, is now saved on the step with a fixed message, instead of escaping to the loop with nothing shown. An `OSError` while queueing still propagates, so the existing rollback-and-requeue behaviour is unchanged. Config refusals are saved as their first distinct issue messages, never as one message per row, and every message is capped at 500 characters. Messages saved before the cap are capped on read.
  - **Revise cancels the old revision's interrupted runs.** Revise is offered when one step failed terminally, even while a sibling run is only interrupted. In the same write transaction that inserts the new revision, every interrupted run of the superseded revision is cancelled, so `/api/runs/{id}/retry` can no longer queue GPU work for a revision nobody can drive. Nothing else can be unfinished at that point, because revise already waits for queued, running, and worker-holding runs. The superseded revision's failed and succeeded runs are unchanged.
- **Routes.** [`experiment_api.py`](../../packages/modelforge/experiment_api.py), under `/api/experiments`:

  | Method and path | Operation | Controls |
  | --- | --- | --- |
  | `GET /api/experiments?offset&limit` | `listExperiments` | The latest revision of each experiment, newest first, with its phase. |
  | `POST /api/experiments` | `createExperiment` | `Idempotency-Key` is required. The same key and inputs return the same revision. Different inputs return `409 idempotency_conflict`. |
  | `GET /api/experiments/{revision_id}` | `getExperiment` | `ExperimentView` |
  | `POST …/approve` `{stage}` | `approveExperimentStage` | Only the stage the plan is waiting on. Repeating it is safe. |
  | `POST …/retry` `{run_id, expected_attempt_id, expected_event, start_from, checkpoint_id}` | `retryExperimentRun` | Only a run the plan offers to retry. Stale values return `attempt_changed` or `run_changed`, as the run routes do. |
  | `POST …/cancel` | `cancelExperiment` | Repeating it is safe. Superseded revisions accept it. |
  | `POST …/revise` | `reviseExperiment` | `Idempotency-Key` is required. Only when the plan offers `revise`. |
  | `GET …/comparisons` | `compareExperiment` | One entry per suite. See below. |

  - `ExperimentView` lists the user's actions: `approve`, `retry`, `revise`, `compare`, and `export`. Queueing isn't listed, because only the controller does it. The view also includes every step with its run, state, `worker_active`, `blocked`, and saved dispatch error, plus `revise_waiting`, `superseded`, and `cancel_requested`.
  - Errors use `ExperimentApiError`, with a fixed `code` and `message` and capped `issues`:
    - 404: `experiment_not_found`, `run_not_found`, `checkpoint_not_found`.
    - 409: `experiment_changed`, `experiment_cancelled`, `experiment_active`, `revision_superseded`, `idempotency_conflict`, `attempt_changed`, `run_changed`, `run_not_interrupted`.
    - 422: `config_invalid` (service issues) and `invalid_request` (schema issues, with paths inside the body).
    - 400: `invalid_request` for a body that can't be read.
    - 503: `training_unavailable`, `ledger_outdated`, and `experiment_storage_unavailable`. The last covers any SQLite, file, integrity, or validation error. Only its type is logged, never paths or rows.
  - It's a separate model from `RunApiError`, so the existing run schema doesn't change.
- **Comparisons.** For each suite, the response gives `status`: `pending`, `comparable`, `incomparable`, or `unavailable`.
  - `pending`: either the baseline or the tuned run hasn't succeeded yet.
  - `unavailable`: a report is missing or damaged. Each suite is read on its own.
  - The protocols are checked before `compare_reports` is called. Any setting that differs, such as precision, quantization, runtime, or template, is listed in `differences` as `{setting, base, tuned}`. The status is then `incomparable`, with no counts.
  - For precision, the reason says that the experiment pins quantization but not compute precision, and that each worker chose its own. Nothing claims that precision is pinned. `baseline_quantization` is documented as the only pinned load setting.
  - When the settings match, the existing `compare_reports` result is returned as is. That includes its own refusals, such as when the cases or prompts differ.
- **Contracts.** The view, request, and error models are in [`experiment_contracts.py`](../../packages/modelforge/experiment_contracts.py).
  - `ExperimentInputs.suites` now accepts a JSON array from a parsed request body (`strict=False` on that field only). Each `DatasetVersionRef` stays strict. Saved definitions and the JSON schema don't change.
- **Schema.** `scripts/export_run_openapi.py` includes the experiment router. In `contracts/runs.openapi.json`, every existing path and component is unchanged. It adds only 7 paths and 13 components, checked structurally against `HEAD`.

## Verification

Everything ran on CPU, with stand-in stages and temporary data folders. Nothing used `~/.modelforge`, a GPU, real data, or the network.

- **Red first.** `uv run --locked --offline python -m unittest discover -s tests -p 'test_experiment_api.py'` failed on the import of `modelforge.experiment_api`. After the first implementation, 8 failed. The parsed body's `suites` list was refused by the strict tuple, which led to the field change above.
- **Green.** `-p 'test_experiment*.py'` ran 55 tests (13 new, 42 existing), and all passed. It was run twice, taking about 56 seconds.
- **Mutation checks.**
  - With the loop not started, 5 of the 6 controller tests failed. Manual mode doesn't depend on the loop, so it still passed.
  - With the protocol diff removed, the precision test failed with `differences == []`.
  - Both mutations were reverted.
- **Schema and generated client.** The schema and the generated `apps/web/src/api/generated/runs` client were each generated twice, and the two generations were identical. The web checks passed: 131 unit tests, typecheck, and build. Independently, the 55 experiment tests and the 7 `test_run_contracts` tests passed.
- **Review follow-up** (retry delay, file errors, capped errors, revise cancelling interrupted runs):
  - `-p 'test_experiment*.py'`: 60 tests (55 earlier plus 5 new) passed in 58 seconds. An earlier run had 2 failures. The broad `OSError` catch swallowed an `OSError` from the queue transaction, which `test_a_failure_after_queueing_rolls_back_the_run_and_the_next_pass_submits_once` expects to propagate, so the catch was narrowed to input resolution. One expected count in the new bounded-delay test was also wrong.
  - `-p 'test_run_contracts.py'`: 7 tests passed. The schema didn't change, so it and the client weren't regenerated.
  - Mutation checks: with scheduled passes ignoring the delay, the delay test failed. Without the cancellation in revise, the superseded-run test failed. Both were reverted, and the 15 `LoopTests` and `SupersededRunTests` tests then passed.
- **Full CPU suite.** 623 tests in total: 610 on the base commit plus 13 new.
  - One discovery run from `tests/` ran 598 tests in 675 seconds. 596 passed. `test_evaluation` and `test_eval_jobs` couldn't be imported, because they import `scripts.*` and need the repository root.
  - Those two modules were rerun from the root with `discover -s tests -p 'test_eval*.py'`. All 27 passed.
  - A small import tidy-up in the new test file came after the full run. The two affected tests were rerun and passed.

[Tests](../../tests/test_experiment_api.py):
- **Loop:**
  - `tick` counts what it queued.
  - A revision whose snapshot raises a SQLite error that includes a path is skipped, and the path isn't logged. The next pass picks it up, and nothing is queued twice.
  - A bounded pass rotates through every revision.
  - Concurrent passes from two services queue each step once.
  - An unchanged step error doesn't advance `PRAGMA data_version`.
  - A failing step is tried again after 5, 10, and 20 seconds, then no less often than every 5 minutes. A control bypasses the delay, a restarted service tries at once, and after the fault clears the run is queued, its error is removed, and its delay is forgotten.
  - The delay state is bounded.
  - A `PermissionError` naming a path is saved as a fixed message, and nothing is logged.
  - A refusal with 1,000 issues is saved in at most 500 characters, and so is an over-long error saved earlier.
  - Revising after a terminal failure cancels the old revision's interrupted sibling, and a direct ledger retry then returns `run_not_interrupted`.
- **Real controller** (`build_local_app` with stand-in stages):
  - Automatic, with a restart while pending. The baseline was held running and the controller stopped. After a restart, with only reads, the loop queued training and then the tuned evaluation. The experiment reached `compare` with exactly 3 runs, still 3 after further passes. The suite was `comparable`, and the list showed it.
  - `pause_after_baseline`: no training after several passes until approval. Re-approving is safe. Then it ran on to `compare`.
  - Manual: nothing is queued without approval, and approving the wrong stage returns 409 `experiment_changed`. Cancel while the baseline runs makes the run `cancelled`, then the plan `cancelled`. A repeated cancel adds no events. Approving after cancel returns 409 `experiment_cancelled`. No new runs.
  - Failed baseline: an interrupted baseline gives `needs_attention` with only a retry action, and no training after several passes. A retry with the wrong attempt returns 409 `attempt_changed` and changes nothing. A retry with current values reuses the run as attempt 2, then the experiment reaches `compare`.
  - Terminal training failure (`out_of_memory`): `revise` is offered, and revise over HTTP creates revision 2. Repeating the key returns it, and the same key with other inputs returns 409. The old revision is `superseded` and refuses approve with `revision_superseded`. The list shows only revision 2.
  - Precision mismatch: training preflight chose `fp16` and the baseline `bf16`. The suite is `incomparable` with `{"setting": "precision", "base": "bf16", "tuned": "fp16"}`, a reason naming both, and no counts. The experiment view never mentions precision.
- **Errors:**
  - 404 for a missing revision.
  - 422 `invalid_request` for a missing key or an unknown field (path `["extra"]`).
  - 400 or 422 for a body that can't be read.
  - 422 `config_invalid` for a suite that overlaps training, at `["suites", 0]` and without row text.
  - 409 for an idempotency conflict.
  - 503 `experiment_storage_unavailable` for a SQLite error naming a path, with the path neither in the response nor in the logs.
  - 503 `ledger_outdated`.
  - Without a runtime, the list is empty and creation returns 503 `training_unavailable`.
- **Existing routes:** adding the router changes no existing operation or component schema.

## Not done, blocked, or uncertain

- **Web e2e tests weren't run.** Nothing in `apps/web` imports the new operations yet.
- **A fixed fault can take up to 5 minutes to clear on its own.** Delays aren't saved and nothing signals that a fault was fixed, so the loop retries on its schedule. A control or a controller restart retries at once.
- **Idle passes still read.** Each pass reads the snapshot of up to 16 active revisions, and a step that is due to be tried again opens its dispatch transactions. Steps that are waiting out a delay open none.
- **Comparison isn't evidence yet.** Comparisons are computed on read, and the planner still gets `comparison="pending"`. A finished experiment stays in `compare` with the `compare` action, and `export` is never offered. Storing comparison and export evidence is the next seam. It needs a scratch-tested migration.
- **Precision is still not pinned.** This slice only reports a mismatch after the tuned run. Pinning it needs `EvalBaseTarget` to carry precision (MF-004a).
- **Progress after a run finishes can take up to a second.** The loop polls, and the training coordinator doesn't notify it.
- **The list uses an offset.** As with `/api/runs`, a revision created between pages can shift the next page.
- **No GPU run.** Nothing here claims trainer or numerical compatibility.
- **PR 65 metadata wasn't read.** `gh pr view 65` needed approval. The base is the local `HEAD`, `4ffdf8b`.
- **Kept for follow-up, as agreed:** experiment summary and full report views, and the browser Experiment page.
