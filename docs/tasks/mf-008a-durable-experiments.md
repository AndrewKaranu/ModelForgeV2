# MF-008a Durable experiments: migration, storage, and dispatch

Status: Review. Uncommitted diff on `mf008a-durable`, based on `c0c0bfa`. Independent review fixes are in an uncommitted copy on `mf008a-durable-review`. [ModelForgeV2 #16](https://github.com/AndrewKaranu/ModelForgeV2/issues/16)

This slice saves experiments in `runs.sqlite3` and executes [planner](mf-008a-experiment-planner.md) actions on the existing run ledger. It has no HTTP routes, generated schema, or UI yet. See [next seam](#next-seam).

## What it does

[`ExperimentService`](../../packages/modelforge/experiments.py) supports these operations.

- **Create.** It freezes [`ExperimentInputs`](../../packages/modelforge/experiment_contracts.py): the mode, the exact SFT request with its training and optional validation versions, one to four ordered suite versions, and `max_new_tokens`. Repeating the same key returns the same revision. The same key with different inputs returns `idempotency_conflict`.
  - Creation resolves the training request against the controller's recipes and saved datasets.
  - It refuses suites that aren't committed, or that are the training or validation version.
  - It refuses any suite with a conversation whose messages and tools exactly match a training or validation row. The issue uses `dataset_incompatible` and reports only the count.
  - It resolves every baseline evaluation, so unscoreable suites fail before anything runs.
  - The baseline quantization comes from the resolved training config and is saved with the revision.
  - Saved rows or files that can't be read return an `invalid_value` issue at the affected input with a fixed message. Missing files, damaged bytes, undecodable text, and rows that fail validation are all covered. The issue never includes row text, file paths, or the original exception. Training rows read by the shared resolver are reported at `("training",)`, because that resolver doesn't say which split failed.
- **Dispatch.** `advance` and `tick` queue what the plan makes eligible. Each step stores its exact request before anything is queued. Tuned requests target the bound, succeeded training run. Queueing the run and binding it to the step happen in one write transaction. That transaction rebuilds the plan, rechecks cancellation and supersession, and refuses an action that is no longer offered. So training is never queued before every baseline succeeds, and nothing is queued after cancellation, even from an earlier snapshot.
  - A run that an earlier controller queued with the step's key, for the identical stored request, is adopted. It is never queued twice.
  - Resolution failures are saved on the step as `dispatch_failed`, with fixed or issue text only. Unreadable rows get the same fixed message as damaged files. The next pass retries.
  - Training replays the user's request, so any setting left to the recipe is resolved again at dispatch. If the resolved quantization differs from the revision's baseline quantization, the step saves `quantization_changed` and nothing is queued. This can happen when a recipe's defaults change without a version bump. The message names both values. Each pass checks again, so restoring the recipe lets the same prepared request queue. Revise isn't offered for this case, so the other way out is to cancel and create a new experiment.
- **Approve.** Approval is accepted only for the stage that the plan is waiting on. Approving an already approved stage changes nothing, so a client can resend after a lost reply. Any other approval returns `experiment_changed`.
- **Retry.** Retry is accepted only when the plan offers `RetryRun` for that run. The run's own attempt and event checks still apply, so a stale retry returns `run_changed` or `attempt_changed`. The new attempt keeps the run ID and the approvals.
- **Cancel.** Cancel records durable intent once, adopts lost bindings, and then cancels every bound run that hasn't ended. Repeating it keeps the first cancellation time and adds no run events. `COALESCE` writes the same value, and the existing `_write_once` trigger rejects any different one. It uses the current attempt and latest event in the same transaction, through [`JobLedger.cancel_current_in`](../../packages/modelforge/job_ledger.py). The plan reports `cancelling` until every bound worker is released. Superseded revisions can still be cancelled.
- **Revise.** Revise is accepted only when the plan offers `revise`. It creates revision N+1 with a fresh ID and no approvals or bindings. The old revision keeps its runs and refuses approve, retry, and revise with `revision_superseded`.
  - The planner offers `revise` as soon as one step in a stage fails, even if a sibling is still queued or running. The service withholds it from the snapshot's actions until no bound run is queued, validating, running, or finalizing, and no bound worker is still active. In that state, `revise_waiting` is true and revise returns `experiment_active`. So a new revision never competes for the GPU with work its predecessor left running. The planner itself is unchanged.
  - Step keys include the revision ID, from the planner's `SubmitRun.idempotency_key`. A revision with the same suites gets new keys and new runs, and never adopts the old revision's runs.

## Storage

Migration 3 in [`job_migrations.py`](../../packages/modelforge/job_migrations.py) adds three tables.

| Table | Contents | Immutability |
| --- | --- | --- |
| `experiment_revisions` | ID, experiment ID, number, request key, mode, definition JSON, cancellation time | Frozen. Cancellation is written once. No deletes. |
| `experiment_approvals` | Revision ID and stage | Insert only |
| `experiment_steps` | Submit key, which is the planner key; revision, stage, and exact dataset ref; request JSON; run ID; last dispatch error | Frozen. The run ID is written once and references `runs`. No deletes. |

Migration 3 also moves the run event version trigger to version 3. [`JobLedger.transaction()`](../../packages/modelforge/job_ledger.py) checks `PRAGMA user_version` inside each experiment write transaction and returns `ledger_outdated` when it doesn't match. Upgrade notes are in [Database upgrades](mf-006a-durable-jobs.md#database-upgrades).

Shared code changes:
- `JobLedger.submit_in`, `retry_in`, `cancel_current_in`, `run_in`, `find_in`, `reading`, and `transaction`. The existing `submit` and `retry` now delegate to them, with unchanged behavior.
- `SftCoordinator.resolve_training` and `resolve_evaluation` were split out of `submit` and `submit_evaluation`.
- `dataset_splits.conversation_sha256` is now public.

## Verification

All of these ran on CPU with scratch temporary data folders. Nothing ran against `~/.modelforge`, a GPU, real data, or a network.

- Red first: `uv run --locked --offline --no-sync python -m unittest discover -s tests -p 'test_experiment*.py'` gave 4 failures and 3 errors, including an import error for the new module.
- Green: the same command ran 36 tests: 16 planner, 6 migration, and 14 experiment. All passed in about 7 seconds.
- Full CPU suite: `uv run --locked --offline --no-sync python -m unittest discover -s tests` ran 604 tests and passed in 641 seconds. That run predates the last change, which allows cancelling superseded revisions. The 36 focused tests were rerun after it and passed.

- Review fixes, red first: the same focused command ran 41 tests with 1 failure and 2 errors. The damaged-suite case raised a raw `ValidationError` containing row text and a local path. Revise was offered while a sibling baseline was queued. After a test-setup fix, the quantization test showed training queued with no error under the changed recipe default.
- Review fixes, green: the focused command ran 42 tests, and all passed in about 9 seconds. The full CPU suite ran 610 tests and passed in 638 seconds.

Cases covered:
- [Migration tests](../../tests/test_experiment_migration.py) cover:
  - A version 2 database, upgraded from the v1 fixture, keeps every row in all four run tables.
  - Fresh and upgraded schemas match.
  - An injected failure at every statement of migration 3 leaves version 2 byte-identical.
  - Reopening changes nothing, and version 2 code refuses the upgraded database without writing.
  - Version 2 event writes are refused.
  - Frozen, write-once, insert-only, foreign key, and check constraints hold.
- [Experiment tests](../../tests/test_experiments.py) cover:
  - Idempotent creation, with an input conflict.
  - Uncommitted, training, and validation suites are refused.
  - Exact overlap with training or validation is refused, and no row text appears.
  - Automatic mode queues baselines only, and nothing more after a repeat or a restart.
  - A stale training action is refused at the queue boundary.
  - A crash after queueing and before binding rolls back, and the next pass queues each run once.
  - A lost binding is adopted, by both dispatch and cancel.
  - Approval scoping and repeats.
  - In-place retry, with stale retries refused.
  - Terminal failure leads to revise, and the old revision keeps its runs.
  - An outdated controller is refused.
  - Cancellation waits for worker release.
  - Cancellation that commits during an earlier dispatch's resolution wins.
  - Review fixes:
    - Training is refused with `quantization_changed` after the recipe's default quantization changes under the same version. The test drives a real stand-in baseline to success first. No training run is queued across repeated ticks, and restoring the recipe queues the same request with `4bit`.
    - Unreadable rows or files at creation are refused with a fixed `invalid_value` issue at the right input. Missing files, invalid rows, and undecodable bytes are covered, for both suites and training. No row text, local path, or chained cause is exposed.
    - An unreadable row at dispatch is saved as a fixed `dispatch_failed` message.
    - Revise is withheld while a failed step's sibling is queued, and while a released run's worker is still active. It succeeds after release.
    - A revision with the same suites gets new revision-scoped keys and new runs.
    - Repeated cancellation keeps the first time and run sequences. A direct update to a different time is rejected by the trigger.
  - A manual end-to-end run with stand-in stages: training stays unqueued while one of two baselines is still running. Training and then tuned runs are queued only after their prerequisites succeed, with their creation times checked against success events. The run ends in `compare`, and both pairs are `compare_reports` compatible.

## Remaining uncertainty

- **Only quantization is checked against the baselines.** Precision isn't pinned. `EvalBaseTarget` has no precision field, so the baseline's precision comes from its own preflight. Training's precision comes from the training preflight, which runs after dispatch, so the dispatch check can't see it. Each preflight picks `bf16` when the GPU supports it and `fp16` otherwise. A pair matches only if both run on hardware that makes the same choice, so a different or remote worker can break it. A mismatch changes the protocol hash, so `compare_reports` reports the pair as not comparable. That happens only after training has run, and comparison isn't wired into the planner yet. Pinning precision needs a change to the evaluation contract owned by MF-004a.
- **Other recipe defaults resolve at dispatch.** Apart from quantization, a recipe default that changes without a version bump changes what training uses, without a refusal. Examples include the learning rate and LoRA settings. The run saves the config it resolved, so its provenance is accurate. But the revision doesn't freeze those values.
- **The quantization check covers new submissions only.** A run adopted under the step's key isn't checked again. Only this service queues with these keys, and it checks before queueing, so this should only matter for data written before this check existed.
- **Comparison and export evidence aren't stored.** The planner gets `comparison="pending"`, so a finished experiment stops at `compare`.
- **Nothing runs `tick` in the controller yet.** Automatic progress after the baselines needs the controller loop below.
- **No GPU run.** Nothing here claims trainer or numerical compatibility.
- **The shared resolver still raises raw row errors.** `SftCoordinator.resolve_training` raises the raw validation error, which includes row text, when a saved training row is invalid. Experiments wrap it. The existing run routes in `job_api.py` turn it into a generic 503 and log only the exception type, so it doesn't leak over HTTP. Any new caller must wrap it the same way.

## Next seam

Items 1 and 2 are implemented in [MF-008a Experiment API and controller loop](mf-008a-experiment-api.md). The web client still needs regenerating.

1. **Routes.** Add an `/api/experiments` router in `job_api.py` style, including `Idempotency-Key` handling:
   - `POST /api/experiments`
   - `GET /api/experiments/{revision_id}`
   - `POST /api/experiments/{revision_id}/approve`, `/retry`, `/cancel`, and `/revise`

   Map `experiment_not_found` to 404. Map `experiment_changed`, `experiment_cancelled`, `experiment_active`, and `revision_superseded` to 409. Expose `revise_waiting`. Map `ledger_outdated` to 503. Map `ExperimentConfigError` to 422. Add response contracts for `ExperimentSnapshot`, then regenerate `contracts/runs.openapi.json` and the web client with `scripts/export_run_openapi.py` and `tools/api-codegen`.
2. **Controller loop.** In `build_local_app`, build `ExperimentService(ledger, dataset_store, training)`. Call `experiments.tick()` after `SftCoordinator.tick()`, or in its own task under the same lifespan lock, and wake training after each dispatch.
3. **Evidence.** Store comparison evidence against the exact report artifacts for each suite, and export and reload verification against the training artifact. Then pass them to the planner.
