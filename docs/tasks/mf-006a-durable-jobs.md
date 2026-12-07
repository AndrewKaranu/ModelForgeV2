# MF-006a Durable jobs with a CPU executor

The local controller persists runs, attempt ownership, event sequences, and published artifact references in `runs.sqlite3`. It uses the [shared run contract](mf-002c-training-contracts.md) and the [immutable artifact store](mf-005a-immutable-artifact-publication.md). [Issue #12](https://github.com/AndrewKaranu/ModelForgeV2/issues/12)

## Try the API

Start the local controller with a private data directory. The directory must be on a local filesystem. Each running controller needs its own directory.

```sh
MODELFORGE_DATA_DIR=/tmp/modelforge-jobs-demo uv run --locked uvicorn modelforge.api:local_app --factory --host 127.0.0.1 --port 8000
```

Submit a test run from another shell. Keep the returned `run_id`.

```sh
curl -fsS -X POST http://127.0.0.1:8000/api/runs \
  -H 'Content-Type: application/json' -H 'Idempotency-Key: cpu-demo-1' \
  -d '{"kind":"cpu_test","steps":20}'
```

| Operation | Result |
|---|---|
| `POST /api/runs` | Accepts a `cpu_test` or `sft` request, chosen by `kind`. SFT requests are refused with `503 training_unavailable` unless training is set up. They aren't queued. MF-006b PR 4 adds that setup. With it, the controller checks the recipe, settings, saved dataset versions, and rows before it queues a run. SFT settings errors return `422 config_invalid` with `issues`. For CPU tests, returns the run with `201`. The same key and request return the same run ID and its current state. Changing the request with that key returns `409 idempotency_conflict`. So does reusing the key of a run whose stored request can't be read. Requests are compared after defaults are applied. A body that can't be decoded returns `400 invalid_request`. |
| `GET /api/runs` | Lists newest runs first with `offset`, `limit`, and `next_offset`. |
| `GET /api/runs/{run_id}` | Returns the kind, request, state, attempt ID and number, latest error, last sequence, and committed artifact reference when available. For training runs, `worker` is the last contact with the current worker. `worker_active` stays true until every launched worker process is confirmed to have exited, so it can be true after cancellation. |
| `GET /api/runs/{run_id}/attempts` | Lists newest attempts first, with their starting checkpoint, saved config and runtime, and worker details. CPU attempts have no training details. |
| `GET /api/runs/{run_id}/attempts/{attempt_id}/preflight` | Returns every preflight issue, or `404 preflight_not_found`. |
| `GET /api/runs/{run_id}/attempts/{attempt_id}/output?offset=0` | Returns up to 64 KiB of an attempt's raw training output. `offset` and `next_offset` count bytes. `complete` is true once the attempt is released and all its output has been read. Output can include dataset text and local paths. Attempts without output return `404 output_not_found`. |
| `GET /api/runs/{run_id}/checkpoints` | Lists the most recently published checkpoints first. `available` is false once the files have been removed. CPU runs have no checkpoints. |
| `GET /api/runs/{run_id}/events?after=0&limit=50` | Returns events after the cursor in sequence order. Continue with `next_after`. The same cursor can resume polling when no newer events exist. |
| `POST /api/runs/{run_id}/cancel` | Cancels queued or active work, or gives up an interrupted run. Needs [what the user saw](#cancel-and-retry). If the run has already ended, it changes nothing and returns the run, so repeating a cancel is safe. |
| `POST /api/runs/{run_id}/retry` | Queues an interrupted run under a fresh attempt. Needs [what the user saw](#cancel-and-retry). Any other state returns `409 run_not_interrupted`. The optional `start_from` is `latest` (default), `beginning`, or `checkpoint` with a `checkpoint_id`. `latest` uses the current attempt's most recently published available checkpoint. If it has none, the new attempt starts where the current one did. This stops a retry from returning to a checkpoint the user skipped. A checkpoint that is unknown, removed, or from another run returns `404 checkpoint_not_found`. So does `latest` if it needs the starting checkpoint but that was removed. CPU test runs always start at step 0, so choosing a checkpoint for one returns the same error. Training runs return `503 training_unavailable` if training isn't set up. |
| `GET /api/runs/{run_id}/artifact` | Reads the verified artifact after success: a CPU test result or a model manifest, chosen by `kind`. |

Preflight reports and artifacts must match the requested run and attempt. Artifacts must also match the run's `kind`. A mismatch is a storage error and returns `503 run_storage_unavailable`, not another attempt's data. `training_unavailable` also uses `503`, so check `code`, not just the status.

### Cancel and retry

Both requests need a JSON body with:

| Field | Value |
|---|---|
| `expected_attempt_id` | The current attempt |
| `expected_event` | The last event the user saw, exactly as `GET /api/runs/{run_id}/events` returned it |

The controller checks both in the same transaction as the change. If either check fails, nothing changes and no worker is told to do anything. The messages are fixed, so they never repeat anything from the request.

1. **Attempt:** if the run is on another attempt, it returns `409 attempt_changed`. This comes before every other check except whether the run exists, so a late or repeated request can't affect a newer attempt.
2. **History:** the whole event must match the saved one, and it must be from the current attempt. If not, it returns `409 run_changed`. A sequence number isn't enough, because a restored backup can use the same number for a different event. Saved events never change, so if this one matches, the events before it do too. Numbers are compared by value, because a browser writes `1.0` as `1` and rounds the digits of very large whole numbers.
3. **What happened since:** a cancel allows newer events if it would still do the same thing: stop a queued attempt, stop active work, or give up an interrupted run. A retry needs the run's latest event. Otherwise, it returns `409 run_changed`.

After the first two checks, retrying a training run returns `503 training_unavailable` if training isn't set up. This is also in the same transaction.

A missing or invalid field returns `422 invalid_request`. A body that can't be read returns `400 invalid_request`.

**Limits:**
- A backup from after the last event the user saw has the same history up to then, so it counts as the same run. The request still does only what they confirmed.
- If the saved event can't be read, the request returns `503 run_storage_unavailable` and nothing changes.
- These checks don't cover checkpoint files. They're checked when the new attempt starts.

This replaced requests without a body. Nothing else used them, because the web app couldn't cancel or retry runs yet.

Andrew approved this change on 2026-11-30, after reviews of [MF-007c PR 3](mf-007c-run-views.md) showed that the web app can't safely check this by itself. The attempt check started as `acc2333`, written by Grok 4.7 through Cursor. Claude Code added the event check and fixed cancel's missing `400` response in the schema. Responses for successful requests, stored data and migrations don't change.

The tests restore a real database backup with the same attempt, state and event number but a different event, and both requests are refused. Deliberate faults in the new checks were run in parallel on this code together with MF-007c PR 3. The first run caught 12 of 15. The other three were test gaps, not bugs: an earlier attempt's event when both attempts were interrupted, a cancel confirmed while queued but sent after training started, and newer events that don't change the state. With tests for each, all three were caught. I didn't rerun the other 12, because only tests had changed. Nothing has run on a GPU.

**Review of `e32d13f` by Gemini 4 Neon, through Cursor:** complete, and its verdict was "ready with minor notes". CI had passed on that commit. I reproduced both findings there, and fixed both in `ef8662c`.

| Finding | Fix |
|---|---|
| P3: a browser rounds the digits of large whole numbers, such as an exploding loss. A cancel was refused until the next event, because the number no longer matched. | Compare these numbers as floats. `true` also no longer matches `1`. |
| P3: whether training was available was checked outside the retry's transaction, before the event. | Check it in the transaction, after the event. |

Gemini also suggested using the existing list of active states, and adding tests for large numbers and a saved event that can't be read. I did all three. Seven new faults were all caught the first time. The full suite, 457 tests, passes on `ef8662c`'s Python code together with MF-007c PR 3. In Gemini's full run, `test_a_lost_worker_group_resumes_from_its_last_checkpoint` failed once, then passed alone. It can stop the worker before the controller has its latest checkpoint. This change doesn't affect that test. A new review still needs to check these fixes.

The list and detail endpoints return `request: null` when the controller cannot read a stored request. The run state and event history remain available, and the ledger preserves the original request.

The CPU executor accepts 1–200 steps and runs independently of the browser. It waits briefly between steps, writes deduplicated progress logs, and publishes a deterministic checksum as a `cpu_test` artifact. The [run API schema](../../contracts/runs.openapi.json), [generated client](../../apps/web/src/api/generated/runs), and [example responses](../../contracts/fixtures/runs) define the contract. After changing it, regenerate the schema and client. CI checks that both are up to date:

```sh
uv run --locked python scripts/export_run_openapi.py
npm --prefix tools/api-codegen ci
npm --prefix tools/api-codegen run generate
```

## Restart and publication

Restart with the same data directory to recover the ledger. Queued work starts automatically. The local CPU executor runs inside the controller, so a stopped process leaves its active attempt interrupted. An explicit retry preserves the run ID and event history while allocating a fresh attempt ID and fence. Workers from an older attempt and attempts cancelled during execution cannot publish.

The coordinator serializes writes in SQLite. It verifies artifact bytes and ownership before committing the artifact event, artifact pointer, and success transition together. The operating system releases the coordinator lock if its process exits. The lock prevents another controller from reconciling still-live local work in the same directory. After taking the lock, startup removes partial artifact files left by a stopped process.

Recovery interrupts only CPU test runs, because their executor runs inside the controller. It doesn't change training runs, which have their own processes and keep running while the controller is stopped. See [how they recover](mf-006b-unsloth-worker.md#what-pr-3a-adds).

## Database upgrades

`runs.sqlite3` is now at version 2, which adds attempts, checkpoints, saved training values, and each run's latest error. When a controller starts with a version 1 database, it takes the coordinator lock, upgrades the database in one transaction, and keeps that lock until it stops. Existing requests, events, states, and artifact references don't change. Attempts and errors for existing runs come from their events. If another controller holds the lock, or the upgrade fails, the database stays at version 1.

A saved config, runtime, or preflight reference can't be replaced.

An older controller can open the database, pause before taking the lock, and continue after the upgrade. Version 1 doesn't check the database version again, so the database protects itself:
- **Older code can't write.** Every ledger write adds an event, and version 2 rejects events from any other ledger version. The whole transaction rolls back. The older controller's submit, retry, and cancel requests return `503`. Each later migration must update this rule.
- **Every run needs its current attempt.** A run can't be added, or moved to a new attempt, unless that attempt is saved for the same run.

**There is no downgrade.** Older controllers refuse a version 2 database. Before upgrading important data, stop the controller and back up the whole data directory.

Version 3 adds [experiments](mf-008a-durable-experiments.md#storage): frozen revisions, stage approvals, and the run each experiment step queued. It upgrades the same way, under the same lock and in one transaction, and leaves every run, attempt, event, and checkpoint unchanged. It moves the event rule to version 3, so a version 2 ledger can't write after the upgrade. Experiment writes also check the database version in their own transaction. A version 2 controller refuses a version 3 database without changing it. To roll back, stop the controller and restore the backup.

## Executor failures

The runner continues after any run or queue error.

| Failure | Result |
|---|---|
| Another connection holds the database | The executor repeats the write under the same attempt until the database is free or the controller stops. Repeating a committed `advance`, `log`, or `finalize` call has no further effect. |
| Storage is unavailable, such as a full disk | The run becomes `interrupted` with a retryable `runtime_error` once the ledger accepts the write. Fix storage, then retry the run. |
| The artifact is corrupt, malformed, or belongs to another attempt | The run becomes `failed` with `artifact_invalid`. |
| This version can't read a queued request | The run becomes `failed` with `config_invalid`, and the queue continues. |
| Any other error | The run becomes `failed` with `runtime_error`. |

The CPU test verifies the ledger and executor boundary. MF-006b will connect the Unsloth worker and handle worker reconciliation and checkpoint resume. MF-007c will consume the run list and event cursor in the browser. [Worker integration](https://github.com/AndrewKaranu/ModelForgeV2/issues/13) · [Run and model views](https://github.com/AndrewKaranu/ModelForgeV2/issues/14)

The saved GPU session's [session.py](evidence/mf-006b/session/session.py) sends cancel and retry without these fields. It's a record of checks that already ran, so it stays unchanged and can't be rerun as it is against this API.

Run `uv run --locked python -m unittest discover -s tests -v`. The job tests include a real Uvicorn process kill and restart, duplicate submissions and events, cancellation, a lost queue notification, stale finalization, and rollback after an injected success-write failure. They also cover unexpected runner errors, a held write lock, a lost finalization response, unavailable storage, and staging cleanup.
