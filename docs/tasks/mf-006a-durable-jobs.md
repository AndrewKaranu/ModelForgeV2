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
| `POST /api/runs` | Returns the run with `201`. The same key and request return the same run ID and its current state. Changing the request with that key returns `409 idempotency_conflict`. |
| `GET /api/runs` | Lists newest runs first with `offset`, `limit`, and `next_offset`. |
| `GET /api/runs/{run_id}` | Returns the state, attempt ID, requested CPU steps, last sequence, and committed artifact reference when available. |
| `GET /api/runs/{run_id}/events?after=0&limit=50` | Returns events after the cursor in sequence order. Continue with `next_after`. The same cursor can resume polling when no newer events exist. |
| `POST /api/runs/{run_id}/cancel` | Cancels queued or active work. Repeating cancellation returns the current terminal state. |
| `POST /api/runs/{run_id}/retry` | Queues an interrupted run under a fresh attempt. Any other state returns `409 run_not_interrupted`. |
| `GET /api/runs/{run_id}/artifact` | Reads the verified CPU test artifact after success. |

The CPU executor accepts 1–200 steps and runs independently of the browser. It waits briefly between steps, writes deduplicated progress logs, and publishes a deterministic checksum as a `cpu_test` artifact. Use the controller’s `/openapi.json` for the response and event schemas.

## Restart and publication

Restart with the same data directory to recover the ledger. Queued work starts automatically. The local CPU executor runs inside the controller, so a stopped process leaves its active attempt interrupted. An explicit retry preserves the run ID and event history while allocating a fresh attempt ID and fence. Workers from an older attempt and attempts cancelled during execution cannot publish.

The coordinator serializes writes in SQLite. It verifies artifact bytes and ownership before committing the artifact event, artifact pointer, and success transition together. The operating system releases the coordinator lock if its process exits. The lock prevents another controller from reconciling still-live local work in the same directory.

The CPU test verifies the ledger and executor boundary. MF-006b will connect the Unsloth worker and handle worker reconciliation and checkpoint resume. MF-007c will consume the run list and event cursor in the browser. [Worker integration](https://github.com/AndrewKaranu/ModelForgeV2/issues/13) · [Run and model views](https://github.com/AndrewKaranu/ModelForgeV2/issues/14)

Run `uv run --locked python -m unittest discover -s tests -v`. The job tests include a real Uvicorn process kill and restart, duplicate submissions and events, cancellation, a lost queue notification, stale finalization, and rollback after an injected success-write failure.
