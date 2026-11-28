# MF-005b Dataset import and persistence

The local controller implements the [dataset import API](mf-002b-dataset-import-api.md) using the [immutable artifact store](mf-005a-immutable-artifact-publication.md). [Issue #9](https://github.com/AndrewKaranu/ModelForgeV2/issues/9)

## Upload, review, and save

The controller accepts one UTF-8 Messages JSONL or Alpaca JSONL file up to 64 MiB. It ignores blank lines and reports original one-based line numbers. It stores the original file bytes as a source artifact before returning `202 validating`. Validation runs in the controller and resumes pending imports at startup. A finished review stores the normalized conversations and the rejection report as separate immutable artifacts. The import ID identifies those reviewed rows for 24 hours.

Auto-detect uses recognizable row keys. A row containing both signatures needs an explicit format. Files with separate Messages and Alpaca records need to be split. An explicit format can produce a review with zero accepted rows, with a rejection report available for correction. Alpaca maps the instruction and optional text input to the user message and output to the assistant message. Messages imports preserve ordered roles, tool definitions, IDs, arguments, and tool results. Other source fields remain in the original bytes.

The SQLite migration adopts the MF-005a index and adds imports, idempotency key bindings, and success receipts. A ready review binds a key to its exact publish inputs. The same key and inputs can retry an unsuccessful write. A successful receipt and its dataset version pointer commit in one transaction. Receipt lookup precedes review expiry, so even after restart a replay returns the original version and a fresh key receives the typed already-published response. Complete artifacts are retained in the private store. Expiry controls access through the staging API.

## Try the real API

Start the controller from the repository root. Use a private test directory if you want to keep test versions separate.

```sh
MODELFORGE_DATA_DIR=/tmp/modelforge-import-demo uv run --locked uvicorn modelforge.api:local_app --factory --host 127.0.0.1 --port 8000
curl -sS -F 'file=@docs/tasks/fixtures/mf-001b-mixed-conversations.jsonl' http://127.0.0.1:8000/api/datasets/imports
```

Poll `GET /api/datasets/imports/{import_id}` until ready, then check `GET /api/datasets/imports/{import_id}/rows?status=rejected`. Publish with `POST /api/datasets/imports/{import_id}/publish`, `Idempotency-Key: demo-returns`, and JSON `{"name":"Returns","allow_excluded_rows":true}`. Restart the controller with the same directory and reopen `GET /api/datasets/{dataset_id}/versions/{version_id}`. Repeat the publish with the same key to recover the original manifest.

Run `uv run --locked python -m unittest discover -s tests -v` for fixture parity, invalid and empty input, a failed receipt write, concurrent publishes, recovery after expiry, background validation resumption, and upgrading an MF-005a index. MF-007b connects the browser to this API.
