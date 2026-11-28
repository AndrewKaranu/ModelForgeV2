# MF-002b Dataset import API

This contract connects the [dataset import journey](mf-001b-dataset-import-journey.md) with the [dataset and artifact models](mf-002a-dataset-contracts.md). FastAPI owns the wire schema. Use the [OpenAPI document](../../contracts/dataset-import.openapi.json), [generated TypeScript client](../../apps/web/src/api/generated/dataset-import/index.ts), and [response fixtures](../../contracts/fixtures/dataset-import.json) to build the UI. The controller mounts the router when a `DatasetImportService` is supplied. Issue [#9](https://github.com/AndrewKaranu/ModelForgeV2/issues/9) delivers the actual parsing, staging, idempotency, and persistence.

## Import, review, save, and reopen

All paths below are relative to `/api/datasets`.

| Purpose | Request | Response |
|---|---|---|
| Stage and validate | `POST /imports`, multipart `file` plus optional `format_hint` | `202` with `import_id` and `state: validating`. Omit the hint or use `auto` to detect the format. Use `messages_jsonl` or `alpaca_jsonl` to retry with an explicit format. |
| Show validation state | `GET /imports/{import_id}` | `200` with `validating`, `ready`, or `failed`. `ready` has authoritative counts, detected format and source, and an expiry timestamp. `failed` has a file-level error code and message. |
| Preview rows | `GET /imports/{import_id}/rows` | `200` with a page of accepted and rejected rows. Use `status=all`, `accepted`, or `rejected`. Rejected entries include source line numbers and issues. |
| Download row errors | `GET /imports/{import_id}/rejections` | `200` with an `application/x-ndjson` attachment of rejected rows. An import with zero rejections has an empty report. |
| Save the reviewed import | `POST /imports/{import_id}/publish` | `201` with the committed dataset manifest. Send `name`, an explicit `allow_excluded_rows: true` when needed, and a required `Idempotency-Key` header. |
| Return to Data | `GET` on `/api/datasets` | `200` with a page of saved datasets and each latest version ID. |
| Reopen a pinned version | `GET /{dataset_id}/versions/{version_id}` and `GET /{dataset_id}/versions/{version_id}/rows` | `200` with the exact committed manifest and its accepted rows. These routes continue to work after the staged import expires. |
| Review excluded rows after reopening | `GET /{dataset_id}/versions/{version_id}/rejections` | `200` with the committed JSONL rejection report, or an empty attachment if no rows were rejected. The report belongs to the version and remains available after staging expires. |

During `validating`, show the loading state and poll the status route. `ready` means validation completed and the row set is fixed, even if no rows were accepted. Preview results use source order and paging defaults to `offset=0` and `limit=50` with a maximum limit of 100. Continue at `next_offset` for the same filter. `null` means the last page. Replacing the file or changing its format starts a new import. Stop polling the old import so a late result cannot replace the current preview. A service must finish staging the upload bytes before returning `202` because FastAPI closes the request file.

For a mixed import, show accepted and excluded counts before enabling **Save N valid rows**. The server checks the acknowledgement against the reviewed result for that import ID. The client sends the name and acknowledgement, and the service publishes from the frozen staged rows. A repeat of the same publish request and key returns the original committed version. A reused key with different inputs is a conflict. Reuse the key after a timeout or retryable save failure. Create a new key after changing the name or acknowledgement. The storage implementation must check a successful replay before applying staged import expiry.

## Error handling

Normalize errors from known routes to `{ "code": "...", "message": "..." }`. Use `code` for UI decisions and `message` for display. A fetch failure or unexpected response still needs the generic network or server error state.

| Signal | UI behavior |
|---|---|
| `400` or `422` `invalid_request`, `413` `payload_too_large` | Show the upload or request error. Let the user correct the file or request. |
| `200` status `failed` with `empty_file`, `unsupported_format`, `ambiguous_format`, `mixed_format`, `file_unreadable`, or `validation_failed` | Keep the selected file and show the file-level problem. An ambiguous format can be retried with an explicit selection. |
| `200` preview row with status `rejected` | Show the source line and row-level validation codes. Leave the rest of the import available. |
| `404` `import_not_found` or `410` `import_expired` | Start a new import. An expired preview should never save different rows in place. |
| `409` `import_not_ready`, `exclusion_confirmation_required`, `import_already_published`, or `idempotency_conflict` | Poll pending imports, ask for explicit exclusion, or resolve the conflicting save attempt as appropriate. |
| `422` `no_valid_rows` | Keep the rejection report available and leave saving disabled. |
| `503` `save_failed` | Retain the reviewed rows and name. Retry with the same key and inputs. |
| `404` `dataset_version_not_found` | Show a version load error and keep the version ID visible. |

## Frontend consumer review

Use the fixtures to walk through `validating` → `ready` with five rows → rejected rows and report → `save_failed` → successful retry → reopen the exact version. Check the separate `failed` example too. Confirm every screen can decide what to show using typed states, codes, IDs, and counts. Flag fields you need to infer from display text, or cases where the client cannot tell whether it should retry, re-upload, or navigate to the saved version.

The generated client exposes one function per operation and accepts a browser `File` for upload. Pass `parseAs: 'text'` to `downloadImportRejections` or `downloadDatasetVersionRejections` for the JSONL attachment. The preview treats uploaded strings and tool definitions as source data.

Regenerate the schema and TypeScript client from the repository root after changing the Python contract:

```sh
uv run --locked python scripts/export_dataset_import_openapi.py
npm --prefix tools/api-codegen ci
npm --prefix tools/api-codegen run generate
```

CI checks generation drift. The generator runs with its own pinned TypeScript version and the app's type checker verifies the output.
