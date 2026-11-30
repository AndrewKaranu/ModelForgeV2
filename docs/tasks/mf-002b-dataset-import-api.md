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
| Use a version for training | `GET /{dataset_id}/versions/{version_id}/ref` | `200` with the version's `DatasetVersionRef`. See [Choose a version for training](#choose-a-version-for-training). |
| Review excluded rows after reopening | `GET /{dataset_id}/versions/{version_id}/rejections` | `200` with the committed JSONL rejection report, or an empty attachment if no rows were rejected. The report belongs to the version and remains available after staging expires. |

During `validating`, show the loading state and poll the status route. `ready` means validation completed and the row set is fixed, even if no rows were accepted. Preview results use source order and paging defaults to `offset=0` and `limit=50` with a maximum limit of 100. Continue at `next_offset` for the same filter. `null` means the last page. Replacing the file or changing its format starts a new import. Stop polling the old import so a late result cannot replace the current preview. A service must finish staging the upload bytes before returning `202` because FastAPI closes the request file.

For a mixed import, show accepted and excluded counts before enabling **Save N valid rows**. The server checks the acknowledgement against the reviewed result for that import ID. The client sends the name and acknowledgement, and the service publishes from the frozen staged rows. Reuse the key and inputs after a timeout or retryable save failure. Create a new key when submitting changed inputs.

The persistence implementation checks prior publish attempts before applying staging expiry. For an authorized request, replay the original `201` manifest when the key and inputs match. Return `409 idempotency_conflict` when the key was used with different inputs. If the key is fresh and the import already has a committed version, return `409 import_already_published` with the original `dataset_id` and `version_id`. Preserve the successful attempt and its import-to-version mapping when staged rows expire so both recovery paths still work.

## Choose a version for training

A training request to `POST /api/runs` needs a `DatasetVersionRef` for each dataset. It contains `dataset_id`, `version_id`, and `manifest`, which has the SHA-256 and size of the stored manifest. Get it from the `/ref` route and use it unchanged as `train_dataset` or `validation_dataset`. It has the same schema in the dataset and run APIs.

Don't hash a manifest response to make the reference. The checksum covers the exact stored bytes, and the response can be formatted differently. A manifest can't contain its own checksum, so the reference has its own route.

- **After saving:** use the IDs from the publish response, or from `import_already_published`.
- **For a saved dataset:** use `dataset_id` and `latest_version_id` from the dataset list.
- **For an older version:** start with the latest manifest and follow each `parent_version_id` until it's `null`. There's no route that lists a dataset's versions. Each import creates a new dataset, so imported datasets have one version.

A version's reference never changes, and this route doesn't read the manifest. The training request checks that the version is saved and that the recipe supports its rows.

## Error handling

Errors from known routes include `code` for UI decisions and `message` for display. Additional recovery fields are documented below. A fetch failure or unexpected response still needs the generic network or server error state.

| Signal | UI behavior |
|---|---|
| `400` or `422` `invalid_request`, `413` `payload_too_large` | Show the upload or request error. Let the user correct the file or request. |
| `200` status `failed` with `empty_file`, `unsupported_format`, `ambiguous_format`, `mixed_format`, `file_unreadable`, or `validation_failed` | Keep the selected file and show the file-level problem. An ambiguous format can be retried with an explicit selection. |
| `200` preview row with status `rejected` | Show the source line and row-level issues. When `field_path` has entries, use its field names and zero-based indices to locate the source value. |
| `404` `import_not_found` or `410` `import_expired` | Start a new import if no save was attempted. If a save might have succeeded, recover it with the publish route first. |
| `409` `import_not_ready` | Keep polling until validation finishes. |
| `409` `exclusion_confirmation_required` | Ask the user to confirm the excluded count, then submit the acknowledgement with a new key. |
| `409` `import_already_published` | Open the exact saved version using the error's `dataset_id` and `version_id`. |
| `409` `idempotency_conflict` | Show the error. Retry the original inputs with that key if they are still available. Use a new key only when the user intentionally submits changed inputs. |
| `422` `no_valid_rows` | Keep the rejection report available and leave saving disabled. |
| Upload returns `503` `save_failed` | Keep the selected file and retry the upload after checking local storage. |
| `503` `save_failed` | Retain the reviewed rows and name. Retry with the same key and inputs. |
| `404` `dataset_version_not_found` | Show a version load error and keep the version ID visible. |

## Frontend consumer review

Use the fixtures to walk through `validating` → `ready` with five rows → rejected rows and report → `save_failed` → successful retry → reopen the exact version. Then simulate losing the original save response and key. Submit with a fresh key and use the `alreadyPublished` fixture to reopen the same version, even after staging expires. Check the separate `failed` and `idempotencyConflict` examples too. Confirm every screen can decide what to show using typed states, codes, IDs, and counts.

The generated client exposes one function per operation and accepts a browser `File` for upload. The generated download operations return a `Blob` suitable for saving the attachment. To read report text in the UI, use `readImportRejections` or `readDatasetVersionRejections` from the [browser API module](../../apps/web/src/api/dataset-import.ts). Each non-empty line represents a `RejectedRow`, as shown in the [sample report](../../contracts/fixtures/rejected-rows.jsonl). Treat uploaded strings and tool definitions as source data.

Regenerate the schema and TypeScript client from the repository root after changing the Python contract:

```sh
uv run --locked python scripts/export_dataset_import_openapi.py
npm --prefix tools/api-codegen ci
npm --prefix tools/api-codegen run generate
```

CI checks generation drift. The generator runs with its own pinned TypeScript version and the app's type checker verifies the output.
