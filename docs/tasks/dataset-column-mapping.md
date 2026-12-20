# Import conversational data with column mapping

This local-file slice of [#53](https://github.com/AndrewKaranu/ModelForgeV2/issues/53) shares the existing preview, rejection report, confirmation, storage and split flow. No training, external provider, account or download is needed.

1. In **Import dataset**, choose a UTF-8 CSV or TSV with headers, a JSON array of objects, or JSON Lines. The controller detects the format from the contents. For one-column tables or ambiguous delimiters, name the file .csv or .tsv. Original Messages and Alpaca JSONL keep their existing validator. Choose **Map columns** to override JSONL detection.
2. Check the suggested columns. For example, use Dolly's **instruction** as the prompt, **context** as the optional context and **response** as the reply. Unmapped category information stays in the original file. Choose **Conversation list** for role/content or ShareGPT human/gpt from/value turns. A populated tools field on conversation rows is preserved. Null, empty, or whitespace-only tools cells mean no tools.
3. Select **Validate file**. Inspect invalid rows; missing answers aren't generated. Changing the mapping clears the review. Excluding rejected rows requires confirmation. Save and reopen the dataset to see its exact mapping. CSV/TSV line numbers point to the first physical line of each record; JSON array numbers are 1-based positions; rejected array rows retain the original text of the item.
4. The workbench sends the selected file to the local controller for inspection, then again for validation. Inspection returns the table header or field names from up to 100 JSON records; it is not a full-file validity check. Validation re-reads the entire file, rejects broken array syntax even after that window, preserves the original bytes, and stores normalized conversation rows separately. A pending review resumes after a controller restart.

## Scope and limits

- Up to 64 MiB per upload. JSON arrays are parsed in memory and limited to 8 MiB; use JSONL for larger sets. CSV/TSV use the Python CSV parser's field-size limit. Up to 128 distinct top-level column names of 256 printable characters each are shown. Multi-line quoted CSV/TSV cells and headers are supported. Add at least one data row below the header before importing.
- Required prompt and response fields must be non-blank text; context and system text may be absent. A single plain-text field, arbitrary nested records, binary media, spreadsheets, Parquet and direct Hub transfer are outside this slice. A valid conversation is not a guarantee that a given model template supports it.
- POST /api/datasets/imports/inspect takes a multipart file. POST /api/datasets/imports accepts that file and an optional mapping JSON string, e.g. {"container":"csv","prompt":"question","response":"answer"}. Mapping is mutually exclusive with an explicit native format. A serialized plan occupies the existing staging hint field; no database migration is needed.
- Mapped imports and their splits use manifest schema 3. Native imports and splits retain schemas 1 and 2 with unchanged checksums. Use a separate data directory for this branch. Older controllers cannot read new mapped manifests; before a downgrade, switch back to the original directory rather than editing the database.

### A large JSONL already on the training machine

Do not upload the file through the dashboard or split it into unrelated datasets. In a terminal
on the machine **running the ModelForge controller**, run:

```sh
modelforge dataset stage /path/to/data.jsonl --prompt problem --response solution
```

Omit the mapping for native Messages or Alpaca records. Use `--messages` for a differently
named message-array field. Supply the same `--data-dir` as the running controller if customized.
Then choose **Import dataset → On the training machine (large JSONL)**, paste the returned
review ID and select **Open staged review**. Inspect accepted/rejected rows, confirm any
exclusions, and save a single immutable version. Original bytes and the mapping are retained.
The browser never submits a host path, including when viewing the dashboard over a tailnet.

The copy streams line by line, reports bytes processed, and refuses growing or changed files.
The host path accepts real regular `.jsonl` or `.ndjson` files, up to 2 GiB, with at most
1 million physical lines and 1 MiB per line. Bounded browser uploads are unchanged. The CLI
checks available scratch space; a conservative allowance for 250 MiB is roughly 1.25 GiB free
plus per-row overhead. The source and normalized content remain on disk in the controller's
private data directory. Ctrl+C during copying cancels before a review is registered. After a hard
kill the next host import cleans the abandoned partial. If the app restarts after staging, reopen
the same ID within 24 hours. Closing the tab does not cancel server validation or publish a
dataset. This verifies disk-backed import, not the memory requirements of training a model.

Acceptance test: after installing the locked development dependencies and building the workbench,
run `MF_LARGE_DATASET_ACCEPTANCE=1 node --test apps/web/e2e/host-dataset.mjs` to exercise
250 MiB through the real controller, host CLI, and browser. Default CI uses a smaller fixture.
