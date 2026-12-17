# Import conversational data with column mapping

This local-file slice of [#53](https://github.com/AndrewKaranu/ModelForgeV2/issues/53) shares the existing preview, rejection report, confirmation, storage and split flow. No training, external provider, account or download is needed.

1. In **Import dataset**, choose a UTF-8 CSV or TSV with headers, a JSON array of objects, or JSON Lines. The controller looks at file contents, not the extension. Original Messages and Alpaca JSONL keep their existing validator. Choose **Map columns** to override JSONL detection.
2. Check the suggested columns. For example, use Dolly's **instruction** as the prompt, **context** as the optional context and **response** as the reply. Unmapped category information stays in the original file. Choose **Conversation list** for role/content or ShareGPT human/gpt from/value turns. A tools field on conversation rows is preserved.
3. Select **Validate file**. Inspect invalid rows; missing answers aren't generated. Changing the mapping clears the review. Excluding rejected rows requires confirmation. Save and reopen the dataset to see its exact mapping. CSV/TSV line numbers point to the first physical line of each record; JSON array numbers are 1-based positions.
4. The workbench sends the selected file to the local controller for inspection, then again for validation. The first request only returns field names from up to 100 records. Validation re-reads the entire file, preserves the original bytes, and stores normalized conversation rows separately. A pending review resumes after a controller restart.

## Scope and limits

- Up to 64 MiB per upload. JSON arrays are parsed in memory and limited to 8 MiB; use JSONL for larger sets. CSV/TSV use the Python CSV parser's field-size limit. Up to 128 distinct top-level column names of 256 printable characters each are shown. Multi-line quoted CSV cells are supported.
- Required prompt and response fields must be non-blank text; context and system text may be absent. A single plain-text field, arbitrary nested records, binary media, spreadsheets, Parquet and direct Hub transfer are outside this slice. A valid conversation is not a guarantee that a given model template supports it.
- POST /api/datasets/imports/inspect takes a multipart file. POST /api/datasets/imports accepts that file and an optional mapping JSON string, e.g. {"container":"csv","prompt":"question","response":"answer"}. Mapping is mutually exclusive with an explicit native format. A serialized plan occupies the existing staging hint field; no database migration is needed.
- Mapped imports and their splits use manifest schema 3. Native imports and splits retain schemas 1 and 2 with unchanged checksums. Use a separate data directory for this branch. Older controllers cannot read new mapped manifests; before a downgrade, switch back to the original directory rather than editing the database.
