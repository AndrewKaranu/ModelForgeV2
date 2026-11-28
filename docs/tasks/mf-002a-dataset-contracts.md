# MF-002a Dataset and artifact contracts

The models in `modelforge.dataset_contracts` define version 1 of the data shared by the importer, storage, and training. The examples come from the [dataset import journey](mf-001b-dataset-import-journey.md). Import and preview endpoints belong to [MF-002b](https://github.com/AndrewKaranu/ModelForgeV2/issues/5), and writing and verifying artifacts belongs to [MF-005a](https://github.com/AndrewKaranu/ModelForgeV2/issues/7).

| Model | Purpose |
|---|---|
| `ConversationRow` | A stable row ID and an ordered sequence of system, user, assistant, and tool messages. Tool calls carry their original IDs and structured arguments. A result references a preceding call ID in the same row. |
| `DatasetSource` and `SourceRow` | A source ID, filename, input format, and reference to the original bytes. Each row records its source ID and one-based physical line number. This lets consumers recover original Alpaca fields and any extra input fields. |
| `ValidationIssue` and `RejectedRow` | A stable error code, a display message, and an optional field path. A rejected row carries its source location and can include the original line, including malformed JSON. |
| `ArtifactRef` | SHA-256 and size in bytes for an exact payload. `ArtifactRef.from_bytes()` computes both. Consumers compare both values when verifying artifact bytes. |
| `DatasetManifest` | The immutable description of one version. It records its dataset and version IDs, parent, name, timestamp, sources, ordered accepted-row shards, validation counts, and rejection report reference when applicable. |

## Serialization and validation

Use JSON with `model_validate_json()` and `model_dump_json()` at artifact boundaries. For the first importer, each accepted shard is UTF-8 JSONL of `ConversationRow` objects in row order. The separate rejection report is JSONL of `RejectedRow` objects. Artifacts hash the bytes as exported, including whitespace and final newlines. An import source artifact keeps the uploaded bytes, so normalizing an Alpaca row does not erase its original `instruction` and `input` fields.

A conversation needs a user message and an assistant action. An assistant action can be text or a tool call. The row contract rejects repeated call IDs and tool results without a preceding, unresolved call. A row may end with a tool call when the call itself is the intended training target. Model selection and chat templates determine whether a valid row is usable for a particular training job.

The manifest checks that accepted and rejected counts add up, shard counts match accepted rows, and there is a report when rows were rejected. A saved version needs at least one accepted row. Version 1 has no parent. Later versions identify a parent, and storage must verify parent ownership and reject stale updates. The manifest is frozen in Python, including its nested references and ordered collections. Storage must still verify the referenced bytes and publish the manifest without overwriting an existing version. It also verifies that row source IDs resolve against the manifest's sources.

MF-002b should translate arbitrary parser and schema errors into these domain codes and provide file-level errors separately. Only the display message is intended for UI copy. Consumers can branch on error codes and field paths. Raw source and rejected-row artifacts can contain user data and should stay under the same access rules as the dataset.
