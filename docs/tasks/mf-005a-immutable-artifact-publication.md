# MF-005a Immutable artifact publication

Status is in review. Codex owns implementation. Independent review is pending. The task depends on the [dataset and artifact contracts](mf-002a-dataset-contracts.md). [Issue #7](https://github.com/AndrewKaranu/ModelForgeV2/issues/7)

## Storage and publication

Use a private local storage directory on a filesystem that supports hard links. `ArtifactStore.put(stream, expected=ref)` copies the bytes from the stream's current position into a temporary file. It flushes the file, checks the SHA-256 and size, and installs the object under its digest. An existing digest can be reused if the stored bytes match. `ArtifactStore.open(ref)` verifies the bytes and returns a binary stream at offset zero.

`DatasetStore.publish(manifest)` verifies all referenced artifacts. It checks the accepted and rejected JSONL against the row contracts, source IDs, and counts. In a SQLite write transaction it checks that the dataset's current version is the requested parent, the version number advances by one, and the version ID is unused for that dataset. It stores the manifest bytes and inserts their pointer in the index. The version becomes visible when the transaction commits. Dataset and version IDs are database keys, while only validated digests enter artifact paths.

Resolve a dataset through `get_latest_ref(dataset_id)` or an exact version through `get_version_ref(dataset_id, version_id)`. Use `read_manifest(ref)` to verify and decode the manifest and `artifacts.open(ref)` for an exact byte stream. Later versions append pointers, so an experiment can keep using the same manifest and shard references.

An interrupted write can leave temporary files or complete objects that were never referenced by a version. The coordinator can call `discard_abandoned_staging()` at exclusive startup before accepting artifact writes. Complete objects are retained because another dataset or job can share them. Dataset readers use the committed index to discover versions.

## Implementation handoff

The storage index uses Python's SQLite driver and WAL mode. MF-005b adds the importer, application schema migrations, and publish receipts. Record a successful receipt in the same transaction as the version pointer so the API can recover a committed version after a lost response. MF-006a can use the artifact store for job outputs and apply its own publication and fencing rules. [MF-005b issue](https://github.com/AndrewKaranu/ModelForgeV2/issues/9) · [MF-006a issue](https://github.com/AndrewKaranu/ModelForgeV2/issues/12)

Run `uv run --locked python -m unittest discover -s tests -v`. The storage tests use the five-row import fixture and cover checksum and size mismatches, rollback after file and SQL failures, process exit between insert and commit, conflicting publishers, and byte-for-byte reads of earlier versions after an edit. GPU verification does not apply to this storage task.
