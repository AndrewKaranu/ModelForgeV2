# Public Hugging Face dataset import (#53)

From **Datasets → Import dataset**, select **Hugging Face**, enter a public, ungated Hub dataset ID, then choose **Find dataset**. This resolves the requested revision (default: main) to a commit. Select one of:

- **Dataset Viewer sample:** choose a configuration and split and enter a zero-based starting row and a count between 1 and 100. The viewer has no arbitrary revision selector; ModelForge accepts a sample only if the viewer reports the same commit as the Hub metadata. If they disagree, choose a supported original file or wait for the viewer. The Viewer must confirm it sampled a complete split, and incomplete cells cannot be imported. For a partial or incomplete response, choose a supported original file instead.
- **Original file:** choose a supported original CSV, TSV, JSON, JSONL, or NDJSON file from that commit. If the file list is truncated, enter its exact repository-relative path. Original JSONL/NDJSON files stream to private disk staging on the ModelForge host: up to 512 MiB per file and 1 MiB per physical line (including its newline). CSV, TSV and JSON retain their 16 MiB download limit; JSON arrays retain their 8 MiB parser limit. Generated or original Parquet is not downloaded here; use a viewer sample or convert it to a supported local file.

**Fetch for review** stores a snapshot in ModelForge, not on Hugging Face. Map columns or review native messages, validate, and explicitly acknowledge any rejected rows before saving. The version records the commit, file path or fetched row range, content hash, and mapping. An original file preserves its exact bytes, while a viewer response is stored as JSONL of the selected row objects. Row numbers in the latter are one-based within the sample; the version also records the zero-based dataset offset.

The downloader makes anonymous, bounded HTTPS GETs only to the Hub, Dataset Viewer, and allowlisted first-party file delivery hosts. It does not read local Hugging Face tokens, accept arbitrary download URLs, fetch embedded assets, execute repository code, or upload anything. Review the source license and any sensitive content before using a dataset. Private/gated sources, full multi-shard import, direct Parquet, and publishing back to the Hub are not included.

Hosted-source staging is durable across controller restarts. Existing local dataset manifest hashes and schemas remain unchanged. This raises the dataset SQLite index to schema 3; use a separate test data directory when switching back to an older checkout. Hosted manifests use schema 4, including derivative splits.

References: [Dataset Viewer row slices](https://huggingface.co/docs/dataset-viewer/en/rows), [Hub revision-pinned file downloads](https://huggingface.co/docs/huggingface_hub/en/package_reference/file_download).

Keep the import page open until **Fetch for review** finishes. Allow space for the transfer, an immutable copy, and validation output. Incomplete transfers are not resumable; retry them rather than training from partial data. A completed transfer is a local snapshot, not a live dependency on the provider during training.
