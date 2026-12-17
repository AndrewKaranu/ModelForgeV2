# Import a public Kaggle dataset file

This option uses the same column mapping, validation, and saved dataset versions as local and Hugging Face imports.

1. Open **Import dataset** and select **Kaggle**.
2. Paste a public dataset URL or enter its `owner/dataset` ID.
3. Enter the positive version number and exact relative file path from that version. Select **Inspect Kaggle file**.
4. Review the detected columns, set the required prompts/answers or conversation list, and validate. If there are rejected rows, acknowledge their exclusion before saving.

ModelForge requests only the specified file, then records its dataset ID, version, path, byte hash, and mapping. The app never signs into Kaggle, runs dataset code, extracts archives, or imports a directory. This first version accepts public UTF-8 CSV, TSV, JSONL, NDJSON or JSON files up to 16 MiB; JSON arrays have the local 8 MiB parser limit. Private datasets, competition files, and uploads to Kaggle are not supported. Kaggle sometimes returns a ZIP even for one requested file. When that happens, download it from Kaggle and use local import with the uncompressed data file; ModelForge will not extract it. If public access fails or a format is unsupported, download or convert the file and use local import.

The adapter uses the [version and file selection supported by KaggleHub](https://github.com/Kaggle/kagglehub#download-dataset). Browser acceptance runs against the real local controller with only the public download replaced by a small fixture; unit tests cover the anonymous transport and size, format and redirect limits.

A separate manual smoke check used the production anonymous adapter with the public dataset `bricevergnou/spotify-recommendation`, version `1`, exact path `data.csv`. Kaggle accepted the pinned JSON RPC and returned a 302 redirect; the allowlisted storage host returned 14,374 CSV bytes. No credentials were sent and no raw payload was retained. This is evidence for that source and request shape, not a network dependency of CI.
