# MF-001b Dataset import journey

Product sketch for [issue #3](https://github.com/AndrewKaranu/ModelForgeV2/issues/3). This describes what the user sees and what must survive saving. [MF-002a](https://github.com/AndrewKaranu/ModelForgeV2/issues/4) defines the stored data contracts, and [MF-002b](https://github.com/AndrewKaranu/ModelForgeV2/issues/5) defines the API.

The first demo should let someone bring in a local dataset, see exactly what will be saved, and reopen that version after restarting ModelForge. It must work without a model provider, API key, or GPU.

## The flow

```mermaid
flowchart LR
    A[Data] --> B[Choose file]
    B --> C[Validate and preview]
    C --> D[Review rows]
    D --> E[Save dataset]
    E --> F[Open saved version]
    D -->|Replace file| B
    E -->|Save failed| D
```

| Screen | What the user sees | What the user can do |
|---|---|---|
| **Data** | A list of datasets, or an empty state with **Import dataset**. | Start an import. Later, select a saved dataset and choose a version. |
| **Choose file** | A file picker and supported formats. The filename suggests a dataset name that can be edited. | Pick a local JSONL file to start validation, or change the selection. |
| **Validate and preview** | Validation progress. Show preliminary counts as such until the whole file has been checked. Once complete, show total, valid, and invalid row counts. | Inspect the preview as it becomes available. Save becomes available after full validation. |
| **Review rows** | Filters for all, valid, and invalid rows, with source line numbers. Expand a row to see ordered messages, tool calls and results, or a validation reason. | Review valid rows, export a report of invalid rows, or choose a corrected file and run validation again. |
| **Save dataset** | The dataset name, exactly how many rows will be saved, and how many will be excluded. | For a mixed file, explicitly choose **Save 2 valid rows**. An all-valid file uses **Save dataset**. |
| **Dataset detail** | A saved confirmation and the immutable version, with its source filename, row counts, import summary, and preview. | Return to Data, then reopen the same version after refreshing or restarting ModelForge. |

## Supported formats for the first demo

Support **messages JSONL and legacy Alpaca JSONL** in the first demo. JSONL is the file format, with one record per line. Messages and Alpaca are row shapes. Give them separate import paths that converge on one conversation representation. This lets the demo cover both a new tool-aware dataset and an existing ModelForge export.

| Priority | Input | What it adds |
|---|---|---|
| First demo | **Messages JSONL**, one `messages` array per row with optional `tools` | Explicit roles, ordered turns, and structured tool calls and results. This is close to the conversational inputs described by TRL. |
| First demo | **Alpaca JSONL**, `instruction`, optional `input`, and `output` | Import the format both ModelForge versions actually saved. Preview how the instruction and optional context become a user turn and the output becomes the assistant response. Preserve the original fields so they remain distinguishable. |
| Next compatibility work | **ShareGPT**, `conversations` with `from` and `value`, plus JSON array files | ShareGPT adds compatibility with existing multi-turn datasets and authoring tools by mapping known role aliases. A JSON array is another way to package the same rows. Support it without introducing a second stored schema. |
| Later | **CSV or TSV with field mapping**, plus **Hugging Face Hub and Parquet** | Columns work for flat examples with a mapping preview. The Hub adds a dataset source, and Parquet adds an efficient tabular transport. Each can feed the same normalization and review flow. |
| Separate dataset workflows | **Preference pairs**, raw text corpora, and agent trajectories | Keep each type's meaning. Use separate contracts for paired responses, continued pretraining, and executable trajectories. |

For the first demo, detect the row shape from recognizable keys and show the choice before saving. If the shape is ambiguous, let the user select a supported format and revalidate. Show an actionable message for unsupported or mixed schemas. Preserve extra fields or report how they are handled. Record original line numbers for JSONL so errors stay easy to find.

Keep the stored conversation independent of an inference API and the base model. One API export may encode tool arguments as a JSON string, while a training template expects an object. Preserve linkage and original source data and convert at the appropriate adapter. Apply the selected tokenizer's chat template at training time, then check which roles and tool events it supports. An imported row can be valid while a specific model recipe cannot use it. [TRL dataset formats](https://huggingface.co/docs/trl/dataset_formats) · [Transformers chat templates](https://huggingface.co/docs/transformers/chat_templating).

The format priorities come from [ModelForge's legacy parity inventory](../parity.md), [Unsloth's dataset guide](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/datasets-guide), [LlamaFactory's adapters](https://llamafactory.readthedocs.io/en/latest/getting_started/data_preparation.html), and the [Hugging Face dataset loading guide](https://huggingface.co/docs/datasets/loading).

## Example walkthrough

Use the [mixed conversation fixture](fixtures/mf-001b-mixed-conversations.jsonl). It contains five source records. The sample data is fictional.

| Source line | Expected result | Preview or recovery |
|---|---|---|
| 1 | Valid multi-turn conversation | Show four user and assistant messages in order. |
| 2 | Valid conversation with a tool call | Show the tool name and arguments, its matching result, and the final assistant reply. Preserve the call/result ID. |
| 3 | Invalid conversation | Explain that the row has a user message and needs an assistant response. |
| 4 | Invalid tool history | Identify the result ID that fails to match a preceding tool call. |
| 5 | Invalid JSON | Show the source line and that the record could not be parsed. Keep the two valid rows available for review. |

After selecting the file, the user sees **5 rows · 2 valid · 3 invalid**. The invalid filter surfaces lines 3 through 5. The review page explains that these rows will be excluded and offers an error report with source line, reason, and original row text where available. The user decides whether to fix the source file or proceed with the valid rows. The original file stays intact either way.

Choosing **Save 2 valid rows** creates `v1` and opens it. Its summary shows **2 rows saved · 3 excluded at import**. The stored training data contains only lines 1 and 2. The import summary records why rows were excluded.

Use the [Alpaca fixture](fixtures/mf-001b-legacy-alpaca.jsonl) for the legacy path. The first row supplies context, and the second has an empty optional input. The third is rejected for missing an answer. Preview both valid conversions and preserve the original instruction and input fields in the import record.

## Failure and recovery states

| Situation | Expected behavior |
|---|---|
| No file selected | Show supported formats and a file picker. |
| Empty file | Explain that the file has no records and offer to choose another. |
| File cannot be read or has an unsupported format | Show the filename and an actionable file-level error. The user can replace the file. |
| Validation is in progress | Keep the selected name and file visible. The user can see that validation is still running. |
| Zero valid rows | Keep the error report available. Saving requires at least one valid row. |
| Save fails | Keep the reviewed results, name, and counts visible. Show the save failure and allow retry. A failed save never shows a new version in Data. |
| Refresh or restart after a successful save | Data lists the saved dataset. Reopen the same version and verify the same rows, message order, and tool linkage. |
| A saved version cannot be loaded | Show a load error and retry action. The version link and displayed identifier remain available. |

## Handoff to contracts and UI

- Keep file errors, row errors, and save failures distinguishable. Include stable source line numbers in the review and import summary.
- Keep ordered messages, tool definitions, and linked calls and results intact through preview and reopen. Preserve or explicitly report additional source fields. Treat sample JSON as illustrative until MF-002a lands.
- Confirm the preview and save refer to the same reviewed data. A retry after a failed or uncertain response must avoid creating duplicate versions.
- The first slice supports one file at a time. In-place row editing, automatic repair, synthetic generation, train and validation splits, and training launch are separate work.

The demo passes when someone can import the mixed conversation fixture in the browser, explain the three errors, explicitly save the two valid rows, restart the controller, and reopen the same version without editing code. The Alpaca path passes when the preview shows both conversions, flags the blank answer, and reopens a version with exactly the two accepted rows.
