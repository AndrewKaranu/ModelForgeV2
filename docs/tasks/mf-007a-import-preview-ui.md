# MF-007a Dataset import and preview

Andrew and Codex built this first pass for [issue #8](https://github.com/AndrewKaranu/ModelForgeV2/issues/8). It follows the [dataset import journey](mf-001b-dataset-import-journey.md) and uses the [dataset import API contract](mf-002b-dataset-import-api.md).

For the current workbench and browser checks, use the [live import walkthrough](mf-007b-live-dataset-api.md). The fixture walkthrough below describes MF-007a as shipped.

## Walkthrough

Start the web app from the repository root with `npm --prefix apps/web run dev` and open `http://127.0.0.1:5173`. The UI displays **Fixture mode** on each screen. Saves are sample snapshots in the current browser and origin. The local controller is optional for the walkthrough.

1. Open **Import dataset**, choose **Messages JSONL**, and click **Validate file**. The review shows five total rows, two valid rows, and three invalid rows. Open line 2 to see the ordered user, assistant, tool result, and assistant messages. The tool call and result both show `call_order_1`.
2. Choose **Invalid**. Open line 4 to see the issue path `messages[2].tool_call_id`. **Download errors** exports the three rejected rows as JSONL.
3. Name the dataset `Returns`, check **Exclude 3 invalid rows**, and click **Save 2 valid rows**. Refresh the saved version and reopen it from **Datasets**. It shows two rows saved and three excluded at import.
4. Repeat with **Alpaca JSONL**. The first row maps its instruction and context to a user message and its output to an assistant message. The third row has a blank output. The review shows two valid rows and one invalid row.

To walk through a failed save, open `http://127.0.0.1:5173/?fixture=save-failure#/data/import` and import either sample. The first save returns the contract's `503` fixture. The name, exclusion choice, and row preview stay in place. **Retry save** uses the same attempt key and opens the saved version.

## Implementation handoff

The generated client runs against a fixture transport. **Choose sample file** accepts a local copy of either bundled JSONL sample. MF-007b will replace the fixture transport with the controller after MF-005b implements parsing, staging, and durable publication.

Run `npm --prefix apps/web run typecheck`, `npm --prefix apps/web test`, and `npm --prefix apps/web run build`. The fixture transport test covers validation, paging, reports, retry, typed already-published recovery, a fresh client reopening the same version, both input shapes, and an unsupported file.
