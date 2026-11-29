# MF-007b Live dataset imports

The Data workbench sends requests to the local controller through the generated dataset client. Vite forwards same-origin requests during development. A production build can be served directly by the controller. [Issue #10](https://github.com/AndrewKaranu/ModelForgeV2/issues/10) · [Development setup](../development.md)

## Browser walkthrough

1. Open **Import dataset**, choose a local Messages JSONL or Alpaca JSONL file, and click **Validate file**. The [five-row conversation sample](fixtures/mf-001b-mixed-conversations.jsonl) gives two valid rows and three invalid rows.
2. Switch to **Invalid** and expand line 4 to see the failed tool linkage. **Download errors** exports lines 3 through 5 as JSONL. Line 2 in the valid view shows the linked tool call and result.
3. Name the dataset, confirm **Exclude 3 invalid rows**, and click **Save 2 valid rows**. The saved page includes a URL pinned to that version.
4. Stop and restart the controller using the same `MODELFORGE_DATA_DIR`. Reopen the pinned URL or the dataset from **Datasets**. Check that the two saved rows, their message order, and the rejection report match.

If a status request is interrupted, **Retry status** continues polling the same staged import. If the save response is interrupted, **Retry save** reuses the same request and key. After a refresh in the same tab, return to **Import dataset** and use **Recover save**. The tab temporarily keeps the attempt ID, selected name, and exclusion acknowledgement in session storage. The controller stores the source data, review, and saved versions.

If the review expired or is missing, validate the file again. If recovery reports an idempotency conflict, use **Start new import**. The dataset list shows the latest version ID alongside each name so you can distinguish datasets that share a name.

The browser acceptance test runs against a temporary storage directory. It drives the production UI in Chromium, restarts the real controller, opens the same version from a new browser context, and drops a successful save response to test recovery after a reload. [Test commands](../development.md#cpu-verification)
