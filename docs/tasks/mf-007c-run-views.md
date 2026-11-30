# MF-007c Run and model views

Status: In progress. PR 1 (run list, live status and activity) is in review as [PR 46](https://github.com/AndrewKaranu/ModelForgeV2/pull/46). PRs 2–4 haven't started, and each needs Andrew's approval.

Owner/tool: Claude Code
Reviewer: Codex
Milestone: first complete experiment
Dependencies: MF-006a and MF-006b (both merged)
Issue: [issue 14](https://github.com/AndrewKaranu/ModelForgeV2/issues/14)
Base commit for PR 1: `4c8d417`
Branch for PR 1: `mf-007c-pr1-run-views`

## Outcome

Users can follow a training run in the browser and understand what happened to it. Closing the browser or restarting the controller doesn't lose the run. The page shows the training state, the worker's connection and the browser's connection separately, so losing contact with a worker never looks like failed training.

## Decisions

Andrew decided these on 2026-11-29:

1. **Layout:** show a run's stages and attempts beside tabs.
2. **Starting runs:** include a form, in the last PR.
3. **Owner:** Claude Code builds this instead of Cursor, and Codex reviews it.
4. **Raw training output:** optional. It stays hidden until opened, shows a warning first, and is plain text.
5. **Inspiration:** use ideas from lab.cloud for the flow and later features, but don't copy its branding, artwork, text or exact design.

## PRs

| PR | Work | Status |
|---|---|---|
| 1 | Run list, live updates, separate statuses, stages, attempts, the current error and activity | In review |
| 2 | Loss chart, settings, checks, checkpoints and the model page | Not approved |
| 3 | Training output, cancel and retry | Not approved |
| 4 | `GET /api/training/options`, the start form, and real-run checks V1–V7 | Not approved. Its GPU session needs separate approval. |

PR 4 can't merge until V1–V7 pass on its final code. Those checks complete issue 14's acceptance criteria.

**PR 1 doesn't include** charts, settings, the full checks report, checkpoint or model pages, output, cancel, retry, starting runs, API changes or GPU work. It adds no dependencies and doesn't change lockfiles, migrations, generated files, the trainer or MF-006b's evidence.

## How PR 1 works

### Pages

| Link | Page |
|---|---|
| `#/runs` | Run list, 50 at a time |
| `#/runs/{run_id}` | Overview of one run |

Run IDs are encoded in links. Unknown tabs, extra path parts, `new`, `.`, `..` and IDs that can't be decoded show "Not found", not another run. Links to later tabs do the same until those tabs exist.

### Separate statuses

| Information | Source |
|---|---|
| Training state | `run.state` |
| Worker connection | `run.worker` |
| Worker exit | `run.worker_active` |
| Browser connection | The last successful request |

None of these can change another. For example, a `running` run with a disconnected worker says **Training**, with "The worker hasn't been heard from" beside it. A cancelled run says **Cancelled**, even while its worker is still stopping. If the controller goes offline, the page keeps the last values and says when they were loaded. CPU test runs have no worker status.

### Stages and attempts

Stages belong to one attempt. An earlier stage is only marked complete if that attempt's events show it finished. **Done** is complete when the saved state is `succeeded`, even if the history hasn't loaded. A failed, interrupted or cancelled attempt marks the stage where it stopped, if its events show which one.

The page follows the current attempt unless the user chooses an older one. An older attempt shows only its own activity, while the header keeps showing the run's current state. Errors from older attempts never appear as the current error.

### Live updates

[`run-data.ts`](../../apps/web/src/runs/run-data.ts) loads the data, separately from React. It uses polling and needs no new API.

- **Timing:** it checks every 2 seconds while a run or its worker is active, or while recovering from a problem. Otherwise, including for a missing run, it checks every 10 seconds, because another tab could retry an ended run. Requests time out after 10 seconds. Coming back online or returning to the tab makes it check sooner. Refreshes never overlap.
- **Events:** pages load in order. Each event must belong to the run and have the next number. Events newer than the loaded run wait for the next refresh. If the history is wrong or was replaced, the page loads everything again. It replaces the old activity only once the new copy is complete.
- **Replaced histories:** restoring a backup can give the same run a different history. The controller adds each event and updates the run's event count, state and update time in one transaction. A retry changes the attempt in the same transaction as its first event. The history was therefore replaced if the count goes down, or if it stays the same but the attempt, state or update time is different. A longer history can't be checked that way, so each request for more events starts with the last known event. If that event is different, the page reloads everything. Until each part reloads, the page says that the old activity, attempts, stages and progress may be out of date.
- **Attempts and checkpoints:** every page reloads after a relevant event, or when the attempt or `worker_active` changes. A failed request is tried again on the next refresh, even without new events. The rest of the page still updates and says which part is out of date.
- **Switching runs:** this cancels the old run's requests. A late response can't change the new page or start another request.
- **Missing runs:** only the `run_not_found` error code clears the page. A plain HTTP 404 doesn't.
- **Run list:** every loaded page is refreshed, and repeated runs are removed. If that fails, the old list stays. **Load more** stays disabled until the last page requested has loaded.

Checkpoints load in PR 1 because later tabs need them, but the page doesn't show them yet. Run data stays in memory only. PR 1 never requests raw training output.

### Safety and accessibility

Names, messages and IDs are plain React text, never HTML. Links use only known routes and encoded IDs. Errors show the controller's typed message or a fixed message, never a raw exception or request body. A dropped connection says the controller can't be reached. A complete response that isn't valid JSON shows a general loading error. The dataset pages use the same messages. The [local request checks and framing protections](../architecture.md#local-request-checks) haven't changed.

Attempts are buttons, tabs are links with `aria-current`, and no status relies only on color. Screen readers hear run state and connection changes, but not every metric. On small screens, stages and attempts appear above the tabs.

## Ideas and sources

I read the lab.cloud and Transformer Lab pages on 2026-11-29. The `pages.dev` docs appear to be an older copy, so their details might be out of date. I haven't used either product. The Primus layout comes from its marketing page.

- **Primus:** [overview](https://lab.cloud/docs/), [FAQ](https://lab.cloud/docs/faq/), [prompt guide](https://lab.cloud/docs/writing-research-prompts/) and [machine learning page](https://lab.cloud/primus/machine-learning/)
- **Transformer Lab:** [jobs and artifacts](https://transformerlab-docs.pages.dev/for-teams/viewing-jobs), [checkpoints](https://transformerlab-docs.pages.dev/for-teams/checkpoints), [tasks](https://transformerlab-docs.pages.dev/for-teams/running-a-task) and [sweeps](https://transformerlab-docs.pages.dev/for-teams/sweeps)
- **Also found by the search:** [RunPod's Transformer Lab guide](https://docs.runpod.io/integrations/transformer-lab.md) and [Hugging Face Trainer recipes](https://huggingface.co/docs/transformers/trainer_recipes)

| Idea | Where it's used |
|---|---|
| Show a project's stages beside its activity (Primus) | PR 1 |
| Stop and ask when a decision is needed (Primus) | PR 1 explains an interruption. PR 3 adds the safe ways to continue. |
| Record how each result was made (Primus) | PR 2 links each model to its run, attempt, settings, runtime and datasets. |
| Keep results with the job that made them (Transformer Lab) | PR 2 |
| Restart from a chosen checkpoint (Transformer Lab), which starts a new job there | PR 3 starts a new attempt **in the same run** |

**Later ideas.** These aren't a priority now, aren't part of MF-007c, and have no issues yet:

- Group datasets, runs and evaluations into projects, with notes and decisions.
- Copy a run's settings, start a new run from a checkpoint, and compare runs.
- Run sweeps. MF-004a's evaluations would help choose the best result fairly.
- Show GPU use, costs and budget limits. This matters more once there are cloud workers.
- Notify users when a run finishes or needs a decision.
- Export a reproducibility package and model card. MF-008a covers the first export.
- Let an agent propose or run experiments, with limits and approvals. This depends on the deferred Pi work.

## PR 1 verification

I ran these on macOS on 2026-11-29. The Python suite ran before the first commit, `956a092`. No Python code has changed since, and both CI runs passed on that commit. The other checks ran after the review changes. The checks by hand were done before them.

| Check | Result |
|---|---|
| Python suite | 436 tests pass |
| Typecheck and build | Pass |
| Node tests | 40 pass |
| Browser tests (Chromium) | 32 pass. No workers were left running. |
| Schema exports and client generation | Nothing changed |
| Deliberate faults | All 64 caught |

### What the tests cover

- **Display rules** (`run-ui.test.mjs`): all 13 example runs, and the real G5 and G8 runs from MF-006b. These cover separate statuses, stages, progress, activity, links and safe errors.
- **Loading** (`run-data.test.mjs`): a fake controller that can delay, fail or change any response. Tests cover the real 916-event run, restarts, wrong or replaced histories, invalid JSON, dropped responses, parts that fail with no new events, missing runs, overlapping refreshes, late responses, timeouts and list paging.
- **Browser** (`e2e/runs.mjs`), with a separate data folder for each test:
  1. All 13 examples at 1200, 768, 375 and 320 px, plus "Not found" pages.
  2. Opening a run and choosing attempts with the keyboard.
  3. A late response after switching runs.
  4. A CPU run across a forced controller stop, in two tabs, followed by a retry.
  5. A real backup of an interrupted CPU run, restored and retried. The same run then has a different attempt with the same number of events. The old activity is marked as out of date until the new activity replaces it.
  6. Invalid JSON and a response cut off partway through, on the Runs and Datasets pages.
  7. The real supervisor with stand-in training stages. Training finishes while the controller is stopped. After a restart, the page shows the same attempt with no missing or repeated events. A name containing HTML appears as plain text. Raw output is never requested, shown or stored.

### Deliberate faults

I made 64 changes, one at a time, in a separate copy. The unchanged code passed there first. Each change was valid code and was caught by the expected test. I checked that the copy was restored after each one. The faults covered event order, run IDs, replaced histories, retrying failed parts, list paging, missing runs, late responses, timeouts, polling, separate statuses, stages, progress, links and error messages.

Before the review, there were 51 faults, and the first run caught 49. One miss was a test gap: if a missing run came back but its activity failed to load, nothing checked that its attempts and checkpoints still loaded. I added that test. The other was a stop check after each response that did nothing, because the check before each request already stops the next one. I removed it, replaced that fault with one that removes the remaining check, and reran all 51. After the review, I updated the faults for the changed code, added 13 for the fixes, and ran all 64.

### Checks by hand

I used a local read-only preview of the built app, with the 13 examples and seven real MF-006b runs. The real runs included G5, G8 and the 900-step run. I looked at selected pages at desktop, tablet, 375 px and 320 px sizes, and at loading, empty, failed, offline and "Not found" screens. After I blocked the page's API requests, it labelled the old worker status. When I allowed them again, it recovered without reloading.

A script measured text contrast on 22 pages at desktop size: the list, a "Not found" page and all 20 runs. It found no visible text below 4.5:1. At 640×480, like 200% zoom on a 1280×960 window, the 900-step run was readable with one column. That page had no animations or transitions. The only console errors were refused connections while I had the preview stopped.

### Problems found and fixed

| Problem | Found by |
|---|---|
| A late response could start another request after leaving a run. | Test |
| **Load more** could be enabled before the new page had loaded. | Self-review |
| A succeeded run showed "Done" as in progress until its history loaded. | Checking by hand |
| Statuses in the run list didn't line up. | Checking by hand |
| "Loading attempts…" never went away if the loaded list was empty. | Checking by hand |
| The focus outline on attempt buttons was cut off. No automated test covers this. | Checking by hand |

### Limits

- **GPU:** nothing from PR 1 has run on a GPU. Saved GPU runs and stand-in stages test the pages, but don't replace V1–V7.
- **Browsers:** automated tests use Chromium. Safari, Firefox and Windows haven't been tested. I checked the screen-reader text in the page, but didn't use a screen reader. I also didn't use the browser's own zoom or turn on its reduced-motion setting.
- **Example data:** the 13 examples don't include full histories, so the preview filled in missing events. Some finished examples therefore show earlier stages as not finished. Real runs save every state change.
- **Replaced histories:** if a restored history is longer, the new status can appear beside old, unmarked activity until the first event request finishes. The two histories are never mixed, and the old activity is marked as out of date if that request fails or finds a different event.
- **Long runs:** the 900-step run loads its 916 events in 10 requests, then loads only new ones. I haven't tested a much longer run.
- **Layout:** at about 1100 px wide, "Last loaded" can move to a second line. This is only cosmetic.

### Next action

Codex checks the review changes. PR 2 needs Andrew's approval before it starts.

## Review

Codex reviewed `956a092` and reported two problems. I reproduced and fixed both. The new browser tests fail on a build of `956a092` and pass with the fixes.

| Finding | Fix |
|---|---|
| P2: a restored run with the same number of events but a different attempt kept its old activity, shown as current. | Detect replaced histories and reload them, and mark the old information as out of date until then. |
| P3: a complete response with invalid JSON said that the controller couldn't be reached. | Show a general loading error. Dropped connections keep the old message. This also affects the dataset pages. |

While fixing the P2 finding, I found two related bugs, and I fixed them too. A longer restored history was added to the end of the old one. A history that changed between pages could also be mixed. Codex hasn't checked these changes yet.
