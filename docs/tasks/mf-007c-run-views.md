# MF-007c Run and model views

Status: In progress. PR 1 (run list, live status and activity) was merged as [PR 46](https://github.com/AndrewKaranu/ModelForgeV2/pull/46). PR 2 (chart, settings, checks, checkpoints and model) was merged as [PR 47](https://github.com/AndrewKaranu/ModelForgeV2/pull/47). PR 3 (training output, cancel and retry) was merged as [PR 51](https://github.com/AndrewKaranu/ModelForgeV2/pull/51). PR 4 is in progress. Its first part, the training options route, was merged as [PR 52](https://github.com/AndrewKaranu/ModelForgeV2/pull/52). The start form is [PR 54](https://github.com/AndrewKaranu/ModelForgeV2/pull/54). Checks V1–V7 passed on its final code, `215cd71`, in a real GPU session on 2026-11-30.

Owner/tool: Claude Code
Reviewer: Codex for PRs 1 and 2, and PR 3 up to its eighth review. Gemini 4 Neon, through Cursor, did the ninth review.
Milestone: first complete experiment
Dependencies: MF-006a and MF-006b (both merged)
Issue: [issue 14](https://github.com/AndrewKaranu/ModelForgeV2/issues/14)
Base commit for PR 1: `4c8d417`
Branch for PR 1: `mf-007c-pr1-run-views`
Base commit for PR 2: `58fa4f7`
Branch for PR 2: `mf-007c-pr2-run-details`
Base for PR 3: `mf-006a-confirmed-controls`, the API PR, which starts from `e7534a9`
Branch for PR 3: `mf-007c-pr3-run-controls`, in the main checkout
Base commit for PR 4: `4ba2dee` for the training options route, and `838f3bb` for the start form
Branch for PR 4: `mf-007c-pr4a-training-options` for the training options route, and `mf-007c-pr4b-start-form` for the start form.

## Outcome

Users can follow a training run in the browser and understand what happened to it. Closing the browser or restarting the controller doesn't lose the run. The page shows the training state, the worker's connection and the browser's connection separately, so losing contact with a worker never looks like failed training.

## Decisions

Andrew decided these on 2026-11-29:

1. **Layout:** show a run's stages and attempts beside tabs.
2. **Starting runs:** include a form, in the last PR.
3. **Owner:** Claude Code builds this instead of Cursor, and Codex reviews it. On 2026-11-30, after Codex's safety filter stopped two of PR 3's reviews, Andrew chose Gemini 4 Neon, through Cursor, for the final review. It didn't write any of the code.
4. **Raw training output:** optional. It stays hidden until opened, shows a warning first, and is plain text.
5. **Inspiration:** use ideas from lab.cloud for the flow and later features, but don't copy its branding, artwork, text or exact design.

## PRs

| PR | Work | Status |
|---|---|---|
| 1 | Run list, live updates, separate statuses, stages, attempts, the current error and activity | Merged |
| 2 | Loss chart, settings, checks, checkpoints and the model page | Merged |
| 3 | Training output, cancel and retry | Merged. [PR 48](https://github.com/AndrewKaranu/ModelForgeV2/pull/48) merged into the API PR's branch after that PR had merged, so [PR 51](https://github.com/AndrewKaranu/ModelForgeV2/pull/51) brought the same branch into `main`. |
| 4 | `GET /api/training/options`, the start form, and real-run checks V1–V7 | The training options route was merged as PR 52. The start form is PR 54, and V1–V7 passed on its final code. |

PR 4 can't merge until V1–V7 pass on its final code. Those checks complete issue 14's acceptance criteria.

**PR 3 doesn't include** the start form, output downloads or GPU work. Its own changes are only to the web app. It's on top of a separate API PR, which makes the controller check what the user saw. Andrew approved that change on 2026-11-30, and both PRs should be merged together, the API first. Neither adds dependencies or changes lockfiles, migrations, the trainer or MF-006b's evidence.

**PR 2 doesn't include** training output, cancel, retry, the start form, model downloads, API changes or GPU work. Like PR 1, it adds no dependencies and doesn't change lockfiles, migrations, generated files, the trainer or MF-006b's evidence.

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

## How PR 2 works

### Tabs

| Link | Tab |
|---|---|
| `#/runs/{run_id}` | Overview: measurements, loss chart and activity |
| `#/runs/{run_id}/settings` | Checks for the chosen attempt, then its settings, recipe, data and runtime |
| `#/runs/{run_id}/checkpoints` | Every checkpoint, including ones whose files were removed |
| `#/runs/{run_id}/model` | The model, or **Result** for CPU test runs |

Overview has no tab name, so `#/runs/{run_id}/overview` is "Not found", as are `output` and any other name. CPU test runs have no Checkpoints tab. Changing tabs keeps the loaded data and the scroll position, and sends no requests. Refreshing opens the same tab. The chosen attempt applies to every tab except Checkpoints and Model, which belong to the run.

### Loss chart

[`metrics.ts`](../../apps/web/src/runs/metrics.ts) finds the steps that led to an attempt:

- **Following checkpoints:** start from the chosen attempt. If it resumed from a checkpoint, find the `checkpoint_saved` event for that checkpoint. Use the attempt that saved it, but only up to that checkpoint's step. Repeat this back to step 0. It never uses the highest step or attempt number to choose.
- **Real runs:** for G8, the chart uses attempt 1 for steps 1–10 and attempt 3 for steps 11–30. It uses nothing from attempt 2, or from attempt 1's later steps 11–22. For G5, it uses attempt 1 for steps 1–30 and attempt 2 for steps 31–120.
- **Separate events:** training and evaluation values for the same step arrive in separate events. They're combined by attempt and step. A later value replaces an earlier one, but a missing value never does.
- **Broken paths:** if the attempts haven't loaded, a starting checkpoint isn't in the history, or a starting step doesn't match its checkpoint, the chart shows only the chosen attempt and says why. Each earlier attempt must start at a lower step than the one after it, so the search always ends, and starting points that form a loop are refused.
- **Before an attempt trains:** the plan said to use the newest attempt that had saved its starting point. That wasn't needed, because each attempt's starting checkpoint is saved when the attempt is created. A new attempt shows the steps it continues, and no steps of its own yet.

The chart is an SVG with one axis. It has a 2px training line and evaluation markers, in the first two default chart colors, which passed the palette checks against the white panel. The legend uses line keys, and evaluation also has markers, so color isn't the only difference. Lines never join across missing steps. Long runs draw at most 400 points per line, keeping each bucket's lowest and highest values and the first and last points. The summary, readout and table use exact values.

Losses often fall by several orders of magnitude. The chart starts on a log scale when the values span more than 100 times, and the user can switch scales. The y-axis always reaches the highest value. Lines resume where an earlier attempt's steps end, at a labeled boundary. A pointer or the arrow keys move a crosshair, and a readout below the chart shows the step, attempt and values. **Show values** lists every step, 100 at a time. The app has no dark mode yet, so neither does the chart.

### Reports and models

These load in the same refresh as the rest of the run. There's no second polling loop.

- **Reports:** each attempt's full preflight report loads once its `preflight_completed` event appears, because the event's copy can be shortened. A report must belong to the run and the attempt.
- **Models:** the model or CPU test result loads when the run has one. It must belong to this run's current attempt. If the run no longer has one, it's removed from the page.
- **Loading once:** reports and models never change once saved, so each loads once. A failure is tried again on the next refresh, even without new events. A replaced history loads them all again and marks the old copies as out of date.

### Settings, checks, checkpoints and model

- **Checks:** passed, found problems, still running, ended before they finished, or finished but not loaded yet. A report that hasn't loaded is never shown as passed or failed without saying so. Worker problems come first, then settings problems with their field path, then dataset rows. Rows show their split, row ID, reason and message, 50 at a time. Reports never include row text.
- **Settings:** before checks pass, only the request is shown, and unset values say "Recipe default". Afterwards, each setting shows what was requested ("Not set" if nothing was), what was used and where it came from: chosen, recipe default, not used, or chosen for the hardware. A setting this version doesn't know is shown by its own name. The recipe, pinned base model, precision, datasets, settings fingerprint and runtime appear below.
- **Checkpoints:** newest first, with the step, attempt, save time and which attempts started from each one. Checkpoints whose files were removed stay in the list.
- **Model:** the linked attempt, base model, datasets, final metrics, settings fingerprint, runtime and every file with its size and SHA-256. The reload check says it shows that the files work, not how good the model is. A CPU test result says it isn't a trained model. There's no download yet. MF-008a covers export.

### Changes found in the worktree

After PR 46's last push, uncommitted changes appeared in this worktree. Claude Code didn't write them. They mark old activity as out of date immediately when a restored history has a different attempt at the same or a lower attempt number, even if it has more events. Ordinary retries always increase the attempt number. This fixes the limit noted in PR 1's review. Andrew chose to include them in PR 2. They were reviewed and tested like the rest of this PR, and the deliberate faults cover them.

## How PR 3 works

The API already had routes for cancel, retry and training output. [The API PR](mf-006a-durable-jobs.md#cancel-and-retry) changes the first two, so that the controller checks what the user saw in the same transaction as the change. PR 3 only changes the web app.

### Cancel and retry

Both open a panel below the run's status, and nothing is sent until the user confirms. **Cancel run** is available until a run succeeds, fails or is cancelled, so it includes interrupted runs. **Retry run** is only available for interrupted runs. Neither can be confirmed while the page can't load the run, or before its activity has loaded and agrees with it. Each panel can send one request, and closes when that request finishes, so trying again needs a new decision. Once it's sent, its second button says **Close** instead of **Keep run**, because closing the panel doesn't stop the request. Held keys are ignored, and no panel can be opened while a request is unfinished. The panel also closes if the run moves to another attempt, its history is replaced, that action isn't allowed any more, or a cancel would now do something else. Its description of what a cancel does never changes while it's open, so a click can't confirm something that it didn't say when the click started. When a press starts, the confirm button remembers its exact choice and whether it was available. For a retry, that's the checkpoint's ID, because two checkpoints can be from the same step. The press does nothing if either has changed. This covers pointers, touch and keys. Each key and pointer is tracked separately, so one that ends never forgets another that's still held. Clicks with no press, such as from a screen reader, still work, even after a press that was abandoned.

[`run-data.ts`](../../apps/web/src/runs/run-data.ts) sends the requests, because it already knows when each copy of the run was requested:

- **One at a time:** unfinished requests are tracked for each run, separately from the page. If the run goes missing for a while, or the user leaves and comes back within the app, nothing else can be sent until the first request has finished. Leaving the page doesn't stop a confirmed request. If the user comes back before its reply arrives, the new page checks the result as soon as it does. Reloading the app, or opening it in another tab, starts with no unfinished requests.
- **Checking the result:** a request is only finished once the run has been loaded by a request that **started after** the reply. A refresh that was already running could still show the old state, and a closed page can't finish a request. The page never changes the run's state by itself. Every copy of a run must have all the fields that these decisions and the pages use, including nested ones, with a known state. Anything less is a loading problem.
- **Already ended:** the API also returns success for a run that has already succeeded or failed. The page says that the run wasn't cancelled.
- **Refused or unknown:** only the controller's own error codes that prove nothing changed count as refused, and the page shows its reason. Any other failure, such as a lost or partial reply, an unknown error or a storage error, means that the change may have been saved. The page says so, then loads the run. It describes what the run shows, but never says that the request worked or failed, or why a run ended. A cancel reply only counts for the same attempt, and a retry reply only counts if it's the next attempt of the same run. **It never sends a request again by itself**, and it refuses redirects, because a browser repeats the request after some of them.
- **Late requests:** each request names one attempt and event, so it can't affect a newer attempt, even if it arrives late. If two retries name the same event, only one can start an attempt. After a lost reply, the page warns that the request could still arrive, until the run has changed so that it can't apply. The page then says so, and keeps that message until the next attempt or the end of the run. It's removed if another request of the same kind works. An older copy of the run never changes what it says. Like unfinished requests, these messages don't depend on the page. They stay if the user leaves and comes back within the app, the run goes missing for a while, or a later request is refused or still pending.
- **What was shown:** each request sends the attempt and the whole last event that were on the page when the user confirmed. The controller decides whether they still apply. There's no separate check before sending, because the run could change after it.
- **A run and its activity:** these are loaded separately, so a backup could be restored in between. The page could then show an old run with the restored activity. The controller alone can't tell, because the event would be right. So the page only pairs them when the activity is complete and its last event has the run's attempt and number, and its last state change has the run's state and error. Every change to these is saved with an event, so the event then stands for everything about the run that the decision relies on, whichever history the run came from. Only a pair can be confirmed. If they don't agree, everything is marked as out of date and loaded again within 2 seconds, even if the run stays the same. While new activity loads, or if it fails to load, the last pair can still be used, as long as the run is on the same attempt and in the same state. The controller still checks it. A replaced or missing history removes the pair.

### Where a retry starts

[`controls.ts`](../../apps/web/src/runs/controls.ts) lists the run's available checkpoints, newest first, and the beginning. CPU test runs always start from the beginning.

- **Exact start:** the page sends the chosen checkpoint's ID or `beginning`, and never `latest`. The button names the step.
- **Suggestion:** it's the same start as `latest` would use: the current attempt's newest available checkpoint, or else where that attempt started. A checkpoint from an attempt the user skipped is never suggested. If the attempt's starting checkpoint was removed, nothing is suggested.
- **Refused checkpoints:** if the last attempt to try the suggested checkpoint was refused, the user has to choose. This is what happened in G8, where `latest` would have used the same damaged checkpoint again. The checkpoint is marked but can still be chosen, because the problem may have been fixed, or only the worker's copy was damaged. `checkpoint_invalid` can also mean that saving a new checkpoint failed. A checkpoint is therefore only marked if the attempt shows no progress after loading it: no measurements, saved checkpoints or verification. Resuming from the last step records no measurements and goes straight to verification. `attempt_pinned` comes before the worker loads the checkpoint, so it isn't progress. The mark is removed after a later attempt shows progress.
- **No silent changes:** a start can only be confirmed when the loaded events, attempts and checkpoints all match the run. The suggestion is chosen once for each panel. A replaced history closes the panel. If that checkpoint is then removed, the user has to choose again. After every reply, the attempts and checkpoints load again, because removing files adds no event.
- **What's removed:** the panel says that a new attempt's checkpoints can replace older ones, even from later steps. The limit applies to the whole run, and counts the most recently saved.
- **A worker that's still stopping:** the run can still be retried. The panel says that the new attempt will wait.

### Training output

`#/runs/{run_id}/output` shows one attempt's raw output. CPU test runs have no Output tab.

- **Private until opened:** a warning says that it can include dataset text and local file paths. Nothing is requested until the user chooses **Show training output**. Hiding it, changing tabs or attempts, leaving the page, or a replaced history removes the text and stops the requests. Browsers can keep a copy of a page and show it again after **Back**, so leaving removes the text before the browser's `pagehide` event finishes. It must then be opened again. It's only kept in memory.
- **Loading:** [`output.ts`](../../apps/web/src/runs/output.ts) continues from `next_offset`, which counts bytes. Each page must match the run, attempt and offset, with a whole-number next offset and a true or false `complete`. It stops when `complete` is true. It loads up to 16 large pages at a time, then pauses for half a second. After a page smaller than 32 KiB, it waits for the usual 2 or 10 seconds. No amount of output can cause constant requests. If a request fails, the text stays, and the page shows the problem and when the text was loaded. After `output_not_found`, it says whether the attempt could still produce output, and stops asking if it can't.
- **Plain text:** control codes are removed, even when a page ends partway through one. An unfinished title or link code ends at the end of its line, so it can't hide the rest. The cancel and substitute characters, and 8-bit control characters, end any code, as they do in a terminal. Other control characters don't, except for line endings. A carriage return starts a new line, so every progress update is kept on its own line. HTML is shown as text.
- **Long output:** the page keeps the last 500,000 characters and says when earlier output isn't shown. It follows new output unless the user has scrolled up.

### Accessibility

Opening a panel moves the focus to its heading. Escape or the second button closes it and returns the focus to the button that opened it. If that button is gone, or is removed while it has focus, such as after cancelling, the focus moves to the run's name. If the run goes missing or comes back, the whole page is replaced, and the focus moves to its new heading if it would otherwise be lost. The confirm button keeps the focus while it's sending. Progress and problems are announced and appear below the panel, next to the button. The progress text's place on the page is always there while the controls are, so screen readers don't miss the first update. New training output isn't announced, but the output box can be scrolled with the keyboard.

## How PR 4 works

### Training options

`GET /api/training/options` returns `TrainingOptions`: whether this controller can start training, and the recipes a new run can use. The start form needs these, because the API didn't list recipes before.

- **Recipes:** these are the recipes the controller loaded from the training runtime at startup, sorted by recipe ID. Each is the full `ModelRecipe`, including its pinned base model, defaults, limits and verification status. A recipe that submission always refuses isn't listed, because the route uses the same check as submission. For example, version 1 of the Llama 3.2 1B recipe doesn't record its chat template arguments.
- **When training can't start:** the route returns `200` with `available: false` and no recipes. That's the case when no runtime is configured, when the controller can't launch workers (for example on Windows outside WSL2), and when none of the loaded recipes can be used. Listing recipes then would only invite a request that can't succeed. A configured runtime with no recipes at all stops the controller at startup, so the route never sees that case.
- **What it doesn't check:** the GPU and datasets. Preflight still checks those when each run starts.
- **Route:** it uses its own `/api/training` router, so a name such as `options` is never read as a run ID. `/api/runs/options` still returns `run_not_found`. It uses the same typed-error handling as the run routes, and the same local request checks as every route.
- **Contract:** the run API schema, the generated run client (`getTrainingOptions()`) and the example responses include it. Nothing in existing routes or saved data changes. Codex reviews this shared contract before the form relies on it.

### Start form

`#/runs/new` opens **Start a run**, which the sidebar and the run list both link to. The form loads the training options and every page of datasets.

- **When training can't start:** the page says why, and shows no form.
- **Choices:** an optional name, a training dataset, an optional validation dataset that must be different, and a recipe. The recipe shows its pinned base model, status, longest sequence and what it supports. The list offers each dataset's latest version, with a link to open it. The API can't list older versions yet.
- **Unverified recipes:** these need their own confirmation, which choosing another recipe clears.
- **Length:** steps or epochs, starting from the recipe's default.
- **Advanced settings:** each one starts at the recipe's default, which is also shown beside it. Only values that differ from the default are sent, so the saved run shows where each value came from. Choices the recipe doesn't support, such as packing or other quantization, aren't offered. **Evaluate every** appears only with a validation dataset.
- **Problems:** the form explains values the server would refuse, beside their fields. The server still decides. Its problems go beside the field in each issue's `field_path`, and anything else goes in a summary with the total count. A problem in **Advanced settings** opens that section, so it can't be hidden.
- **Review:** before starting, the page shows the exact dataset versions, the recipe and every changed setting. Each dataset reference comes from `getDatasetVersionRef()`, never from the browser. Starting a run queues it, and the page says that the checks and training happen after that.

### Sending the request

The request and a new idempotency key are saved in session storage before sending. Only dataset references are saved, never rows. The request stays saved until it's resolved, so it can be sent again after a lost response or a reload.

| Response | What happens |
|---|---|
| A run | The saved request is cleared, and the run's page opens. |
| `config_invalid`, `invalid_request` or `training_unavailable` | The contract says no run was created, so the saved request is cleared and the form keeps its values. If this answers a saved request sent again, the page also says that the earlier request was never confirmed. |
| `idempotency_conflict` | The page explains it, and doesn't choose a new key. Nothing new can start until the saved request is dismissed. |
| A lost connection, `run_storage_unavailable`, or anything else | The run may have started. The page offers to send the same request with the same key, which returns the same run if the first one arrived. It never chooses a new key until the saved request is dismissed, and dismissing it warns that the run might have started. |

- **Double clicks:** a request in progress blocks any other, so a double click sends one request.
- **Storage unavailable:** if storage can't save the request, the page warns that it can't be sent again after a reload. It can still be sent again from the same page.
- **Duplicated tabs:** the plan said only one tab should own a saved request. A duplicated tab copies session storage, but sending the same request and key returns the same run. So instead of tracking which tab owns it, the page relies on the idempotency key.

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

## PR 2 verification

I ran these on macOS on 2026-11-30. The Python suite ran before the first commit, `8c4fa64`. No Python code has changed since. The other checks ran again after the review changes. The checks by hand were done before the review changes.

| Check | Result |
|---|---|
| Python suite | 436 tests pass |
| Typecheck and build | Pass |
| Node tests | 61 pass |
| Browser tests (Chromium) | 34 pass. No workers were left running. |
| Schema exports and client generation | Nothing changed |
| Deliberate faults | 110 of 112 caught by the expected test. The other 2 make the test run hang. |

### What the new tests cover

- **Chart and Checks components** (`run-views.test.mjs`): the real components rendered to HTML in Node. They cover a 150,000-step run on both scales, a one-step run, a zero loss, and saved check results that may be out of date.
- **Chart path** (`metrics.test.mjs`): G8, G5 and the 900-step run, broken links, mismatched starting steps, loops, several retries, separate evaluation events, missing values, gaps in lines, thinning, axis ticks and number formatting.
- **Settings, checks and checkpoints** (`details.test.mjs`): requested and used values, every source, unknown settings, an unreadable request, every check state, grouped problems, checkpoint order and starting points, and file sizes.
- **Loading** (`run-data.test.mjs`): reports and models load once, as each is saved, and failures are retried without new events. A report or model from another run or attempt is never shown, and a model is removed when the run no longer has one. Shorter histories are tested both within the same attempt and back to an earlier one.
- **Browser** (`e2e/runs.mjs`):
  1. G8's saved data in a real page. The chart's path, readout and value table are checked with the keyboard, as are the attempt boundary and an older attempt's path. Every tab is checked against the saved data. Changing tabs keeps the scroll position and sends no requests, a refresh opens the same tab, and unknown tabs are "Not found".
  2. A report with a worker problem, a settings problem and 120 dataset rows. Rows appear 50 at a time, and an HTML-like row ID is plain text.
  3. A real CPU run's Result tab, which says it isn't a trained model, and its "no checkpoints" page.
  4. The real supervisor with stand-in stages. After the controller restart, every chart step, every setting, each checkpoint and each model file matches the API. Raw output isn't requested or shown on any tab.

### Deliberate faults

I added 53 faults to the 51 from PR 1, for 104 in all. After the review, I added 8 more for the fixes, for 112. I made them one at a time in a separate copy, after checking that the unchanged code passed there. Each was valid code, and the copy was restored after each one. The new faults covered the chart's path, merging, thinning, axis and number format, reports, models, settings, checks, checkpoints, tab routes, and the kept history change.

The first runs found two test gaps. The kept history change also catches a shorter history that goes back to an earlier attempt, and a replaced attempt with the same number. That hid two older rules. A shorter history within the **same** attempt, and a different attempt with a higher number and the same event count, still need them. I added tests for both cases.

Two of the review faults were wrong at first. One changed only the linear-scale code, but the long test run used the log scale. I added a long run with a zero, which stays on a linear scale. The other changed the reports in place, so a later update still showed them. I rewrote it to collect the reports and show them only at the end, as the reviewed code did. Both are now caught. I ran all 112 faults once, then reran the 8 review faults after fixing those two.

Two faults remove a check that keeps the search through earlier attempts finite. With either one, the chart's loop test never finishes, so the run stops at its time limit. These faults are detected, but by the time limit, not by a named test. I didn't add an unreachable guard just to turn this into a named failure.

### Checks by hand

I used the read-only preview with the 13 examples and nine real MF-006b runs. I gave the failed `run_d` example a realistic history in the preview, so its checks could be seen. I looked at every tab of G8, plus G5, G1's failed checks, `run_d`'s dataset problems, the 900-step run and the CPU result. I used desktop, tablet, 375 px and 320 px sizes, and moved through the chart with the keyboard and its log scale. The script found no visible text below 4.5:1 on the 8 new pages I measured. Nothing scrolled sideways except tables, which scroll inside their panels. The only console errors were 404s that the preview's data caused.

### Problems found and fixed

| Problem | Found by |
|---|---|
| The chart's top tick could be below the highest loss, which cut off the line. | Checking by hand |
| Step ticks counted from the first step, as 1, 11 and 21. | Checking by hand |
| Most of a long run lay flat near zero on a linear scale. The chart now starts on a log scale for wide ranges, and follows the data until the user chooses. | Checking by hand |
| Checks disappeared until the attempts loaded. | Checking by hand |
| "Recipe default" was shown for unset values that the hardware chose. | Checking by hand |
| A finished run with no saved model would have said "Loading" forever. | Checking by hand |
| Table cells broke words in half on small screens. | Checking by hand |
| The preview server mixed G8 and G9 again, because they share an ID. The app correctly said the history was incomplete. | Checking by hand |
| A loop check could never run, so I removed it and made the tests exact. | Tests |

### Limits

- **GPU:** nothing in PR 2 has run on a GPU. Saved GPU runs and stand-in stages test the pages, but don't replace V1–V7.
- **Browsers:** automated tests use Chromium. Safari, Firefox and Windows haven't been tested, and neither has a real screen reader.
- **Example data:** only one of the 13 examples has a full history, so some example pages show unfinished stages or no checks.
- **Model downloads:** there are none yet. MF-008a covers export.
- **Dark mode:** the app has none yet, so the chart has light colors only.

### Next action

Codex reviews PR 2. PR 3 needs Andrew's approval before it starts.

## PR 3 verification

I ran these on macOS on 2026-11-30, on the code in `f5993ea`, which includes the API PR. Generation and the 43 faults ran on earlier code, as described below. Only this record has changed since then. The client was generated in the API PR's worktree before the ninth review's fixes. Those fixes don't change the schemas or fixtures, which I exported again, and Gemini also generated the same client.

| Check | Result |
|---|---|
| Python suite | 457 tests pass |
| Typecheck and build | Pass |
| Node tests | 114 pass. There are fewer than before, because the tests for the removed checks are gone. |
| Browser tests (Chromium) | 50 pass. No workers were left running. |
| Schemas, fixtures and client generation | Generating them again changes nothing |
| Deliberate faults | 43 of 43 caught after the eighth review's fixes, including 15 for the API PR, and 20 of 20 after the ninth, including 7 for the API PR. Earlier results are [below](#deliberate-faults-2). |
| **Back** in Chrome | The restored page shows no output and requests none |

Before the API PR, the Python suite passed with 436 tests on `e7534a9`. Earlier fault results, after each review's fixes: 84 of 84 after the first, 17 of 17 after the second, 8 of 8 after the third, 19 of 19 after the fourth, 20 of 20 after the fifth, 11 of 11 after the sixth, and 21 of 21 after the seventh.

On `521f24c`, client generation failed in the main checkout, because macOS doesn't let it list `~/Desktop` when it looks for a `tsconfig`. I deleted the schemas and clients in a separate copy, generated them again there, and compared them with the repository.

### What the new tests cover

- **Retry choices** (`controls.test.mjs`): which states allow each action, G8 before and after its checkpoint was refused, skipped and removed checkpoints, and which failures count as a refused checkpoint. The real retry panel is also rendered to HTML.
- **Cancel and retry** (`run-data.test.mjs`): the fake controller now follows the real rules for both. Tests cover an old refresh that finishes after the reply, double clicks, runs that had already ended, lost and unusable replies, an unreachable controller, refusals, old pages, leaving the page, late replies, and when a start can be confirmed. They also cover restored backups, which runs and activity can be paired, and what's said about lost requests as the run changes.
- **Output** (`output.test.mjs`): control codes split at every position, byte positions, long output, busy workers, missing, failed and wrong pages, hiding during a request, and the hidden first view.
- **Browser** (`e2e/runs.mjs`):
  1. Cancelling a real CPU run with the keyboard. Nothing is sent before it's confirmed, two presses send one request, and the focus is never lost.
  2. A real retry that's saved but loses its reply. Only one attempt starts. Another page that still shows the older attempt sends its retry, and the controller refuses it.
  3. G8's saved data. The chosen checkpoint is removed while the details reload. Nothing can be confirmed, and nothing replaces it.
  4. Added after the first review: a held key, repeated clicks, the empty progress region, a replaced history, an old cancel panel with a real controller, and leaving the page.
  5. Added after the eighth review: changing between two checkpoints from the same step during a press, abandoned mouse, touch and Space presses, and keyboard focus when the run goes missing and comes back. A training run, with the real supervisor and stand-in stages, is also cancelled just after a measurement, so the browser sends that event's numbers back.
  6. The real supervisor with stand-in stages. The newest checkpoint is damaged and refused, as in G8, and the user chooses an earlier one. Both requests and both saved starting checkpoints are checked. Output continues after a forced controller stop and matches the API. It's hidden again after changing attempts or tabs, HTML is plain text, and only the opened attempts' output is requested. Nothing is stored in the browser.

### Deliberate faults

**Before the first review**, I made the faults one at a time in a separate copy. The unchanged code passed before and after. The first run had 57 faults. It caught 47 and missed 10:

- **Two changed code that did nothing:** faster checks while waiting for a result, and clearing a pending reply when the run goes missing. I removed both lines, so these faults no longer apply.
- **Eight were test gaps:** an old refresh counted as a new one, a 200 reply that can't be read counted as refused, a retry wasn't checked for a cancelled run, a closed page could send a request, a start could be confirmed while details were loading (two faults), control codes split between pages, and the note about earlier output disappeared. The first test for an old refresh could never fail. I fixed or added tests for all eight.

I then ran those eight again, with three new faults for the browser tests. Ten were caught. The 200 reply was still missed, because my fake reply had no `Content-Type`, so the client didn't read it as JSON. I fixed that in both tests that used it, and the fault was caught. The other 47 weren't run again. After they were caught, the only changes to app code were a wrapped line and the two removed lines.

**After the first review**, I ran a new set in parallel: 75 faults for the Node tests with four workers, and 10 for the browser tests with two. Each worker had its own copy, and each fault named the test that should catch it. Any other failure didn't count. Timeouts and unexpected failures were run again alone. The unchanged code passed in every copy before and after, with every worker running at the same time. The faults took 241 and 67 seconds, not counting the checks of the unchanged code or the reruns.

- **Caught:** 81 of the 85. One of these timed out first, then was caught by the expected test when run alone.
- **Test gap:** an old message stayed on a new attempt in the same state. I added a test.
- **Code that did nothing:** a retry compared the run's state and update time twice, so I removed the extra checks. Their two faults no longer apply. I added one for the comparison that covers both.
- **Mistake in the fault list:** the held-key fault didn't name its expected test, so it didn't count at first.

I reran the held-key fault, the test gap and the faults for the changed comparison, six in all, and all six were caught. That makes 84 that still apply. I didn't rerun the other 78 after those last changes, which only removed the two duplicate checks and added the test.

**After the second review's fixes**, I ran 17 faults for the changed code, with four workers. Some replaced faults from the earlier set. 16 were caught. The missed fault kept a warning after the run moved to a new attempt. It showed that **the app was wrong, not just the tests**: without an API check, a late request could still affect the new attempt. I changed the app to keep the warning, added a test, and replaced the three faults for that rule. I then ran all 17 again, and all were caught.

**After the third review's fixes**, I ran eight faults for the changed checks. All eight were caught by the expected tests.

**After the fourth review's fixes**, I ran 19 faults for the changed code, and all were caught by the expected tests. Some replaced earlier faults. After that run, I only added a test that the page shows the warning.

**After the fifth review's fixes**, I ran 19 Node faults and 2 browser faults. 17 were caught. Two were test gaps, so I added tests. One timed out, even alone, because rejecting every `null` stops most tests from finishing. I ran only the test that should catch it, and it did. The last one made no visible difference: a run with a null `sft` gives the same loading error with or without that check, but TypeScript needs the check. I didn't count that fault, which leaves 20, and all are caught. The old test for leaving the page passed even when the page kept requesting output. The new test fails.

**After the sixth review's fixes**, I ran 12 faults, and 6 were missed the first time. Four showed that my new tests were too weak, so I improved them. One showed that nothing tested an earlier fix, which stops a panel from opening while a request is pending, so I added that. For the last, I'd named the wrong test. After those changes, 11 were caught. The other, moving the focus after every update, made no difference, probably because React puts it back. I didn't count that fault, and corrected a comment that was wrong about it.

**After the seventh review's fixes**, I ran 15 Node faults. Two were missed, so I wrote a test for each. Those tests found **a real bug in the new history check**. The page noted the history number too late, so a history that was replaced during the check could be marked as checked. I fixed it and added a fault for it. Four browser tests also needed changes, because the buttons now wait for the history to be checked. I then ran all 16 Node faults and 5 browser faults, and all 21 were caught.

**After the eighth review's fixes**, I ran 43 faults in parallel: 15 for the API PR, 19 for the Node tests and 9 for the browser tests. Earlier faults for the removed checks no longer apply. The first run caught 36. The other seven were test gaps, not bugs. Three were in the API's tests, and [its record](mf-006a-durable-jobs.md#cancel-and-retry) lists them. In the Node tests, nothing covered a last event from another attempt, checking again soon when the run isn't active, or a lost cancel or retry when another attempt looks the same. I added tests and reran those seven, and all were caught. I didn't rerun the other 36, because only tests had changed. The unchanged code passed in every copy before and after each run.

**After the ninth review's fixes**, I ran 20 faults for the changed code in parallel: 7 for the API PR, 4 for the Node tests and 9 for the browser tests. All 20 were caught the first time. The unchanged code passed in every copy before and after.

### Checks by hand

These were done before the first review, except for the Chrome check, which ran again after the ninth review's fixes. Headless Chromium doesn't restore pages after **Back**, so a test there can't show this problem. I used the installed Chrome with a temporary profile and page restoring turned on. On `521f24c`, the restored page showed the output and requested more. With the fix, Chrome still restored the page, but it showed no output and requested none. A browser test that runs in CI checks that the text is gone before the `pagehide` event finishes.


I looked at G8's saved data at 1200 and 375 px, showing a refused checkpoint, a failed retry, the cancel panel and example output. A script found no visible text below 4.5:1 and no sideways scrolling, and there were no unexpected console errors. The tests also check the retry panel for sideways scrolling at 768, 375 and 320 px. I found two problems and fixed both. The retry error appeared above the panel, away from the button on a phone. The Output tab was cut off at 375 px, so the tabs now wrap. I checked the first fix again on the 375 px screenshot, but didn't look at the wrapped tabs.

### Limits

- **Restored backups:** a backup that includes the last event shown has the same history up to then, so it counts as the same run. A request can still change it, but only in the way that the user confirmed. A late request could also apply again if a backup brings back the attempt and event that it named. The page can't know that, so it may already have said that the request couldn't apply.
- **Reloads and other tabs:** these don't know about unfinished or lost requests. They can't cause extra attempts, because each request names what was shown.
- **Checkpoint lists:** these are loaded separately, and the controller doesn't compare them with what was shown. A retry names an exact checkpoint, which must still be available and belong to the run. Its files are checked before they're used.
- **Abandoned key presses:** if the browser never reports that Space was released, such as after switching to another app, clicks from a screen reader can be ignored if the choice has changed since. This lasts until that key is released again or the panel is reopened. They never confirm something else.
- **GPU:** nothing in PR 3 has run on a GPU. V1–V7 are in PR 4.
- **Output:** the page has to read all of the output to reach the end, so very long output takes longer to open. I tested about 2 MB. Loading also pauses for half a second after about every 1 MB. While output over 500,000 characters is still growing, text can move if the user has scrolled up. If only an output file is replaced, the page can't tell. A replaced run history hides the output.
- **Browsers:** Safari, Firefox, Windows and real screen readers haven't been tested.

### Next action

A new review checks the ninth review's fixes in this PR and the API PR. Andrew then reviews both before they're merged together, the API first. PR 4 needs Andrew's approval before it starts.

## PR 4 verification

I ran these on macOS on 2026-12-01, on uncommitted changes based on `838f3bb`, which includes #52.

| Check | Result |
|---|---|
| Python suite | 458 tests pass |
| Typecheck and build | Pass |
| Node tests | 121 pass |
| Browser tests (Chromium) | 54 pass. No workers were left running. |
| Schema exports and client generation | Nothing changed |

### What the new tests cover

- **Form rules** (`start-run.test.mjs`): only changed settings are sent, using the real runtime recipe and the API example's recipe, which is set by epochs. They also cover:
  - unsupported choices and evaluation without a validation dataset
  - value checks, and the unverified recipe confirmation
  - where server problems go
  - which responses count as refusals, including dropped connections and invalid JSON
  - the saved request, including broken storage
- **Browser** (`e2e/start-run.mjs`), with the real controller and stand-in training stages:
  1. A run started using only the page. It covers a double click, the review, and the request the server saved, compared exactly with the dataset references it gave out. The run then trains to success.
  2. A lost reply after the server saved the run, and again after a reload. The request is sent again with the same key and body, and only one run exists. A request that never reached the server is sent again the same way and starts one run.
  3. A refusal beside its field in **Advanced settings**, with the summary count. Also a key conflict, which keeps the saved request until it's dismissed, and a refused resend of a saved request.
  4. Training that isn't available, 120 datasets across three pages, an unverified recipe whose confirmation clears when the recipe changes, and storage that can't save.

### Checks by hand

I started a run from the page against a controller with stand-in stages, on its own port and with temporary data. The server saved exactly what the review showed: only LoRA rank, the two dataset versions, and the name as plain text. The run succeeded. At 320 px, nothing scrolled sideways, and no text on the form was below 4.5:1 contrast. Its only run had finished and its worker had exited when I stopped the preview.

### Problems found and fixed

| Problem | Found by |
|---|---|
| After the server refused an advanced setting, the problem was hidden inside the closed **Advanced settings** section. | Browser test |
| The unit dropdown stretched across the whole row. | Checking by hand |

### Limits

- **GPU:** V1–V7 passed on PR 4's final code. The next section has the results.
- **Dataset versions:** the form can only use each dataset's latest version, because the API can't list older ones.
- **Browsers:** automated tests use Chromium. Edge on Windows loaded the pages in V7. Safari, Firefox and screen readers haven't been tested.

## PR 4 GPU session

Andrew approved the session, with headless Edge on Windows, after PR 54's reviews. It ran on his PC on 2026-11-30, from 22:44 to 22:56 Eastern (03:44–03:56 UTC on 2026-12-01). It used commit `215cd71`, PR 54's final head, checked out unchanged in a new folder, `~/mf-007c/215cd71-1/`. [The session plan](mf-007c-gpu-session-plan.md) has the setup and pass conditions.

A Playwright script on the Mac drove the real page through an SSH tunnel. Every action went through the page: importing, starting, retrying, cancelling and opening output. The script read the API only to compare it with the page. The only actions outside the page simulated crashes, through `target.py` on the PC. Both scripts are in [`evidence/mf-007c/session/`](evidence/mf-007c/session/), and the results record their checksums.

| Check | Conditions | What it showed |
|---|---|---|
| V1 | 13 of 13 | Both datasets were imported, and the run started, using only the page. The server saved exactly one changed setting, the name as typed, and the dataset references it gave out. Every training and evaluation loss and the adapter match MF-006b's G3 run. |
| V5 | 9 of 9 | The model page lists every file with its checksum and exact size, the settings fingerprint, runtime, both dataset versions, and the base model and revision. The reload check doesn't claim quality. |
| V2 | 11 of 11 | A 900-step run. The page was closed and reopened, then the controller was killed and restarted during training. The page kept **Training** and labelled the worker status as last known. The run succeeded on the same attempt, with complete events in order, each activity item shown once, and every loss matching MF-006b's 900-step run. |
| V4 | 10 of 10 | The API's output matches `worker.log` byte for byte, by size and SHA-256, and ends at its last byte. The page shows exactly the app's cleaning of it, 91,818 characters. The output wasn't on any other tab, in browser storage or in the address. |
| V3 | 14 of 14 | The worker group was killed after the checkpoints at steps 10, 20 and 30. The page showed the interruption. The retry was chosen on the page from the **oldest** checkpoint, step 10, trained only steps 11–120, and matches MF-006b's G4 reference. The chart reads attempt 1 at step 10 and attempt 2 from step 11. |
| V6 | 4 of 4 | The page showed the cancelled run's worker still stopping, then its exit once confirmed. The run has no model and no retry button. |
| V7 | 5 of 5 | V1–V6 ran in Chromium on the Mac through the tunnel. Headless Edge on Windows loaded the run list and V1's run, and showed the controller as connected on both. The controller listened only on `127.0.0.1`. |
| After | 2 of 2 | No worker was active, and no session process was left. |

**Evidence.** [`evidence/mf-007c/`](evidence/mf-007c/) has the results and, for each run, its record, attempts, checkpoints, preflight reports, model manifest and events, exported through the API after the session. Raw output, weights, databases and dataset text stayed in the private session folder on the PC. [`tests/test_mf007c_evidence.py`](../../tests/test_mf007c_evidence.py) rechecks the main claims from those files rather than trusting the results:

- every check passed in real mode on `215cd71`, with the scripts in the repository
- every event, checkpoint, preflight report and model belongs to its run and attempt
- the page sent only the changed settings, and the runtime recorded them as chosen
- the three finished runs match their MF-006b references exactly, including the adapter
- the 900-step run kept one attempt, the retry started from an older checkpoint, and the cancelled run published nothing
- the evidence has no local paths, tokens or fixture text

The tests can't show that the GPU runs happened. The raw session folder stays on the PC for review.

**On the PC afterwards.** `~/mf-003a` matched its list from before the session, all 40,233 entries. The three MF-006b folders were unchanged. No GPU work or ModelForge process was left, and port 8010 was free. Edge's temporary profile was deleted. `C:` had 136.5 GB free. The session folder uses 14 GB, and stays until Andrew decides to remove it.

**After the session.** The commit that adds the evidence changes only `docs/` and `tests/`, so the app code is still `215cd71`'s.

### Next action

Andrew decides whether to merge PR 54, and whether issue 14 is complete.

## Review

### PR 1

Codex reviewed `956a092` and reported two problems. I reproduced and fixed both. The new browser tests fail on a build of `956a092` and pass with the fixes.

| Finding | Fix |
|---|---|
| P2: a restored run with the same number of events but a different attempt kept its old activity, shown as current. | Detect replaced histories and reload them, and mark the old information as out of date until then. |
| P3: a complete response with invalid JSON said that the controller couldn't be reached. | Show a general loading error. Dropped connections keep the old message. This also affects the dataset pages. |

While fixing the P2 finding, I found two related bugs, and I fixed them too. A longer restored history was added to the end of the old one. A history that changed between pages could also be mixed. Codex hasn't checked these changes yet.

### PR 2

Codex reviewed `8c4fa64` and reported five problems. I reproduced each one with a test that failed on that commit, then fixed it. The chart and Checks tests render the real React components to HTML in Node.

| Finding | Fix |
|---|---|
| P2: if a later report failed to load, a report that had already loaded was lost and never loaded again. A restored history with no reports also stayed marked as out of date. | Show each report as soon as it loads. Clear the out-of-date mark once every report has loaded, including when there are none. |
| P2: the chart passed every measurement to `Math.min` and `Math.max` at once, which breaks very long runs. Codex saw this at 70,000 steps in Chromium. Node allows about twice as many arguments, so the test uses 150,000 steps. | Find the lowest and highest values in one loop. |
| P3: saved check results that were reloading didn't say they might be out of date. | Show the reload problem beside them. |
| P3: a training line with one point drew nothing. The saved one-step `limit-short` run showed an empty chart. | Draw a marker for a one-point line. Points on longer lines still have no markers. |
| P3: on a log scale, a loss of zero was drawn at the height of the lowest positive value. | Don't offer a log scale when any loss is zero. |

CI also failed on `8c4fa64`. After clicking the CPU run in the list, a browser test waited for any "Succeeded" badge. The list has one too, so on CI's slower machine the wait could finish before the run page appeared. The test then found no tabs. This was a test bug, not an app bug. I couldn't reproduce it on macOS, even with the browser's CPU slowed 20 times. The test now waits for the run page's own badge and tab links, and other waits on run pages use the run page's badge too.

Codex hasn't checked these changes yet.

### PR 3

Codex reviewed `521f24c` and reported 10 problems. CI had passed on that commit. I reproduced all 10 there before accepting any fix. One of my tests expected the third problem, so I replaced it.

| Finding | Fix |
|---|---|
| P1: an old cancel panel could stop an attempt that it didn't show. | Compare a new copy of the run with the one the user confirmed before sending. |
| P1: one confirmation could send several requests. Holding Enter sent 20 in my test, and a redirect sent a second. | Each panel sends one request and then closes. Ignore held keys and refuse redirects. |
| P1: if a run went missing and came back, a second request could be sent before the first finished. | Track unfinished requests for each run, separately from the page. |
| P1: after **Back**, the browser could show private output again. | Remove it before the `pagehide` event finishes. |
| P2: partial replies were accepted, unknown 4xx replies counted as refusals, and a lost request was described as safe to try again. | Check every copy of a run, accept only known refusal codes, and say what's still unknown. |
| P2: after a history was replaced, a refused checkpoint could stay chosen. | Close the panel, and compare the run's history before sending. |
| P2: output could load without pausing, and missing output was requested forever. | Pause after 16 pages, and stop when no output can appear. |
| P3: a cancelled control code could hide the text after it. | End codes at cancel, substitute and 8-bit control characters. |
| P3: a checkpoint that worked could stay marked as refused, because resuming from the last step records no measurements. | Count verification and saved checkpoints as progress, but not `attempt_pinned`. |
| P3: the progress region wasn't there for screen readers until it had text. | Keep it on the page while it's empty. |

While fixing these, I found and fixed two more problems. If missing output was followed by a failed request, my first fix could stop loading for good. A panel opened during a request could also have been confirmed as soon as that request finished.

The web app couldn't fully close the gaps in the first and third findings. The API PR now does. **Second review, of `87069e3`:** neither run reached a verdict, so this isn't a complete review. The first was stopped with the thread. The second failed with a provider error, but had reproduced two problems in Chromium. I reproduced both with tests that fail on `87069e3`. CI had passed on that commit.

| Problem | Fix |
|---|---|
| After a lost reply, leaving the run and coming back removed the warning. | Keep these warnings for each run, separately from the page. |
| A cancel could be sent to a restored history for the same attempt, if it had grown past the one shown. | Before sending, check that the last event shown is exactly the same. |

I found and fixed two related problems. A later request that was refused replaced the warning. The warning also disappeared on a new attempt, which a late request could still affect.
**Third review, of `bc67bfa`:** Codex's safety filter stopped it before it reached a verdict, so this isn't a complete review either. Typecheck, all 99 Node tests and the build had passed. Its notes had no confirmed findings, but it was testing two timing cases. I reproduced both with tests that fail on `bc67bfa`.

| Problem | Fix |
|---|---|
| While activity was still loading, the check could use an event older than the confirmed run. A restored history could match at that event but be different after it, and a cancel was sent to one. | Require the confirmed run's own last event. |
| The run was loaded before the event was checked. If the attempt changed during that check, the cancel was still sent. | Check the event first, and load the run last. |


**Fourth review, of `9e7ca91`:** this one was complete, and its verdict was "changes needed". Codex verified the other recorded fixes, including **Back** in Chrome. I reproduced all five findings on `9e7ca91`, including its exact steps for the first one, where the cancel was sent.

| Finding | Fix |
|---|---|
| P1: a history that was restored and had grown between the last two checks looked like ordinary progress, so a cancel was sent to it. | Finish with one request for the confirmed event and everything after it. Codex suggested reading the run until two copies matched. During fast training or on a slow connection, they might never match, which would block a cancel. |
| P2: one lost-retry warning didn't say that the request could still arrive, and warnings disappeared while another request was pending. | Say it in both messages, and keep showing warnings. |
| P2: a run without `kind` was accepted, and so was a retry reply for the wrong attempt number. | Check every required field, and that the reply is the next attempt. |
| P3: after a lost cancel reply, the page said that the run "had already ended" without knowing that. | Only say what the run showed. |
| P3: output with an invalid `complete` value stopped loading. | Check `complete` and the byte offset before using the page. |


**Fifth review, of `706c3ee`:** this one was complete, and its verdict was "changes needed". CI had passed on that commit. Codex rated most of the findings as unlikely, including both P1s. I reproduced the six problems in the app, and checked the problem in the test with a fault.

| Finding | Fix |
|---|---|
| P1: a click on an old panel could use activity from a newer, restored history. | Use the run and activity that were shown together, and refuse activity that's out of date. |
| P1: a state change without a valid state was ignored, so a cancel was sent to a run that had been interrupted. | Require valid states, and compare them with the loaded run. |
| P2: about 2,000 new events blocked a cancel, such as after returning to an old tab. | Use a time limit instead of a page limit. |
| P2: a run with an incomplete request could crash the page. | Check the nested fields that the pages use. |
| P2: after confirming a cancel, **Keep run** only closed the panel. | Change it to **Close** once the request is sent. |
| P3: a lost-retry warning could give an old attempt as the current one. | Say "when last checked". |
| P3: the test for leaving the page couldn't count more than one output request. | Count every request that the page sends. |


**Sixth review, of `ca0c9ab`:** this one failed with a provider error before it reached a verdict, so it isn't a complete review. All its standard checks had passed, including 112 Node tests and 42 browser tests. Its saved notes had four problems. I reproduced all four on `ca0c9ab`.

| Problem | Fix |
|---|---|
| P1: if a queued run started while the button was held down, the panel's text changed, and the same click still cancelled the run. | Never change what the panel says a cancel does. Close it if that would be different. |
| P3: if the panel was closed during a cancel, keyboard focus was lost when the cancel finished. | Move the focus to the run's name when the focused button is removed. |
| P3: each request had its own time limit, so a check could take almost 30 seconds and still send. | Use one 10-second limit for the whole check, and refuse late answers. |
| P3: a state change that didn't follow the state before it was accepted. The real controller never sends one. | Check each change's earlier state. |


**Seventh review, of `498c222`:** this one was complete, and its verdict was "changes needed". CI had passed on that commit. I reproduced all seven findings there. Codex reproduced both P1s with the real controller.

| Finding | Fix |
|---|---|
| P1: the page could pair a run with a restored history's activity, and cancel the restored run. | Check that they're from one history before a panel can open. |
| P1: pressing Space on an unavailable button could confirm a retry if the button became available before Space was released. | A press only counts if the button was available, and said the same thing, when it started. |
| P3: if the page was busy near the time limit, the request could be sent after it. | Check the time as well as the timer. |
| P3: after a run had ended, a lost-retry warning still said that another attempt could start. | Use different wording for a run that has ended. |
| P3: a control character inside a color code left part of the code in the output. | Don't end codes at most control characters. |
| P3: events with no type, and changes the controller doesn't allow, were accepted. The real controller never sends either. | Check both. |
| P3: a setting named like a built-in JavaScript property could crash the Settings tab. The real controller refuses these. | Only look up names in the page's own lists. |

**Eighth review, of `13f1601`:** Codex's safety filter stopped it before it reached a verdict, so it isn't a complete review. CI passed on that commit, and so did the Node tests, typecheck and build that Codex ran. Its notes had five unfixed problems. Before changing any code, I reproduced the first and the screen reader problem on `13f1601`. Codex reproduced the second and the focus problem in Chromium. It found the time limit problem by reading the code.

| Problem | Fix |
|---|---|
| P1: during the first history check, an old run could be paired with a restored backup's activity, and a cancel stopped the restored run. The limits wrongly said this could only happen after the first check. | The controller checks the last event shown in the same transaction as the change. The page only pairs a run with activity that agrees with it. |
| P1: a press compared the button's text. Two checkpoints can be from the same step, so a different one could be sent. | Compare the checkpoint's ID. |
| P3: after a press that was abandoned, the next screen reader click could be ignored. | Keep pointer and key presses separate, and forget them once they end. |
| Not rated: keyboard focus was lost if the run went missing while the confirm button had focus. | Move it to the new page's heading, and back if the run returns. |
| Not rated: the time limit wasn't checked after the events were processed. | The page no longer checks before sending, so there's no limit to miss. |

Andrew then chose to make the controller check what the user saw, instead of adding more checks to the page. That's a separate API PR, which this one is on top of. It replaces several of the earlier fixes above: loading and checking the run and its events before sending, the 10-second limit, the second load of each history, the copy of the controller's state rules, and keeping each lost-request warning until the run ends.

**Ninth review, of `fb6dcc7`, with the API PR at `e32d13f`:** Gemini 4 Neon, through Cursor, reviewed both PRs. It hadn't written any of the code. The review was complete. Its verdict was "changes needed" for this PR, and "ready with minor notes" for the API PR. CI had passed on both commits. I reproduced all seven findings there. [The API PR's record](mf-006a-durable-jobs.md#cancel-and-retry) has its two, and these are the other five:

| Finding | Fix |
|---|---|
| P2: while Space was held, releasing another key made the page forget that press. Releasing Space could then confirm a choice that had changed or become available. | Track each key separately. |
| P2: if a run and its activity didn't agree, neither was marked as out of date. If the run then stayed the same, its activity was never loaded again, so the controls stayed unavailable. | Mark both as out of date and load everything again. |
| P3: if a mouse press was released somewhere else, a click from assistive technology that looks like a mouse click could be ignored. | Forget a pointer that's released away from the button. |
| P3: after a lost reply, the result looked certain if the run had ended. | Keep it marked as uncertain. |
| P3: if the user left a run and came back during a request, its result could take 10 seconds to appear. | Tell the open page when the reply arrives. |

I also found that cancelling one pointer forgot another that was still held, and reproduced it on `fb6dcc7`. Each pointer is now tracked separately too. An older history test used a run and event that disagreed, which the real controller never saves, so I corrected its data.

A new review needs to check these fixes.

### PR 4

Codex reviewed `acca4cc` and reported four problems. I reproduced each one with a test that failed on that commit, then fixed it.

| Finding | Fix |
|---|---|
| P2: if a run was saved but its reply was lost, and the controller restarted without a training runtime, the page hid the saved request. The controller still returns the original run for the same request and key. | The saved-request banner shows whatever else the page shows: loading, a load error, or training that isn't available. A browser test restarts the real controller without training, and sending again opens the original run. |
| P2: a late reply could clear a newer saved request, or open its run after the user had left. | A reply clears the saved request only if it still holds that request's key. It opens its run only if the page that sent it is still showing. |
| P2: the form could change while the dataset references loaded, so the review could mix the old request with the new recipe's name. | The form is locked while the references load. Any edit since the lookup started also discards its result. |
| P3: values such as `1e309` became `Infinity`, which JSON sends as `null`, so the recipe default was used silently. Large whole numbers could also be rounded. | Numbers must be finite, and whole numbers must be safe integers. |

Codex's second review, of `5aef8d9`, found two more problems. I reproduced both with browser tests that failed on that commit.

| Finding | Fix |
|---|---|
| P2: a page that had been left could still clear the saved request. Suppose its request was refused after the user returned and sent the same request and key again. The refusal removed the record of the resend. If that resend was saved but its reply was lost, a reload had nothing to send again. | A page that has been left never changes the saved request, whatever its reply. The new test sends the same request again, delivers the old refusal, loses the resend's reply and reloads. The saved request is still there, and sending it again opens the run. |
| P3: a success could arrive after the address had changed, but before the page closed, and overwrite where the user was going. | A success opens its run only if the page is still open and the address is still **Start a run**. The test changes the address without closing the page, which reproduces that window. |

Codex hasn't checked these changes yet.
