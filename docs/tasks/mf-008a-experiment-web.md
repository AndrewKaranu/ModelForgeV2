# MF-008a Experiment browser flow

Status: Review. Uncommitted diff on `mf008a-experiment-web`, stacked on `dfeeb8c` (the [experiment API](mf-008a-experiment-api.md), PR 66). [ModelForgeV2 #16](https://github.com/AndrewKaranu/ModelForgeV2/issues/16)

Owner/tool: Grok Build agent
Reviewer: not yet assigned
Dependencies: PR 66 (`/api/experiments` routes and the generated `runs` client)
Branch and worktree: `mf008a-experiment-web`, a scratch worktree. The parent handles publication.

## Outcome

A user can start an experiment from the browser and follow it to a downloadable adapter. They choose saved training, validation, and 1 to 4 test-suite versions, a mode, and the usual training settings. The experiment page shows one timeline with progress and the next step, offers only the controls the plan allows, compares each suite with the reason for any mismatch, and offers the adapter ZIP once training has succeeded and no suite is pending.

## What changed

Browser UI only. No backend, contract, migration, or generated client files changed.

- **Routes and navigation.** `#/experiments` (list), `#/experiments/new` (start), `#/experiments/new?revise=<revision>` (revise), and `#/experiments/<revision>` (one revision). Experiments has its own section in the sidebar.
- **Start form** ([`start-experiment.tsx`](../../apps/web/src/experiments/start-experiment.tsx)):
  - Modes are radio choices, each with what it does: automatic, pause after the baseline, or manual.
  - Training, validation, and each suite pick a dataset and then one of its saved versions, newest first. Split outputs are separate datasets, so they appear here too.
  - From 1 to 4 suites. Before sending, the form refuses a missing version, a repeated suite, a suite that is the training or validation version, and a reply limit outside 1 to 2048. The server still checks overlap by content and reports it on the suite.
  - Recipe, length, and advanced settings use the run form's own `TrainingControls`, which was extracted from [`start-run-page.tsx`](../../apps/web/src/runs/start-run-page.tsx) with the same markup. `buildRequest` sends only the settings that differ from the recipe's defaults.
  - Review fetches each version's reference from the server and checks it against the manifest shown. Nothing is worked out in the browser. The review heading takes focus when it appears, and **Change inputs** puts focus back on **Review**.
  - One dataset can supply both the training and the validation version, as long as the versions differ (`buildRequest(…, { sameDataset: 'allowed' })`, then `checkExperiment` refuses the same version twice). The standalone run form still refuses the same dataset, because it picks whole datasets.
  - **Lost replies and reloads.** The request and its `Idempotency-Key` are saved in `sessionStorage` (`modelforge.pending-experiment.v1`) and read back before sending. If it can't be saved, nothing is sent and the page says so, because a request that can't be repeated could create an experiment the user never sees. Until a sent request is confirmed, the page offers **Send it again** with the same key, or **Dismiss it**. Only answers that prove nothing was created clear it. A lost connection keeps it. A reply is acted on only while the hash the form was mounted at (`route`, passed from `main.tsx`) is still open, not a hash rebuilt from the `revise` parameter.
  - Server problems are placed on their field (`suites[i]`, `max_new_tokens`, and training paths with or without a `training` prefix). Anything else goes in the summary, which receives focus.
  - **Revise** opens the same form filled from the revision's inputs and posts to `reviseExperiment` with its own saved key. The form only appears while the revision offers `revise`.
- **Experiment page** ([`experiment-page.tsx`](../../apps/web/src/experiments/experiment-page.tsx)):
  - It polls every 2 seconds while something can change, otherwise every 10, and wakes when the tab is visible again. A reload or another tab shows the same state, because everything comes from `getExperiment`.
  - The experiment view is shown as soon as it loads. The comparisons load afterwards, on their own, and are checked against the revision; a failed or refused comparison request shows a notice in the comparison section and never hides a newer experiment view. A refresh that started before a control was sent, or before its answer was shown, is dropped (a generation counter), so a late poll can't put back the state from before an approval, retry, or cancel.
  - **Next step** gives one sentence from the phase and the offered actions, such as which approval is due, which run to retry, that revise waits for other runs, or a saved dispatch error that the controller will retry. Superseded revisions link to the latest revision and take only cancel.
  - **Controls** come only from `actions`: approve the named stage, retry an interrupted run, revise, and cancel. After any failure the page refreshes. It says that nothing changed only for codes that prove it.
  - **Retry** first loads the run, its last event (which must agree with the run), and for training runs its attempts and checkpoints. It then shows a confirmation naming the attempt it would start, the event it was last seen at, and exactly where it starts: the current attempt's newest available checkpoint, else the checkpoint it started from, else the beginning (`plannedStart`). Confirming sends only that snapshot: `expected_attempt_id`, `expected_event`, and `start_from: checkpoint` with the ID or `start_from: beginning`. `latest` is never sent, so the controller can't start somewhere the user didn't see. If the checkpoint the attempt started from was removed, nothing is guessed: the page points to the run page to choose. While the confirmation is open, each refresh re-reads the run; a new attempt, event, or state closes it with a note, as does the experiment no longer offering that retry. Nothing about it survives a reload.
  - **Cancel** needs a second confirmation, which is about one state of the experiment (`cancelEffectKey`: phase, cancel intent, and which runs have started or ended). If a refresh shows that changed, for instance an approval from another tab, the confirmation closes with a note and nothing is sent.
  - Both confirmations open with focus on the safe choice (**Keep it running**, **Don’t retry**), close on Escape, and put focus back on the button that opened them, or on the experiment's name if that button is gone.
  - **Timeline**: a `<progress>` of finished runs, and the baseline, training, and adapter stages with each step's state, run link, and saved error.
  - **Comparison by suite**: comparable suites show the counts table and link to the existing case comparison. Incomparable suites show a table of `differences` (setting, base, adapter) and the server's reasons, with no counts. Unavailable and pending suites say what they're waiting for.
  - **Adapter**: once the training step has succeeded and every suite has a non-pending comparison, the page shows the existing `AdapterDownload` button and a link to the run's Model tab. The text says the ZIP is the run's own export and that there is no experiment-level export, receipt, or report.
- **Logic** ([`experiment-data.ts`](../../apps/web/src/experiments/experiment-data.ts)) is pure and unit tested: routes, form checks, field placement, filling the form from a revision, reply outcomes, timeline, next step, download readiness, the retry plan and its staleness, and when cancel is offered and its confirmation stays valid.
- [`start-run.ts`](../../apps/web/src/runs/start-run.ts): `buildRequest` takes an optional `{ sameDataset: 'allowed' }`. The default is unchanged, and the run form doesn't pass it.

## Independent review fixes

A Codex review of the first diff raised six issues. All are fixed in the browser code; none needed a backend change.

1. Retry sent `start_from: latest` after a single read of the run, with no confirmation. Now it resolves the run, event, attempts, and checkpoints first, shows exactly what it would send, sends only that, and closes itself when a refresh shows the run or the experiment changed.
2. The experiment view and the comparisons were one fetch, so a comparison failure hid a newer view, and a poll that started before a control could overwrite the control's answer. They're separate now, and refreshes from before a control are dropped.
3. The cancel confirmation stayed open across phase changes. It now closes when what a cancel would do changes. **No backend guard was added**, on purpose: `POST /experiments/{id}/cancel` takes no body, and a conditional cancel (an expected phase or step set) would be a contract change to the API and the generated client, which this task doesn't own (PR 66 does). It would also have to keep two existing behaviours: cancel is replayable (repeating it is safe, `COALESCE(cancel_requested_at, …)`), and a superseded revision still accepts it so a sibling run can be stopped. The remaining window is one request in flight, and a cancel's effect is bounded to this revision's own unfinished runs; a cancel that lands after everything finished records intent and shows the revision as cancelled without touching any saved run or artifact. If the parent wants the guard, the smallest shape is an optional `expected_phase` in the cancel body, checked inside the same `ledger.transaction()` as the update and ignored when absent, which keeps replay and superseded cancel working.
4. A request was sent even when `sessionStorage` refused it, and the "still on this page" check compared against a hash rebuilt from the `revise` parameter. Now a request is sent only after it's saved and read back, and the check uses the hash the form was mounted at.
5. The run form's "different dataset" rule blocked a valid experiment that trains and validates on two versions of one dataset. The experiment form allows it and refuses only the same version twice. The run form is unchanged.
6. Focus: the review heading takes focus and **Change inputs** returns it; confirmations open on the safe choice and return focus to their opener.

## Verification

Everything ran on CPU, in this worktree, with temporary data folders. Nothing used `~/.modelforge`, a GPU, real data, or the network.

- `npm --prefix apps/web run typecheck`: exit 0.
- `npm --prefix apps/web test`: 141 tests passed, 131 existing and 10 in [`tests/experiments.test.mjs`](../../apps/web/tests/experiments.test.mjs). The three added for the review cover: one dataset supplying two versions while the run form still refuses it; the retry plan (own checkpoint, starting checkpoint, removed checkpoint → null, unknown attempt → null, evaluations restart), `agrees`, `retryBody`, and `retryStale`; `canCancel`, `cancelEffectKey` (changes on phase, cancel intent, and a run ending, not on queued → running), and `offersRetry`.
- `npm --prefix apps/web run build`: built.
- **Browser test extended, not run here.** [`e2e/experiments.mjs`](../../apps/web/e2e/experiments.mjs) is in `test:e2e`. Chromium can't start in this agent's sandbox (`bootstrap_check_in … Permission denied`), and running it outside the sandbox wasn't approved in this session. The parent reported the earlier version passing in a focused Chromium run; its fixes (publish key from the import ID, waiting for the list) are kept. The test now covers, in order:
  - Refusing the training dataset's only version as validation ("Choose a different version, or none."), and a suite equal to the training version.
  - The review heading taking focus, and **Change inputs** returning it to **Review**.
  - `Storage.prototype.setItem` throwing: nothing is sent, nothing is saved, no experiment exists.
  - A lost create reply, a reload, and **Send it again**, with one experiment created from identical bodies and keys.
  - Pause after the baseline, a reload, then approval while a refresh is delayed by 3 s: the **Approve training** button never comes back for 4.5 s after the approval.
  - Both suites comparable; the download's URL is `/api/runs/{training run}/export` and the readiness route answers 204; a reload shows the comparisons and the download again; opening the changed cases.
  - An fp16-trained adapter reported as incomparable on `precision`, with no counts.
  - An interrupted baseline (stand-in `runtime_fault`): the confirmation names attempt 2, "from the beginning", and the event number; focus is on **Don’t retry**; a reload forgets it; closing returns focus to the button; confirming posts exactly `{ run_id, expected_attempt_id, expected_event, start_from: 'beginning' }`, the run reaches attempt 2, and the experiment reaches compare.
  - A second interrupted baseline retried through the API while the confirmation is open: it closes with a note, nothing was posted from the page, and no retry button remains.
  - Manual mode: the cancel confirmation opens on **Keep it running** and returns focus to **Cancel experiment**; approving the baseline through the API while it's open closes it with a note, with `cancel_requested` still false; a confirmed cancel reaches `cancelled` with only the baseline step bound to a run.
  - Five experiments in the list, and the not-found page.
- **API dry run of the new browser steps** (a throwaway script outside the repository, using the test controller `tests/sft_controller.py` with stand-in stages, 8 s): the interrupted baseline's run was `interrupted` at attempt 1, event 7, and `GET /runs/{id}/events?after=6&limit=1` returned that event; a retry naming a different attempt was refused `409 attempt_changed`; the confirmed retry with `start_from: beginning` reached `compare` with the suite `comparable` and the run at attempt 2; readiness answered 204 and the export 200 with `attachment; filename="modelforge-<run>.zip"`; approving the manual baseline moved the phase off `awaiting_approval` (step `queued`); cancel then reached `cancelled` with only the baseline step bound.
- The earlier dry run of the original flow (idempotent create, approval, comparable suites 31/32 → 32/32, fp16 incomparable, manual cancel) still stands; nothing it exercised changed on the server.

## Not done, blocked, or uncertain

- **Run the browser tests**, outside a restricted sandbox: `npm --prefix apps/web run build && npm --prefix apps/web run test:e2e`. The existing `start-run.mjs` e2e also covers the `TrainingControls` extraction, and wasn't run here either. Timing assumptions worth watching in the new steps: the delayed-refresh check assumes the stand-in training takes longer than 4.5 s to reach a state that re-offers any approval (it never does, so the check is strict), and the stale-retry and cancel-invalidation steps dispatch a synthetic `online` event to ask for a refresh instead of waiting for the 10 s idle poll.
- **No conditional cancel on the server.** See review fix 3 for the rationale and the smallest shape if the parent wants it.
- **No experiment-scoped export, receipt, or full report.** The API never offers `export`, and comparisons aren't saved as evidence. The page downloads the training run's existing export and says so.
- **Retry offers one start, not a choice.** It names the checkpoint `latest` would use and sends that ID. Choosing another checkpoint still happens on the run page, and if the starting checkpoint was removed the page sends nothing and points there.
- **No live step count for a running run.** The timeline shows states. Step and case progress are on the linked run page.
- **The list has no names.** `ExperimentSummary` has no label, so the list shows the experiment ID, revision, mode, and phase.
- **Precision isn't pinned** (MF-004a). The UI only reports a mismatch after the adapter is evaluated.
- No GPU run, so nothing here claims trainer or numerical compatibility.
