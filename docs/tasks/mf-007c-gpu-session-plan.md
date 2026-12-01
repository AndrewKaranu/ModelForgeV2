# MF-007c GPU session plan: checks V1–V7

Status: approved. Andrew approved the read-only pre-checks, then the session with headless Edge on Windows, on 2026-12-01. The session runs on PR 54's final code, after its review. The pre-checks have run, and their results are below. **All checks passed** on PR 54's final head, `215cd71`, on 2026-11-30. [The MF-007c record](mf-007c-run-views.md#pr-4-gpu-session) has the results.

This session completes issue 14's acceptance criteria. It checks the run views and start form with real Unsloth training on Andrew's PC, through the browser. [PR 54](https://github.com/AndrewKaranu/ModelForgeV2/pull/54) can't merge until every check passes on its final code.

## Which code it tests

- **Commit:** the final head of PR 54, after Codex's review and any fixes. It includes `main` at `838f3bb` or later, so PRs 1–3, the confirmed cancel and retry checks, and the training options route.
- **Changes after the session:** if the session finds a problem, fix it in PR 54 and rerun every affected check on the new commit. Adding only evidence and docs afterwards doesn't change the app code. Before committing the evidence, check that `apps/`, `packages/` and `runtimes/` match the tested commit. A test can't check this, because later PRs will change those folders.
- **Trainer:** PR 54 doesn't change the trainer, so the runtime is the one MF-006b verified.

## Before asking for approval (needs a separate OK)

These only read from the PC. I won't run them until Andrew says so.

1. **No other GPU job:** `nvidia-smi` shows no compute processes, and no ModelForge controller or worker is running in WSL. The controllers on ports 5189 and 5193 run on the Mac, so they don't count.
2. **Free space on `C:`:** check Windows drive `C:` with PowerShell, not WSL's virtual disk. Last time it had about 154 GB free. MF-006b's last session used about 25 GB, and this one should use about the same or less. WSL's disk file doesn't shrink by itself. If less than 50 GB would remain afterwards, stop and ask.
3. **`~/mf-003a` before:** list every file, folder and link with MF-006b's `folder_manifest.py`. Don't change anything.
4. **Kept folders:** confirm that the three MF-006b session folders are still there. Don't change them.

**Results, 2026-12-01.** Andrew approved these read-only checks, and they ran over SSH. Nothing on the PC was changed. The `~/mf-003a` list was written to a temporary file in WSL's `/tmp`, copied to the Mac's private scratchpad, then deleted from `/tmp`.

| Check | Result |
|---|---|
| GPU jobs | No compute processes in WSL, and no ModelForge controller or worker running. Windows lists only desktop apps using the GPU, such as the window manager, browsers and Wallpaper Engine. GPU use was 0%, with 1,205 MiB of the 8,192 MiB in use. The RTX 3070 Ti driver is still 610.88. |
| Listening ports in WSL | Only WSL's DNS. Port 8010 is free. |
| Free space on `C:` | 151.3 GB of 930.5 GB. About 126 GB would remain after a 25 GB session. |
| WSL's disk file | 71.9 GB and not sparse, unchanged. It would grow by about the session's size. WSL itself reports 886 GB free, but that's its virtual limit, not real space. |
| `~/mf-003a` | 40,233 entries. The list's SHA-256, `a84d5a36…b41f`, is identical to MF-006b's G0 list from 2026-11-29, so nothing in the folder has changed since then. |
| Kept folders | `562df1f-1` (16 GB), `e8a82de-1` (15 GB) and `e8a82de-2` (25 GB) are all there. |
| `~/mf-007c` | Doesn't exist yet. |

Desktop apps use about 1.2 GB of GPU memory. MF-006b's runs peaked at about 1.3 GB on an 8 GB card, so this is enough room. Games or other GPU-heavy apps shouldn't run during the session.

## Setup

Everything goes in a new folder, `~/mf-007c/<short-sha>-1/`, created only if it doesn't exist.

1. **Checkout:** clone the exact commit from a Git bundle. Run `uv sync --locked` for the controller and for `runtimes/unsloth`, copying packages instead of linking them. Don't install system packages.
2. **Caches:** copy the uv and model caches from `~/mf-006b/e8a82de-2/` without links, and use the model offline. Don't change that folder. This session won't test downloading the model again.
3. **Web app:** build it on the Mac from the same commit. Copy `dist` into the session folder, and check that every file's checksum matches the Mac build.
4. **State:** keep the data folder, GPU lock (`XDG_STATE_HOME`), caches and raw evidence inside the session folder.
5. **Controller:** run it with the environment's Python on `127.0.0.1:8010`, as MF-006b did, with `MODELFORGE_SFT_RUNTIME` set to the session's runtime.
6. **Tunnel:** forward a Mac loopback port with `ssh -L`. Closing the tunnel ends access from the Mac.

## How the checks run

A Playwright script on the Mac, `ui_session.mjs`, drives the real page through the tunnel. It uses the Chromium that the browser tests already use.

- **Through the page:** every action in V1–V6 goes through the page: importing data, starting, cancelling, retrying and opening output.
- **Through the API:** the script reads the API only to compare it with what the page shows.
- **On the PC:** a few read-only commands run over SSH. They compare output with `worker.log`, list processes and listening ports, and take folder manifests.
- **Stopping workers:** V2 stops the controller, and V3 stops the worker. These are the only actions outside the page, just as a crash would happen outside it. The script finds a worker by its attempt ID and process group, never by a saved process ID, as MF-006b's script did.
- **Passing:** each check has named conditions, and passes only if they all do. The script stops at the first failure, and I keep a record of it.
- **Rehearsal:** the script runs first on the Mac against the stand-in training stages, as the browser tests do. Any change to the script after the rehearsal means rehearsing again.

## Checks

The datasets are MF-003a's fixture conversations. They're imported through the page. Runs use the recipe's verified settings unless a check says otherwise, so their losses can be compared with MF-006b's saved runs.

| Check | Steps | Pass conditions |
|---|---|---|
| V1 | Import the training and validation fixtures on the Import page. On **Start a run**, choose both and keep the recipe. Under **Advanced settings**, change **Checkpoints kept**, which doesn't affect training. Review, and start. | The run's saved request has exactly the reviewed values: that one setting, the two references from `getDatasetVersionRef()`, and the name. The resolved settings show that value as chosen and the rest as recipe defaults. The run trains to success with no errors in the page. All 30 training losses, all 3 evaluation losses and the adapter match MF-006b's G3 run, which used the same data and verified settings. |
| V2 | Start a 900-step run from the page, with the settings of MF-006b's 900-step G12 run. A 120-step run trains in about a minute, which is too short for these steps. During training, close the browser and open it again. Then kill the controller and start it again. | The page shows the same run and attempt the whole time, and shows each activity item once, compared with the API's events. While the controller is down, the page keeps showing **Training**, and labels the old worker status as last known. Training continues on the same attempt, and every loss matches G12's 900-step run. |
| V3 | Start a 120-step run that saves every 10 steps, as G4 did. Stop the worker group after at least two checkpoints. Retry from the page, choosing the oldest available checkpoint. | The group's processes exit and the GPU lock is free. The page shows the interruption and its error. The retry starts from the chosen checkpoint and step, and trains only the later steps. The first attempt's losses, and every later loss, match G4's uninterrupted run. The chart reads attempt 1 at the checkpoint's step, and attempt 2 just after it. |
| V4 | In V2's run, open **Training output** before the controller restart, and let the run finish. | The API's whole output matches `worker.log` in length and SHA-256, and its last offset is the file's size. The page shows exactly the app's own cleaning of that raw text. Past the 500,000-character limit, it shows the end of the cleaned text and says earlier output isn't shown. The output isn't on the other tabs, in browser storage or in the address. |
| V5 | Open the finished run's **Model** tab. | Every file, size and checksum, the attempt, settings, datasets, metrics and reload check match the model manifest. The page doesn't claim the reload check shows quality. |
| V6 | Start another run, then cancel it from the page during training. | The page shows **Cancelled** with "The worker is still stopping", then shows the exit once the API's `worker_active` is false. The run has no model, and there's no retry button. |
| V7 | Throughout V1–V6, use the Mac through the tunnel. Separately, open the app in headless Edge on Windows (needs approval). | The Mac checks pass. Edge loads the run list and V1's run, and shows **Local controller connected**. The controller listens only on `127.0.0.1`. If headless Edge isn't approved or can't run, ask Andrew to open the page. Otherwise, Windows is reported as not tested. |
| After | Cancel anything still active, and wait until no worker is active. Stop the controller and close the tunnel. List `~/mf-003a` again. | No ModelForge process is left running. The `~/mf-003a` lists before and after are identical. The MF-006b folders are unchanged. |

**Headless Edge:** this works as it did for MF-006b. It uses a new temporary profile and opens only `http://localhost:8010`. It doesn't use Andrew's profile or sign-ins. I'll delete only that temporary profile afterwards. It's the only part of the session that writes outside the session folder.

## Scripts and rehearsal

The scripts are in [`evidence/mf-007c/session/`](evidence/mf-007c/session):

| Script | Purpose |
|---|---|
| `ui_session.mjs` | Runs V1–V7 and `after` through the page, on the Mac. It reads a config file with the address, the session folder, the references and the run lengths. It saves each check's named conditions, the commit and both scripts' checksums. It never saves raw output. |
| `target.py` | Runs on the training machine, using only the standard library. It starts and kills the session's controller, kills an attempt's worker group as MF-006b did, and gives `worker.log`'s size and checksum. It also lists listening addresses and leftover processes. Every command uses only the session folder. |

**Rehearsal, 2026-12-01:** every check passed against the real controller and the stand-in training stages, on the Mac, with 61 conditions in all. The stand-in's losses are 1/step, so the rehearsal compared with those. V6 saw the worker still stopping before its exit was confirmed. The results had no raw output. V1 then ran again in real mode against the stand-ins, to exercise the real comparisons. It failed on exactly the four conditions that compare with G3's losses, evaluation losses and adapter, and passed the other nine.

## Evidence

After the checks, the controller is started again briefly, and each run is exported through the API. Only results that are safe to commit go into `docs/tasks/evidence/mf-007c/`:

- **Copied:** each check's conditions, the commit, script checksums, and each run's record, attempts, checkpoints, preflight reports, model manifest and events. The API gives each checkpoint's manifest reference, not the manifest itself.
- **Output as checksums:** V4's output is compared by checksum and byte count. Raw output stays in the private session folder.
- **Never copied:** weights, databases, dataset text, local paths or tokens.

Tests will recheck the main claims against the saved events and manifests, as `tests/test_mf006b_evidence.py` did. They can't prove that the GPU runs happened, so the raw folder stays on the PC for review.

## Not covered

- a full WSL2 shutdown (never run `wsl --shutdown`)
- other GPUs or precisions
- downloading the model again
- Safari, Firefox and screen readers
- choosing older dataset versions, which the API can't list yet
- multiple GPUs and cloud workers

## Estimates

- **Time:** setup takes about 30 minutes, mostly copying the environments. The checks take about 45–60 minutes, because the 120-step runs take the longest. Collecting the evidence and writing it up takes about 30 minutes.
- **Disk:** about 25 GB, mostly the two environments and the model cache. Checkpoints and models are small.
