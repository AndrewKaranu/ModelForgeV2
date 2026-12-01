# MF-004a GPU session plan: checks E1–E8

Status: complete. **Every check passed** on `c2b57da` on 2026-12-01, with 77 conditions. The first attempt failed before anything ran, because WSL had stopped the idle distro. [The MF-004a record](mf-004a-evaluation.md#gpu-session) has both results. Andrew approved rerunning the failed CI job, then running the session only if it passed. It did. The scripts were rehearsed on the Mac on 2026-12-01. Andrew approved the read-only pre-checks, which have passed. Their results are below.

**Approvals needed, each separately:**
1. the read-only pre-checks on the PC (approved, and done)
2. the session itself (approved on condition that the CI rerun passed, and done)

This session checks evaluation with real Unsloth training and generation on Andrew's PC, through the browser. [PR 57](https://github.com/AndrewKaranu/ModelForgeV2/pull/57) can't merge until every check passes on its final code. Issue 15 asks for one small domain suite, run against the exact base revision and the adapter with fixed settings. Its per-example outputs, metrics and protocol must be saved, and failed or missing results must be shown.

## Which code it tests

- **Commit:** PR 57's final head, currently `c2b57da`. It includes `main` with PRs 55 and 56. The session starts only after CI passes on that commit and Codex's checkout has pulled it.
- **Changes after the session:** if the session finds a problem, fix it in PR 57 and rerun every affected check on the new commit. Adding only evidence and docs afterwards doesn't change the app code. Before committing the evidence, check that `apps/`, `packages/` and `runtimes/` match the tested commit.
- **Trainer:** PR 56 split the model loader, which changes the trainer fingerprint. E1 therefore trains a new adapter on this commit, and compares it with MF-006b's G3 run before any evaluation.

## Pre-checks (need a separate OK)

These only read from the PC.

1. **No other GPU job:** `nvidia-smi` shows no compute processes, and no ModelForge controller or worker is running in WSL.
2. **Free space on `C:`:** check Windows drive `C:` with PowerShell, not WSL's virtual disk. After MF-007c it had 136.5 GB free. This session should use about 15 GB, like MF-007c's folder (14 GB). WSL's disk file doesn't shrink by itself. If less than 50 GB would remain, stop and ask.
3. **`~/mf-003a` before:** list every file, folder and link with MF-006b's `folder_manifest.py`, and compare it with the last list, which has SHA-256 `a84d5a36…b41f`. Don't change anything.
4. **Kept folders:** confirm that `~/mf-006b/562df1f-1`, `e8a82de-1` and `e8a82de-2`, and `~/mf-007c/215cd71-1`, are still there. Don't change them.
5. **`~/mf-004a`:** confirm it doesn't exist yet.

**Results.** The PC was offline on the first try. The checks ran over SSH once Andrew said it was back. The `~/mf-003a` list went straight to the Mac's private scratchpad, so nothing was written on the PC.

| Check | Result |
|---|---|
| GPU jobs | WSL reports no compute processes, and no ModelForge controller or worker is running. GPU use was 0%, with 955 MiB of 8,192 MiB in use. The RTX 3070 Ti driver is still 610.88. |
| Listening ports in WSL | Only WSL's DNS. Port 8010 is free. |
| Free space on `C:` | 141.6 GB of 930.5 GB. About 126 GB would remain after a 15 GB session. |
| WSL's disk file | 85.7 GB. It would grow by about the session's size. |
| `~/mf-003a` | 40,233 entries. The list is byte-for-byte identical to the one taken after MF-007c's session (SHA-256 `a84d5a36…b41f`). |
| Kept folders | `~/mf-006b/562df1f-1` (16 GB), `e8a82de-1` (15 GB) and `e8a82de-2` (25 GB), and `~/mf-007c/215cd71-1` (14 GB), are all there. This checked that they exist and their sizes, not every file. |
| `~/mf-004a` | Doesn't exist yet. |

**CI on `c2b57da`:** the pull request run passed. The push run failed one Python test, `test_a_lost_worker_group_resumes_from_its_last_checkpoint`. The commit changes only files in `apps/web`. The log fits a race in the test: it kills the workers as soon as the stage signals step 5, which can be before the supervisor records the step-4 checkpoint. The run then resumes from step 2. This hasn't been reproduced, so the cause isn't proven. The failed job passed when rerun as attempt 2, before the session started. That doesn't prove the cause or fix the test.

## Setup

Everything goes in a new folder, `~/mf-004a/<short-sha>-1/`, created only if it doesn't exist. This is the same setup as MF-007c.

1. **Checkout:** clone the exact commit from a Git bundle. Run `uv sync --locked` for the controller and for `runtimes/unsloth`, copying packages instead of linking them. Don't install system packages.
2. **Caches:** copy the uv and model caches from `~/mf-007c/215cd71-1/` without links, and use the model offline. Don't change that folder.
3. **Web app:** build it on the Mac from the same commit. Copy `dist` into the session folder, and check that every file's checksum matches the Mac build.
4. **State:** keep the data folder, GPU lock (`XDG_STATE_HOME`), caches and raw evidence inside the session folder.
5. **Controller:** run it with the environment's Python on `127.0.0.1:8010`, with `MODELFORGE_SFT_RUNTIME` set to the session's runtime. The runtime has `eval_stage.py`, so evaluation is available.
6. **Tunnel:** forward a Mac loopback port with `ssh -L`. Closing the tunnel ends access from the Mac.
7. **Keep the distro running** (added after the first attempt): hold one WSL connection open with a time-limited `sleep`, and stop it afterwards. Otherwise, WSL can stop an idle distro and end the controller. This changes no WSL settings.

No Windows browser is used this time, so nothing is written outside the session folder.

## How the checks run

A Playwright script on the Mac, `ui_session.mjs`, drives the real page through the tunnel.

- **Through the page:** every action goes through the page: importing the three fixtures, training, evaluating, retrying, cancelling and comparing.
- **Through the API:** the script reads the API only to compare it with the page. The one exception is E7's refusal, which the page already blocks. That request is sent to the API to show that the controller refuses it too.
- **Crashes:** E4 kills an evaluation's worker group, and E5 kills the controller. These are the only actions outside the page. They run on the PC through `target.py`, which finds a worker by its attempt and process group, as before.
- **Outputs:** model outputs are compared only by SHA-256. The results never contain output text.
- **Passing:** each check has named conditions, and passes only if they all do. The script stops at the first failure and keeps a record of it.

## Checks

The data is MF-003a's training and validation fixtures and MF-004a's held-out test suite of 32 rows, all imported through the page. Evaluations use the product's default protocol: greedy decoding, up to 256 new tokens, the recipe's sequence limit, and the adapter's quantization and precision.

| Check | Steps | Pass conditions |
|---|---|---|
| E1 | Import the three fixtures. Start a run with the recipe's settings, as G3 did. Evaluate the base model on the test suite from **Start an evaluation**. Then evaluate the adapter, starting from the run's Model tab. Open the adapter's Results, choose the baseline, and open the comparison. | Training uses no changed settings. Its training and evaluation losses and its adapter match G3 exactly. Both evaluations succeed on attempt 1, and each request is exactly what the page showed. Each report has exactly one result per suite row. Both share one protocol checksum, with greedy decoding, 256 tokens, the recipe's sequence limit, and the adapter's quantization and precision. The adapter report names the training run's saved adapter, both use the exact pinned base, and the overlap is 0. The adapter changes at least one output. The comparison API says the pair is comparable, its counts are the reports' counts, and each row's change follows the two reports. The pages show the same counts, offer only this baseline, and list the improved and regressed cases. The scores and evaluation times are recorded, but they aren't pass conditions. |
| E2 | Evaluate the base model again from the page. | Same protocol checksum. Every output's SHA-256 and every count are identical to E1's base evaluation, so greedy decoding is repeatable on this runtime. |
| E3 | After `after`, run `e3_diagnostic.py` on the PC with the controller stopped. It's a diagnostic, outside the product, as Andrew decided. | No pass conditions. It records how G11's 12 validation rows score with the product's settings, and whether G11's own method still gives the same output hashes as MF-006b's `held-out.json`. Any difference is explained in the record. |
| E4 | Evaluate the base model from the page. After 5 cases, kill the attempt's worker group. Retry from the page. | Every worker process was in the supervisor's group, and they all exit with the GPU lock free. The run is interrupted with `worker_disconnected`, can be retried and has no report, and the page shows the error. The retry evaluates every case once from case 1. Its report belongs to attempt 2, and its outputs match E1's base evaluation. |
| E5 | Evaluate the adapter from the page. After 3 cases, once the page shows **Evaluating**, kill the controller, then start it again. | While the controller is down, the page keeps **Evaluating** and labels the worker status as last known. The evaluation finishes on the same attempt, with complete events in order and every case counted once. Its outputs match E1's adapter evaluation. |
| E6 | Start a training run with the recipe's settings. After 3 training steps, start a base evaluation from the page. Watch both until they end. | The evaluation waits in the queue while training runs. The two are never active together. The evaluation launches only after the training worker is released. Both succeed. |
| E7 | Evaluate the base model, and cancel it from the page once it shows **Evaluating**. Then try to evaluate the adapter on its own training data. | The evaluation is cancelled with no report, its worker exits, and there's no retry button. Results say no report was saved. The page won't start the training-data evaluation. The controller refuses it with `config_invalid` on `suite`, and no run is created. |
| E8 | Open both E1 reports' Results. Visit the run list, Overview and Settings pages. | Results show every count and the protocol checksum. Outputs appear only on the Results and comparison pages, never in other pages, browser storage or the address. The controller listens only on loopback. |
| After | Cancel anything still active, and wait until no worker is active. Stop the controller. List `~/mf-003a` again. | No ModelForge process is left. The `~/mf-003a` lists before and after are identical. The kept folders are unchanged. |

**Timing:** E4, E5 and E7 interrupt an evaluation partway through. Base replies can run to 256 tokens, so a base evaluation should take a few minutes. If the adapter's evaluation in E5 finishes before the controller stops, the check still holds: the page keeps its last known state, and the journal is read after the restart.

## Scripts and rehearsal

The scripts are in [`evidence/mf-004a/session/`](evidence/mf-004a/session):

| Script | Purpose |
|---|---|
| `ui_session.mjs` | Runs E1, E2, E4–E8 and `after` through the page, on the Mac. It saves each check's named conditions, the commit, the run IDs and the three scripts' checksums. |
| `target.py` | MF-007c's script, extended to find the evaluation stage's processes. It starts and kills the controller, kills an attempt's worker group, and lists listening addresses and leftover processes. A rehearsal-only command releases a waiting stand-in stage. |
| `e3_diagnostic.py` | E3, run on the PC with the runtime's Python. It reads the adapter by its manifest reference from the session's store and checks every file. It prints counts and hashes only. |
| `e3_limit.py` | Added during the session. It reruns the unchanged E3 script with a 64-token limit, to explain why some base outputs differed from G11's. |
| `collect.py` | Runs on the Mac after the checks. It exports each run through the API, and replaces every model output with its SHA-256. |

**Rehearsal, 2026-12-01:** run on the Mac against the real controller and the stand-in stages, on PR 57's head plus the review fixes, `c2b57da`.
- **Result:** every check passed, with 75 conditions in all.
- **Fixes to the script:** the rehearsal found three problems in the script itself, all fixed. It expected a base request without the stored default quantization. In E5 and E7 it acted before the page had seen the evaluation running, so the page rightly still showed "Queued", and a cancel confirmed from that view was rightly refused.
- **Privacy:** the results contained no stand-in output.
- **Real mode:** E1 then ran in real mode against the stand-ins. It failed on exactly the three conditions that compare with G3's losses, evaluation losses and adapter, and passed the other 23.
- **Export:** I added `collect.py` after the first rehearsal, then rehearsed everything again. All 75 conditions passed again. The export covered all nine runs and contained no model output.
- **E3:** it can't run without the GPU. It compiles and imports on the Mac, and its model code follows G11's, which ran on the PC.

## Evidence

After E3, the controller is started again briefly, and each run is exported through the API. Only safe results go into `docs/tasks/evidence/mf-004a/`:

- **Copied:** each check's conditions, the commit, script checksums, E3's counts and hashes, and each run's record, attempts, preflight reports and events.
- **Reports:** each report's protocol, checksum, totals and lineage are copied, with each output replaced by its SHA-256. Raw reports stay in the private session folder.
- **Never copied:** output text, weights, databases, dataset text, local paths or tokens.

Evidence tests recheck the claims from those files, as `tests/test_mf007c_evidence.py` does. They can't prove that the GPU runs happened, so the raw folder stays on the PC for review.

## Not covered

- a full WSL2 shutdown (never run `wsl --shutdown`)
- other GPUs, precisions or recipes
- other reply limits or quantization, which are allowed but not exercised
- hosted models, judges and general benchmarks
- Safari, Firefox, Windows browsers and screen readers

## Estimates

- **Time:** setup takes about 30 minutes. The checks take about 45–60 minutes: two training runs of about a minute each, and seven evaluations of a few minutes each. E3, collecting evidence and writing up take about 30 minutes.
- **Disk:** about 15 GB, mostly the two environments and the model cache.
