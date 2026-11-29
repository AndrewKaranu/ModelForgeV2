# MF-006b Run Unsloth training through durable jobs

Status: In progress. PR 1 of 5 merged in [PR 35](https://github.com/AndrewKaranu/ModelForgeV2/pull/35). PR 2 is ready for review. Training can't be started yet.

Owner/tool: Claude Code
Reviewer: Codex (suggested)
Milestone: First SFT experiment
Dependencies: [MF-003a](mf-003a-unsloth-spike.md), [MF-006a](mf-006a-durable-jobs.md), and [MF-002d](mf-002c-training-contracts.md#chat-template-arguments), all merged
Issue or PR: [#13](https://github.com/AndrewKaranu/ModelForgeV2/issues/13)
Base commits: `c7995f4` for PR 1 and `673a658` for PR 2
Branches and worktree: `claude/epic-napier-8ade35` for PR 1 and `mf-006b-pr2-preflight` for PR 2, both in `.claude/worktrees/epic-napier-8ade35`

## Outcome

Unsloth training runs through the durable job system. It survives browser disconnects and controller restarts, and resumes only from verified checkpoints. Each published adapter links to the attempt that made it.

## Approved decisions

Andrew approved this plan on November 29, 2026. Each item names the PRs that add it. Anything for PR 3 or later isn't implemented yet.

- **Where it runs:** the controller and worker run together in WSL2, and the API stays on loopback. A small host class keeps the boundary open for remote workers. The Mac connects through an SSH tunnel.
- **Processes (PR 3):** each attempt gets its own supervisor, which uses the locked runtime's Python. It runs `preflight`, `train`, and `verify` as separate processes. Workers write a numbered journal, and only the controller opens SQLite. File locks show whether processes are still running. Last contact is for display only and never changes the run state.
- **GPU (PR 3):** one lock per user account, outside the data directory, stops two jobs from using the GPU at once. A new job can't start until every process from the last one has exited, even after cancellation. MF-004a must use the same lock.
- **Saved values (PRs 3 and 4):** each attempt saves its resolved config and measured runtime before training, and they can't be replaced. Resume uses the saved config. The runtime will also record the Python version and a hash of the trainer source, so any change to either blocks resume.
- **Checkpoints (PR 3):** checksum every file when publishing, and check them all again before building the trainer. If a checkpoint fails, the run stays interrupted until the user chooses what to do. It never switches checkpoints on its own. By default, a retry uses the current attempt's newest available checkpoint. If it has none, the new attempt starts where the current one did. Andrew approved this change during PR 1 review, so a retry never returns to a checkpoint the user skipped. Keep the newest `keep_checkpoints` checkpoints, and keep the manifests and history for the rest.
- **Base model (PRs 2 and 4):** training and verification load the pinned snapshot by its local path, offline. Saved adapter configs record the repository and revision. MF-003a copied `loaded_base_revision` from its config, so it doesn't prove which revision was loaded.
- **Prompts (PR 2):** all rendering uses the recipe's `chat_template_kwargs`. Version 1 of `llama-3.2-1b-instruct-qlora` is refused everywhere.
- **Tool results (PR 2):** pass `ToolResult.content` unchanged as a string in training and inference. Tool-call arguments stay objects. Version 2 was verified with strings, so it doesn't need a new version. The Llama template JSON-encodes strings again, so its prompts contain extra escape characters, but those tokens receive no loss. Any change needs a recorded recipe setting, a new recipe version, and new GPU evidence.
- **Row checks (PRs 2 and 3):** check every row in both datasets before training. Never drop or truncate rows. The pinned Llama template leaves out assistant text when the message also has a tool call, and it allows only one call per message. Rows like these are refused and listed by ID.
- **Training output:** users can choose to view an attempt's raw terminal output in the app. PR 1 defines the API route, PR 3 reads the output, and MF-007c builds the view. Raw output never goes into events, controller logs, exports, fixtures, or committed evidence. PR 36 added the `Host` and `Origin` checks that PR 4 needs.
- **Dependencies:** don't add any to the root project, not even for development. `runtimes/unsloth/uv.lock` records them, so any change means a new runtime ID and GPU check.

## PRs

| PR | Scope | Status |
|---|---|---|
| 1 | Run contracts, SQLite migration, and read API | Merged in [PR 35](https://github.com/AndrewKaranu/ModelForgeV2/pull/35) |
| 2 | Rendering, masks, base lookup, and dataset and worker checks | Ready for review |
| 3 | Supervisor, journal, recovery, checkpoints, resume, and output reader | Not started |
| Separate | `Host` and `Origin` checks, required before PR 4 | Merged in [PR 36](https://github.com/AndrewKaranu/ModelForgeV2/pull/36) |
| 4 | Unsloth stages and the first GPU checks | Not started. Each GPU session needs Andrew's approval. |
| 5 | Full GPU acceptance and evidence | Not started. Each GPU session needs Andrew's approval. |

PR 1 doesn't include training, preflight checks, saving or loading checkpoints, reading output, UI changes, or GPU work. It doesn't change recipes, dependencies, the spike, or MF-003a evidence.

## What other tasks need

**[MF-007c](https://github.com/AndrewKaranu/ModelForgeV2/issues/14)** can use the [run client](../../apps/web/src/api/generated/runs) and [example responses](../../contracts/fixtures/runs) after contract review. PR 1 owns the shared schemas and generated client, so agree on changes there before relying on them.
- Show run state, last contact, and `worker_active` separately. A cancelled run can still be stopping, and a running one can be disconnected. `worker` covers only the current attempt, so it can be null while an earlier attempt's process keeps `worker_active` true. CPU runs always have a null `worker` and `worker_active: false`, even while running.
- Check the error `code`, not just the status. `503` can mean `training_unavailable`, where the request was valid but no run was created, or `run_storage_unavailable`.
- The generated client can retry without a body. It leaves out the JSON header, and the API also accepts an empty JSON body.
- Order events by `sequence`, and continue with `next_after`. Identify metrics by attempt ID and step, because resumed attempts repeat steps. `attempt_pinned` gives the starting step.
- Handle requests that can't be read, unavailable checkpoints, and both artifact kinds. A preflight event may list only some of its issues, so use the report for the rest.
- Keep training output hidden until the user opens it. First warn that it can include dataset text and local paths. Show plain text and ignore terminal control codes. Continue from `next_offset`, which counts bytes, not characters. Stop when `complete` is true. If the attempt has no output, the route returns `output_not_found`.

**[MF-004a](https://github.com/AndrewKaranu/ModelForgeV2/issues/15)** can start on its evaluation records and result parsing. After PR 2, use `render_chat()`, `check_chat_template()`, and `prompt_sha256()` from `chat_rendering`, plus `find_base_snapshot()` from `base_snapshot`. Load the base model from the returned folder, not its repository name. Pass messages and tools to `render_chat()` unchanged, and don't call `apply_chat_template` directly. After PR 4, use the shared model loader. Compare prompt hashes, and take the GPU lock before inference. PR 1 doesn't define evaluation schemas.

## What PR 2 adds

| Module | Purpose |
|---|---|
| `chat_rendering.py` | Renders prompts, checks the template, and builds masks from rendered prefixes. Errors never include row text. |
| `sft_preflight.py` | Checks and encodes every row. Preflight and training share `prepare_split()`, so they can't disagree. If there are any issues, don't train. |
| `base_snapshot.py` | Finds the pinned model folder. `download_base_snapshot()` can use the network and is only for preflight. `find_base_snapshot()` is always offline. |
| `worker_preflight.py` | `check_host()` runs before torch is imported. `check_runtime()` then compares the worker with the recipe, and measures its runtime and precision. Each reports every problem it can check. |

I checked these details in the locked packages' source code:
- **Triton 3.8.0** uses `CC` if it's set, then `gcc`, then `clang`. The compiler check makes the same choice and uses the same flags and Python header folder. If `CC` is set but empty, Triton doesn't look for another compiler, so the check fails.
- **huggingface_hub 1.33.0** can return an incomplete folder offline if its saved file list is missing. The lookup checks for the config, tokenizer config, `tokenizer.json`, and every weight file. Masks need token positions, which only fast tokenizers provide, and `tokenizer.json` holds the fast tokenizer. Repositories without that file aren't supported yet. It refuses a folder for another repository or revision, including one reached through a link. It sends no saved token, and doesn't download pickled weights or Python code. It doesn't compare file contents with separate checksums.
- **transformers 5.17.0** can't render an empty conversation, so it can't build a mask for a row that starts with an assistant message. These rows are reported as `template_error`.
- **torch 2.14.1** counts emulated bf16 as supported by default. Preflight accepts only hardware support, and uses fp16 otherwise. This doesn't change the RTX 3070 Ti, which supports bf16.

To check for missing content, `encode_row()` first searches for message text, tool call names, and tool names. Matching text elsewhere can hide something that's missing, so it then removes each of these and renders the conversation again: each message's text, each call, and each tool. If nothing changes, the template was already leaving that part out, so the row is refused. If the render fails, the template needs that part, so this check doesn't refuse the row. With the pinned Llama template, this refuses every message that has both text and a tool call, whatever the text says.

This doesn't compare tool-call arguments. It also can't prove that everything rendered correctly, or find every template that leaves out only part of a message. It adds one render for each non-empty message text, call, and tool, so preflight takes longer on long conversations.

If the tokenizer can't encode or decode a row, it's reported as `span_mismatch`, without the row's text or the tokenizer's error. The other rows are still checked. This uses an existing reason, so the shared contract doesn't change.

## What PR 3 must add

- If `CC` is set, pass it to the worker with the other allowed environment variables. Otherwise, the check and Triton could use a different compiler than the user chose.
- Turn off Hugging Face telemetry before the worker imports its libraries.
- Take the GPU lock, and report `gpu_busy` if another process holds it. Save the full preflight report and its event.
- Require `preflight_completed` and `attempt_pinned` before a training run enters `running`. The event validator checks only when these events can appear, and `advance()` doesn't require them yet.
- Give every attempt in a run the same `config_sha256`. The database stops a saved config from being replaced, but doesn't compare attempts.
- Save each preflight report and artifact under its own run and attempt. PR 1 already checks this when reading them.

PR 4 must add the training stage and model loader to `TRAINER_SOURCES`, so changes to either block resume.

Each later ledger migration must replace the `run_events_ledger_version` trigger with one for its own version. Otherwise, it would reject every new write.

## PR 1 acceptance evidence

The version 1 test database, `tests/fixtures/run-metadata-v1.sql`, was created by the ledger code at `c7995f4`. It covers every run state, multiple attempts, and a request that can't be read.

- **Migration:** existing values stay the same, and attempts and errors match the saved events. A failure at any step leaves the database unchanged. So does finding a newer database or a held controller lock. The controller uses one lock for the upgrade and until it stops. The database blocks version 1's own write statements, and runs without their current attempt. Saved values can't be replaced, and a run can't use another run's attempts or checkpoints.
- **Recovery:** CPU recovery and the CPU queue leave training runs unchanged. Existing hard-restart, cancellation, idempotency, and stale-attempt tests still pass.
- **API:** SFT errors match `parse_sft_request`, and valid SFT requests are never queued. Missing attempts, reports, output, and checkpoints each return their own error. Reports and artifacts are returned only if they match the requested run and attempt, and artifacts must also match the run's kind. Retry works with or without a body, including from the generated client. `latest` never returns to a checkpoint the user skipped. CPU retries never record a starting checkpoint. A run whose request can't be read still owns its idempotency key.
- **Contracts:** tests cover the new event rules, and the fixtures and schema match their generators. The dataset client is unchanged.

Tests that need training rows add them directly to the database. They check storage and API behavior, not training.

Commands run and observed results on macOS:

- `uv run --locked python -m unittest discover -s tests`: 163 tests passed, 36 of them new.
- In `apps/web`, type checking, both unit tests, the build, and the browser test passed. The browser test covers datasets, not runs.
- The fixtures, both API schemas, and both generated clients were regenerated. A second run made no changes.
- **Live controller check:** using temporary data on port 8011, a CPU run succeeded and another was cancelled. After `SIGKILL` and a restart, an active run was interrupted. Its retry succeeded under a second attempt, with no gaps in its events. A valid SFT request returned `training_unavailable` and added no run.
- **Live upgrade check:** while the controller from `c7995f4` was running, the new one refused to upgrade its database, and the old run kept going. After the old controller was killed, the new one upgraded a copy of the data. It read the old artifact and interrupted the active CPU run. The old controller then refused to open the upgraded copy.
- **Race with an older controller:** the `c7995f4` controller opened the database and was paused before it took the lock. The new controller upgraded the database and stopped, then the old one continued. Before the fixes, the old controller's submit and retry left two runs that the new controller couldn't find. After its cancel, the run was `cancelled` but still showed its old error. Now all three requests return `503`, and existing runs don't change.
- **Deliberate faults:** the first version's tests caught all 19 faults. For the review fixes, I tested 19 faults, including some from the first set. The first pass missed one: nothing checked that a run can't use another run's attempt as its current attempt. I added a test, and all 19 are now caught. Every source file was restored afterwards.

Checks not run and why:
- GPU checks, because PR 1 doesn't run training.
- Windows and WSL2. The controller lock's code moved to its own module without changes to its behavior.
- The `Host` and `Origin` checks are in a separate, unmerged change. In a throwaway clone, they merged with PR 35 without conflicts. All 169 Python tests and all frontend checks passed, including browser tests for the checks. This used a small update to that change's tests. They now use the run database only after the controller starts.
- GitHub Actions passed on `7e2f1e4`, before the review fixes. Check the PR for results on later commits.

### First review of `7e2f1e4`

I reproduced each problem below before fixing it. The two reviews disagreed on the lock: one said the original order was correct, but the race test showed it wasn't.

| Finding | Fix |
|---|---|
| The lock was released between the upgrade and startup, so an older controller could save runs without attempts (P1) | The upgrade now runs at startup, under the lock that the controller keeps until it stops. The database requires each run's current attempt to exist, and rejects all writes from other ledger versions. The review asked only for the attempt check. I added the version check because a version 1 cancel could still leave the wrong error. |
| Preflight and artifact reads could return another attempt's data | The IDs must match, and artifacts must also match the run's kind. A mismatch returns `503 run_storage_unavailable`. One review suggested `preflight_not_found`, but that would hide damaged data. |
| A CPU retry could record a starting checkpoint that the executor ignores | CPU retries always start at step 0, and choosing a checkpoint returns an error. This also fixes `latest`, which had the same problem. |
| Reusing the key of a run whose request can't be read returned `503` | It now returns `409 idempotency_conflict`. |
| `latest` could return to a checkpoint the user skipped | Andrew chose to follow the current attempt instead. |

Open issues and next action:
- PR 1 merged. Andrew approved starting PR 2. See its results below.

## PR 2 acceptance evidence

- **Rendering:** every render uses exactly the recipe's arguments. Version 1 is refused even if its saved fields change. Plain text, objects, numbers, and `null` all stay strings in tool results.
- **Masks:** with stand-ins for the tokenizer and template, all 112 spike rows have the same text, tokens, and labels as the spike. Tests cover prefixes that change, generation prompts that don't match the reply, tokens that cross into an assistant message, template errors, and dropped text, calls, and tool definitions.
- **Rows:** every bad row in both splits is reported in order, and none is dropped or truncated. Tests cover lengths just below, at, and above the limit. They also cover long rows that would have nothing left to train on if cut. Private text never appears in issues or tracebacks.
- **Base model:** only the pinned revision is requested, even if `main` points to another complete revision. Wrong revisions or repositories, linked snapshot folders, incomplete downloads, and unsafe weight paths are refused.
- **Worker:** each PR 2 issue code has its own test. Compiler tests build real shared libraries, with and without `Python.h`. Driver, GPU, and package problems use stand-ins. `gpu_busy` needs the GPU lock, so PR 3 adds it.

Commands run and observed results on macOS:

- `uv run --locked python -m unittest discover -s tests`: 212 tests passed, 43 of them new. The compiler tests used this Mac's compiler and weren't skipped. They replace the platform and driver checks.
- **Real Llama template:** I rendered the pinned template with Jinja 3.1.6, the locked version, using the same template settings as transformers 5.17.0. Its checksum matches the recipe. All 112 rows match the spike, the prompt hash matches MF-003a's GPU reload, and the three evidence examples have the same text. A message with both text and a call returns `content_not_rendered`. Two calls in one message, or a conversation that starts with an assistant message, return `template_error`. The template was only in memory, and Jinja was in a temporary environment. A stand-in tokenizer was used, so this doesn't check the real token IDs.
- **Deliberate faults:** the first pass missed 2 of 46. One showed that a generation prompt that didn't match the reply wasn't tested, so I added a test. The other was in an unnecessary check, so I removed the check and replaced that fault. The tests now catch all 46, and every source file was restored.
- **Base update:** PR 2 was built on `f604ed6`, where all 206 tests passed. After PR 36 merged, the branch moved to `673a658` and all the tests were run again. The fault and real-template checks used `f604ed6`. The files they use are the same on `673a658`.
- The new modules don't import torch, transformers, huggingface_hub, unsloth, or Jinja when loaded. Contracts, generated files, recipes, lockfiles, the spike, and MF-003a evidence are unchanged. PR 2 doesn't change the frontend, so its checks weren't run locally.

Checks not run and why:
- **The real tokenizer, GPU, driver, and CUDA checks:** these need the GPU worker. G1 and G2 cover them in the GPU session before PR 4 merges. No GPU session was run for PR 2.
- **Real model downloads:** tests use a stand-in for Hugging Face. G10 covers the real cache.
- **Linux compiler checks:** these are skipped if the compiler or Python headers are missing. Check the GitHub Actions results.

### First review of `2b38abf`

The [review of PR 37](https://github.com/AndrewKaranu/ModelForgeV2/pull/37) also checked the real pinned tokenizer. For all 112 rows, the prompt text, tokens, and loss labels matched the spike. I reproduced the problems below before fixing them. The first example uses the real template. For the base model, I confirmed that the lookup accepted an incomplete folder. The failure to load the tokenizer is the reviewer's result.

| Finding (all P2) | Fix |
|---|---|
| Text dropped beside a tool call could match that call, so the row was accepted | Remove each text, call, and tool in turn, then render again. A Llama-only rule would have missed the same problem in other places: dropped calls, tools, and user, system, or tool messages, and other templates. |
| A base model folder without `tokenizer.json` was accepted, but the tokenizer couldn't load | `tokenizer.json` is now required. |
| A tokenizer error stopped the whole split, and could show row text | Encoding, position, and decoding errors are now reported for that row as `span_mismatch`, and the other rows are still checked. A template that doesn't return text is reported as `template_error`. |

Results after the fixes, on macOS:
- All 216 Python tests pass, 4 more than before the review. They also passed after merging the fixes with the latest `main`, including PR 38, in a throwaway clone. There were no conflicts.
- With the real template and a stand-in tokenizer, all 112 rows still match the spike, and the prompt hash still matches MF-003a. Every review example I reproduced is now reported correctly.
- The first pass missed 2 of 56 deliberate faults. One showed that no test covered text dropped from a message before the last one, so I added a case. The other was an unnecessary second trim, which I removed. All 56 are now caught, and every source file was restored.
- I haven't checked the fixes with the real tokenizer or on a GPU. GitHub Actions hasn't run on them yet.

One of the two CI runs on `2b38abf` failed in `test_run_outlasts_a_held_write_lock`. This is an MF-006a test that PR 2 doesn't change, and the other run passed. The test's short database wait also affects its status checks. On `673a658`, without PR 2, removing the wait caused the same error in 14 of 25 runs. All 25 runs passed with the test's normal wait, so the cause of the CI failure isn't proven. The test hasn't been changed.

Next action: check the fixes. PR 3 needs Andrew's approval.
