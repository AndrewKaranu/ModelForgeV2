# MF-006b Run Unsloth training through durable jobs

Status: In progress. PR 1 of 5 is in review ([PR 35](https://github.com/AndrewKaranu/ModelForgeV2/pull/35)). Training can't be started yet.

Owner/tool: Claude Code
Reviewer: Codex (suggested)
Milestone: First SFT experiment
Dependencies: [MF-003a](mf-003a-unsloth-spike.md), [MF-006a](mf-006a-durable-jobs.md), and [MF-002d](mf-002c-training-contracts.md#chat-template-arguments), all merged
Issue or PR: [#13](https://github.com/AndrewKaranu/ModelForgeV2/issues/13)
Base commit: `c7995f4`
Branch and worktree: `claude/epic-napier-8ade35`, in `.claude/worktrees/epic-napier-8ade35`

## Outcome

Unsloth training runs through the durable job system. It survives browser disconnects and controller restarts, and resumes only from verified checkpoints. Each published adapter links to the attempt that made it.

## Approved decisions

Andrew approved this plan on November 29, 2026. Sections marked "PR 2" or later aren't implemented yet.

- **Where it runs:** the controller and worker run together in WSL2, and the API stays on loopback. A small host class keeps the boundary open for remote workers. The Mac connects through an SSH tunnel.
- **Processes (PR 3):** each attempt gets its own supervisor, which uses the locked runtime's Python. It runs `preflight`, `train`, and `verify` as separate processes. Workers write a numbered journal, and only the controller opens SQLite. File locks show whether processes are still running. Last contact is for display only and never changes the run state.
- **GPU (PR 3):** one lock per user account, outside the data directory, stops two jobs from using the GPU at once. A new job can't start until every process from the last one has exited, even after cancellation. MF-004a must use the same lock.
- **Saved values (PRs 3 and 4):** each attempt saves its resolved config and measured runtime before training, and they can't be replaced. Resume uses the saved config. The runtime will also record the Python version and a hash of the trainer source, so any change to either blocks resume.
- **Checkpoints (PR 3):** checksum every file when publishing, and check them all again before building the trainer. If a checkpoint fails, the run stays interrupted until the user chooses what to do. It never switches checkpoints on its own. By default, a retry uses the current attempt's newest available checkpoint. If it has none, the new attempt starts where the current one did. Andrew approved this change during PR 1 review, so a retry never returns to a checkpoint the user skipped. Keep the newest `keep_checkpoints` checkpoints, and keep the manifests and history for the rest.
- **Base model (PRs 2 and 4):** training and verification load the pinned snapshot by its local path, offline. Saved adapter configs record the repository and revision. MF-003a copied `loaded_base_revision` from its config, so it doesn't prove which revision was loaded.
- **Prompts (PR 2):** all rendering uses the recipe's `chat_template_kwargs`. Version 1 of `llama-3.2-1b-instruct-qlora` is refused everywhere.
- **Tool results (PR 2):** pass `ToolResult.content` unchanged as a string in training and inference. Tool-call arguments stay objects. Version 2 was verified with strings, so it doesn't need a new version. The Llama template JSON-encodes strings again, so its prompts contain extra escape characters, but those tokens receive no loss. Any change needs a recorded recipe setting, a new recipe version, and new GPU evidence.
- **Row checks (PRs 2 and 3):** check every row in both datasets before training. Never drop or truncate rows. The pinned Llama template leaves out assistant text when the message also has a tool call, and it allows only one call per message. Rows like these are refused and listed by ID.
- **Training output:** users can choose to view an attempt's raw terminal output in the app. PR 1 defines the API route, PR 3 reads the output, and MF-007c builds the view. Raw output never goes into events, controller logs, exports, fixtures, or committed evidence. Before PR 4 merges, a separate PR must add `Host` and `Origin` checks to the API.
- **Dependencies:** don't add any to the root project, not even for development. `runtimes/unsloth/uv.lock` records them, so any change means a new runtime ID and GPU check.

## PRs

| PR | Scope | Status |
|---|---|---|
| 1 | Run contracts, SQLite migration, and read API | In review |
| 2 | Rendering, masks, base lookup, and dataset and worker checks | Not started |
| 3 | Supervisor, journal, recovery, checkpoints, resume, and output reader | Not started |
| Separate | `Host` and `Origin` checks, required before PR 4 | Needs Andrew's approval |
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

**[MF-004a](https://github.com/AndrewKaranu/ModelForgeV2/issues/15)** can start on its evaluation records and result parsing. Use the shared rendering and base lookup after PR 2, and the shared model loader after PR 4. Pass the same template arguments and string tool results, compare prompt hashes, and take the GPU lock before inference. PR 1 doesn't define evaluation schemas.

## What PR 3 must add

- Require `preflight_completed` and `attempt_pinned` before a training run enters `running`. The event validator checks only when these events can appear, and `advance()` doesn't require them yet.
- Give every attempt in a run the same `config_sha256`. The database stops a saved config from being replaced, but doesn't compare attempts.
- Save each preflight report and artifact under its own run and attempt. PR 1 already checks this when reading them.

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
- Reviewers check the fixes. Confirm the MF-007c and MF-004a owners' feedback before finalizing the contracts.
- PR 2 needs Andrew's approval.
