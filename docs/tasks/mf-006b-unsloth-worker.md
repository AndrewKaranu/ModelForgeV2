# MF-006b Run Unsloth training through durable jobs

Status: In progress. PR 1 of 5 is ready for review. Training can't be started yet.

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
- **Checkpoints (PR 3):** checksum every file when publishing, and check them all again before building the trainer. If a checkpoint fails, the run stays interrupted until the user chooses what to do. It never switches checkpoints on its own. Keep the newest `keep_checkpoints` checkpoints, and keep the manifests and history for the rest.
- **Base model (PRs 2 and 4):** training and verification load the pinned snapshot by its local path, offline. Saved adapter configs record the repository and revision. MF-003a copied `loaded_base_revision` from its config, so it doesn't prove which revision was loaded.
- **Prompts (PR 2):** all rendering uses the recipe's `chat_template_kwargs`. Version 1 of `llama-3.2-1b-instruct-qlora` is refused everywhere.
- **Tool results (PR 2):** pass `ToolResult.content` unchanged as a string in training and inference. Tool-call arguments stay objects. Version 2 was verified with strings, so it doesn't need a new version. The Llama template JSON-encodes strings again, so its prompts contain extra escape characters, but those tokens receive no loss. Any change needs a recorded recipe setting, a new recipe version, and new GPU evidence.
- **Row checks (PRs 2 and 3):** check every row in both datasets before training. Never drop or truncate rows. The pinned Llama template leaves out assistant text when the message also has a tool call, and it allows only one call per message. Rows like these are refused and listed by ID.
- **Training output:** users can choose to view an attempt's raw terminal output in the app. PR 1 defines the API route, PR 3 reads the output, and MF-007c builds the view. Raw output never goes into events, controller logs, exports, fixtures, or committed evidence. Before PR 4 merges, a separate PR must add `Host` and `Origin` checks to the API.
- **Dependencies:** don't add any to the root project, not even for development. `runtimes/unsloth/uv.lock` records them, so any change means a new runtime ID and GPU check.

## PRs

| PR | Scope | Status |
|---|---|---|
| 1 | Run contracts, SQLite migration, and read API | Ready for review |
| 2 | Rendering, masks, base lookup, and dataset and worker checks | Not started |
| 3 | Supervisor, journal, recovery, checkpoints, resume, and output reader | Not started |
| Separate | `Host` and `Origin` checks, required before PR 4 | Needs Andrew's approval |
| 4 | Unsloth stages and the first GPU checks | Not started. Each GPU session needs Andrew's approval. |
| 5 | Full GPU acceptance and evidence | Not started. Each GPU session needs Andrew's approval. |

PR 1 doesn't include training, preflight checks, saving or loading checkpoints, reading output, UI changes, or GPU work. It doesn't change recipes, dependencies, the spike, or MF-003a evidence.

## What other tasks need

**[MF-007c](https://github.com/AndrewKaranu/ModelForgeV2/issues/14)** can use the [run client](../../apps/web/src/api/generated/runs) and [example responses](../../contracts/fixtures/runs) after contract review. PR 1 owns the shared schemas and generated client, so agree on changes there before relying on them.
- Show run state, last contact, and `worker_active` separately. A cancelled run can still be stopping, and a running one can be disconnected.
- Order events by `sequence`, and continue with `next_after`. Identify metrics by attempt ID and step, because resumed attempts repeat steps. `attempt_pinned` gives the starting step.
- Handle requests that can't be read, unavailable checkpoints, and both artifact kinds. A preflight event may list only some of its issues, so use the report for the rest.
- Keep training output hidden until the user opens it. First warn that it can include dataset text and local paths. Show plain text and ignore terminal control codes. Continue from `next_offset`, which counts bytes, not characters. Stop when `complete` is true. If the attempt has no output, the route returns `output_not_found`.

**[MF-004a](https://github.com/AndrewKaranu/ModelForgeV2/issues/15)** can start on its evaluation records and result parsing. Use the shared rendering and base lookup after PR 2, and the shared model loader after PR 4. Pass the same template arguments and string tool results, compare prompt hashes, and take the GPU lock before inference. PR 1 doesn't define evaluation schemas.

## PR 1 acceptance evidence

The version 1 test database, `tests/fixtures/run-metadata-v1.sql`, was created by the ledger code at `c7995f4`. It covers every run state, multiple attempts, and a request that can't be read.

- **Migration:** existing values stay the same, and attempts and errors match the saved events. A failure at any step leaves the database unchanged. So does finding a newer database or a held controller lock. Saved values can't be replaced, and checkpoints can't belong to another run's attempt.
- **Recovery:** CPU recovery and the CPU queue leave training runs unchanged. Existing hard-restart, cancellation, idempotency, and stale-attempt tests still pass.
- **API:** SFT errors match `parse_sft_request`, and valid SFT requests are never queued. Missing attempts, reports, output, and checkpoints each return their own error. Retry works with or without a body.
- **Contracts:** tests cover the new event rules, and the fixtures and schema match their generators. The dataset client is unchanged.

Tests that need training rows add them directly to the database. They check storage and API behavior, not training.

Commands run and observed results on macOS:

- `uv run --locked python -m unittest discover -s tests`: 159 tests passed, 32 of them new.
- In `apps/web`, type checking, the unit test, the build, and the browser test passed. The browser test covers datasets, not runs.
- The fixtures, both API schemas, and both generated clients were regenerated. A second run made no changes.
- **Live controller check:** using temporary data on port 8011, a CPU run succeeded and another was cancelled. After `SIGKILL` and a restart, an active run was interrupted. Its retry succeeded under a second attempt, with no gaps in its events. A valid SFT request returned `training_unavailable` and added no run.
- **Live upgrade check:** while the controller from `c7995f4` was running, the new one refused to upgrade its database, and the old run kept going. After the old controller was killed, the new one upgraded a copy of the data. It read the old artifact and interrupted the active CPU run. The old controller then refused to open the upgraded copy.
- **Deliberate faults:** the tests caught all 19, covering recovery, queueing, retry, migration, write-once values, API errors, and contract rules. Every source file was restored afterwards.

Checks not run and why:
- GPU checks, because PR 1 doesn't run training.
- Windows and WSL2. The controller lock's code moved to its own module without changes to its behavior.
- GitHub Actions hadn't run when this record was written. Check its results on the PR.

Open issues and next action:
- The MF-007c and MF-004a owners review the contracts, and Codex reviews PR 1. Finalize the contracts after their feedback.
- PR 2 needs Andrew's approval.
