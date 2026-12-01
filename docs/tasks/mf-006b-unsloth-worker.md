# MF-006b Run Unsloth training through durable jobs

Status: Done. PR 1 merged in [PR 35](https://github.com/AndrewKaranu/ModelForgeV2/pull/35). PR 2 merged in [PR 37](https://github.com/AndrewKaranu/ModelForgeV2/pull/37). PR 3a merged in [PR 39](https://github.com/AndrewKaranu/ModelForgeV2/pull/39). PR 3b merged in [PR 40](https://github.com/AndrewKaranu/ModelForgeV2/pull/40). PR 4 merged in [PR 41](https://github.com/AndrewKaranu/ModelForgeV2/pull/41), after its [first GPU session](#first-gpu-session-results-562df1f) passed on `562df1f`. PR 5 merged in [PR 44](https://github.com/AndrewKaranu/ModelForgeV2/pull/44), and issue 13 is closed. **Every GPU check, G0–G12, [passed on `e8a82de`](#pr-5-gpu-session-results-e8a82de).**

Owner/tool: Claude Code
Reviewer: Codex (suggested)
Milestone: First SFT experiment
Dependencies: [MF-003a](mf-003a-unsloth-spike.md), [MF-006a](mf-006a-durable-jobs.md), and [MF-002d](mf-002c-training-contracts.md#chat-template-arguments), all merged
Issue or PR: [#13](https://github.com/AndrewKaranu/ModelForgeV2/issues/13)
Base commits: `c7995f4` for PR 1, `673a658` for PR 2, `332b9e9` for PR 3a, `c7acb4b` for PR 3b, `3fcdb9e` for PR 4, and `e8a82de` for PR 5
Branches and worktree: `claude/epic-napier-8ade35` for PR 1, `mf-006b-pr2-preflight` for PR 2, `mf-006b-pr3a-supervisor` for PR 3a, `mf-006b-pr3b-checkpoints` for PR 3b, `mf-006b-pr4-unsloth-stages` for PR 4, and `mf-006b-pr5-gpu-acceptance` for PR 5, all in `.claude/worktrees/epic-napier-8ade35`

## Outcome

Unsloth training runs through the durable job system. It survives browser disconnects and controller restarts, and resumes only from verified checkpoints. Each published adapter links to the attempt that made it.

## Approved decisions

Andrew approved this plan on November 29, 2026. Each item names the PRs that add it. PR 3 is now split into 3a and 3b. [PR 3a](#what-pr-3a-adds) adds everything listed for PR 3 except checkpoints, and [PR 3b](#what-pr-3b-adds) adds those. [PR 4](#what-pr-4-adds) adds the Unsloth stages.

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
| 2 | Rendering, masks, base lookup, and dataset and worker checks | Merged in [PR 37](https://github.com/AndrewKaranu/ModelForgeV2/pull/37) |
| 3a | Supervisor, journal, recovery, cancellation, training output, and model publishing | Merged in [PR 39](https://github.com/AndrewKaranu/ModelForgeV2/pull/39) |
| 3b | Saving checkpoints, deleting old ones, and resuming from them | Merged in [PR 40](https://github.com/AndrewKaranu/ModelForgeV2/pull/40) |
| Separate | `Host` and `Origin` checks, required before PR 4 | Merged in [PR 36](https://github.com/AndrewKaranu/ModelForgeV2/pull/36) |
| 4 | Unsloth stages and the first GPU checks | Merged in [PR 41](https://github.com/AndrewKaranu/ModelForgeV2/pull/41). GPU checks G1–G4 and G10 passed on `562df1f`. Any change to the trainer code means rerunning every affected check. |
| Separate | API route for dataset version references, and cleanup of Unsloth's generated code | Merged in [PR 42](https://github.com/AndrewKaranu/ModelForgeV2/pull/42) and [PR 43](https://github.com/AndrewKaranu/ModelForgeV2/pull/43) |
| 5 | Full GPU acceptance and evidence | Merged in [PR 44](https://github.com/AndrewKaranu/ModelForgeV2/pull/44). Every GPU check passed on `e8a82de`. See the [results](#pr-5-gpu-session-results-e8a82de). |

PR 1 doesn't include training, preflight checks, saving or loading checkpoints, reading output, UI changes, or GPU work. It doesn't change recipes, dependencies, the spike, or MF-003a evidence.

## What other tasks need

**[MF-007c](https://github.com/AndrewKaranu/ModelForgeV2/issues/14)** can use the [run client](../../apps/web/src/api/generated/runs) and [example responses](../../contracts/fixtures/runs) after contract review. PR 1 owns the shared schemas and generated client, so agree on changes there before relying on them.
- Show run state, last contact, and `worker_active` separately. A cancelled run can still be stopping, and a running one can be disconnected. `worker` covers only the current attempt, so it can be null while an earlier attempt's process keeps `worker_active` true. CPU runs always have a null `worker` and `worker_active: false`, even while running.
- Check the error `code`, not just the status. `503` can mean `training_unavailable`, where the request was valid but no run was created, or `run_storage_unavailable`.
- The generated client can retry without a body. It leaves out the JSON header, and the API also accepts an empty JSON body.
- Order events by `sequence`, and continue with `next_after`. Identify metrics by attempt ID and step, because resumed attempts repeat steps. `attempt_pinned` gives the starting step.
- Handle requests that can't be read, unavailable checkpoints, and both artifact kinds. A preflight event may list only some of its issues, so use the report for the rest.
- Keep training output hidden until the user opens it. First warn that it can include dataset text and local paths. Show plain text and ignore terminal control codes. Continue from `next_offset`, which counts bytes, not characters. Stop when `complete` is true. If the attempt has no output, the route returns `output_not_found`.

**[MF-004a](https://github.com/AndrewKaranu/ModelForgeV2/issues/15)** can start on its evaluation records and result parsing. After PR 2, use `render_chat()`, `check_chat_template()`, and `prompt_sha256()` from `chat_rendering`, plus `find_base_snapshot()` from `base_snapshot`. Load the base model from the returned folder, not its repository name. Pass messages and tools to `render_chat()` unchanged, and don't call `apply_chat_template` directly. After PR 4, use the shared model loader, and pass it a `max_seq_length` with room for each whole prompt and reply, not just the training limit. Compare prompt hashes, and take the GPU lock before inference. PR 1 doesn't define evaluation schemas.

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

## What PR 3a adds

| Module | Purpose |
|---|---|
| `sft_supervisor.py` | Runs one attempt. Each stage is a separate process. It's the only writer of the journal, and never opens SQLite. |
| `worker_protocol.py` | Defines attempt files and messages between processes. Files are opened without following links. |
| `process_lock.py` | Takes and checks the locks that show what's running, including the GPU lock. MF-004a must also hold the GPU lock. |
| `local_attempt_host.py` | Prepares, starts, checks, stops, and reads attempts on this machine. A remote host would provide the same methods. |
| `sft_jobs.py` | Checks training requests, saves results, and recovers attempts after a restart. |

**Starting:** the controller copies the inputs, then saves `launched_at` before it starts the supervisor. A controller that restarts at any point can launch it again. The supervisor takes `supervisor.lock`, then `attempt.lock`, and creates `started.json`, which can only be created once. Launching an attempt again has no effect. A process has 60 seconds to record its start. If it doesn't, its guard ends it. The controller that launched it can also kill it, in case it froze before starting its guard. After three failed launches, the run is interrupted.

**Process checks:** these decide whether an attempt has ended, so their order matters.
1. The controller reads `started.json`, then checks `attempt.lock`, then `supervisor.lock`. A supervisor that starts during the checks can't look like it has exited.
2. It reads the journal after these checks. If every process has exited, the journal is complete.
3. Before releasing an attempt, it creates `stop` and checks again. Otherwise, a late supervisor could check for `stop` just before it was created, and keep running after its release. Any supervisor that starts later sees `stop`.

**Ending processes:** a process ID saved on disk is never signalled, because it could belong to another process by then. There are two safe ways to end an attempt's processes:
- **The guard:** before taking any locks, the supervisor starts a guard in its own process group. The guard can only kill its own group. Both the supervisor and the guard refuse to start unless the supervisor leads its own session. Leading a group isn't enough, because other programs in the same session can join it. Only processes started from the supervisor's session can be in it, and the supervisor always leads its own group. The guard kills the group if the supervisor exits, if startup takes longer than 60 seconds, or if the controller creates a `kill` file. It doesn't need a controller, and it doesn't hold any locks. It ignores SIGTERM, SIGINT, and SIGHUP. If the guard stops, the supervisor ends its stage, and the run can be retried.
- **The controller that launched the process:** the process's ID and group ID can't be reused until the controller collects its exit status. Until then, the controller can safely kill its group, even if the guard is frozen too.

A stopped or cancelled attempt has 30 seconds to exit before the controller uses both. The run isn't interrupted, the attempt isn't released, and another run can't start until all processes holding its locks have exited. This includes cancelled runs.

**Cleanup:** the controller tries to delete the inputs, outbox, unfinished input copy, and `unsloth_compiled_cache/` as soon as an attempt is released. Unsloth writes generated code to that last folder, about 2.8 MB for each attempt that trains or verifies. The PR 4 GPU session found that it was being left behind. Attempts that were already released are cleaned up too. It checks again at startup and every five minutes, in case it stopped or a deletion failed. It only deletes files for attempts that the database shows are finished. It doesn't follow links, even if an attempt's folder or the whole `attempts` folder has been replaced with one. It keeps records, `worker.log`, and unknown folders.

**Journal:** each message, its events, and the new journal position are saved in one transaction. The first event's key includes the message's number and hash. This allows a repeated message, but refuses a reused number with different content. It doesn't need a database migration. A message's files are checked and copied to the artifact store first. If storage isn't available, training continues and the message is tried again. Damaged files and invalid messages stop the worker and interrupt the run. Event times are when the worker recorded them.

**Saved values:** training can't start until preflight passes and the config and runtime are saved. Every attempt uses the run's first saved config. If a worker would use a different precision, that attempt is interrupted.

**Model:** the supervisor checks that the model files are complete before verification, so the GPU isn't used for a model that can't be published. It also refuses them if they change during verification. The controller checks every file again, then saves the artifact and the `succeeded` state together. After release, the attempt's input and output folders are deleted. Its records and `worker.log` are kept.

**Environment:** workers get only the variables listed in `local_attempt_host.py`. This includes `CC`, so Triton and preflight use the same compiler. Hugging Face telemetry is off, and its saved token isn't sent automatically. Proxy settings aren't passed, because they can contain passwords. Training and verification are offline.

**Availability:** without `MODELFORGE_SFT_RUNTIME`, which PR 4 adds, an install can't start training. Submitting or retrying a run returns `training_unavailable`. Its attempts can still be stopped and recovered, and their output can still be read. Training needs POSIX, so on Windows, run the controller in WSL2.

**Limits**
- Stages inherit the locks. But Python's `subprocess` closes inherited files by default, so a program started by a stage doesn't normally hold them. When the supervisor exits, the guard ends that program too, unless it left the process group. While the supervisor is running, a program left by one stage could overlap the next. After the supervisor exits, the locks could be free for a moment before the guard ends the program. PR 4's stages must wait for any programs they start.
- If both the guard and supervisor are gone, a stage exits the next time it sends a message. If it's stuck and never sends one, nothing can end it safely. The controller waits without interrupting the run or starting another, so someone must end the stage manually. The same is true if the whole group, including the guard, is frozen while holding locks and the controller that launched it has stopped.
- A journal grows until its attempt ends, and `worker.log` has no size limit.

## What PR 3b adds

`checkpoint_store.py` stores checkpoint files and has the checks for resuming. The rest of PR 3b extends the PR 3a modules. The database already had the tables it needs, so there's no migration or API change.

**Saving**
1. When Trainer has finished saving, the train stage copies the checkpoint to `outbox/checkpoints/STEP`, then sends `checkpoint_written`. It must not change that copy afterwards.
2. The supervisor checksums every file and syncs them to disk. It reads the step and epoch from `trainer_state.json`, so the manifest has the step that Trainer would resume from. The step must be an integer. Python treats `2.0` as equal to `2`, and `true` as equal to `1`, but Trainer can't resume from those values. It builds the manifest from the attempt's saved config and runtime, then adds it to the journal. Steps must increase, and must be after the step the attempt started from.
3. The controller checks the manifest's run, attempt, and ID before using the ID as a folder name. It copies the files to a hidden folder in `checkpoints`, and checks the exact file list and every checksum. After syncing the copy to disk, it renames the folder to `checkpoints/CHECKPOINT_ID`. The worker never has access to this copy. If a controller stopped after the rename, the next one uses the folder only if it passes the same checks.
4. One transaction checks the fence, saved values, and step. It then saves the checkpoint, its event, and the journal position, and marks old checkpoints unavailable. The outbox copy is then deleted.

Checkpoints that are incomplete or don't match their step stop the attempt with `checkpoint_invalid`. If the worker's copy is damaged before the controller saves it, the run is interrupted with `artifact_invalid`. If the controller's storage isn't available, training continues and the message is tried again. A failed copy is removed, so it doesn't use space that training needs.

**Deleting:** each run keeps its newest `keep_checkpoints` checkpoints. "Newest" means saved last, even if an earlier attempt reached a later step. A checkpoint is always marked unavailable before its files are deleted. Its manifest and events are never deleted. Running attempts have their own copy of their starting checkpoint, so deleting the stored one doesn't affect them. The controller looks for files to delete after it saves a checkpoint or releases an attempt, at startup, and every five minutes. It deletes only:
- checkpoints marked unavailable
- files from a finished attempt that were never saved as a checkpoint, including partial copies

It keeps files from attempts this database doesn't know, and folders with any other name. It never follows links. If the `checkpoints` folder itself is a link, nothing is saved, deleted, or resumed from there. Resuming gives `checkpoint_invalid`, with a message about the link. Running training continues, and its progress is saved once the folder is fixed. Use `MODELFORGE_DATA_DIR` to store data on another disk.

**What the worker is told to do:** `spec.json` has the attempt's config, inputs, and starting checkpoint. It's on disk before launch, so it could change, even while no controller is running.
- Before every launch, including after a restart, the controller builds the spec from the database again. It must match the prepared file exactly. The controller then gives its checksum to the supervisor on the command line.
- Before recording its start, the supervisor checks that the file it read has that checksum.
- Before each stage, the supervisor checks `spec.json` again. Once the config and runtime are saved, it checks those files too.

If the file doesn't match before launch, the attempt never starts. If any of these files changes between stages, the attempt stops. Either way, the run is interrupted with `runtime_error`, and retrying creates a new spec. If a ModelForge update changes the spec format after an attempt is prepared but before it starts, the run is also interrupted.

**Resuming:** every check must pass before training starts. The run's saved config is used exactly, without reading the current recipes. Stored files are opened from the `checkpoints` folder, and the worker's copies from the attempt folder. Neither folder can be a link, and nor can anything inside it.

| Where | What's checked |
|---|---|
| Controller, before launch | The recipe isn't refused. The checkpoint is available, and its manifest matches its run, attempt, step, and the exact config and runtime its attempt saved. The stored files have the exact file list and checksums, with no links. |
| Supervisor, after preflight and before saving values | `can_resume()` passes with the final config and the runtime preflight measured. The attempt's own copy of the files passes the same file checks. |
| Controller, when it saves the attempt's values | The worker used the attempt's starting checkpoint. Its manifest and `can_resume()` are checked again. |

`attempt_pinned` then records the starting checkpoint and step. A damaged or missing checkpoint gives `checkpoint_invalid`, and a mismatch gives `checkpoint_incompatible`. Both interrupt the run, and nothing is used in its place. The next default retry uses the same checkpoint, so the user must fix the problem, choose another checkpoint, or start from the beginning. If only the worker's copy was damaged, retrying makes a new copy. A storage read error isn't treated as damage, and is tried again.

**Limits**
- The outbox grows while the controller is stopped. When it restarts, it copies every saved checkpoint in order, including any that `keep_checkpoints` then deletes.
- Saving needs space for up to two extra copies of a checkpoint: one in the outbox, and one being copied. Trainer also keeps its own.
- If the train stage exits before its message reaches the supervisor, that checkpoint isn't saved.
- The checkpoint contract doesn't require `scaler.pt`. [PR 4's stage](#what-pr-4-adds) requires it for fp16 runs.
- `spec.json`, the saved config, and the runtime are checked just before each stage starts. If one changes after that check but before the stage reads it, the supervisor won't notice until the next stage. The same is true of the checkpoint copy after it's checked.

## What PR 4 adds

| File | Purpose |
|---|---|
| `runtimes/unsloth/sft_stage.py` | Runs `preflight`, `train`, or `verify`, each in a new process. |
| `packages/modelforge/unsloth_loading.py` | Loads the pinned tokenizer, base model, and adapters. MF-004a must use it too. It imports ML libraries only when they're needed. |
| `tests/fake_ml/` and `tests/fake_stage.py` | Run the real stages with stand-ins for the ML libraries, hardware checks, and download. |

**Setup:** set `MODELFORGE_SFT_RUNTIME` to an installed `runtimes/unsloth` folder. The controller starts that folder's Python directly, because `uv run` could change the runtime. If the folder, its Python, or its recipes aren't usable, the controller doesn't start, and the error says what to fix. Without the setting, training is unavailable, as before. See [the development guide](../development.md#train-with-unsloth).

**Preflight** checks the host before it imports torch. It then checks the runtime, downloads the pinned model, and checks every row. Worker and dataset problems are reported together. If the download fails and the worker has problems too, those are reported first. On an unsupported platform, nothing else is checked. Only preflight can use the network, and it never imports Unsloth.

**Loading**
- `load_base_model()` uses the folder from `find_base_snapshot()` and works only with `HF_HUB_OFFLINE=1`. It never uses a saved Hugging Face token. Unsloth reports each model it chooses before it loads it, and any folder except the pinned one stops the load.
- Callers must pass `max_seq_length` to `load_base_model()`. Training passes its own limit. To generate, pass enough for the whole prompt and reply, because Unsloth cuts longer prompts. Never pass more than the base model supports, because Unsloth can then change how it handles positions.
- Every stage loads the tokenizer with `load_tokenizer()`, not the one Unsloth returns. Unsloth can change its tokenizer's chat template, padding token, and padding side, so it might not match the one preflight used.
- An adapter must load every tensor. By default, PEFT only warns about missing or unexpected ones.

**Training** reads the saved config and measures the worker again. If the worker has changed since preflight, training stops. It encodes every row again with the code that preflight used. It then reads every setting back from the live trainer, as well as the precision, LoRA modules, and effective batch size. Packing and the loss target are checked by comparing the trainer's rows with the encoded ones. Batches are padded to a multiple of eight only if the sequence limit is one too, so padding can't go past the limit. The stage also pads the longest row in each dataset. That batch must fit the limit, and its inputs, mask, and labels must be the same length. Any difference fails the run with `settings_not_applied`. A setting that isn't read back also counts as a difference. Training uses one GPU, because jobs share one GPU lock.

**Checkpoints** are copied to the outbox after Trainer has saved every file and deleted its old ones. Two files are left out: `README.md` can have a local model path, and `training_args.bin` is a pickle with the output path. Resuming doesn't need either. Each `adapter_config.json` records the pinned repository and revision. The final model is saved in the same way. For fp16, `scaler.pt` is required when saving and before resuming. The stage checks this, so the shared checkpoint contract doesn't change.

**Prompt check:** this confirms that training and inference use the same prompt. It uses a fixed example with no user data. If the recipe supports tools, the example has a tool call and a tool result stored as a string.
- **Train** encodes the whole example with `encode_row()`, as it does for training rows, and takes the tokens before the answer. Before it loads the model, they must match the tokens that inference gets from the prompt alone. If they don't, the run fails with `config_invalid`.
- **Verify** renders and encodes the prompt with the saved tokenizer in its new process. The result must match what training saved. Verify then loads the model and adapter, and generates from those exact tokens.
- Both stages log the prompt's hash and token IDs in a run event. The hash is also the model manifest's `prompt_sha256`.

**Verification** loads the saved adapter on the pinned base model in a new process. The saved tokenizer must have the recipe's chat template and pass the prompt check. This happens before the model loads, because the prompt can be longer than the training limit. The model is loaded with the training limit, or with room for the prompt and 16 new tokens if that's longer. Verify reads the limit back from the loaded model. If there isn't enough room, the run fails with `settings_not_applied` and nothing is generated. The saved config and training limit don't change. The model must then generate at least one token, and every output value must be finite.

**Results and errors:** final losses come from Trainer's log at the last step. Trainer's own average covers only the steps since the last resume. With a validation dataset, training always ends with an evaluation. Running out of GPU memory fails the run with `out_of_memory`. Other crashes can be retried from a checkpoint. Messages never include exception text. Tracebacks go only to the attempt's private output.

Changes to the stage or the model loader now block resume. Both are part of `modelforge_trainer`.

### What the locked packages do

I downloaded these packages from the URLs in `uv.lock`, checked their hashes, and read their source without installing or running them: Unsloth and unsloth-zoo 2026.11.12, transformers 5.17.0, PEFT 0.22.0, and accelerate 1.16.0. **These findings come from reading the source.** The [GPU session](#first-gpu-session-results-562df1f) confirmed the behavior it covered. It didn't reproduce the problems, such as wrong labels or a cut prompt.

- **Resuming at the last step trains an extra one.** Trainer checks whether to stop only after each step. With the 30-step fixture run, step 30 is partway through an epoch, so resuming there would train step 31 and save a checkpoint. Unsloth changes other parts of this loop, but not its step logic. If no steps are left, the stage loads the checkpoint's adapter and doesn't call `train()`. After training, it also checks that the run ended at the expected step.
- **Trainer hides bad losses by default.** `logging_nan_inf_filter` replaces NaN and infinite losses with an average of earlier ones. The MF-003a spike used this default, so its `all_losses_finite` result alone couldn't rule out a bad training loss. **G3 has now ruled it out:** with the filter off, every loss is finite and equal to MF-003a's, and the adapter is identical. The stage turns the filter off, and a bad loss fails the run before that step's checkpoint is saved. Infinite gradient norms are left out instead, because they're normal while an fp16 scaler adjusts.
- **Unsloth cuts long inputs, but not their labels.** If a batch is longer than `max_seq_length`, Unsloth shortens the inputs and mask. Its default loss flattens the outputs and labels, then uses the label positions to choose outputs. It never compares their lengths. This can match labels in every row after the first with the wrong outputs, and may not raise an error. In the stand-in, two 129-token rows padded to 136 give 65 of 130 labels the wrong outputs. This affects only limits that aren't multiples of eight, so the recipe's default of 2048 is safe. The PR 41 review found this.
- **Unsloth cuts long prompts when generating.** It uses the `max_seq_length` that the model was loaded with, and only logs a warning. The length check in `generate()` doesn't catch this, because it uses the base model's much larger `max_position_embeddings`. The returned sequence still starts with the whole prompt, so it doesn't show what the model read. The second PR 41 review found this.
- **Unsloth can load a different model.** It can replace a repository name and then ignore the requested revision. If the model folder has an adapter config, it loads the base model named there, without a revision.
- **Trainer's resume only warns about adapter tensors that don't match.** The stage loads them strictly first.
- **Trainer saves the gradient scaler only if it has one.** If `scaler.pt` is missing on resume, Trainer uses a new scaler and reports no error.
- **Trainer logs, evaluates, and saves, in that order.** It then calls `on_save`, after deleting its old checkpoints.

### First GPU session

**Andrew approved this session, with both optional checks. It ran on 2026-11-29, and the [results](#first-gpu-session-results-562df1f) are below.** It covers G1–G4 and G10 on PR 4's final code. Any change to the trainer code afterwards means running them again.

1. Check that no other GPU job is running. Record checksums for every file in `~/mf-003a` without writing there (G0).
2. Create `~/mf-006b/<short-sha>-1/` only if it doesn't exist, with `src/`, `data/`, `state/`, `hf/`, and `evidence/` inside it. Set `MODELFORGE_DATA_DIR`, `XDG_STATE_HOME`, and `HF_HOME` to folders inside it. Check out the exact commit in `src/`. Run `uv sync --locked` there for the controller, and again in `src/runtimes/unsloth` for training. Use a free loopback port. Ask before installing any system package.
3. Run the checks in the table. Save commands, safe logs, events, manifests, metrics, and hashes.
4. Check the `~/mf-003a` checksums again. Keep the session folder for review.

| Check | What it must show for PR 4 |
|---|---|
| G1 | Preflight passes. With no compiler, and with Python headers hidden, it reports the right issue before training. System files aren't changed. |
| G2 | With the real tokenizer, all 112 fixture rows have the same text, tokens, and labels as in the spike. Rows with text and a tool call, rows with several calls, and version 1 are refused. |
| G3 | The 30-step run imports, trains, and verifies. Every setting is read back, and losses are finite with the filter off. Saved files have no local paths. Compare it with MF-003a. |
| G4 | Make a longer reference run. Start another run with the same settings, then disconnect its clients, kill the controller, and restart it. Training continues in the same attempt, with no missing or repeated events. Its losses and adapter match the reference. |
| G10 | `main` points to a decoy revision, but only the pinned files load. A pinned revision that isn't in the offline cache fails. The adapter reloads in a new process with every tensor. Using the real tokenizer, the `train` and `verify` prompt-check events have the same hash and token IDs for the tool-result example. The hash also matches the model manifest. Save both events, and the prompt rendered from the fixed example. |

G3 and G4 use the default limit of 2048, so they don't test other limits. Add a **short run with `max_seq_length` set to 251**, the longest row MF-003a recorded with the real tokenizer (`max_row_tokens` in `inspect.json`). The old padding would have made that row's batch 256 tokens long. Train for one full epoch (12 steps), so every row is used. Confirm that batches are no longer than the limit, and that the log doesn't have Unsloth's truncation warning. Don't train with the old padding on the GPU, because its out-of-range reads could cause CUDA errors. This check needs approval with the rest of the session.

The 251-token run can't check for cut prompts during verification. The tool-result prompt has 223 tokens with the real tokenizer, so with 16 new tokens it needs 239. Add a **two-row, one-step run with `max_seq_length` set to 129**, using two fixture rows that fit. The reviewer used rows of 71 and 88 tokens. The run must succeed, training must still use 129, and both prompt-check events must have all 223 tokens. The verification log must not have Unsloth's truncation warning. This check needs approval with the rest of the session too.

I also want to run two short checks for problems that stand-ins can't rule out. Both need approval, and PR 5 covers them if they don't run in this session:
- **Retry after the last step:** stop verification once the last checkpoint is saved, then retry. No steps should be trained, and the final adapter should match.
- **Short resume:** resume from a checkpoint once. PR 5's G5 is the full comparison.

Don't run `wsl --shutdown`.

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

PR 37 merged, and both CI runs on `3ae9a59` passed. Andrew approved starting PR 3.

## PR 3a acceptance evidence

Tests use real supervisor and stage processes. A stand-in program runs the stages without loading a model, so these results don't cover Unsloth, a GPU, or numerical results. Only tests can run the stand-in.

- **Restarts:** a real controller was killed at 22 points, before and after the calls that claim, prepare, launch, save, and release an attempt. Each time, a new controller finished the same attempt. No stage ran twice, and no events were missing or repeated. Training also kept running after a controller was killed, another stopped normally, and a client disconnected. A new controller could start while the worker was still running, so the worker doesn't hold the controller's lock.
- **Crashes:** tests kill the whole group, only the supervisor, or only a stage. If only the supervisor is killed, its guard ends the leftover stage without a controller. If the guard is gone too, the leftover stage keeps its locks, including the GPU lock, and nothing else starts until it exits. Another test finishes a run after its journal is read, and checks that the run isn't interrupted. A retry or a new run can't start while a process from the last attempt still holds its lock. Tests also cover late and repeated launches, a supervisor that can't start, and a child process left behind by a stage.
- **Cancellation:** tests cancel a run while it's queued, at three points during launch, during each stage, and after its work finishes but before it's saved. Others use a stage that ignores SIGTERM, a frozen supervisor, and controllers killed at four points while stopping a run. Nothing is published after a run is cancelled.
- **Old attempts:** every message type is refused if it has an old attempt ID or fence. So are attempts to launch, interrupt, or fail the run, or read its config.
- **Journal:** tests cover incomplete, invalid, skipped, repeated, and changed messages, as well as full or busy storage and lost responses. If any write for a model message fails, none of it is saved, and it can be sent again.
- **Files and GPU:** changed, missing, or linked model files, and changed or missing manifests, are never published. Separate data directories share one GPU lock, and the second attempt reports `gpu_busy`.
- **Output and privacy:** output can be read during and after training, after a restart, and for older attempts. Tests cover split and invalid UTF-8, offsets past the end, links, named pipes, and IDs from other runs. Test secrets never reach the worker. Private text printed by a stage, or put in an invalid message, appears only in `worker.log` and the output route.

Commands run and observed results on macOS:

- `uv run --locked python -m unittest discover -s tests`: for `06bfdcf`, 294 tests passed, 76 of them new, in about 170 seconds. Before PR 3a, the 218 tests took about 16 seconds. The new tests take longer because they start real processes and wait for real timeouts.
- **Deliberate faults:** for `06bfdcf`, I recorded only the test group that caught each of 65 faults. The [results after review](#first-review-of-06bfdcf) replace that run.
- **Problems fixed during development:** a supervisor that started late could keep running after its attempt was released. Incomplete models were verified before being refused. Without `-P`, Python could load a module from the attempt's folder instead of the real one.
- The fixtures and both API schemas were regenerated without changes. The generated clients, database migration, recipes, lockfiles, spike, and MF-003a evidence weren't changed.

Checks not run and why:
- **Unsloth, the GPU, and numerical results:** PR 4 adds the real stages and the first GPU checks. No GPU session was run.
- **Linux, WSL2, and stopping WSL2:** these tests ran only on macOS. GitHub Actions will run them on Linux. Process groups and locks can behave differently there, so check its results.
- **A real full disk or power loss:** tests simulate storage errors, but don't cause real ones.
- **Frontend checks:** PR 3a doesn't change the frontend. GitHub Actions will run them.

### First review of `06bfdcf`

All three CI runs passed on Linux, including the process and lock tests: one on `474ff20` and two on `06bfdcf`. I reproduced all three findings from the [review of PR 39](https://github.com/AndrewKaranu/ModelForgeV2/pull/39) before fixing them.

| Finding | Fix |
|---|---|
| A process that stalled before recording its start couldn't be stopped, so the next run stayed queued (P2) | Startup is now limited to 60 seconds. The controller can kill a process it launched, even if it froze before starting its guard. The reviewer used the same controller. I also found that after a restart, a stall that held the locks couldn't be stopped. The guard fixes this, because it starts before the locks are taken. |
| A saved process ID could be reused between the lock check and the signal (P2) | Saved IDs are never signalled. The guard kills its own group. The controller only signals a process it launched and hasn't collected. |
| Files stayed on disk if the controller stopped between releasing an attempt and cleaning it up (P3) | Cleanup is retried at startup and every five minutes, including after a failed deletion. It also removes unfinished input copies, which had the same problem. |

There's one tradeoff. If the guard and supervisor are both gone and a stage is stuck, the controller now waits. Before, it would have used the saved ID, which might have belonged to another process.

**Other problems found while testing the fixes**
- **Cleanup followed a linked attempt folder.** It could then delete folders named `inputs` and `outbox` outside the data directory. I reproduced this in a temporary folder. Cleanup now refuses a linked attempt folder or a linked `attempts` folder.
- **The guard relied on one check.** This fix wasn't enough, as the second review found. The first fault run removed the supervisor's check that it leads its own process group. The test then started the supervisor in the same group as the fault tests, and its guard killed them all. Only test processes were affected. The controller always starts the supervisor in a new session, and the supervisor's own check was working. The guard now makes its own check too. With either check removed, the other one still protects other programs. The tests now use a separate group and confirm that another program in it survives.

**Results after the fixes, on macOS**
- All 317 Python tests pass, 23 more than on `06bfdcf`, in about 200 seconds. They also pass with SIGINT and SIGHUP ignored, as with some background jobs and `nohup`. The fixtures and API schemas didn't change when regenerated.
- All 91 deliberate faults are caught. For each one, I recorded which test caught it.
- **I discarded two sets of results.** The first run stopped early, as described above. In the second, all 90 faults appeared to be caught, but 18 of those results weren't valid. One new test expected SIGINT and SIGHUP to stop the supervisor, so it failed in a background job even on the correct code. I fixed the test and reran all 18. This time, every copy first had to pass the training tests on the correct code, in the same setup. The tests missed 7 faults. I added tests for 6, including the link problem above. The seventh was in code that was no longer needed, so I removed it. I then reran those 6, 2 new faults for linked folders, and 1 whose code had changed. All 9 were caught, after the correct code passed in every copy.
- **The most serious test gap was the guard's startup limit.** If it stayed on after training started, the guard would kill any run longer than 60 seconds. The code was correct, but no test ran for that long. A test now runs past a shorter limit.
- On Linux, one CI run on `0149584` passed all 317 tests. The other failed only in the older `test_run_outlasts_a_held_write_lock`. See the second review below. WSL2, Unsloth, and the GPU are still untested.

### Second review of `0149584`

**Finding (P2):** the supervisor and guard only checked that the supervisor led its process group. Another program in the same session can join that group. I reproduced this with the real supervisor, and its guard killed an unrelated program. The controller always starts the supervisor in a new session, so this could only happen if it was started another way. I was wrong to say that the group check protected other programs.

**Fix:** the supervisor and guard now each check that the supervisor leads its own session. Tests start both in a shared session, with and without leading a group, next to another program in the same group. Both refuse to start, and the other program survives. Another test confirms that a program in another session can't join a running supervisor's group. One limit remains. If a program starts others and then replaces itself with the supervisor using `exec`, they could still be in its group. The controller doesn't do this.

**Other changes**
- **`pgrep`:** the reviewer couldn't run three tests that used `pgrep` to find the guard. They now record its process ID. The recovery tests also pass without `pgrep` or `pkill`.
- **CI failure:** the older `test_run_outlasts_a_held_write_lock` also failed on PR 37, with the same error. Its 0.05-second database wait was only meant for log writes, but it also affected status checks. If a status check couldn't read the database in time, it returned an error instead of the run's state. Only log writes now use the short wait. With no wait at all, the old test failed 17 of 25 runs. With no wait for log writes, the new test failed none of 25, or with its normal wait. I couldn't reproduce the failure with the old test's normal wait, so a slow CI machine is the likely cause, but this isn't proven. The app's code hasn't changed.

**Results, on macOS:** all 318 Python tests pass. Five faults replace the two earlier checks on who leads the group. They remove each session check, change each one back to a group check, and change both back. The correct code passed first, and then all five faults were caught. I also reran four faults that rely on the changed guard tests, again after the correct code passed. All four were caught by the expected tests. The final list has 94 faults, and each has a valid result showing that it was caught. Both CI runs passed on `6202ceb`. PR 39 merged at that commit, and Andrew approved starting PR 3b.

## PR 3b acceptance evidence

These tests use real supervisors and stand-in stages, which save small files instead of real checkpoints. They don't import torch or use a GPU, so they don't prove that Trainer can resume from these files, or that the results match.

- **Saving:** each checkpoint has the exact files, step, epoch, config, and runtime. Stored copies are private and separate from the worker's files. Incomplete, linked, repeated, or out-of-order checkpoints stop the attempt, as do ones saved for a different step. If the worker's copy is damaged, it's never saved. If the disk is full, training continues, the failed copy is removed, and the checkpoint is saved later. The disk errors are simulated.
- **Ownership:** old attempts and fences can't save checkpoints. Only the expected ID can become a folder name. A failed write to the database saves nothing, including changes to old checkpoints. If a run is cancelled during a copy, nothing is saved and the copy is deleted.
- **Deleting:** each run keeps its newest checkpoints across attempts, and other runs aren't affected. Replaced files are deleted while training continues. Failed deletes are retried, and don't block other deletes or interrupt training. Cleanup keeps files from active attempts, files it can't match to this database, and anything reached through a link.
- **Resuming:** a run can resume several times, including after its last step. Metrics continue from the saved step, and every attempt has the same config. Changing the recipes has no effect. Damage tests change, shorten, remove, add, and link files. They also replace or link the folder, and damage the manifest. Mismatch tests cover the run, attempt, step, checkpoint, dataset, config, checkpoint kind, saved runtime, measured runtime, and precision. Each case stops before training. Tests of damaged files and of the worker's checks confirm that the next default retry uses the same checkpoint. After file damage, an older checkpoint or step 0 works. Storage errors are retried instead of being treated as damage. A refused recipe never starts.
- **Crashes:** the controller is killed at 12 points while saving and deleting checkpoints, and at 4 points while starting a resume. These include partway through a copy, and between the folder rename and the database commit. After each restart, there is one supervisor, no repeated or missing events, and only the expected files. After a worker group is killed, the run resumes from its last checkpoint.
- **Real manifests:** the resume check accepts the three committed MF-003a checkpoint manifests with their own runtime. It refuses them if the trainer source changes. This doesn't check the files on the GPU PC.

Commands run and observed results on macOS:
- `uv run --locked python -m unittest discover -s tests`: all 358 tests passed in 320 seconds, 40 more than PR 3a. Most of the new time is spent starting real processes.
- The 140 tests in `test_training_ledger`, `test_sft_jobs`, and `test_sft_checkpoints` also passed with SIGINT and SIGHUP ignored.
- The fixtures, API schemas, and generated clients didn't change when regenerated. Dependencies, lockfiles, recipes, the spike, and MF-003a evidence didn't change either. No test processes were left running.

**Deliberate faults:** I tested 82 faults in four separate copies. The checkpoint and ledger tests passed on the correct code in each copy first. 73 were caught and 9 were missed:
- **Five were test gaps.** Two were important. Some cleanup errors could have interrupted a healthy run, and an unreadable `checkpoints` folder could have stopped new runs from starting. The code already handled both. I added tests, and all five faults are now caught.
- **Two were in code that wasn't needed.** Other checks already covered it, so I removed it.
- **Two don't change the result.** The stored copy is already complete before its outbox copy is deleted. Cleanup deletes the exact checkpoint ID, not the folder name it found.

I reran the five faults from the test gaps, plus five related ones, on the final code. **One result wasn't valid:** removing the code above had turned that fault into a syntax error, so no test had checked it. I corrected the fault and reran it after the resume tests passed on the correct code. Two tests caught it, including the one for damaged files. I then compiled every fault, and no others had this problem. All 78 faults that change behavior are caught. Not all of them were rerun after the last changes.

**Other problems found while building this**
- If this version couldn't read a run's saved config, the attempt was retried forever. This was already in PR 3a. The run now fails with `config_invalid`.
- Folders that only contain other folders weren't synced to disk before their files were reported. This was already in PR 3a. Every parent folder is now synced.
- In the first version, one failed delete blocked the others, and a damaged worker copy told the user to choose another checkpoint. Tests now cover both fixes.

Checks not run and why:
- WSL2, Unsloth, real checkpoints, and the GPU. PR 4 and PR 5 cover these, and each GPU session needs Andrew's approval.
- A full disk and power loss. The tests simulate disk errors and check that files are synced before a checkpoint folder appears.
- GitHub Actions hadn't run when these results were recorded. Both runs later passed on `04f20cc`.

### First review of `04f20cc`

The reviewer's local run and both CI runs passed all 358 tests. I reproduced all three findings before fixing them.

| Finding | Fix |
|---|---|
| **P2:** if the starting checkpoint was removed from `spec.json`, the worker trained from step 0 while the controller was stopped. The controller refused it only after reconnecting. | [The controller and the worker now check the spec](#what-pr-3b-adds) before launch, at startup, and before each stage. This covers the whole spec, including the config and inputs, and launches after a restart. |
| **P2:** saving and deleting refused a linked `checkpoints` folder, but resume followed the link. | Checks and copies now open files from the `checkpoints` folder and refuse links anywhere along the path. The error says that the folder is a link. The supervisor checks from the attempt folder in the same way, so a linked `inputs` or `outbox` folder is refused too. |
| **P2:** a step of `2.0` in `trainer_state.json` was accepted. Trainer can't resume from it. | The step must be an integer, and the epoch a number. The supervisor reads the file as Transformers 5.17.0 does, as UTF-8 with Python's `json` module. |

**What I found while reproducing them:**
- **The first finding was worse than reported.** While the controller was stopped, the worker trained all 6 steps and saved a model. The controller never accepted the model, but the whole training run was wasted. The same problem affected the config and inputs in the spec.
- **A step of `true` was also accepted,** because Python treats it as equal to `1`.
- **I confirmed the Trainer problem in the 5.17.0 source.** A float step reaches `range()`. The source also shows that a missing `scaler.pt` is skipped without an error. The PR 4 notes now cover this.

**Related changes**
- The spec is now rebuilt for every launch, so a problem can be found after a restart but before training starts. That attempt is now stopped and released. The run fails if the problem is permanent. Otherwise, it's interrupted.
- The stored checkpoint is fully checked before its files are copied, but not again if an attempt is relaunched. By then, the worker has its own copy, which the supervisor checks. The manifest is still checked for each launch.

**Deliberate faults:** this time I ran every fault on the final code. The list has 94, including new ones for these fixes. It leaves out faults in code that no longer exists, and the two that don't change the result. Before counting any result, I checked that the fault compiled and that a named test caught it. The tests passed on the correct code in all four copies first. **All 94 faults were caught.**

**That still wasn't enough.** I checked which test caught the fault that matches the first finding. It was a cancellation test, not one for a changed spec. The test for a spec changed while the controller was stopped still passed with that fault. Its helper also changed the JSON's spacing, so the check was refusing that instead of the missing checkpoint. The fix was correct, but the test didn't prove it. The changed specs in these tests are now valid and use the app's own formatting. Only the cases for missing, unreadable, linked, or reformatted files are different. I reran the four faults in the spec checks before and at launch. All four are caught by changed-spec tests, including the reviewer's case. The app code hasn't changed since the full fault run.

**Results after the fixes, on macOS:** all 369 Python tests pass in 347 seconds, 11 more than on `04f20cc`. The 151 tests in `test_training_ledger`, `test_sft_jobs`, and `test_sft_checkpoints` also pass with SIGINT and SIGHUP ignored. The fixtures and API schemas didn't change when regenerated. Dependencies, lockfiles, recipes, the spike, and MF-003a evidence didn't change either. No test processes were left running. CI hasn't run on these fixes yet. WSL2, Unsloth, real checkpoints, and the GPU are still untested.

Both CI runs passed on `1782edd`. PR 40 merged at that commit, and Andrew approved starting PR 4.

## PR 4 acceptance evidence

**This evidence doesn't show that Unsloth training works.** The tests run the real stages, supervisor, and controller in real processes. The ML libraries, hardware checks, and download are stand-ins. No GPU session has run. G1–G4 and G10 must pass on the final code before PR 4 merges.

The stand-ins copy how the locked packages behave where the stages depend on it, including the problems the stages must avoid. A test confirms that the stand-in Trainer trains an extra step after the last one, hides bad losses by default, and saves local paths. It also confirms that PEFT only warns by default. Otherwise, a simpler stand-in could let the stages' protections be removed without failing a test. The stand-in model depends on its optimizer state, so a wrong resume changes the final adapter. I also checked that every `TrainingArguments` and `Trainer` argument the stage sets, and every training argument it reads back, exists in transformers 5.17.0.

- **Loading:** train and verify are offline, and every load uses the pinned folder. Another model, an unconfirmed model, an adapter config in the base folder, another revision, or a changed template stops the stage before any model is loaded. In the unconfirmed case, the stage stops after the load, but doesn't use the model. Unsloth is imported first.
- **Training:** the run saves checkpoints at steps 10, 20, and 30, and publishes an adapter with no local paths. Losses and evaluations are reported, and the supervised token count is exact. Training length matches the stand-in Trainer's with partial batches, and when it's set in epochs or steps.
- **Resume:** a resumed run has exactly the same losses and adapter as an uninterrupted one. That also holds for the adapter after both the controller is replaced and the worker group is killed. Retrying after the last step never trains, and gives the same metrics and adapter. Tests cover this with regular evaluations, only a final evaluation, no validation data, the end of an epoch, and a length set in epochs. A resume that would start at the wrong step stops first. So does one whose adapter doesn't match.
- **Settings:** the tests change each setting, the precision, LoRA modules, effective batch size, and loss filter, and find every change. A new setting that isn't read back also counts as a change.
- **Errors:** tests cover bad training and evaluation losses, running out of memory, the wrong final step, a missing scaler, damaged dataset copies, and a worker that changes after preflight. They also cover five problems with saved files during verification. Every stage refuses version 1.
- **Setup:** relative folders work. Incomplete runtimes are refused with a clear error. Training is available only when a runtime is set.

Commands run and observed results on macOS:
- `uv run --locked python -m unittest discover -s tests`: all 406 tests passed in 435 seconds, 37 more than PR 3b.
- The 188 tests in `test_training_ledger`, `test_sft_jobs`, `test_sft_checkpoints`, and `test_unsloth_worker` also passed with SIGINT and SIGHUP ignored.
- The fixtures and API schemas didn't change when regenerated. Dependencies, lockfiles, recipes, dataset fixtures, the spike, MF-003a evidence, and the web app didn't change either. No test processes were left running.

**Deliberate faults:** all 67 are caught on the final code. They ran in four separate copies, after the worker tests passed on the correct code in each one. Before counting any result, I checked that the fault compiled and that a named test caught it.

The first run had 68 faults. The tests caught 63 and missed five:
- **Two tests could pass for the wrong reason.** If a failed download was ignored, preflight passed without checking any rows. Training then failed with the same error code, so the test didn't notice. In the other test, a checkpoint linked to Trainer's file could change before it was checksummed, so it matched its own checksum. The tests now check that only preflight ran, and the contents of the saved file.
- **One was a test gap.** The token count was only checked to be above zero. It's now compared with a separate calculation.
- **One was in code that wasn't needed,** so I simplified it. The check on the final step already covers that case.
- **One didn't change the result.** It led me to check relative runtime folders, as in the development guide, which no test covered. Workers start in another folder, so the path must be absolute. The code was already correct. I added a test and replaced that fault with one that uses the relative path.

I then reran the whole list on the final code.

Checks not run and why:
- WSL2, the real ML libraries, the real tokenizer and model, and the GPU. Each GPU session needs Andrew's approval. The source findings in [PR 4's design](#what-the-locked-packages-do) also need to be confirmed there. One question is whether Unsloth returns output values in a form the verification check can use.
- GitHub Actions hadn't run when these results were recorded. Both runs later passed on `2625457`.

### First review of `2625457`

Both CI runs passed. I checked both findings before changing anything.

| Finding | Fix |
|---|---|
| **P2:** padding to a multiple of eight can go past `max_seq_length`. Unsloth then cuts the inputs, but not the labels. | Padding is rounded up only when the limit is a multiple of eight. Before training, the stage also checks that the longest batch in each dataset fits, and that its inputs, mask, and labels are the same length. |
| **P3:** G10 didn't compare a tool-result prompt between training and the reloaded adapter. | The stages now make this comparison in every run, and G10 will check it with the real tokenizer. See the [prompt check](#what-pr-4-adds). |

**P2 can silently train on the wrong labels.** I followed it through the locked Unsloth and unsloth-zoo source. The default loss never compares the lengths of the outputs and labels. Positions past the end of the batch could still cause a GPU error. My stand-ins missed this because they never padded a batch. They now copy the collator, the truncation, and how the loss chooses outputs. With the old code and a limit equal to the longest fixture row (489 tokens in the stand-in), 3 of 12 steps used the wrong labels, 828 in total. **The run still passed verification and succeeded.** This hasn't been reproduced with real Unsloth.

**Other changes**
- The new length check first crashed if a dataset was empty. A test found this. The row comparison now reports it instead.
- The prompt check also works with the real pinned chat template, which accepts both examples. The template text has the recipe's checksum, and I used the same Jinja settings as transformers 5.17.0. The tool result renders as a JSON-encoded string, as decided. The tokenizer was still a stand-in, so G10 must check the real tokens.

**Results after the fixes, on macOS**
- All 413 Python tests pass in 430 seconds, 7 more than on `2625457`. The 195 training tests also pass with SIGINT and SIGHUP ignored.
- In a separate copy of the same code, the fixtures and API schemas didn't change when regenerated. Dependencies, lockfiles, recipes, dataset fixtures, the spike, MF-003a evidence, and the web app didn't change either.
- **All 90 deliberate faults are caught on the final code.** This includes 25 new ones for these fixes. Two earlier faults were replaced, because verification no longer compares the saved and pinned tokenizers directly. The faults ran in four separate copies, after the worker tests passed on the correct code in each one. Before counting any result, I checked that the fault compiled and that a named test caught it.
- **One fault needed another check.** It brings back the old padding and removes the length check, to show that the tests can find wrong labels without that check. A test of the length check caught it first, which didn't show this. I ran the whole-run and padding tests on their own. Both pass on the correct code and fail with this fault. The whole-run test fails because it finds wrong labels.

Both CI runs later passed on `3ac7ad8`. At that point, WSL2, the real ML libraries and tokenizer, and the GPU were still untested.

### Second review, of `3ac7ad8`

| Finding | Fix |
|---|---|
| **P2:** verification loads the model with the training limit. If the test prompt is longer, Unsloth cuts it, but the logged hash and token IDs still describe the whole prompt. | Verification checks the prompt first, then loads the model with enough room for the prompt and reply. It checks the loaded model's limit before generating. Training still uses the requested limit. |

I confirmed this in the locked source and reproduced it with stand-ins before changing the stage. With a training limit of 200, the model read only 200 of the stand-in's 375 prompt tokens, and the cut part included the tool result. **The run still succeeded, and both prompt-check events matched.** My stand-in missed this because it didn't cut prompts when generating. It does now. This hasn't been reproduced with real Unsloth. The reviewer measured 223 prompt tokens, and rows of 71 and 88 tokens, with the real tokenizer. I haven't checked those numbers.

`load_base_model()` now requires `max_seq_length`, so MF-004a can't use the training limit by accident. The planned 251-token GPU run would have missed this, so the plan now has a 129-token run too.

**Results after the fix, on macOS**
- The new regression test failed on the old stage and passes with the fix. Two more tests check that a longer training limit is kept, and that verification needs exactly enough room for the prompt and reply.
- All 416 Python tests pass in 434 seconds, 3 more than on `3ac7ad8`. The 198 training tests also pass with SIGINT and SIGHUP ignored. No test processes were left running.
- The fixtures and API schemas didn't change when regenerated. Dependencies, lockfiles, recipes, dataset fixtures, the spike, MF-003a evidence, and the web app didn't change either.
- **All 99 deliberate faults are caught:** the 90 earlier ones and 9 new ones. They ran in four separate copies, after the worker tests passed on the correct code in each one. I checked that every fault compiled, that a named test caught it, and that every copy was restored.
- **Two faults needed another check,** because another test caught each one first. One brings back this bug and removes the check on the loaded limit. The regression test passes on the correct code and fails with this fault because the prompt is cut. The other makes training load a longer limit. Two tests that should succeed instead fail with `settings_not_applied`, so the existing settings check stops it.

Both CI runs later passed on `562df1f`, and the review passed.

### First GPU session results (`562df1f`)

Andrew approved the session and both optional checks. It ran on 2026-11-29 in WSL2, on the same PC, GPU, and driver (610.88) as MF-003a. It used a separate clone at exactly `562df1f`, new environments, a new model download, and its own data, GPU lock, and uv cache. Most files in `~/mf-003a` are hard-linked, probably to uv's shared cache, so the session copied its packages from its own cache. No system packages were installed, and `wsl --shutdown` wasn't used. **All required checks passed, and so did both optional ones.**

| Check | Result |
|---|---|
| G0 | `~/mf-003a` is unchanged. All 40,233 files, folders, and links have the same paths, sizes, checksums, and link targets before and after. |
| G1 | Preflight passes normally. With an empty `PATH`, it reports only `compiler_missing`. With Python headers hidden in a private mount, it reports only `python_headers_missing`. Neither run reached training, and system files didn't change. |
| G2 | With the real tokenizer, all 112 rows have the same text, tokens, and labels as in the spike. Token counts match MF-003a's record. A row with text and a tool call is refused as `content_not_rendered`, and a row with several calls as `template_error`. Version 1 is refused. |
| G3 | The 30-step run passes. All 30 training losses and 3 evaluation losses equal MF-003a's, and the adapter file is identical (`12bec639…`). Peak memory is also the same, at 1,344 MiB. The loss filter was off and every setting was read back. None of the 47 stored files has a local path, including the published model and checkpoints. |
| G4 | The controller was killed after step 25 was visible. Its client had already been stopped. The same workers went from step 27 to step 73 while it was down for about 20 seconds. After a restart, the same attempt finished all 120 steps, with no missing or repeated events. All losses, gradient norms, and evaluation losses match the uninterrupted run, and the adapter weights are identical. |
| 251-token limit | All 12 steps ran. The longest row's batch is 251 tokens. A CPU check showed the old padding would have made it 256. There was no truncation warning. |
| 129-token limit | A one-step run on rows of 71 and 88 tokens passes. Training kept the 129-token limit, and both prompt-check events have all 223 tokens. There was no truncation warning. |
| G10 | With `main` pointing to a broken decoy in a copy of the cache, a run loaded only the pinned revision. Its first loss equals G3's. A revision that isn't in the offline cache gives `base_model_unavailable`. In a new process, all 224 adapter tensors match the saved file. Copies with a missing or extra tensor are refused. In six runs, the train and verify prompt checks have the same hash and 223 token IDs, and the hash matches the manifest. The tool result is still a JSON-encoded string. |
| Retry after the last step (optional) | Verification was killed after checkpoint 30 was saved. The retry started at step 30 and trained no steps. Its adapter and final losses equal G3's. |
| Short resume (optional) | Training was killed at step 14. The retry started from checkpoint 10. All 20 training losses and both evaluation losses it produced equal G3's, and so do the final metrics and adapter. |

**Also confirmed:** `generate()` with `output_logits=True` works with the pinned Unsloth version, and loading from the pinned local folder works, including on resume. A test message sent through the Unsloth logger that gives the truncation warning appeared in the process's output, so a real warning should appear in the worker log. The real tokenizer also confirms the reviewer's count of 223 prompt tokens, and that the fixture has rows of 71 and 88 tokens.

**Differences**
- `adapter_config.json` lists the same seven `target_modules` in a different order in each of the three run pairs compared. No other field differs, and the weights are identical. PEFT probably stores the names in an unordered set, but I haven't confirmed that. This changes the file's checksum, so don't use it to compare models.
- MF-003a's `tokenizer_config.json` is different, because it saved the tokenizer that Unsloth had changed. PR 4 saves the pinned one. `tokenizer.json` and the chat template are identical. The new config also includes the loading options `is_local` and `local_files_only`. Neither contains a path.
- Peak memory is lower for the retry after the last step, because it didn't train.
- The runtime ID and MF-003a's recorded package versions are the same. The fingerprint also has the Python version and `modelforge_trainer`, which MF-003a didn't record.

**Script errors:** my session scripts had two mistakes. One waited for the wrong import state, so I imported the datasets again. The other expected a run ID instead of the whole run, so it stopped after submitting G4's reference run. That run kept going. Running the fixed script with the same idempotency key returned the same run. No app code changed.

**Found during the session, but not fixed here**
- **No API route returns a published dataset's manifest checksum.** Training requests need it, so the web app can't submit a run using only the API. For this session, I read it from the dataset store. MF-007c and MF-008a need a route that returns it.
- **Cleanup leaves Unsloth's `unsloth_compiled_cache/` behind.** It takes about 2.8 MB for each attempt that trains or verifies. It's in the attempt's private folder, so runs don't share it. Removing it changes attempt cleanup, not the trainer code.

**Not tested:**
- Worker loss beyond the two killed stages, cancellation, GPU lock conflicts, damaged or mismatched checkpoints, held-out results from the published adapter, and browser access from Windows or through an SSH tunnel. These are G5–G9, G11, and G12 in PR 5.
- fp16, other GPUs, and a full WSL2 shutdown.
- The exact controller command in the development guide. The session started the same app with the environment's Python instead of `uv run`.

Evidence is in `~/mf-006b/562df1f-1/` on the PC. `evidence/` has the API results and session checks, and `evidence/private/` has raw output that must not be committed. Apart from three files with local paths (the MF-003a checksum list from before the session and both install logs), the files outside `private/` had no home folder paths or text from fixture messages longer than 25 characters when I checked. The second MF-003a checksum list was made after that check, and it's identical to the first. `evidence-checksums.txt` has checksums for the files outside `private/`. Keep the folder for review. No weights, raw logs, or databases were copied into the repository.

PR 4 later merged in [PR 41](https://github.com/AndrewKaranu/ModelForgeV2/pull/41) without any changes to its tested code. See the [PR 5 results](#pr-5-gpu-session-results-e8a82de) for the checks that were left.

## PR 5 GPU session

**Andrew approved this session, including headless Edge. It ran on 2026-11-29, and the [results](#pr-5-gpu-session-results-e8a82de) are below.** It runs every check, G0–G12, on one commit: `e8a82de`, the merge of PR 43. Its trainer files are identical to the ones tested on `562df1f`. The earlier checks run again so that all the evidence comes from the same code, which now includes PRs 42 and 43. If the session finds a problem in the app, fix it in a separate PR. Then rerun every affected check on the new commit.

### Scripts

The scripts are in [`evidence/mf-006b/session/`](evidence/mf-006b/session). They aren't part of the app. The session uses a separate clone of `e8a82de` and keeps these scripts in their own folder, so the tested checkout doesn't change. Every result records the exact commit, any changed files, and every script's checksum. The evidence tests require the same commit and scripts for every check, so changing a script means rerunning every check.

| Script | Purpose |
|---|---|
| `session.py` | Runs the checks through the HTTP API, using only the standard library. Each check has named conditions, and passes only if they all do. It sends cancel and retry without [what the user saw](mf-006a-durable-jobs.md#cancel-and-retry), as the API expected at the time, so it can't be rerun as it is against the current API. |
| `model_checks.py` | Runs the checks that use the real tokenizer and model directly: G2, part of G10, and G11. The ones that load the model take the GPU lock first. |
| `change_manifest.py` | Changes a checkpoint's details for G9. It only accepts a folder whose name starts with `data-g9`. |
| `folder_manifest.py` | Lists every file, folder, and link in `~/mf-003a` for G0, without changing anything. |
| `collect.py` | Copies only results that are safe to commit. It never copies worker output, weights, or databases. |

Before signalling a worker, `session.py` finds it by its attempt ID and process group. It never uses a saved process ID, because another program could have that ID by then. It only signals its own workers, controllers, and test client. Datasets are imported through the API, and their references come from PR 42's new route.

### Steps

1. Check that no other GPU job is running, and list everything in `~/mf-003a` (G0). Never write to that folder, or link or copy files from it.
2. Create `~/mf-006b/e8a82de-1/` only if it doesn't exist. Keep the checkout, scripts, data, GPU lock, model cache, uv cache, and evidence inside it. Copy the uv and model caches from `~/mf-006b/562df1f-1/`, without links. Don't change that folder. The first session downloaded both caches, so this session won't test downloading the model again.
3. Clone the exact commit from a Git bundle, then run `uv sync --locked` for the controller and for training, with packages copied instead of linked. Don't install any system packages.
4. Run the checks in this order: `setup`, G1, G3, G2, G4–G9, the two sequence limits, G10, G11, G12, `cleanup`, and G0. Stop at the first failure and investigate it. Keep a record of the failure, even if the cause is in a script.
5. Collect the safe evidence and check it with `tests/test_mf006b_evidence.py`. Keep the session folder for review.

| Check | Pass condition |
|---|---|
| G0 | The lists of `~/mf-003a` before and after are identical. |
| G1 | A missing compiler or missing headers is the only problem reported, and training doesn't start. G3 covers normal preflight. System files don't change. |
| G2 | All 112 rows match the spike, and token counts match MF-003a. Unsupported rows and version 1 are refused. The tool-result prompt has 223 tokens. |
| G3 | Every loss and the adapter match MF-003a exactly. The values are saved before training, and every output belongs to one attempt. |
| G4 | After the controller is killed during a 120-step run, the same workers and attempt continue. The result matches an uninterrupted run, with no missing or repeated events. |
| G5 | After the whole worker group is killed, its processes exit and its locks are released. The retry starts from the newest checkpoint with the same saved values. Every later loss and the adapter match G4's uninterrupted run. |
| G6 | After only the supervisor is killed, its other processes exit and both locks are free before any retry. Separately, a run that finishes while the controller is stopped is saved once. Both results match G3. |
| G7 | Cancelling adds no more events, checkpoints, or model. The next worker starts only after the cancelled one has exited. A second controller with different data reports only `gpu_busy`, and its retry works once the GPU is free. |
| G8 | In a copy, one changed byte in the newest checkpoint gives `checkpoint_invalid` before any worker starts. No other checkpoint is used automatically. Choosing the older one gives the same result as G3. The original data doesn't change. |
| G9 | Each change is made in its own copy, and refused before training. Changed trainer source gives `checkpoint_incompatible` after preflight. A different package version gives `worker_incompatible`. Changed checkpoint details give `checkpoint_incompatible` before any worker starts. The originals don't change, and retrying the original run gives the same result as G3. |
| Sequence limits | The 251- and 129-token runs keep their limits and have no truncation warning. Each prompt check in both runs has all 223 tokens. |
| G10 | With `main` pointing to a decoy, only the pinned revision loads. A revision that isn't in the offline cache is refused. Every adapter tensor matches its file, and copies with a missing or extra tensor are refused. |
| G11 | A new process checks every published file and its run, attempt, and datasets. It then generates replies for the 12 held-out rows, with and without the adapter. The adapter changes the output. Compare the results with MF-003a's 12/12 and 2/12, and explain any difference. These results describe the fixture, not general model quality. |
| G12 | Output read before and after a controller restart matches the saved output, with nothing missing or repeated. Training matches G4's uninterrupted run, and the API listens only on loopback. During another long run, a Windows browser and a Mac browser using an SSH tunnel each open the app, close it, and open it again. Training continues between visits. MF-007c will test the output view. |
| `cleanup` | Released attempts keep their records. They have no `inputs`, `outbox`, or `unsloth_compiled_cache` folders, and no processes are left running. This tests PR 43 with real Unsloth. |

**Windows browser:** use Microsoft Edge on the PC, in headless mode, with a new temporary profile. Open only `http://localhost:8010`. This doesn't use Andrew's Edge profile or sign-ins. Delete only the temporary profile afterwards. It's the one part of the session that writes outside the session folder. If Edge can't run this way, ask Andrew to open the page. If neither happens, the Windows part isn't verified.

**Mac browser:** forward a loopback port to the controller with `ssh -L`, then open it in the built-in browser. Closing the tunnel ends this access.

**Not covered:** a full WSL2 shutdown (don't run `wsl --shutdown`), fp16, other GPUs, or downloading the model again.

The evidence tests recheck the main claims using the saved events and manifests, not only the script's results. They can't show that the GPU runs happened, so the evidence still needs review.

## PR 5 GPU session results (`e8a82de`)

**All 18 checks passed in one set, with 376 conditions.** Every result used `e8a82de`, the same scripts, and a checkout with no changed files. The hardware and driver (610.88) are the same as for MF-003a. The first attempt stopped at G5 because of a mistake in a script. After the fix, every check ran again from the start in a new folder.

| Check | Result |
|---|---|
| G0 | All 40,233 files, folders, and links in `~/mf-003a` are the same before and after. |
| G1 | A missing compiler and missing headers were each the only problem reported, and training didn't start. |
| G2 | All 112 rows match the spike, and token counts match MF-003a. Unsupported rows and version 1 are refused. The tool-result prompt has 223 tokens. |
| G3 | All 30 training losses, all 3 evaluation losses, and the adapter are identical to MF-003a's. |
| G4 | The controller was killed during a 120-step run. The same workers and attempt continued, and the result matches an uninterrupted run. |
| G5 | All worker processes were killed at step 34. The retry started from checkpoint 30 with the same saved values. Every later loss and the adapter match G4's uninterrupted run. |
| G6 | After only the supervisor was killed, its other processes exited. The retry started from checkpoint 10, and the result matches G3. A run that finished while the controller was stopped was saved once, and also matches G3. |
| G7 | Cancelling added no more events, checkpoints, or model. The next worker started 0.06 seconds after the cancelled attempt was released. The second controller reported only `gpu_busy`, and its retry worked later. |
| G8 | One changed byte in the newest checkpoint gave `checkpoint_invalid` before any worker started. Nothing was used in its place. Choosing checkpoint 10 gave the same result as G3. |
| G9 | The changed trainer source and checkpoint details gave `checkpoint_incompatible`, and the different package version gave `worker_incompatible`. None of them reached training. The original data and source didn't change. Retrying the original run gave the same result as G3. |
| Sequence limits | The 251- and 129-token runs kept their limits and had no truncation warning. |
| G10 | Only the pinned revision loaded. All 224 adapter tensors match their file. A revision that isn't in the offline cache, and adapters with a missing or extra tensor, were refused. |
| G11 | **The published adapter gets 12 of 12 held-out rows right, and the same model without it gets 2 of 12.** MF-003a had the same results. MF-003a saved the output text of four rows, and those outputs are identical with and without the adapter. This describes the fixture, not general model quality. |
| G12 | Output read before and after a controller restart matches the saved file, with nothing missing or repeated. Training matches G4's uninterrupted run, and the API listened only on loopback. During a 900-step run, each browser opened the app twice, and both showed **Local controller connected**. Headless Edge on Windows read steps 94 and 354. The Mac browser read steps 208 and 401 through an SSH tunnel. The same attempt finished all 900 steps. |
| `cleanup` | With real Unsloth, released attempts keep their records. None of them kept `inputs`, `outbox`, or `unsloth_compiled_cache`. No processes were left running. |

In G5 and G6, the script saw a lock still held after the kill, and the app released the attempt only after that. In both, it took 0.41 seconds until every process was gone and both locks were free.

### First attempt: G5 stopped the session

G1–G4 passed, but two of G5's 26 conditions failed: both locks were still held when the script could no longer find the workers. The retry worked, and its result matched G4's uninterrupted run. The session stopped there. Its folder, `~/mf-006b/e8a82de-1/`, is kept for review.

**The cause was in the script, not the app.** I measured it with two short runs in separate data folders. The first diagnostic mixed up the process names, so I fixed that and repeated it. In the second one, 14 ms after the kill, the script could no longer find the workers. The train process was already a zombie with no command line, but it still had other threads listed, and both locks were still held. They were free by 317 ms, and every process was gone by 414 ms. The script finds workers by their commands, so it stopped seeing them too early. The app checks the locks. In the failed G5, it released the first attempt, then started the retry 0.4 seconds later.

**The check is now stricter.** It waits up to 30 seconds for every process to exit and both locks to be free, before any retry. It also needs the app to release the attempt after the last time a lock was seen held. The old script didn't check that. The new rule fails for a simulated early release. G3–G6 passed in a Mac rehearsal before every check ran again on the PC.

### Evidence

The [evidence folder](evidence/mf-006b) has the results, run events, checkpoint and model manifests, G11's hashes, and the scripts. It doesn't have worker output, weights, databases, or generated text. The only full prompt is the fixed prompt-check example, which has no user data. The copy on the Mac matched the PC's collected files exactly.

`tests/test_mf006b_evidence.py` rechecks the saved data:
- Every check used the same commit and scripts, and the scripts in the repository are the ones that ran.
- Every saved checkpoint, model, and preflight report belongs to the attempt that made it, and matches its stored checksum. This includes the manifest that G9 changed on purpose. Only its PEFT version differs from the original.
- Every failed attempt has exactly the expected error, even if a later attempt succeeded. There are no others. Each run's final state matches its events.
- Refused attempts have the expected starting checkpoint and preflight problems, and never trained. Only the expected ones launched a worker.
- Interrupted runs match uninterrupted ones, and retries start from the right checkpoint. G3 matches MF-003a.
- Every successful run used the same prompt in training and inference.
- There are no local paths, tokens, tracebacks, or fixture message text longer than 20 characters.

**A test first failed on the real evidence.** `collect.py` sorts JSON keys. That changed the order of the packages in each manifest, so 19 runs didn't match their stored checksums. I compared one stored manifest with its copy, and only the key order was different. The test now restores the worker's package order, but still needs the exact stored checksum. The rehearsal missed this because its stand-in had only one package. The scripts and results didn't change.

**At `dbb7e0f`, the tests caught all 40 deliberate changes to the real evidence,** and passed on the unchanged evidence. [The first review](#first-review-of-dbb7e0f) found gaps that these changes didn't cover. The changes include wrong owners, losses, adapters, prompts, and limits. They also include single changes inside manifests, missing or failed checks, another commit or script version, and private data.

**Full suite at `dbb7e0f`, on macOS:** all 433 Python tests pass in 444 seconds, including its 10 evidence tests. Regenerating the fixtures and API schemas changed nothing. No test processes were left running. PR 5 adds only evidence, tests, and docs, so the app code on its branch is the same as on `e8a82de`. Linux CI hadn't run when this was written. Both runs later passed on `1897ed3`, which includes the fixes from the first review.

### Limits

- The evidence tests can't prove that the GPU runs happened. The raw folders on the PC are kept for review.
- Browser visits were recorded by hand from what each page read. Edge read up to 100 events at a time, and its second visit started from a later event. The app was loaded separately from the API page. MF-007c will test the output view.
- These aren't tested: a full WSL2 shutdown, fp16, other GPUs, or the exact `uv run` controller command in the development guide. This session didn't download the model again, but the first GPU session did. The old padding and cut-prompt bugs weren't reproduced with real Unsloth.
- As in the first GPU session, `adapter_config.json` can list the same modules in a different order. Don't use its checksum to compare models.

### First review of `dbb7e0f`

Both findings were gaps in the evidence tests, not problems with the GPU results. I reproduced both on a copy of the real evidence before changing the tests. Each change still passed all 10 tests.

| Finding | Fix |
|---|---|
| **P2:** the tests skipped every check on G9's changed manifest. Putting the original manifest back still passed, even though it didn't match its stored checksum. | Only the checkpoint that G9 tried to resume from can differ from its event. Its changed manifest must match its stored checksum, run, attempt, and step, and must not be resumable. A new test checks the original against its event's checksum. Only the PEFT version can differ between the two. |
| **P3:** G8's refused retry wasn't checked, because a later attempt succeeded. Changing its error still passed. | G8's second attempt must target the newest checkpoint from its first attempt. It must end with `checkpoint_invalid` without launching a worker. Its events can only be three state changes, so it can't have any metrics or checkpoints. |

**The second problem affected more than G8.** Apart from some preflight problems, the tests mostly checked each run's final result. They didn't check the errors from the stopped attempts in G5 and G6, the stopped first attempt in G8 and G9, or the attempt that found the GPU busy. They also didn't check which problem the reports for G1 and G9's package change found. The tests now list every failed attempt and its exact error, so a changed, missing, or extra error fails. They also compare preflight reports with their stored checksums, and final states with the events.

**Results, on macOS:** all 13 evidence tests pass on the unchanged evidence, 3 more than before. **They catch all 68 deliberate changes:** both of the reviewer's, 26 related ones, and the 40 earlier ones. In eight of the new changes, the checksum was updated to match, and the content checks still caught them. Only the evidence tests and this record changed. The GPU evidence, its scripts, and the app didn't change, so no GPU checks need to run again. The rest of the Python tests weren't rerun, because this change doesn't affect them. Both CI runs later passed on `1897ed3`.

### Completion

[PR 44](https://github.com/AndrewKaranu/ModelForgeV2/pull/44) merged as `01a9443` on 2026-11-30 (UTC), with exactly the code from `1897ed3`. Andrew then asked for issue 13 to be closed. The app and runtime code on `01a9443` are the same as on `e8a82de`, so the GPU results still apply. Any later change to the trainer code means rerunning every affected check.

**Session folders:** Andrew decided on 2026-11-29 to keep all three on the PC for now. They use about 56 GB of WSL's virtual disk, which is stored on the PC's `C:` drive. Deleting them can't be undone, and doesn't give `C:` its space back until that disk is compacted. Don't delete them, compact the disk, or run `wsl --shutdown` without Andrew's approval. Before another GPU session, check the free space on `C:`. WSL can show much more free space than `C:` has.

**Still not tested:** see the PR 5 [limits](#limits). MF-007c will build and test the training output view.
