# MF-002c Training and run contracts

The models in `modelforge.training_contracts` define version 1 of the data shared by SFT requests, training workers, the job coordinator, and run views. They build on the [dataset and artifact contracts](mf-002a-dataset-contracts.md) and reuse `ArtifactRef` for every checksum. These contracts don't define HTTP routes, persistence, or a training implementation. The durable job API and storage belong to [MF-006a](https://github.com/AndrewKaranu/ModelForgeV2/issues/12). The pinned runtime and real recipe values belong to [MF-003a](https://github.com/AndrewKaranu/ModelForgeV2/issues/11).

| Model | Purpose |
|---|---|
| `ModelRecipe` | A tested combination of base model and tokenizer, each pinned to a 40-character commit. It also records the chat template checksum and [template arguments](#chat-template-arguments), tool and system-role support, LoRA target modules, allowed quantization, sequence-length limit, runtime ID, and default settings. Recipes ship with ModelForge as data and are not user input. An `unverified` recipe needs an explicit acknowledgement. |
| `SftRequest` | What a client asked for: a recipe reference, a pinned training dataset version, an optional separate validation dataset version, and any settings to override. A missing setting means "use the recipe default". `output_label` is display text only. Storage paths are always assigned by the system. |
| `ResolvedSftConfig` | The exact configuration a worker must apply. It embeds the recipe and pinned datasets, records every setting with a concrete value, and includes a `SettingResolution` for each field saying where its value came from. `config_sha256` fingerprints everything that changes training behavior. |
| `RunEvent` | One persisted event, with a run ID, attempt ID, a sequence starting at 1, a timestamp, and one payload: `state_changed`, `preflight_completed`, `attempt_pinned`, `metric`, `log`, `checkpoint_saved`, or `artifact_ready`. |
| `WorkerContact` | Worker connectivity (`connected`, `stale`, `disconnected`) and last contact time, tracked separately from run state. |
| `CheckpointManifest` | The files saved at one step, with checksums, plus the config fingerprint, training dataset, and runtime that produced them. A `resumable` checkpoint must include optimizer, scheduler, RNG, and trainer state. |
| `ModelArtifactManifest` | A ready LoRA adapter. It holds the adapter and tokenizer files with checksums, the embedded resolved configuration, runtime, final metrics, and evidence of a clean reload and generation. |

Use JSON with `model_validate_json()` and `model_dump_json()` at boundaries, as in MF-002a. All models are frozen and strict, and they reject unknown fields. The [training fixtures](../../contracts/fixtures/training) show every document, and the [run fixtures](../../contracts/fixtures/runs) show run API responses. They are contract examples, not results from real runs. Their model revisions, checksums, and runtime versions are placeholders. Regenerate both sets after changing the contract:

```sh
uv run --locked python scripts/generate_training_fixtures.py
```

The test suite fails if the checked-in fixtures drift from the generator.

## Chat template arguments

Added by [MF-002d](https://github.com/AndrewKaranu/ModelForgeV2/issues/27). `ModelRecipe.chat_template_kwargs` holds the extra variables passed to the chat template. Training, evaluation, and inference must all pass exactly these arguments. Together with the template checksum, they stop a prompt from depending on the date or on a caller's defaults. Llama 3.x templates insert today's date unless `date_string` is set, and Qwen3 uses `enable_thinking`.

- The field is optional in version 1 and defaults to `{}`.
- Names must be ASCII identifiers. Values must be strings, booleans, integers, or finite floats. Null, lists, and objects are rejected. To leave a variable unset, omit it.
- `RESERVED_TEMPLATE_ARGUMENTS` are rejected with `reserved_template_argument`. They are renderer inputs such as `messages`, `tools`, and `add_generation_prompt`, or values the recipe already pins, such as `chat_template` and the special tokens. For example, passing `chat_template` would replace the template whose checksum the recipe records. The list matches `apply_chat_template` in transformers 5.17.0. Check it when the runtime changes.
- The contract can't tell whether a template uses an argument, because templates ignore variables they don't know. Verifying a recipe must include checking its rendered prompts.
- Arguments are part of the config fingerprint, so a checkpoint can't resume after any name, value, or JSON type changes. An empty value is left out of the hash. Configs saved before this field existed keep their fingerprint and still validate.
- Validated arguments are stored in a `FrozenMapping`, a read-only mapping with its own copy of the data. It isn't a `dict` subclass, because `dict`'s own methods could still edit one. It is saved as a normal JSON object. To pass arguments to code that needs a `dict`, use `dict(recipe.chat_template_kwargs)`. This prevents accidental edits, not code that deliberately changes Python internals.
- `model_copy(update=...)` skips validation, as it does for every contract, so it can still add an editable dictionary. Don't use it to set arguments outside tests. `can_resume` recalculates the config's fingerprint and refuses a config that no longer matches its `config_sha256`. This protects resume only, not new runs.
- An empty value means that the config records no arguments. It doesn't prove that none were used. `llama-3.2-1b-instruct-qlora` version 1 was trained with `date_string` set to `26 Jul 2024`, but its saved config is empty. `can_resume` can't detect this, because the config and its fingerprint haven't changed. The [shared renderer](#shared-rendering-rules) refuses version 1. The spike's `template_arguments()` supplies the date for that exact recipe only.
- Changing a published recipe's arguments requires a new `recipe_version`.

### Shared rendering rules

Use `modelforge.chat_rendering` for every prompt, including in MF-004a. `template_arguments()` is the only source of template arguments, and `check_chat_template()` checks the tokenizer's template. Compare prompts using `prompt_sha256()`. See the [MF-006b decisions](mf-006b-unsloth-worker.md#approved-decisions).

- **Tool results:** training and inference pass `ToolResult.content` unchanged as a string. Tool-call arguments stay objects. Recipe version 2 was verified this way, so it doesn't need a new version. Any change needs a recorded recipe setting, a new recipe version, and new GPU evidence.
- **Recipe version 1:** the renderer and the base model lookup refuse every `llama-3.2-1b-instruct-qlora` version 1 recipe, even if its other fields have changed. They never supply its original date. The MF-003a spike still supplies that date for its saved outputs.

## Requested and resolved settings

Call `parse_sft_request()` on raw request JSON, then `resolve_sft_request()` with the available recipes. Resolution reports every problem it finds at once, raising `SftConfigError` with a tuple of `ConfigIssue`s. It never clamps or silently changes a value. Hardware-dependent precision stays unset until worker preflight calls `finalize_precision()`. That adds a `hardware` resolution and a new fingerprint.

| Issue code | Meaning |
|---|---|
| `unknown_setting` | A field the contract doesn't define, at any level. One example is the legacy `use_qlora` flag. |
| `invalid_value` | The value has the wrong type or range. This also covers both `epochs` and `max_steps` set together, and an evaluation cadence set without a validation dataset. |
| `unsupported_setting` | The value is valid in general, but the recipe can't honor it. Examples: a disallowed quantization, a sequence length over the recipe limit, or packing on a recipe not verified with loss masking. |
| `recipe_not_found`, `recipe_version_mismatch` | The requested recipe ID or version isn't available. |
| `unverified_recipe_not_acknowledged` | The recipe is unverified and the request didn't set `acknowledge_unverified_recipe`. |
| `dataset_incompatible` | A row can't be used with the recipe, for example because it has tools the recipe doesn't support, or too many tokens. `row` gives the split, row ID, and reason, but never the row's content. Only this code can have a `row`. `modelforge.sft_preflight` checks every row and never drops or truncates one. `check_row_support()` doesn't need a tokenizer, so MF-006b PR 3 can also use it when a run is submitted. |

Each `SettingResolution` source is one of the following:
- `requested`: the client set the value.
- `recipe_default`: the value came from the recipe.
- `not_applicable`: the setting is unused. Examples are `epochs` when `max_steps` is set, or the evaluation cadence without a validation dataset.
- `hardware`: preflight chose the value.

Loss is computed on assistant turns only (`loss_target: assistant_only`). This is the only value in version 1. Another option needs an explicit schema change.

The fingerprint excludes resolution notes and the request hash. A value set explicitly therefore matches the same value taken from the recipe default. Changing any applied setting, the recipe, a dataset version, or the precision changes the fingerprint. Because the notes are outside the fingerprint, each one is validated on its own:
- its resolved value must equal the applied value, with the same JSON type
- a `requested` note must have a non-null requested value that matches what was applied
- a `recipe_default` note must match the recipe default and have no requested value
- only `epochs`, `max_steps`, and `eval_every_steps` can be `not_applicable`. Both the requested and resolved values must be null.
- only precision comes from `hardware`

## Run states

```mermaid
stateDiagram-v2
    [*] --> queued
    queued --> validating
    validating --> running
    running --> finalizing
    finalizing --> succeeded
    queued --> failed
    validating --> failed
    running --> failed
    finalizing --> failed
    queued --> cancelled
    validating --> cancelled
    running --> cancelled
    finalizing --> cancelled
    validating --> interrupted
    running --> interrupted
    finalizing --> interrupted
    interrupted --> queued: new attempt
    interrupted --> failed
    interrupted --> cancelled
```

`check_transition()` enforces this table. `succeeded`, `failed`, and `cancelled` are terminal. A transition to `failed` or `interrupted` must carry a `RunError` with a stable code and a `retryable` flag. A transition to `cancelled` may carry one, and other transitions can't. An interrupted run never becomes successful or failed without evidence. It goes back to `queued` as a new attempt, or someone fails or cancels it explicitly. `validate_run_events()` checks a whole log and returns the current state. It enforces:
- contiguous sequence numbers and a single run ID
- legal state changes, and no events after a terminal state
- an attempt ID that is new to the run exactly when an interrupted run is requeued; an attempt ID is never reused
- `preflight_completed` and `attempt_pinned` events only while `validating`, and at most once per attempt
- `metric` and `checkpoint_saved` events only while `running` or `finalizing`, and `artifact_ready` only while `finalizing`, at most once per attempt
- a transition to `succeeded` only after the *current* attempt has announced its artifact; an artifact from an earlier attempt doesn't count

`preflight_completed` lists up to the first 50 dataset issues, the total count, and a reference to the full report. `passed` is true only when there are no worker or dataset issues. `attempt_pinned` records the config, runtime, and starting point saved before training. CPU test runs have neither event. For training runs, the ledger will require the saved values before `running`.

Resumed attempts can repeat steps. Identify metrics by both attempt ID and step.

## Resume versus restart

`can_resume(checkpoint, config, worker)` requires precision finalized by worker preflight, a config that still matches its own `config_sha256`, and a `resumable` checkpoint whose config fingerprint and training dataset both match exactly. The recorded runtime must have the recipe's pinned runtime ID and match the candidate worker's runtime ID, package versions, and image digest when both record one. A different GPU model or driver is allowed. If the resume checks fail, starting from earlier weights creates a new run with a new resolved configuration. Exact bitwise reproduction across hardware is not promised.

Version 1 supports single-process resume. A resumable checkpoint must contain `optimizer.pt`, `scheduler.pt`, `trainer_state.json`, the adapter files, and the exact top-level file `rng_state.pth`.

## Model artifacts

An artifact is ready only after the worker reloads the saved files cleanly and generates from a fixed prompt. `verification.passed` must be `true`. An artifact rejects:
- `checkpoint-*` folders at any depth, and trainer state files, so publishing an adapter doesn't upload optimizer state
- a resolved configuration without precision
- a runtime that differs from the recipe's
- a missing final evaluation loss when a validation dataset was used

## Boundaries for review

- **MF-006a:** this contract defines `run_id`, `attempt_id`, event payloads, and transition rules. MF-006a issues attempt IDs, allocates sequence numbers, persists events, deduplicates submissions, and rejects stale finalization with a fencing token in its own envelope. It must persist the artifact pointer and the transition to `succeeded` under the same fence, so a stale attempt can't mark a run successful. Event sequence numbers are per run, not per attempt.
- **MF-003a:** replaces the placeholder recipe values with a measured, pinned recipe for the RTX 3070 Ti, records the real `RuntimeFingerprint`, and implements `dataset_incompatible` preflight checks and supervised-token inspection.
- **MF-007c:** renders `ResolvedSftConfig.resolutions` to show requested versus resolved values, and shows `WorkerContact` separately from run state.

## Legacy defects these rules prevent

Legacy training runs and recipes are not carried forward. The [parity inventory](../parity.md) is used only as a list of mistakes to avoid.

| Legacy defect | Rule here |
|---|---|
| `use_qlora` accepted and ignored; inference forced to 4-bit (D-05) | Unknown fields are rejected. Every setting appears in the resolved configuration with its source. |
| Four different training recipes (D-07) | One recipe definition, versioned and referenced by ID and version. |
| Training and inference used different prompt formats (D-12) | The recipe pins the chat template by checksum, and the artifact carries the configuration it was trained with. |
| Outputs overwritten by name or timestamp (D-06) | Storage paths are system-assigned. `output_label` is display text only. |
| Artifacts without base revision, dataset, or checksums (parity §12) | Commit-pinned base model, pinned dataset manifests, and per-file checksums. |
| No cancel, no resume, in-memory status (D-13) | Persisted events, explicit `cancelled` and `interrupted` states, and resumable checkpoints with an exact-match rule. |
| Checkpoints and optimizer state pushed with the model (RMT-09) | Artifact manifests reject training state. |
| Path traversal through caller-supplied names (RMT-03) | File paths are relative POSIX paths with no `.`, `..`, or duplicates. |
