# MF-003a Verify Unsloth training, adapter reload, and checkpoint resume

Status: Review

Owner/tool: Claude Code
Reviewer: Codex
Milestone: First SFT experiment
Dependencies: [MF-002c](https://github.com/AndrewKaranu/ModelForgeV2/issues/6) (merged in `41c1d2d`)
Issue or PR: [#11](https://github.com/AndrewKaranu/ModelForgeV2/issues/11)
Base commit: `41c1d2d`
Branch and absolute worktree path: `mf-003a-unsloth-spike`, `/Users/andrewkamami/Documents/Codex/2026-10-09/im/ModelForge-unsloth-spike`. The GPU work ran in `~/mf-003a` inside WSL2 Ubuntu on Andrew's PC.

## Outcome

A small QLoRA SFT run trains on the RTX 3070 Ti with the exact settings resolved by the MF-002c contracts, using a pinned runtime. Loss is computed on assistant turns only. The saved adapter reloads in a fresh process and changes behavior. A fresh process resumes a mid-run checkpoint and reproduces the uninterrupted run. The real checkpoint and adapter files validate as MF-002c manifests. MF-006b can build the worker on this runtime and recipe.

## Results

| Check | Result | Evidence |
|---|---|---|
| Hardware and OS | NVIDIA GeForce RTX 3070 Ti, 8,192 MiB, compute capability 8.6, bf16 supported. Driver 610.88, which supports CUDA 13.3. Windows 11 Pro build 26200, with WSL2 Ubuntu 24.04.3 on kernel 6.6.87.2. AMD Ryzen 5 5600X and 32 GB RAM; WSL sees 15 GB. The Windows desktop uses about 1.1 GB of VRAM. | [environment.json](evidence/mf-003a/environment.json) |
| Runtime | `runtimes/unsloth/uv.lock`, 112 packages, runtime ID `mf-unsloth-2026.11.12-lock-c09710a61d0d`. Unsloth and unsloth-zoo 2026.11.12, torch 2.14.1+cu130, transformers 5.17.0, TRL 1.15.0, PEFT 0.22.0, bitsandbytes 0.50.2, datasets 4.8.5, accelerate 1.16.0, triton 3.8.0, xformers 0.0.36. uv-managed CPython 3.12.16. | [environment.json](evidence/mf-003a/environment.json) |
| Model revision | `unsloth/Llama-3.2-1B-Instruct-bnb-4bit` at `fcecd050a91025151bbf518e41a5577c356efdce`, for both the model and the tokenizer. The chat template SHA-256 is `5816fce1…6223a4`, and it is identical after Unsloth saves and reloads the adapter. | [recipe](../../runtimes/unsloth/recipes/llama-3.2-1b-instruct-qlora.json) |
| Supervised tokens | The template renders each prefix consistently for all 112 rows, and every supervised span decodes back to exactly its assistant text. There is a single BOS and no truncation. 2,771 of 12,459 training tokens are supervised (22%). Assistant text, tool calls, and `<\|eot_id\|>` receive loss. System, user, tool instructions, and tool results (`ipython`) do not. | [supervised-tokens.md](evidence/mf-003a/supervised-tokens.md), [inspect.json](evidence/mf-003a/inspect.json) |
| Settings reach the runtime | The live `TrainingArguments`, PEFT config, and model were read back and compared with the resolved config. There were no mismatches: max_steps 30, learning rate 2e-4, batch 4 × accumulation 2, warmup 3, r 16, alpha 16, dropout 0, 4-bit, sequence length 2,048, seed 3407, eval and save every 10 steps, keep 3, bf16, all 7 projection modules. 11.27M of 1.25B parameters are trainable (0.90%). | [run_a-applied-settings.json](evidence/mf-003a/run_a-applied-settings.json) |
| Finite loss | Run A: loss went from 1.373 at step 1 to 0.00027 at step 30, all finite. Eval loss on the separate validation version was 0.0128, then 0.00068, then 0.00053 at steps 10, 20, and 30. Training took 27.8 s. The task is a toy format task, so the low loss shows the pipeline works, not model quality. | [run_a-summary.json](evidence/mf-003a/run_a-summary.json), [run_a-metrics.jsonl](evidence/mf-003a/run_a-metrics.jsonl) |
| Peak VRAM | Spike rows of at most 251 tokens at batch 4: 1,290 MiB allocated and 1,344 MiB reserved. Probe at full length, batch 4, 3 steps: 1,024 tokens used 1,730/1,848 MiB, and 2,048 tokens used 2,282/2,500 MiB (allocated/reserved). | [memory-probe.json](evidence/mf-003a/memory-probe.json) |
| Save and reload | A fresh process loaded the base at the pinned revision and attached the saved adapter. It generated greedily on 12 held-out rows. With the adapter: 12/12 exact matches. Same weights with the adapter disabled: 2/12. | [reload.json](evidence/mf-003a/reload.json) |
| Checkpoint resume | Run B, in a fresh process, resumed `run_a/checkpoint-20` and logged steps 21–30. Its losses were identical to run A at every compared step, and the final adapter is bitwise identical to run A's. | [resume-comparison.json](evidence/mf-003a/resume-comparison.json) |
| Contract manifests | Real checkpoints 10, 20, and 30 validate as resumable `CheckpointManifest`s, and `can_resume` returns true for each. The real adapter validates as a `ModelArtifactManifest`, with reload verification, bf16 precision, eval loss, and a matching runtime. | [manifests.json](evidence/mf-003a/manifests.json), [model-artifact.manifest.json](evidence/mf-003a/model-artifact.manifest.json) |

## Findings for MF-006b and later tasks

1. **Pin the base revision on every load.** PEFT writes `base_model_name_or_path`, but `revision: null` to `adapter_config.json`. Loading from the adapter folder alone gets whatever the repository's main branch points to. Always load the base at `recipe.base_model.revision`, then attach the adapter.
2. **Pass template arguments explicitly.** Llama 3.x templates insert today's date unless `date_string` is passed. The spike passes a fixed `date_string`, which keeps masks and checksums stable. Recipes need a place for template arguments. Resolved by [MF-002d](mf-002c-training-contracts.md#chat-template-arguments): recipe version 2 records the same `date_string` in `chat_template_kwargs`, and the spike reads it from there. The evidence above was recorded with version 1 and is unchanged. A CPU test checks that version 2 differs only in its status, version, and these arguments, and that the arguments match [inspect.json](evidence/mf-003a/inspect.json). The GPU checks are in [MF-002d follow-up](#mf-002d-follow-up).
3. **Build masks from rendered prefixes, not from header markers.** Masking by user and assistant markers would leave tool results (`ipython`) supervised. The spike's prefix-render method is template-agnostic and checks itself. Reuse `encode_row` in the worker.
4. **Tool results are JSON-encoded twice.** The template applies `tojson` to string tool content, so results render as `"{\"status\": …}"`. The model trains and serves the same way, so this is consistent, but MF-006b should decide whether to pass parsed objects.
5. **Worker prerequisites.** Triton needs a C compiler and `Python.h` at runtime. The runtime uses uv-managed CPython for the headers, so only `build-essential` is a system prerequisite. Both first attempts failed at step 0 without these. Their logs are kept as `failed-run_a-*.log`.
6. **xformers doesn't load with torch 2.14.1+cu130**, so Unsloth falls back to PyTorch SDPA attention. Training works, but xformers is dead weight in this lock. Revisit when bumping the runtime.
7. **There is headroom.** At 2,048 tokens and batch 4, the peak was under 2.5 GB of 8 GB. The recipe limit can likely rise, but only after it is measured.

## Implementation handoff

Commit SHA and PR/diff: see the PR for `mf-003a-unsloth-spike`.

Changed behavior:
- New pinned runtime: `runtimes/unsloth/pyproject.toml` and `uv.lock`, Linux x86_64 only, with uv-managed CPython.
- New spike script: `runtimes/unsloth/mf003a_spike.py`.
- Deterministic fixtures and MF-002a dataset manifests: `runtimes/unsloth/fixtures/`.
- A verified recipe: `runtimes/unsloth/recipes/llama-3.2-1b-instruct-qlora.json`.
- GPU evidence: `docs/tasks/evidence/mf-003a/`, with home paths sanitized.
- CPU tests in `tests/test_unsloth_runtime.py`.
- Updated GPU section in `docs/development.md`.

Commands run and observed results:
- On the worker, inside `runtimes/unsloth`: `uv sync --locked`, then `environment`, `inspect`, `train`, `resume`, `reload`, `manifests`, and `probe`. All exited 0 after the prerequisites were installed. Results are in the table above.
- On the Mac: `uv run --locked python -m unittest discover -s tests` ran 58 tests, all OK.

Evidence/artifact locations: `docs/tasks/evidence/mf-003a/`. Weights and checkpoints stay on the worker under `~/mf-003a/src/runtimes/unsloth/out/`, about 60 MB for the adapter and 82 MB per checkpoint. They are not committed.

Checks not run and why:
- Training through the actual worker and job ledger, and restart or reconciliation: those belong to MF-006b.
- A second model architecture or template family.
- Multi-GPU or per-rank RNG state, since the host has one GPU.
- Native Windows. The worker target is Linux, here WSL2.
- Frontend checks: Node isn't installed on the Mac, and this change doesn't touch `apps/web`. CI runs them.
- The committed recipe says `verified`. The evidence run used the identical recipe while it was still `unverified` (with acknowledgement). Only the status field differs, and a test checks that.

Open issues and next action:
- Codex reviews this PR.
- MF-006b builds the worker on this runtime, adopting findings 1–4.

## MF-002d follow-up

MF-002d changed how the spike renders prompts, resumes checkpoints, and reloads adapters:
- **Saved run details:** each run saves its config, request, and runtime in its own folder before training starts. A later run can't change which config an earlier run's checkpoints belong to. MF-003a outputs have no per-run files. For those, the spike reads the shared `resolved-config.json`, which it no longer writes, and gets the runtime from the evidence.
- **Runtime for MF-003a outputs:** `reload` needs only the config. `resume` and `manifests` use the runtime in `manifests.json`, or in `environment.json` if `manifests` hasn't run yet. If neither file exists, they stop. Don't rerun `environment` before then. It replaces `environment.json`, which may then describe a later runtime. A different lockfile is still refused, because its hash is part of the runtime ID. Packages changed outside the lockfile might not be detected.
- **Resume check:** `resume` runs `can_resume` against the config and runtime saved by the original run. If they don't match, it stops before building the trainer. No run can write to an existing run folder, including a resumed run.
- **Version 1 date:** all rendering uses `template_arguments()`, which supplies the original date for the exact version 1 recipe.

### GPU checks for `2665fcc`

These checks ran on November 28, 2026, on the same GPU and locked runtime as MF-003a. They used a separate folder and a copy of the version 1 outputs. A checksum of every file in the original MF-003a output folder was the same before and after. The raw MF-002d outputs, including those from the second set of checks below, were not committed. They were deleted from the worker on November 29, 2026, after PR 33 merged. These tables are the remaining record. The original MF-003a outputs are still on the worker.

| Check | Result |
|---|---|
| Version 2 training | All 30 losses, all 3 evaluation losses, and the final adapter are identical to MF-003a run A. The adapter is bitwise identical. No settings mismatches. |
| Version 2 resume from step 20 | Losses for steps 21–30 and the final adapter are identical to the new run A and to MF-003a run B. |
| Version 2 reload and manifests | 12/12 exact matches with the adapter and 2/12 without it. The prompt hash, output hash, and saved examples match MF-003a. All manifests validate, and `can_resume` is true for all three checkpoints. |
| Version 1 checkpoint with the version 2 recipe | Refused with exit code 1. `run_b` wasn't created, and no output files changed. |
| Version 1 resume | The config fingerprint is unchanged, and prompts use `26 Jul 2024`. Losses for steps 21–30 and the final adapter are identical to MF-003a. |
| Version 1 reload and manifests | The prompt hash, output hash, and saved examples match MF-003a. The three checkpoint manifests are also identical. |
| Without the version 1 date | The saved empty arguments produce `28 Nov 2026`, and the prompt hash doesn't match MF-003a. |

`resume-comparison.json` leaves out step 30 because the final metrics row for that step replaces the row with its loss. Step 30 was compared directly from the metrics files.

### GPU checks after the second review

The second review found that MF-003a outputs couldn't be reloaded before `manifests.json` existed, and that template arguments could still be edited. These checks ran on November 29, 2026, with both fixes, on the same GPU and locked runtime. They used a fresh copy of the version 1 outputs without any files written by `reload` or `manifests`, and `environment` wasn't rerun. The checksum of the original MF-003a output folder was unchanged. Version 2 training, resume, reload, and manifests were not rerun.

| Check | Result |
|---|---|
| Version 2 `inspect` | `inspect.json` and `supervised-tokens.md` are byte-identical to MF-003a. `recipe.json` is byte-identical to the one from the earlier version 2 run. |
| Version 1 checkpoint with the version 2 recipe | Refused with exit code 1. `run_b` wasn't created, and no output files changed. |
| Version 1 resume without `manifests.json` | The config fingerprint is unchanged, and prompts use `26 Jul 2024`. Losses for steps 21–30 and the final adapter are identical to MF-003a. |
| Version 1 reload without `manifests.json` | 12/12 exact matches with the adapter and 2/12 without it. The prompt hash, output hash, and saved examples match MF-003a. |
| First version 1 `manifests` run | The contents of `manifests.json` and the three checkpoint manifests match MF-003a, and `can_resume` is true for all three checkpoints. The artifact manifest validates. It differs only in its timestamps and the new empty `chat_template_kwargs` field. `config_sha256` is the same. |

### Not covered

Neither set of checks compares checkpoint files with previously saved checksums before resuming or runs the real worker. Both belong to MF-006b.
