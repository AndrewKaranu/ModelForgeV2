# Gemma 3 1B text-only GPU trial (#28)

Opt-in scratch harness: `runtimes/unsloth/gemma3_trial.py --help`. The candidate remains outside the catalog. Start with a fresh private scratch directory and the locked Linux runtime. Stage the four regular files at revision `bfae90ad90f41a9be81bd68255d733bb80c97159`. The observed upstream LFS SHA-256 for `model.safetensors` was `e942612b4e35a71cea0de3e252f875bedec94670915a65522f64ee327cd7e263`; supply it to `stage-assets` with `--weights-sha256`. Do not train if the shared GPU is busy.

## Observed evidence

WSL RTX 3070 Ti, BF16, pinned Gemma 4-bit, 72 synthetic text-only training rows and 12 validation rows. Batch size 1, accumulation 4, sequence limit 256, 12 optimizer steps. No production catalog or runtime was changed.

- Offline preflight passed in 6.8 s. Hub 1.33.0 requires an explicit local-only lookup even when offline mode is set.
- Training passed in 192.9 s. Loss was finite, final train loss 0.0273001, final held-out validation loss 0.0181050, and 2,317 supervised tokens were reported. Checkpoint manifests were verified at steps 10 and 12. The opt-in resume path below was added later; this evidence did not exercise it.
- Peak Torch reserved memory was 1,156 MiB and GPU-wide usage rose 1,375 MiB over the sampled baseline. These figures cover this small fixture, not the candidate's maximum sequence length.
- Fresh-process adapter reload and generation passed in 46.4 s. Adapter files were unchanged. Prompt hash `7858449b61409233d716dafb95e682779ed2c011d668874bf834a1fd2fe2ebc5`; output hash `745b205cb1e959adab172e116e940f4e31761b85555b3a24a4fa7cd3575f317b`.

Unsloth represented the requested LoRA targets as a scoped expression, but all seven projections were attached in each of 26 layers. The trainer now compares actual default adapter attachment paths for this form and rejects missing or extra targets.

This is a smoke test, not a model-quality result. The scored comparison below verified evaluation but did not show an improvement. Checkpoint resume and the long-sequence memory test both passed on WSL. This harness does not change the selectable catalog.

## Scored held-out comparison

The opt-in `compare` command runs after `verify`. It pins the eight tool-free synthetic rows in `fixtures/gemma3-held-out-text.rows.jsonl` into the scratch folder, then runs the unchanged `eval_stage.py` twice: once against the exact pinned base with no adapter, and once independently reloading the adapter named by the published manifest. Both use the same greedy decode, 64-token reply limit, evaluation protocol hash, and strict `SCORER_VERSION` scoring contract. It writes `reports/eval-base.json`, `reports/eval-adapter.json`, and `reports/compare.json`, and never replaces them.

From `runtimes/unsloth`, after `verify` passed in the same scratch folder:

```sh
uv run --locked --offline python gemma3_trial.py compare \
  --scratch "$SCRATCH" --python .venv/bin/python --max-new-tokens 64
uv run --locked --offline python gemma3_trial.py report --scratch "$SCRATCH"
```

The command refuses to start if the adapter files, saved config/runtime, and manifest disagree; if any held-out row overlaps training or validation; or if an evaluation completes out of pinned order or with inconsistent token counts. A report that stops at the reply limit is scored incorrect, by the shared scorer.

Observed on WSL / RTX 3070 Ti: the pinned base scored **5/8** and the reloaded adapter **4/8** under the same greedy 64-token protocol. All eight cases were scored for both targets, with no failures or truncation. One case regressed (`gemma-heldout:6`), none improved, and the adapter files were unchanged. Protocol SHA-256: `e1508f2c3a1b076dc1a47c588288351a77881ac4294d032e55895d475af59774`.

This verifies the scoring path and that the pinned template rendered this suite, including its two system-turn cases. It does not establish general model quality or longer-sequence behavior. The GPU lock is acquired per stage, so keep the GPU otherwise idle for comparable runs. See the [quality follow-up](mf-003b-gemma3-quality-followup.md) for a non-extrapolated reading of this score and the expanded benchmark that must run before a catalog decision.

## Checkpoint resume (opt-in)

The `resume` command is a separate opt-in path for the existing 12-step run. It reads the passed `reports/train.json` and the verified `outbox/checkpoints/10.manifest.json`, requires the saved config and runtime to match, and checks every checkpoint file against the manifest. It copies that checkpoint and the same train/validation inputs into a fresh attempt folder, `attempts/gemma3-trial-2`, then runs preflight and training once. It writes `reports/resume-preflight.json`, `reports/resume-train.json`, and `reports/resume.json`. The checkpoint keeps its original attempt ID and checkpoint ID, while the resumed attempt has its own. The source attempt is digested before and after, and the report says so. The path refuses a missing, changed, or incompatible checkpoint before creating any output, and never writes to the original attempt.

It records the resumed steps only. It does not compare losses with the uninterrupted run and does not claim numerical equivalence.

From `runtimes/unsloth`, after a 12-step run (`prepare --max-steps 12 --batch-size 1 --max-seq-length 256`) has passed `train` with a checkpoint at step 10, on the same offline WSL / RTX 3070 Ti runtime:

```sh
uv run --locked --offline python gemma3_trial.py resume \
  --scratch "$SCRATCH" --python .venv/bin/python --checkpoint-step 10
uv run --locked --offline python gemma3_trial.py report --scratch "$SCRATCH"
```

The CPU stand-in checks in `tests/test_gemma3_trial_harness.py` cover copying and provenance, source-attempt immutability, refusal of a changed checkpoint, refusal of a non-resumable step, refusal of a changed worker runtime before training, fresh report names, and the CLI option. On WSL / RTX 3070 Ti, `checkpoint_gemma3-trial-1_10` resumed in `gemma3-trial-2`, ran steps 11 and 12, and left the source attempt unchanged. This verifies resume, not numerical equivalence.

## Long-sequence VRAM evidence (opt-in)

WSL / RTX 3070 Ti result: three batch-1 BF16 training steps completed in 87.6 seconds with finite loss. The pinned tokenizer measured 1,023–1,024 input tokens and 395–401 supervised tokens per row, with no truncation. PyTorch peak reserved memory was 1,276 MiB. GPU-wide sampling peaked at 2,341 MiB of 8,192 MiB, up from an 836 MiB baseline; one-second sampling may miss shorter spikes. The candidate remains outside the catalog.

`context` is a separate path for the remaining longer-sequence memory question. Use a fresh private scratch folder of its own, not the one used for `prepare`, `train`, `compare` or `resume`; the command refuses a scratch that already holds the ordinary smoke attempt. It writes only `context/`, `attempts/gemma3-context-1/`, and `reports/context-*.json` plus `reports/context.json`.

What it does:

- Generates deterministic synthetic text from a fixed word list and seed. The rows are checked against every fixture and the held-out suite and must have zero overlap.
- Runs `context_probe.py` in the locked runtime with `CUDA_VISIBLE_DEVICES` empty. The probe loads the pinned tokenizer from the staged snapshot, chooses the largest word prefix that fits, and records each row's rendered SHA-256, rendered characters, input tokens, supervised tokens, label count, `truncated: false`, and the tokenizer file pins.
- Refuses to continue unless every row is between 960 and 1,024 tokens and the shared `prepare_split` path reports no issues. Training therefore receives genuinely long rows, not short rows with a larger declared limit.
- Resolves a separate request with `max_steps=3`, `per_device_batch_size=1`, `gradient_accumulation_steps=1`, `max_seq_length=1024`, and no validation split.
- Runs the real preflight and train stages in `attempts/gemma3-context-1`, writing `reports/context-preflight.json`, `reports/context-train.json`, and a compact `reports/context.json`.

From `runtimes/unsloth`, with the already-installed locked runtime and the archived files, use a fresh scratch folder:

```sh
SCRATCH="$HOME/gemma3-context-$(date +%Y%m%dT%H%M%S)"
mkdir -m 700 "$SCRATCH"
uv run --locked --offline python gemma3_trial.py stage-assets \
  --scratch "$SCRATCH" --assets /absolute/path/to/pinned-assets \
  --weights-sha256 e942612b4e35a71cea0de3e252f875bedec94670915a65522f64ee327cd7e263
uv run --locked --offline python gemma3_trial.py context \
  --scratch "$SCRATCH" --python .venv/bin/python
```

Read `$SCRATCH/reports/context.json` for the compact result, `context-tokenize.json` for the per-row token evidence, and `context-train.json` for the stage's losses and VRAM samples. A passing run should show three training rows, a rendered token count in the 960–1,024 band, positive supervised tokens for every row, and no `too_long`, masking, or truncation issue.

This measures memory and sequence handling on one pinned 4-bit model and one seed. It does not show model quality, generalize to other sequence lengths, or promote the recipe. The GPU lock is still taken per preflight and train stage, so keep the GPU otherwise idle for comparable samples.
