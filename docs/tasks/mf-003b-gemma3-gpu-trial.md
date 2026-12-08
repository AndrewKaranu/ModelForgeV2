# Gemma 3 1B text-only GPU trial (#28)

Opt-in scratch harness: `runtimes/unsloth/gemma3_trial.py --help`. The candidate remains outside the catalog. Start with a fresh private scratch directory and the locked Linux runtime. Stage the four regular files at revision `bfae90ad90f41a9be81bd68255d733bb80c97159`. The observed upstream LFS SHA-256 for `model.safetensors` was `e942612b4e35a71cea0de3e252f875bedec94670915a65522f64ee327cd7e263`; supply it to `stage-assets` with `--weights-sha256`. Do not train if the shared GPU is busy.

## Observed evidence

WSL RTX 3070 Ti, BF16, pinned Gemma 4-bit, 72 synthetic text-only training rows and 12 validation rows. Batch size 1, accumulation 4, sequence limit 256, 12 optimizer steps. No production catalog or runtime was changed.

- Offline preflight passed in 6.8 s. Hub 1.33.0 requires an explicit local-only lookup even when offline mode is set.
- Training passed in 192.9 s. Loss was finite, final train loss 0.0273001, final held-out validation loss 0.0181050, and 2,317 supervised tokens were reported. Checkpoint manifests were verified at steps 10 and 12; resume was not exercised.
- Peak Torch reserved memory was 1,156 MiB and GPU-wide usage rose 1,375 MiB over the sampled baseline. These figures cover this small fixture, not the candidate's maximum sequence length.
- Fresh-process adapter reload and generation passed in 46.4 s. Adapter files were unchanged. Prompt hash `7858449b61409233d716dafb95e682779ed2c011d668874bf834a1fd2fe2ebc5`; output hash `745b205cb1e959adab172e116e940f4e31761b85555b3a24a4fa7cd3575f317b`.

Unsloth represented the requested LoRA targets as a scoped expression, but all seven projections were attached in each of 26 layers. The trainer now compares actual default adapter attachment paths for this form and rejects missing or extra targets.

This is a smoke test, not a model-quality result. Scored evaluation against the exact base, checkpoint resume, and longer-sequence memory measurements remain open before catalog promotion.
