# Public benchmark canary (experimental, local only)

The initial canary only accepts the pinned Llama 3.2 1B 4-bit version-2 recipe and its original Unsloth lock. This CLI keeps public diagnostics separate from ModelForge’s private, domain-specific evaluation and blind review. It answers a narrower question: on a fixed public slice, can the same local model/runtime compare the base and published adapter without changing the test? It is not a leaderboard run, release gate, or substitute for a genuinely held-out domain test. No public benchmark row should be used to train, tune, select, or repeatedly iterate on the adapter.

## Frozen protocol

| Task | Exact input | Method |
| --- | --- | --- |
| ARC-Challenge | [AllenAI ARC, revision `210d026`](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453/ARC-Challenge), config `ARC-Challenge`, `test`, 1,172 Parquet rows, CC BY-SA 4.0 | Pinned HFLM conditional likelihood for every full answer continuation in original choice order. Reports `acc` and character-normalized `acc_norm` (`loglikelihood / len(choice)`). Never asks the model to generate a choice letter. |
| IFEval | [Google IFEval, revision `966cd89`](https://huggingface.co/datasets/google/IFEval/tree/966cd89545d6b6acfd7638bc708b98261ca58e84), 541 JSONL rows, Apache 2.0. The source split is labeled `train`, but here it is evaluation-only. | Pinned HFLM greedy generation, up to 1,280 new tokens, and pinned upstream strict/loose prompt/instruction scorers. Refuses to truncate or quietly lower the cap. |

Both are zero-shot, raw task prompts, no chat template or system message, batch size 1, and seeds 0. This is a deliberate diagnostic protocol; an instruct model’s chat-formatted score would be a different protocol. For each task, choose the 32 source IDs with the lowest SHA-256 over `modelforge-diagnostic-v1:<task>:<id>`, then preserve their original source positions and order. The immutable IDs and positions are checked at load time, along with full input checksum, row count, and uniqueness. The code contains the full SHA-256 values and records them in the report. Selection is independent of the model and its results; no claim is made that 32 cases represent all topics or instruction types.

The [pinned EleutherAI LM Evaluation Harness v0.4.13 commit](https://github.com/EleutherAI/lm-evaluation-harness/commit/ddd67220430a2470529f25fd5c05a576ca1057a0) supplies HFLM and the IFEval checker. The worker constructs only the two known request formats; it does not load operator-supplied task YAML. A future protocol change must have a new protocol ID and freeze its task inputs separately.

## Local setup and commands

1. Copy the two exact public inputs into a disposable evaluation workspace. Download paths are `ARC-Challenge/test-00000-of-00001.parquet` and `ifeval_input_data.jsonl`. The worker does not fetch or embed dataset contents.
2. Prepare a **separate** Python 3.12 environment on the supported Linux x86-64 NVIDIA/WSL2 worker. Keep all existing training packages at the versions in the adapter’s source `runtimes/unsloth/uv.lock`, including ModelForge. The ARC reader uses PyArrow from the pinned training lock. Add the pinned harness from its exact Git commit (non-editable VCS install so its distribution records the commit) with the Hugging Face and IFEval dependencies. Stage trusted NLTK `punkt_tab` data before the run; the worker refuses rather than let upstream download it on import. Do not change the working training environment to make the canary pass.
3. Cache the exact base and tokenizer revision locally, keep the published adapter ZIP, and set an outbound-network-denied environment where available. The worker acquires the shared local GPU lock before importing the model runtime, uses offline model loading, strips provider credentials, and refuses Python socket connections. This guard is not an OS sandbox or a substitute for using trusted installed code.

Use the interpreter from that separate environment and point at the exact local input paths:

```sh
CANARY_PYTHON=/path/to/canary-venv/bin/python
"$CANARY_PYTHON" -I -m modelforge.benchmark_canary check-inputs \
  --arc /data/arc.parquet --ifeval /data/ifeval.jsonl
"$CANARY_PYTHON" -I -m modelforge.benchmark_canary check-worker \
  --arc /data/arc.parquet --ifeval /data/ifeval.jsonl \
  --adapter /data/modelforge-adapter.zip --runtime-lock /checkout/runtimes/unsloth/uv.lock
"$CANARY_PYTHON" -I -m modelforge.benchmark_canary run \
  --arc /data/arc.parquet --ifeval /data/ifeval.jsonl \
  --adapter /data/modelforge-adapter.zip --runtime-lock /checkout/runtimes/unsloth/uv.lock \
  --output /data/new-diagnostic-subset-report.json
```

`check-inputs` needs no GPU and prints only pinned protocol facts/IDs/hashes, not source prompts. `check-worker` checks the hardware/locked runtime, pins, installed dependencies, tokenizer and context without model inference; its success does not guarantee an actual model run. `run` acquires the local GPU lock, loads the exact base twice with identical precision, tokenizer, backend and execution settings, and adds the saved adapter in only the second leg. It doesn't switch providers, backends, model architectures or adapters. The report records full task denominator, per-case likelihoods or instruction bits, both legs’ failures and unattempted rows, runtime and dependency versions, elapsed seconds and peak PyTorch VRAM (allocated memory, not total device use). It contains no generated text and does not merge scores across tasks. An incomplete task has no score or paired delta. If an inference or scoring failure stops a leg, completed rows remain visible and subsequent rows in that leg are marked unattempted. A preflight refusal or interrupt does not publish a result. The CLI checks the report directory before loading the worker, and publishes to a new path without overwriting. Python dependency banners are directed to stderr so the check JSON remains parseable. Ctrl+C exits without a partial report; this prototype does not resume or integrate into the controller’s jobs UI.

## Verified scope and limits

- Local CPU tests cover reproducible selection, checksum refusal, exact request types, the pinned commit gate, no-truncation refusal, matching legs and failed-case accounting. The fixture backend is not an inference or score validation.
- On one Linux/WSL2 NVIDIA RTX 3070 Ti worker, a separate environment with the locked training dependencies and pinned harness completed two paired runs of the frozen subset. Both runs scored all 32 ARC cases and all 32 IFEval prompts (49 instructions) in each leg, with no failures or unattempted cases. The repeated baseline matched per case. An already-held GPU lock prevented the model runtime from importing, and an interrupted run left no report and released the lock.
- Running the pinned upstream harness separately at the exact frozen source positions, with the same local base and adapter, tokenizer, and raw zero-shot prompts, matched every ARC choice log-likelihood exactly, along with all four IFEval metrics and every per-instruction outcome. Peak PyTorch allocation was approximately 1.1 GiB per leg on this worker. These checks cover the frozen subset and tested runtime only. Full splits, chat-formatted prompts, other models or hardware, and leaderboard equivalence are not verified. Keep the canary experimental.

## Public benchmark setup (workbench)

On the GPU machine, prepare the isolated environment, pinned inputs, base snapshot and NLTK resources described above. Install this version of ModelForge there as well as in the controller: the worker entry point is `python -I -m modelforge.benchmark_jobs`. The web app never installs Python packages, downloads models, or accepts arbitrary file paths, custom task definitions or remote execution. Start the normal launcher with these **operator-only**, absolute environment paths:

```sh
export MODELFORGE_BENCHMARK_PYTHON=/absolute/path/to/canary-venv/bin/python
export MODELFORGE_BENCHMARK_ARC=/absolute/path/to/test-00000-of-00001.parquet
export MODELFORGE_BENCHMARK_IFEVAL=/absolute/path/to/ifeval_input_data.jsonl
export MODELFORGE_BENCHMARK_LOCK=/absolute/path/to/runtimes/unsloth/uv.lock
```

In a successful training run, open the adapter artifact panel, expand **Public benchmarks: compare base and adapter**, select ARC-Challenge, IFEval, or both, and choose the frozen diagnostic subset or full pinned split. The full split is a separate protocol, not a validated leaderboard run. Even for single-task runs both pinned inputs must currently be staged. An unsupported recipe is refused before launch. The independent process uses the same per-user GPU lock as training; a busy GPU is a visible refusal, not a silent fallback. Watch scored counts across both legs, pause at the next case boundary, and reopen after a browser/controller restart. Resume checks the full measured protocol fingerprint before reusing scored cases; no cross-job baseline reuse. Download the complete report to inspect exact per-case scores, hashes and execution provenance. Infrastructure failures are not counted as wrong answers. Each distinct comparison retains a private local adapter copy, journal, and report under the data directory. Previously published accelerated-hardware results cover the two frozen 32-row subsets only. Full splits, pause/resume and new UI path require a fresh real GPU comparison.
