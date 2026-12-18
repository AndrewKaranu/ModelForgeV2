# Local recipe acceptance on an isolated worker

A passing cached smoke test is not proof of a cold download or compatibility
after a runtime change. Check each separately. Do not point this exercise at a
normal workbench data directory, training runtime, or Hugging Face cache.

## Offline controller check

From the repository root:

```sh
uv run --locked python -m unittest discover -s tests -p test_local_recipe_provisioning.py -v
uv run --locked python -m unittest discover -s tests -p test_eval_jobs.py -v
```

The first suite drives the recipe CLI with a synthetic Hub and tokenizer. It
checks metadata-first provisioning, exact revisions, which requests get an
opted-in read token, cache-only worker reads, and safe refusals. It neither uses
credentials nor loads CUDA. The evaluation suite uses a durable scratch ledger
and CPU stages, including an old adapter evaluated with refreshed compatible
evidence while its training manifest stays unchanged.

## Cold public or approved gated smoke

Prepare a reviewed runtime checkout A with its own locked environment. Use a
scratch data directory, a new empty weights cache, and a loopback port not used
by normal work. Set aside enough space for the pinned weights. Stop if a normal
job needs the GPU; run this serially under the ordinary ModelForge GPU lock.
Do not change the host's GPU settings or a live installation.

```sh
scratch="$(mktemp -d "${TMPDIR:-/tmp}/modelforge-acceptance.XXXXXX")"
export MODELFORGE_DATA_DIR="$scratch/data"
export HF_HUB_CACHE="$scratch/hub"
export XDG_CACHE_HOME="$scratch/cache"
# Point the CLI at the approved scratch checkout's runtime, not the live runtime.
export MODELFORGE_SFT_RUNTIME="/absolute/path/to/checkout-A/runtimes/unsloth"

modelforge recipe setup OWNER/MODEL --revision FULL_COMMIT
modelforge recipe list
```

For the gated leg only, the operator must already have accepted the specific
repository's terms and authenticated an approved read account through the normal
local credential store. Add `--use-hf-token` to that one setup command. Do not
capture or share the token, its path, command environment, or raw provider
errors. A separate `HF_HUB_CACHE` keeps weights cold without requiring an
existing login to be copied into the scratch directory. Do not simulate
authorization by modifying the model's config or turning on remote Python.

Begin each independent public or gated leg with a new empty weights cache.
A single setup invocation must fetch the exact pinned metadata and weights, then
run the three-step train/save/reload/generate smoke. Record the checkpoint
commit, reviewed lock digest, GPU class, command exit, and verified status.
For an unavailable gate or missing login, record the refusal and confirm no
verified recipe was issued. A cache-only rerun is not cold-download evidence.

## Evaluate the same adapter across two reviewed locks

1. While using checkout A, start the scratch workbench with
   `modelforge start --port TEST_PORT`. Use disjoint synthetic training,
   validation and held-out data. Train a small **regular run** with the verified
   local recipe so the adapter is durably published; the CLI smoke by itself
   does not save a workbench run.
2. Record the succeeded run ID, original model artifact SHA-256, exact model
   and tokenizer commits, template digest, precision, quantization, and lock
   digest. Save the original manifest from the Run artifact API for comparison.
3. Wait until the run is no longer using the worker, then stop **only this
   scratch controller**. Switch to a separately reviewed checkout B with a
   genuinely different compatible lock and its own environment. Do not edit the
   lock just to change its hash, modify the old manifest, change the model pin,
   or copy older verification evidence.
4. Keep the same scratch data directory and weights cache. With checkout B's
   runtime selected, confirm the recipe is unverified, run
   `modelforge recipe verify LOCAL_RECIPE_ID`, then start checkout B's scratch
   controller on the same test port. Submit a **new** adapter evaluation of
   the original run against the held-out data. Do not retry an evaluation pinned
   to the old worker evidence.
5. Require successful generation on B; the evaluation report should show B's
   runtime evidence and refer to A's original artifact. Confirm the original
   manifest and artifact SHA-256 did not change. Record the comparison and
   stop the scratch controller. Keep credentials and dataset rows out of the
   acceptance log.

A model that advertises custom Python or uses an unqualified pre-quantization
format remains unsupported on this path. Use a published, natively supported
checkpoint only after independently qualifying its actual runtime and hardware.
