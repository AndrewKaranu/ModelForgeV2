# Install activation contract (#69): validate, switch atomically, reconcile, prove on the GPU

Status: Review (design only)

Owner/tool: Claude Code
Reviewer: unassigned
Milestone: #69 compute install, after the restart design ([compute-install-restart-design.md](compute-install-restart-design.md))
Dependencies: `install_job_journal.py`, `install_runner.py`, `uv_install_process.py`, `release_bundle.py`, `sft_jobs.py` (`load_training_setup`), `sft_supervisor.py` (GPU lock), `job_ledger.py` (`claim_training`), `worker_preflight.py`, `process_lock.py`
Issue or PR: #69. Neither the issue text nor review #109 was read (Bash and network were unavailable). The statement that #109 proves only a synthetic exit is taken from the requester and is consistent with the tests read below.
Base commit: `e809ce4`
Branch and absolute worktree path: `compute-install-activation-contract`, `/Users/andrewkamami/.hermes/cache/scratch/mf008a.5ya3yVfK/compute-install-activation-contract`
Write scope: this file only. No production code, no install, no browser Apply, no GPU or PC session, no `git` or `gh` write, no commit. Nothing was run; every claim below is from reading source or is marked as unverified.

## Outcome

One reviewable contract for the step after a successful install job: how a built environment becomes the runtime the controller trains with, without ever leaving the controller without a working runtime, and what exact evidence is required before anyone says "this GPU can train with it".

## What the code says today (read, not run)

1. **Install `succeeded` means almost nothing about the environment.** `_settle` maps `exited(0)` to `SUCCEEDED` (`install_runner.py`). `installed_environment` returns `plan.venv` as data only. All install tests, including the paired harness `tests/test_install_supervised.py`, use a `/bin/sh` script as uv (`exit 0`, `exit 3`, `sleep 60`) and a synthetic wheel. So the whole chain proves: the orchestrator reacts correctly to an exit code. It does not prove that `uv sync` ever created a venv, that torch imports, or that any CUDA call works. **Activation must derive nothing from the install except eligibility, and must re-establish every fact itself.**
2. **After a controller restart a running install is `unknown` for good** (`UvInstallProcessRunner._after_restart`). The supervisor in the restart design is not implemented (no `install_supervisor.py`). Consequence: a job that was running across a restart can never become `succeeded`, so it can never be activated. That is safe, and activation must not try to work around it.
3. **The per-job layout already gives the right isolation.** Each install builds under `runs/<job_id>/` (`bundle`, `venv`, `uv-cache`, `uv-python`, `home`) and the plan is confined to that root (`_plan_confined`). Nothing writes to the active runtime. That is the foundation for "not in place": the live runtime is never the target of `uv sync`. Today's developer flow (`cd runtimes/unsloth && uv sync --locked`) is in place and is the failure mode this design removes.
4. **The controller does not follow a pointer; it loads a folder once.** `local_app` reads `MODELFORGE_SFT_RUNTIME`, `load_training_setup` returns a fixed `TrainingSetup` (command string with `<dir>/.venv/bin/python`, recipes), and `LocalAttemptHost` and `SftCoordinator` keep it for the controller's life. A switch is therefore inert until the next controller start, **unless** the configured path itself goes through the switched pointer, in which case the next launch silently picks up the new interpreter while the in-memory recipes are the old ones. This design forbids that (see Pointer).
5. **Shared admission has two layers and neither is held for the controller's life.**
   - Cross-process, cross-data-directory: `gpu-0.lock` (`gpu_lock_path()`, one per user). `SftCoordinator` takes it non-blocking in the worker's `_run` and reports `gpu_busy` if held; the compute **Test GPU** route takes it non-blocking and holds it until the script's process group is gone (`docs/development.md`).
   - Per data directory: `JobLedger.claim_training` refuses to claim while any attempt has `launched_at IS NOT NULL AND released_at IS NULL` or any `sft`/`eval` run is `validating`, `running` or `finalizing`. It already takes `include_sft` and `include_eval` switches, which `SftCoordinator` sets from what is available.
   - The data directory is owned by one controller through `coordinator_lock` (`run-coordinator.lock`).
6. **The bundle does not carry a complete training runtime.** `BUNDLE_FILES` is `pyproject.toml`, `uv.lock`, `.python-version` plus one wheel, and `hatch` packages only `packages/modelforge`. `load_training_setup` needs `<dir>/sft_stage.py`, `<dir>/uv.lock`, `<dir>/recipes/*.json` and `<dir>/.venv/bin/python` (and optionally `eval_stage.py`). The install venv is `runs/<id>/venv`, not `.venv`, and contains none of the stage files or recipes. Also `check_runtime` hashes `<dir>/uv.lock` into the runtime ID that recipes pin, and `derive_release_lock` rewrites the lock (the wheel is named by path and hash), so the bundle's lock bytes differ from `runtimes/unsloth/uv.lock`. **A succeeded install is not yet something `load_training_setup` can load, and its runtime ID would not equal the recipes' pinned ID.** See Blocking decision B1.

## Blocking decision before implementation

**B1. What is "the runtime" that activation switches?** Two options; recommend the first.
- **(a) Extend the bundle** (owner: the release-bundle task; raise first per AGENTS) so `sft_stage.py`, `eval_stage.py`, `recipes/` and the original runtime `uv.lock` are digest-bound manifest members. Activation then assembles `releases/<activation_id>/` from the verified bundle bytes (copies, not links to a checkout) plus `.venv` pointing at `runs/<job_id>/venv`. Runtime ID and the trainer hash come from verified bytes. Cost: a bundle schema change.
- (b) Keep the stage files and recipes in the ModelForge checkout and switch only the interpreter. Cheaper, but the trainer hash and recipe IDs then come from a tree the bundle did not verify, and the runtime ID uses a lock the venv was not installed from. The "activated runtime" would be a mix nobody verified as a unit.

Decision for the implementation track: choose (a), a digest-bound complete runtime, and restart-to-apply. Do not hot-swap a controller's interpreter or source tree. Continue with isolated fixtures first; the bundle schema change, production integration and both GPU checks remain separate deliverables.

## Design

### 1. Separate record, separate states

Activation has its own durable record, never a state added to the install journal (the install journal is identity only and deliberately has no apply path). Layout under the install root, private (0700 folders, 0600 files, `O_NOFOLLOW`), same idioms as `install_job_journal.py` and `install_runner.py`:

- `activation/activation.lock` (exclusive `flock`, serialises all activation work in this root).
- `activation/<activation_id>.json`: `activation_id` (client-generated 32 hex, as for installs), `job_id`, `plan_hash`, `bundle_digest`, `venv_fingerprint`, `state`, `revision`. Bound at creation; the same ID with different values is refused; replay returns the record and does nothing.
- `activation/<activation_id>.intent`: written and fsynced **before** the pointer rename. Holds `{from_target, to_target, nonce, tmp_name}`.
- `activation/<activation_id>.events`: append-only evidence (states, check names, exit codes, durations; never argv, env, paths or output).
- `active` (symlink, relative target) and `previous` (symlink to the prior target, for rollback and display).

States: `pending → validating → validated → smoking → smoked → switching → active`, with terminals `failed(reason)`, `rolled_back`, and `unknown` (reconcile can't tell; a human resolves). Each transition names the exact activation ID, like the install journal. An activation is **at most once**: a failed or interrupted one is never resumed or re-run; the user starts a new activation ID.

Eligibility (all required, checked inside the lock): journal state is `succeeded` for exactly this job ID; its recorded `plan_hash` and `bundle_digest` equal the ones the activation names and the orchestrator's trusted bundle digest; `runs/<job_id>` is a real directory at its resolved path owned by this user with no group/other write; no other activation is non-terminal. Anything else raises `NotActivatable`-style refusal and writes nothing.

### 2. Targeted environment validation (before anything can switch)

Runs against the **candidate path only**, never the active runtime, and never writes outside `activation/` and a scratch folder it owns. It needs no GPU and no gpu lock, so it can fail fast before the GPU is touched.

Parent-side checks (no code from the candidate runs):
- `venv/pyvenv.cfg` exists; `venv/bin/python` resolves (as a link chain) to a regular executable **inside `runs/<job_id>`** (uv-managed Python under `uv-python`). A link leaving the job root fails.
- No file or folder under the job root is group/other writable. No symlink under `venv` points outside the job root, except the documented Python link inside `uv-python` (check by resolved prefix, report count).

Candidate-side checks, in one subprocess: `<venv>/bin/python -I -P <fixed checker>`, fixed environment (same discipline as the install runner: nothing inherited, `HF_HUB_OFFLINE=1`, `PATH=/usr/bin:/bin`, own process group and session, no stdin, no shell, output captured through a bounded pipe, time limit with group kill). The checker is a file from this repository's verified tree, not from the candidate. It does **not** import torch.
1. `sys.version_info[:2] == (3, 12)`, `platform.machine() == "x86_64"`, `sys.platform == "linux"`, `sys.prefix` equals the venv path as launched and `sys.executable` is under it.
2. Package set equals the bundle lock exactly: read distributions with `importlib.metadata`, compare name and version with the staged `uv.lock` (build suffix such as `+cu130` allowed, as `_unlocked_packages` already does). Missing, extra or different versions all fail, and every difference is listed. Wheel-installed `modelforge`: the distribution's recorded wheel hash (`direct_url.json`) must equal the manifest's wheel `sha256`; if the record is absent that is a failure, not a pass (open: whether uv writes it for path wheels; test first).
3. Every tracked package in `RUNTIME_PACKAGES` is present at the lock version. `modelforge` is importable from inside the venv (`importlib.util.find_spec`, no import of heavy modules).
4. Host-with-candidate: compiler works and `Python.h` exists for **the candidate's** interpreter (`sysconfig` include of the candidate, compile the same two probes `worker_preflight._compiler_issue` uses). Reuse the logic, not the controller's Python, because the docs say the controller's check does not cover the runtime's Python.
5. Venv fingerprint: sha256 over the sorted list of `(distribution, version, sha256 of its RECORD file)` plus `pyvenv.cfg` bytes. Stored in the activation record. **One-time deep check**: re-hash every file listed in each RECORD (this reads multiple GiB for torch; its measured cost is an acceptance number, not an assumption). The cheap fingerprint is recomputed at switch time; the deep check is not.

What this does not show: that CUDA works, that the files on disk are still the ones RECORD hashed after the deep check, or that the model loads. Those are the GPU proof and the restricted-write rule below.

TOCTOU: after a job is `succeeded` nothing is supposed to write to its root. The design does not trust that: at validation start, the job root's tree is made read-only for this user (`chmod a-w`, recorded) and the cheap fingerprint is recomputed under the activation lock immediately before the pointer rename. A mismatch fails the activation (`candidate_changed`) and leaves the pointer alone.

### 3. Preserving the current runtime on every failure

- The only operation that touches the live pointer is one `rename(2)` of a freshly created symlink over `active`. Every earlier step writes only under `activation/`, a scratch folder, or the candidate's own job root.
- The activation never writes to, chmods, moves or deletes the current target, `.venv`, or any previous release. It deletes nothing at all. Cleaning old releases is a separate, explicit task with its own retention rule: never remove the target of `active` or `previous`, nor any release a launched-and-unreleased attempt used.
- If validation, smoke, eligibility, admission or the pre-switch fingerprint check fails, `active` is byte-for-byte what it was: same target string, same symlink inode, and the previous release's tree hash is unchanged. Tests assert exactly that.
- Rollback is a compare-and-swap: after switching, rollback is only done if `active` is still the symlink this activation created (same inode and nonce in the intent). If someone else changed it, record `unknown` and stop; never overwrite a pointer this activation does not own.

### 4. Atomic, not in-place, activation

1. Build `releases/<activation_id>/` completely (B1). Verify it. Fsync files and the folder.
2. Create `.active.tmp.<activation_id>` as a symlink to `releases/<activation_id>` (relative), fsync the directory.
3. Write and fsync the intent (`from_target`, `to_target`, nonce).
4. `os.replace(tmp, active)`; fsync the directory. A reader doing `readlink`/`open` sees either the old or the new target, never a missing or half-written one. Same directory, so no cross-device rename.
5. Re-point `previous` to `from_target` the same way (create tmp, `replace`).
6. Post-switch check (cheap, no GPU work): resolve `active`, run `load_training_setup` on it, run the candidate's `python -V` through the exact path the controller will use, recompute the cheap fingerprint. Pass: record `active`. Fail: compare-and-swap rollback, record `rolled_back` with the reason.

Why a symlink and not a copy or `mv` of the venv: venvs embed absolute paths (shebangs, `pyvenv.cfg`), so they cannot be moved; the release folder only references the venv where uv built it.

**Effect is at the next controller start, by design.** The controller must resolve `active` once at startup and pin the resolved release path in `TrainingSetup.command` (not the `active` string). A switch then cannot change which interpreter a running controller launches, so recipes and interpreter always come from the same release for the controller's life. Hot swap was rejected: it needs `SftCoordinator`/`LocalAttemptHost` to re-read setup per attempt, recipe advertising to change under running runs, and a quiesce protocol. A later "Apply and restart" is a separate task that stops the controller, waits for exit, and starts it again.

### 5. Shared admission

Activation is a GPU job for admission purposes.

Order, inside the activation lock, in the controller process that owns this data directory's `coordinator_lock`:
1. **Pause claims**: have `SftCoordinator` call `claim_training(include_sft=False, include_eval=False)` for the duration. Those switches already exist; the coordinator needs a pause flag that sets them (a production change for the implementation task; coordinate with the owner of `sft_jobs.py`).
2. `try_lock(gpu_lock_path())` **non-blocking**. Held by anything (training, eval, Test GPU, another controller on another data directory) means refuse with `gpu_busy` immediately and change nothing; never wait, never interrupt a run. (Same rule as the Test GPU route.)
3. Check this data directory's ledger with the same predicate `claim_training` uses as "busy" (any launched-unreleased attempt; any `sft`/`eval` run in `validating`, `running` or `finalizing`). Any hit: release the lock, refuse with `training_active`.
4. Hold `gpu-0.lock` through the smoke and the switch. The smoke child inherits the descriptor, so the lock stays held until its whole process group is gone, even if the controller dies (the idiom the Test GPU route uses). Release after the post-switch check.
5. Unpause claims in a `finally`. A controller crash discards the in-memory pause on restart and reconcile decides what state the pointer is in.

Residual race if pause were skipped: a run could claim and launch between step 3 and the GPU lock, and then fail preflight with the retryable `gpu_busy`. That does not corrupt anything, and there is a test that it only fails retryably, but the pause removes it.

Queued runs wait; none is dropped or failed by activation.

### 6. Reconcile after a crash

`recover()` for activations, called at controller startup before training starts. It launches nothing, runs no smoke and runs no validation. The pointer itself is the source of truth for what is active; the record only explains it.

| Found | Meaning | Result |
|---|---|---|
| State before `switching`, no intent | Never reached the switch | `failed(interrupted)`. Pointer untouched. Remove only `.active.tmp.<own id>`. |
| Intent, `active` resolves to `from_target` | Crash before the rename | `failed(not_switched)`. Nothing re-run. |
| Intent, `active` is the symlink with this nonce/inode, target = `to_target` | Crash after the rename | Run the cheap post-switch check under `try_lock(gpu-0.lock)`. Pass: `active`. Fail: compare-and-swap rollback, `rolled_back`. Lock busy: stay `switching`, retry on the next reconcile. |
| Intent, `active` resolves to neither, is dangling, is not a symlink, or its inode differs | Someone else changed it, or damage | `unknown`. Change nothing. Controller refuses to start training with a message to resolve it by hand (`load_training_setup` already raises when the folder is unusable). |
| Rollback was started and `previous` differs | Crash during rollback | `unknown`. Never guess. |
| Smoke subprocess still alive (gpu lock held) | Smoke outlived the controller | Stay in `smoking`; reconcile is read-only and re-checks later. The state never advances without the smoke result file. |
| Record or intent unreadable, wrong job or ID, truncated | Corrupt | `unknown`. |

Idempotence: running reconcile twice gives the same result and the same bytes in the records. A terminal activation is never reopened.

### 7. The exact GPU proof

Two tiers. Only tier A gates the switch. Tier B is the evidence required before anyone writes "trainer-compatible", and it is **not** performed by activation.

**Tier A: activation smoke (gating).** One fixed script, run with the **candidate's** Python by its release path (not through `active`): `python -I -P`, offline, fixed env, own session and process group, no stdin, hard limit **120 s** (to be confirmed by measurement; killing the group at the limit), holding the inherited `gpu-0.lock`. It writes one JSON result file with `write_new` and fsync; the parent trusts only that file plus the exit status, and only if the process group is empty. Pass only if **every** item holds:
1. `check_host`-equivalent for the candidate (compiler, `Python.h`, driver loads).
2. `import torch` succeeds from inside the venv (`torch.__file__` under the venv); `torch.version.cuda` is not `None`; `driver_cuda_version() >= cuda_number(torch.version.cuda)`; `torch.cuda.is_available()`; `torch.cuda.device_count() >= 1`.
3. `check_runtime(torch, recipe, <release folder>)` returns **no issues for every recipe the release would advertise** and a `RuntimeFingerprint` for each, with `runtime_id == recipe.runtime_id` (this is what ties the release to the pinned recipes; B1 decides what the lock bytes are).
4. A real CUDA kernel round trip: the existing `_gpu_works` computation (`ones*2` sum equals 4) plus a **Triton kernel compile-and-run** (a tiny elementwise add, result compared on CPU). The MF-003a failures only showed up at the first compiled kernel, so a CUDA-only sum is not enough.
5. A **bitsandbytes 4-bit** matmul on the GPU (small `Linear4bit` forward, finite output, no NaN) and `import unsloth` completing without raising. No model download, no training, no network.
6. Precision decision: `bf16` or `fp16` as `check_runtime` chose, recorded.
7. After the group exits: the lock is still ours, no descendant remains, and GPU memory in use per `nvidia-smi` is back within a measured tolerance of the pre-smoke reading (proves nothing leaked into a surviving process; the tolerance is set from measurement).

Recorded in the activation evidence: the `RuntimeFingerprint` JSON per recipe, `venv_fingerprint`, GPU name, memory, driver version, duration, timestamps, candidate release ID. Not recorded: paths, environment, output.

What tier A shows: this interpreter, with these packages, on this GPU and driver, can compile and run a kernel, run a 4-bit op, and passes the same runtime check a worker will repeat. What it does **not** show, and the result must say so: model download, tokenization, training steps, loss behaviour, checkpoint save/resume, adapter export, numerical equality with any earlier runtime, or any change in behaviour. A passing tier A makes the state `active`, never "verified".

**Tier B: evidence before any compatibility claim (separate, approved GPU session).** Per AGENTS, run a real job through the **activated** runtime: the existing `docs/tasks/mf-008a-gpu-smoke.md` flow (pinned Llama 3.2 1B QLoRA recipe, 96/16/32/32 rows, 30 steps; previous record: about 4 min 18 s wall, 68 s training) started with `modelforge start` on the activated pointer. Require: the run's pinned `RuntimeFingerprint` equals tier A's for that recipe (`same_runtime`), preflight passes, training succeeds, `check_export` passes on the downloaded ZIP, and evaluations are `comparable`. Only then may a document say the runtime is GPU-verified. The UI should keep "Activated" and "GPU-verified" as separate badges, like today's "Configured" and "Not verified".

## Tests

All CPU tests use fixtures: a fake venv tree with a `bin/python` shell script that prints canned JSON, a synthetic bundle (as `test_release_bundle.py` builds), and a fake `uv`/GPU-lock holder. Linux-only tests skip on macOS with a stated reason, as the install tests do. New file names are proposals; none are created here.

Files: `tests/test_activation_journal.py` (record, states, replay), `tests/test_activation_validate.py` (static and candidate-side checks), `tests/test_activation_switch.py` (pointer, rollback, reconcile, admission), `tests/test_activation_gpu_smoke.py` (opt-in, needs `MODELFORGE_TEST_GPU_RUNTIME`, runs tier A only).

Layer 1: journal and eligibility
- J1 Same ID, same values: same record, no second run. J2 Same ID, other job/plan/bundle: refused. J3 Job `pending`, `running`, `failed`, `cancelled`, `unknown` (restart-while-running per the restart design): refused, no record written. J4 Job succeeded but `runs/<id>` missing, linked, group-writable or not user-owned: refused. J5 Second non-terminal activation: refused, serialised by the lock.

Layer 2: validation (fixture venvs; each case also asserts the pointer and previous release are unchanged)
- V1 wrong Python minor, V2 non-x86_64, V3 `bin/python` linking outside the job root, V4 missing tracked package, V5 extra package, V6 version mismatch (also `+cu130` accepted), V7 wheel hash mismatch or absent `direct_url`, V8 `sys.prefix` not the venv, V9 checker times out with a setsid descendant (group killed, nothing left), V10 checker prints oversized output (bounded), V11 candidate's `Python.h` missing, V12 candidate environment tries to read the network (offline flag asserted, no socket opened by the checker).
- V13 candidate mutated between validation and switch (fingerprint changes): `candidate_changed`, pointer untouched.

Layer 3: admission
- A1 `gpu-0.lock` held by another process: refused `gpu_busy` in under 100 ms (measured), lock holder undisturbed, nothing written but the failed record. A2 launched-unreleased attempt in the ledger: refused `training_active`, lock released. A3 run in `validating` (claimed, not launched): refused. A4 claim pause: with a queued run, `claim_training` is not called with either switch on during activation, and the run is claimed afterwards. A5 queued run is not failed or dropped. A6 two controllers on different data directories: the second refuses on the GPU lock. A7 resume of an in-flight attempt after a controller restart still uses the release it started with (its command path was pinned).

Layer 4: switch and rollback
- S1 Concurrent reader loop of at least 10,000 `readlink`/`open(.../bin/python)` calls while the switch runs: every read resolves to either the old or the new release; zero `ENOENT`/dangling results. S2 Forced `os.replace` failure (read-only directory, `ENOSPC` stub): pointer unchanged, `failed(switch_failed)`. S3 Post-switch check fails: compare-and-swap rollback, pointer equals the original target and `previous` is correct. S4 Rollback `replace` also fails: `unknown`, no further writes. S5 Pointer replaced by a third party after the switch: rollback refused, `unknown`. S6 Activating the already-active release: no-op and recorded, no smoke rerun. S7 No path in the activation ever calls delete on a release (assert by file-tree hash of all releases before and after, and by a stub that fails the test on `unlink` or `rmtree` of a release).

Layer 5: crash and reconcile (kill at each marked point with a stub that raises `os._exit`; then run `recover()` in a new object)
- C1 after record created, C2 after validation, C3 after smoke result written, C4 after intent before tmp symlink exists, C5 after tmp symlink before `replace`, C6 after `replace` before post-check, C7 after post-check before the record says `active`, C8 mid-rollback. Expected per the reconcile table: one of `failed`, `active`, `rolled_back`, `unknown`, as listed. Each case also asserts: recover launches nothing (spawn stub records zero calls), a second `recover()` changes no bytes, `active` always resolves to a complete release, and no temp symlink of another activation is touched.
- C9 smoke child alive with the lock held while the controller dies: `gpu-0.lock` stays held, state stays `smoking`, a new activation is refused `gpu_busy`, and after the child exits reconcile reports the result only if the result file is complete.

Layer 6: smoke contract (fixture runner)
- G1 Each tier A item failing alone (stubbed result): activation `failed(smoke_<item>)`, pointer unchanged. G2 Result file missing, truncated, or from another activation/venv fingerprint: fail closed. G3 Smoke exceeds the limit: group killed, lock held until the group is gone, then failed. G4 Result claims success but the process exit was nonzero or a descendant remains: fail. G5 Evidence JSON contains no path, environment value or raw output (grep the record for the fixture's sentinel strings). G6 Runtime fingerprint in the record is the same bytes that `RuntimeFingerprint.model_validate_json` accepts.

Layer 7: real, opt-in (not run here)
- R1 (Linux, `MODELFORGE_TEST_UV` and `MODELFORGE_TEST_PYTHON312` set, as `SyntheticUvProof`): real `uv sync` of the synthetic bundle, then layers 2 to 4 against the result. This is the first test that stands on a real uv-built venv; its absence is why install success proves only a synthetic exit.
- R2 (approved GPU session, tier A): on the RTX 3070 Ti WSL2 host with a real release, run tier A; save the evidence JSON.
- R3 (same session, tier B): as above.

## Measurable acceptance

The numbers are proposed budgets or pass/fail counts. Every time or size below is a thing to **measure** in R1 and R2 and then record; none was measured here.

| # | Criterion | Pass |
|---|---|---|
| 1 | Failure before the switch leaves the runtime intact | For every injection in V1 to V13, A1 to A3, G1 to G4: `readlink active` identical, symlink inode identical, previous release tree hash identical (0 differences in the run) |
| 2 | Switch is atomic to readers | S1: at least 10,000 reads, 0 dangling or missing, 100% old-or-new |
| 3 | Crash convergence | C1 to C9: each ends in exactly one of `failed`, `active`, `rolled_back`, `unknown` after one `recover()`; second `recover()` changes 0 bytes; 0 spawns during recover |
| 4 | No unowned overwrite | S5 and C8 end `unknown` with the third party's pointer unchanged |
| 5 | Admission never interrupts | A1 to A3: 0 signals sent to any process, 0 ledger writes to runs, refusal under 100 ms |
| 6 | No deletion | S7: all release trees hash-identical before and after in every test |
| 7 | At most once | Replay of any activation ID, in any state, performs 0 validations, 0 smokes, 0 renames |
| 8 | Validation budget | Static and candidate-side checks finish within the limit set from R1 (proposed 30 s excluding the deep RECORD check); the deep check's measured time and bytes read are recorded |
| 9 | Smoke budget and exit proof | Tier A completes within 120 s or is killed; at exit the process group is empty and the GPU memory reading is back within the measured tolerance; lock was held for the whole run (checked by a second `try_lock` probe inside the smoke window failing) |
| 10 | Claim accuracy | Activation evidence says "activated"; the string "verified", "compatible" or any numerical claim appears only in a record created by tier B |
| 11 | Install-success is not trusted | J3 and V-cases pass with a journal `succeeded` record whose venv is bogus: activation fails on validation, not on eligibility |
| 12 | Privacy | G5: no absolute path, environment value, credential or private example text in records, events or logs |

Verification commands (existing, from `docs/development.md`): `uv run --locked python -m unittest discover -s tests -v` for layers 1 to 6. Layer 7 uses the opt-in variables and, for R2 and R3, an approved GPU session with separate ports, data directory and GPU slot.

## Scope, boundaries and ownership

Allowed implementation paths (a later task): a new `packages/modelforge/runtime_activation.py` (journal, validation driver, pointer, reconcile), a fixed checker and smoke script for the candidate (placed outside the importable package path the candidate sees), and the tests above.
Shared files and owners: `release_bundle.py` and its manifest schema (release-bundle task; needed for B1(a)); `sft_jobs.py` and `job_ledger.py` (training owner; claim pause, startup pointer resolution); `install_job_journal.py` and `install_runner.py` stay unchanged.
Non-goals: a route, a browser Apply, hot swap, deleting or garbage-collecting releases, installing system packages, changing the driver, running the GPU, claiming trainer or numerical compatibility, multi-GPU, remote workers.
Runtime allocation for the later work: its own install root and data directory per worktree, its own ports, GPU slot coordinated through `gpu-0.lock` and the session owner.

## Remaining uncertainty and next action

- **Not read:** issue #69 and review #109 (no network). #106's diff was not read; I only read the files at `e809ce4`.
- **Not verified (reading only):** that uv writes `direct_url.json` with the wheel hash for path wheels; that a `.venv` symlink to the real venv gives the right `sys.prefix`; that `os.replace` of a symlink over a symlink behaves as assumed on the target filesystems (expected on ext4 in WSL2, to test on the real host, not on `/mnt/c`); the deep-check and smoke durations; that `import unsloth` and a Triton/bitsandbytes probe pass on the 3070 Ti host.
- **Known gap that blocks building:** B1 (the bundle is not a loadable runtime and its lock bytes differ from the recipes' runtime ID).
- **Known limit that survives this design:** no supervisor exists yet, so a restarted controller leaves a running install `unknown` and it can never be activated. That is the safe side.
- **Next action:** reviewer decides B1 and the restart-to-apply model. Then one implementation task for `runtime_activation.py` and layers 1 to 6, one for the claim pause in `sft_jobs.py`, and an approved GPU session for tier A (R2) and tier B (R3).

## Reusable implementation prompt

Read AGENTS.md and this document. Confirm your worktree, base commit and write scope. Wait for B1 to be decided. Implement layers 1 to 6 with fixtures first, with no route and no UI, then stop. Do not run the GPU, install anything or claim compatibility without an approved session. End with the implementation handoff from the task template, separating verified results from assumptions.
