# Develop and verify ModelForge locally

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and the [Node.js](https://nodejs.org/en/download) release specified in `.node-version`. The Python version is specified in `.python-version`. Run these commands from the repository root unless a command specifies a different path.

```sh
uv python install
uv sync --locked
npm --prefix apps/web ci
```

Start the API and web app in separate terminals.

```sh
uv run --locked uvicorn modelforge.api:local_app --factory --host 127.0.0.1 --port 8000
```

```sh
npm --prefix apps/web run dev
```

Open `http://127.0.0.1:5173`. The page shows **Local controller connected** after the health request succeeds. The dev proxy targets port `8000`. To run a second worktree, start its API with `--port 8001` and run its frontend with `MODELFORGE_API_ORIGIN=http://127.0.0.1:8001 npm --prefix apps/web run dev -- --port 5174` on macOS or Linux. In PowerShell, set `$env:MODELFORGE_API_ORIGIN` first.

The controller stores dataset metadata and artifacts under `~/.modelforge` by default. Set `MODELFORGE_DATA_DIR` to a private directory on a local filesystem with hard-link support to use a different location. Give concurrent worktrees separate data directories. [Live dataset import walkthrough](tasks/mf-007b-live-dataset-api.md)

To serve the built workbench and API from one process on macOS or Linux, build the frontend and pass its output path when starting the API.

```sh
npm --prefix apps/web run build
MODELFORGE_WEB_DIST=apps/web/dist uv run --locked uvicorn modelforge.api:local_app --factory --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. For PowerShell, set `$env:MODELFORGE_WEB_DIST = 'apps/web/dist'` before running the `uv run` command.

### Check and start with one command

`modelforge check` reports what is missing and how to fix it. `modelforge start` runs the same checks, then serves the built app and the API from one process in the foreground. Run them from the repository root after `uv sync --locked` and the build above.

```sh
uv run --locked modelforge check
uv run --locked modelforge start
```

`start` prints `Starting ModelForge` first. That only means the checks passed. When it has taken the data folder's lock and bound the port, it prints `ModelForge is ready`, and Uvicorn logs `Uvicorn running on`. Open `http://127.0.0.1:8000` after that. If the port is taken or another controller holds the data folder, it prints the error and `ModelForge did not start`, never `ready`, and exits with a nonzero code. Press Ctrl+C to stop. Both commands take the same options.

| Option | Default | Meaning |
| --- | --- | --- |
| `--port` | `8000` | Port on `127.0.0.1`. Give each worktree its own. |
| `--data-dir` | `MODELFORGE_DATA_DIR`, then `~/.modelforge` | Where datasets, runs and artifacts are stored. Give each worktree its own. |
| `--runtime` | `MODELFORGE_SFT_RUNTIME` | A training runtime folder such as `runtimes/unsloth`. Without one, only CPU test runs work. |

There's no `--host`. The controller always listens on `127.0.0.1`, because the [local request checks](architecture.md#local-request-checks) aren't authentication. To reach it from another machine, use [an SSH tunnel or WSL2 forwarding](#open-the-app-from-another-machine-or-port).

The controller and training are reported separately.

- **Controller:** the browser build (`apps/web/dist`, or `MODELFORGE_WEB_DIST`), a free port, a data folder you can write to, at least 1 GiB of free space, and, if you set `--runtime`, a complete runtime. `check` exits with 1 and `start` refuses to run if any of these fails. Each problem comes with its fix, and all are listed together.
- **Training:** whether this machine can train, and whether a runtime was chosen. A machine without an NVIDIA GPU still starts the controller, and CPU test runs work. `Training: not ready` lists what the host lacks, such as the platform, a C compiler, or the NVIDIA driver. `Training: host checks passed` doesn't prove the GPU works. The worker checks the GPU, the CUDA version and the model download when a run starts. Training doesn't change the exit code.

With `--runtime`, `check` also warns when less than 20 GiB is free where the data folder is stored, because training checkpoints and model files need about that much. The warning doesn't change the exit code. All sizes here use GiB (2^30 bytes).

`check` doesn't import torch, create folders, or open files in the data folder. It measures free space on the nearest folder that exists. It also can't tell whether another controller holds the data folder. If one does, `start` stops with the message that the folder is in use.

The `uvicorn` commands above still work, and they remain the way to run the API without a browser build.

To train, install the runtime as in the next section, then run `uv run --locked modelforge start --runtime runtimes/unsloth`.

### See what this machine can do in the browser

**Settings → Compute & Storage** (`#/settings/compute`) answers the same question as `check`'s training section, in the app. It shows whether CPU test runs work (they always do), where training stands, the first thing in the way, and one concrete next step. **Recheck** probes the machine again.

To enroll SSH workers from Settings, follow [SSH worker setup and troubleshooting](ssh-workers.md). It covers the worker allowlist, the independently obtained fingerprint, the fixed read-only checks, and the optional exact-attempt SSH training setup. The original browser enrollment notes remain in the [remote runner design](tasks/remote-runner-design.md#browser-enrollment-71).

The training state is the first of these that applies: `unsupported_platform`, `hardware_unavailable` (no NVIDIA driver), `host_incomplete` (no C compiler or Python headers, or a host check this version has no wording for), `runtime_missing` (no `--runtime`), then `configured`. Each check says where its fact comes from. Low free space is the next step only when none of those earlier problems applies. Otherwise the Storage section still reports it, but it doesn't hide the platform or hardware problem.

- **Checked on this machine just now:** the platform, whether the NVIDIA driver loads, and whether a C compiler builds a test file. These reuse `worker_preflight.check_host`. The build-tools check uses the Python that runs the controller, not the runtime's Python in `runtimes/unsloth`. The worker repeats the check with the runtime's Python when a run starts. A check this version can't explain gets its own "Other host checks" row, so it isn't blamed on the compiler.
- **Configured, not yet shown to work:** the controller was started with a runtime and recipes. Nothing has run on the GPU.
- **Checked when a run starts:** the GPU, the CUDA version, the model download, and the runtime's own Python and build tools. Only the worker's preflight can show these, so `configured` never means a GPU run works.

The inventory is read-only. It doesn't import torch, create folders, install anything, delete anything, or run the command it suggests. It doesn't suggest recreating or deleting the runtime's environment. Its only added reads are the fixed GPU list below, and the **Test GPU** button, which you click yourself.

- **The GPU list is detected, not verified.** On each probe, when the platform can train, a fixed `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits` runs read-only. It finds the tool on `PATH` or at `/usr/lib/wsl/lib/nvidia-smi` (WSL2), and runs in its own process group with an 8 second limit that kills everything it started. The page shows each GPU's model and VRAM, or says the tool wasn't found or couldn't be read. Names are reduced to printable ASCII. A listed GPU doesn't show that CUDA or training works.
- **Configured and verified are separate badges.** The runtime row says **Configured**. The "GPU, CUDA and model" row says **Not verified**, and stays that way after a passing GPU test, because only a run checks the model download and training.
- **Test GPU is a click, never automatic.** `POST /api/compute/gpu-test` runs one fixed script in the configured runtime's own Python (`python -I`, offline): it checks `torch.cuda.is_available()`, runs a 1024-element sum on CUDA and calls `torch.cuda.synchronize()`. It downloads no model and trains nothing. It's bounded like the probe (60 seconds, its own process group, killed with everything it started even after a normal exit, and a child that can't be collected blocks the next test).
- **It never takes the GPU from a run.** It first takes the GPU lock that training and evaluation use (`gpu-0.lock` under `XDG_STATE_HOME`), without waiting. If the lock is held, the result is `gpu_busy`, the script never starts, and nothing is interrupted. The lock is held until the script's group is gone, so a run can't start under a test.
- **Tests don't overlap.** A second request while one runs gets `409` with `code: gpu_test_running`, and the button is disabled. Every other outcome is a `200` with a `status` (`passed`, `cuda_unavailable`, `torch_missing`, `compute_failed`, `wrong_result`, `timed_out`, `gpu_busy`, `runtime_missing`, `unsupported_platform`, `could_not_run`), a fixed message, the device name when known, when it ran, and how long it took.
- **The evidence is scoped and short-lived.** The last result is kept in the controller's memory only, against the runtime's Python and the GPU list from the latest probe. A recheck that finds different GPUs hides it, and a restart forgets it. Both the local request checks and the rule for state-changing methods apply to the route, so another site can't start a test.

- **The probe is bounded.** `check_host` runs in a fixed child process (`python -I`) in its own process group. Each compiler run is limited to 8 seconds, and the whole probe to 20. At that limit the controller kills the child's whole group, so a wedged driver load or compiler, and anything it started, can't hang the controller. A child that can't be collected (for example, stuck in a driver call) stops new probes until the system lets go of it, so they can't pile up. The page then shows "The compute check couldn't run".
- **Waiting requests don't take shared threads.** Requests that arrive during a probe wait for the same one. The probe and the free-space read each run in their own short-lived thread, one at a time, never in the pool that other routes use. A free-space read that doesn't finish in 3 seconds is shown as unknown.
- **Rechecks are limited.** `GET /api/compute/inventory` returns the last probe, and probes once if there isn't one. `POST /api/compute/inventory/recheck` probes again, but not more than once every 5 seconds. A recheck that comes too soon gets `429` with `Retry-After`, `code: recheck_too_soon` and `retry_after_seconds`, and doesn't probe. The page keeps the last result, disables **Recheck** with a countdown ("Recheck in 3s"), and doesn't show an error. A failed recheck counts too, and a failed probe keeps the last good result, so reading can't get around the limit.
- **Local request checks cover both routes.** The [checks](architecture.md#local-request-checks) apply to every request, so both routes refuse a wrong `Host` or `Origin`. Only the recheck is also protected by the rule for state-changing methods, which refuses `Sec-Fetch-Site: cross-site` even without an `Origin`. A cross-site `GET` with no `Origin` isn't refused, because reads never are. The page can't read the answer, and it can only cause the first probe when none has run yet. The recheck is a `POST` because it starts work.

The response holds states, fixed text, relative commands and sizes. It leaves out absolute paths, environment values, credentials and any text a probe produced, so it can be pasted into a bug report.

#### Install plan (preview)

**Settings → Compute & Storage → Install plan (preview)** (`GET /api/compute/install-plan`) shows what installing the locked runtime would do on this machine. It is a preview only. It installs nothing, downloads nothing, runs no command and creates no folder, and this version has no route or button that applies it (`apply_available` is always `false`). To install, run the command shown yourself.

- **Already present, missing, blocked, not checked.** Each step says which. Steps for **you** are the OS and tools: a supported platform, the NVIDIA driver, a C compiler and Python headers, `uv`, the locked runtime files, and free space. Steps the **app** would manage are the locked Python 3.12, the runtime environment in `runtimes/unsloth/.venv`, and the package download cache. The driver and compiler can block training, and the page says they may not block every install. Commands for your own steps are fixed text that ModelForge never runs. `uv` is linked to its install guide, not installed.
- **Exact scope.** The app would write only `runtimes/unsloth/.venv`. uv may also write its own managed Python folder (only if it lacks Python 3.12) and its package cache, which uv shares with other projects. The plan lists what it never touches: your data folder, system packages, the driver, `uv.lock` (`--locked` never rewrites it), remote machines and base models.
- **Download size.** The runtime's `uv.lock` records every file's size. The plan sums the largest wheel per package that fits Python 3.12 on Linux x86_64 and shows it as a **Lockfile package estimate: about X GiB**. It is conservative for those packages but it isn't a total or a maximum: it leaves out the managed Python, anything built from source, base models and uv's cache. A package that isn't from a registry, has no recorded size, or has wheels where none is known to fit makes the whole figure **Unknown**. Python and the cache are always **Unknown** because the preview doesn't read uv's folders. If an environment folder exists, the download is also **Unknown**, because its packages aren't compared with the lock. Base models download when a run starts and aren't part of this plan.
- **A found environment is not a verified one.** If `.venv` has a Python, the plan says **Found, not verified**: it never says installed, current or up to date, because it doesn't run that Python or compare packages with the lock (`modelforge check --runtime` and the worker do). The version comes from `pyvenv.cfg` when it can be read and is otherwise unknown. The environment's platform is always unknown.
- **Driver and build tools.** A missing driver, compiler or Python headers can block training. They don't necessarily block every package install, and the plan doesn't claim either way.
- **A failed refresh clears the plan.** If the page can't reload the preview, it shows the failure and removes the older plan instead of leaving it beside a newer check.
- **No repair commands.** For a missing or unreadable runtime definition the plan only says to check your checkout. It doesn't suggest `git restore` or any command that could overwrite your changes.
- **What is read.** The compute inventory the controller already has, `runtimes/unsloth/uv.lock` and `pyproject.toml`, the environment's `pyvenv.cfg` (for the Python version) and whether `.venv/bin/python` exists, and whether `uv` is on `PATH`. It doesn't run `uv`, compare installed packages with the lock (`modelforge check --runtime` and the worker do that), or read `~/.modelforge`.
- **A different Python is blocked, not repaired.** If `.venv` uses another Python than the lock needs, the plan says so and blocks the app's steps. It never offers to delete or recreate it.
- **Nothing the browser sends matters.** The route takes no parameters and no body. The plan comes from the repository's own lock files. The same local request checks apply as for the inventory.

`modelforge.compute_install_plan` also holds an **installer foundation** that nothing uses yet: a fixed command (`uv sync --locked` in `runtimes/unsloth`), a `CommandRunner` that a caller must pass in (there is no default), and a `RecordingRunner` for tests. The module can't start a process, and a test checks that no route or other module calls `apply_plan`.

**Next step, not built:** an app-managed install that runs the runtime install from the browser. It needs its own review before anything is exposed: how the app asks for consent and shows progress, how a job runs `uv sync --locked` in `runtimes/unsloth` as a durable job that survives a browser refresh and can be cancelled, and how it reports a half-finished install. It also needs a real `CommandRunner` that is bounded like the GPU test (own process group, time limit, no shell, fixed environment), an apply route that takes only a plan ID or hash of the plan the user saw (never a command or path), and the Python and cache sizes from uv itself instead of "Unknown". Keep system packages (a driver or compiler) and administrator rights out of it. The page should keep showing the command for those, because ModelForge must not change system dependencies or escalate privileges.

#### Optional: enable the Linux managed runtime installer

Browser Apply is off by default. To use an independently pinned release with the normal Linux launcher, follow [Configure Linux Browser Apply](tasks/linux-runtime-apply.md). Installing, activating for a restart, and verifying GPU training are separate.

#### Start without training

`start` refuses to run if the runtime you name is missing or incomplete, instead of quietly starting without training. That includes a stale `MODELFORGE_SFT_RUNTIME` left in your shell or profile. To start with CPU test runs only, unset the variable for that command and don't pass `--runtime`.

```sh
env -u MODELFORGE_SFT_RUNTIME uv run --locked modelforge start
```

In PowerShell, run `Remove-Item Env:MODELFORGE_SFT_RUNTIME` first. In the same shell, `unset MODELFORGE_SFT_RUNTIME` works for the rest of the session. Passing `--runtime` overrides the variable.

#### Keep the controller in the foreground on WSL2

`modelforge start` doesn't detach. It runs until you press Ctrl+C or close its terminal, and it prints its logs there. Treat that terminal as the controller's lifetime.

- Start it in a WSL2 terminal and leave the terminal open. Don't add `&`, `nohup` or `disown`, or start it from a shortcut that exits. If WSL2 stops, the controller stops with it, and a training worker may stop too.
- Keep `--data-dir` in the Linux file system, such as `~/.modelforge`, not under `/mnt/c`. Dataset storage needs hard links and file locks, and `check` warns when the folder is on a Windows drive. The repository and the runtime's `.venv` should also be in the Linux file system.
- Open `http://localhost:8000` in a Windows browser. If it can't connect, see [WSL2 localhost forwarding](#open-the-app-from-another-machine-or-port) below. Don't change `--host` to make it work, because there isn't one.
- If `check` says the NVIDIA driver couldn't be loaded, install or repair the driver in Windows, not in WSL2.

### Train with Unsloth

Training needs Linux x86_64 with an NVIDIA GPU. On Windows, run the controller in WSL2. [The GPU sessions](tasks/mf-006b-unsloth-worker.md#pr-5-gpu-session-results-e8a82de) tested the runtime install, training, and recovery in WSL2, and opened the app from a Windows browser and through an SSH tunnel. They started the controller with the environment's Python instead of `uv run`.

1. Install the training runtime. It has its own environment, so this doesn't change the main one.

   ```sh
   (cd runtimes/unsloth && uv sync --locked)
   ```

2. Start the controller with the runtime's folder.

   ```sh
   MODELFORGE_SFT_RUNTIME=runtimes/unsloth uv run --locked uvicorn modelforge.api:local_app --factory --host 127.0.0.1 --port 8000
   ```

If the runtime isn't complete, the controller stops and says what to fix. Without this setting, the app works as usual, but training requests return `training_unavailable`. Preflight downloads the pinned model on the first run and tells you how to fix any worker problems. Keep the controller on loopback, because training output can include dataset text and local paths.

### Export a trained model for local inference

Open the completed run’s **Model** tab to download the adapter ZIP or build a deployment export. See [local deployment exports](tasks/local-deployment-exports.md) for merged Safetensors, GGUF and local Ollama setup.

### Open the app from another machine or port

The controller only accepts requests for `localhost`, `127.0.0.1`, or `[::1]`, on any port. In the browser, use one of those names, not a machine name or network address. Keep `--host 127.0.0.1`. The [local request checks](architecture.md#local-request-checks) aren't authentication, and they don't make it safe to listen on other network interfaces.

- **WSL2:** With localhost forwarding on, start the controller in WSL2 and open `http://localhost:8000` on Windows.
- **SSH tunnel:** Replace `user@host` with your SSH login for the machine running the controller. The local port can be different. For this example, open `http://localhost:9000`.

  ```sh
  ssh -N -L 9000:127.0.0.1:8000 user@host
  ```

- **Vite:** There are no allowed origins to configure. In `apps/web/vite.config.ts`, `changeOrigin: false` forwards the browser's `Host` so the controller can compare it with `Origin`. If Vite rewrites `Host`, saving from the app fails and the controller can't refuse names such as `evil.localhost`. `cors: false` turns off Vite's default, which lets pages on any loopback port read proxied responses. Keep both settings. They work with any frontend port and any `MODELFORGE_API_ORIGIN`. Also keep the middleware that stops other pages from [framing the app](architecture.md#framing-and-docs-pages). It covers the dev server and `vite preview`. A page on the Vite port must use its `/api` proxy, because the controller refuses its direct requests.

FastAPI's `/docs` and `/redoc` pages are off. Use `/openapi.json` on the controller's port, not the Vite port, to see the running API's schema. The app can't be opened in a frame, which some editors use for built-in previews. Open it in its own browser tab.

Command-line clients such as `curl` work without an `Origin` header. `invalid_host` means the address isn't one of the three allowed names. `cross_origin_request` means the request came from another site, port, or loopback name, or that a proxy changed `Host` or `Origin`.

### Upgrade to a version with dataset splits

Saving splits writes three dataset versions whose manifests have `schema_version` 2 and a `derivation` field. Imported versions still have `schema_version` 1, and their manifest bytes and checksums don't change. `contracts/fixtures/dataset-manifest-v1.golden.jsonl` pins them. Reads only work forward: this version reads both schemas, and earlier versions only read schema 1. Nothing is migrated. The SQLite schemas stay the same, existing manifests aren't rewritten, and there's no tool that converts between the two schemas.

Training runs on the controller by default, as do evaluation stages. Opt-in SSH supervised fine-tuning uses a pinned Linux worker only after independent operator approval of each specific attempt; the controller verifies the files it collects before offering an adapter download. The worker installs `modelforge` from the matching checkout. Stages get shard files and their checksums, not manifests, so only the controller reads `schema_version`. A CPU-only controller can use trusted recipe metadata without a local NVIDIA runtime. See [the optional SSH training setup](ssh-workers.md#step-5-enable-training-on-the-saved-worker-optional).

1. **Back up.** Stop the controller and wait for it to exit. Copy the whole data directory, `MODELFORGE_DATA_DIR` or `~/.modelforge`, including `datasets.sqlite3`, `runs.sqlite3`, and `objects`. The databases and objects only match each other when they're copied together.
2. **Upgrade.** Check out the new commit, run `uv sync --locked`, and start the controller on the same data directory. If you train, also run `uv sync --locked` in `runtimes/unsloth`. There's no migration step.
3. **Roll back.** Until someone saves a split, the data directory only has schema 1 manifests, and earlier versions read it as before. After a split is saved, running an earlier version on that directory isn't harmless. The dataset list fails with a server error when a page includes a split. Split versions and their rows can't be opened. Runs and evaluations that use a split can't be submitted, and attempts that were already queued fail and report the dataset as damaged, even though nothing is damaged. Parent versions still open. To roll back completely, stop the controller and restore the backup. This loses everything saved after the upgrade. There's no supported way to remove only the splits, so don't edit `datasets.sqlite3` by hand.
4. **Upgrade again.** Earlier versions never rewrite schema 2 manifests, so a version with splits reads the same directory again, including splits saved before the rollback.

## CPU verification

Run the same checks defined in the GitHub Actions workflow.

```sh
uv run --locked python -m unittest discover -s tests -v
npm --prefix apps/web run typecheck
npm --prefix apps/web test
npm --prefix apps/web run build
```

Run the browser tests after building the frontend. They cover dataset import, [run views](tasks/mf-007c-run-views.md), [experiments](tasks/mf-008a-experiment-web.md), the local request checks, and framing. The request and framing tests include the Vite proxy, `vite preview`, changed ports, pages on other ports, and DNS rebinding. The run tests restart the real controller during CPU test runs and during training with stand-in stages, so they don't need a GPU. They use temporary folders and their own ports, and never open `~/.modelforge`. GitHub Actions installs the Linux browser dependencies using `--with-deps`.

```sh
npm --prefix apps/web exec -- playwright-core install --only-shell chromium
npm --prefix apps/web run test:e2e
```

The workbench and CI can run on a machine without an NVIDIA GPU.

Use the [durable jobs API walkthrough](tasks/mf-006a-durable-jobs.md) to submit CPU test runs and inspect their events through the local controller.

### MF-008a adapter export

Open **Model** on a succeeded training run and select **Download adapter ZIP**. The readiness check can report missing files in the run view. The download request checks the published bytes, builds one temporary ZIP in the controller's data directory, and streams it to the browser with its size and SHA-256. The browser handles failures that occur after the readiness check.

From `runtimes/unsloth`, use the locked runtime and the exact base revision already in the local cache.

```sh
uv run --locked --offline python -m check_export /path/to/download.zip
```

The checker verifies the manifest and model file checksums, then compares the hashes of the regenerated verification prompt and output against the publication record. The archive includes dataset version references, resolved settings, runtime information, metrics, and verification hashes. It omits dataset rows, output labels, worker logs, and generated example text.

MF-008a export verification used CPU stand-ins for the ML libraries. GPU reload and numerical reproducibility remain unverified for this change.

## GPU training runtime

The Unsloth training runtime is a separate uv project in `runtimes/unsloth`, pinned by its own `uv.lock`. It is not part of the controller environment. It targets Linux x86_64 with an NVIDIA GPU. Andrew's Windows PC runs it under WSL2 Ubuntu 24.04. The [MF-003a spike](tasks/mf-003a-unsloth-spike.md) verified it on that host, with an RTX 3070 Ti, 8 GB, on driver 610.88.

The worker needs three things:
- an NVIDIA driver that supports the CUDA runtime in the lock. Torch 2.14.1 uses CUDA 13.0.
- a C compiler. Triton compiles a CUDA helper the first time a kernel runs. On Ubuntu, install it with `sudo apt-get install -y build-essential`.
- [uv](https://docs.astral.sh/uv/getting-started/installation/). The runtime uses uv-managed CPython, which ships the `Python.h` headers Triton also needs. System Python headers are not required.

After setting up the runtime as shown below, check the platform, compiler, Python headers, and NVIDIA driver. This needs neither torch nor a training run. Run it in `runtimes/unsloth`. It prints nothing if it finds no problems.

```sh
uv run --locked python -c "from modelforge.worker_preflight import check_host; [print(issue.code, issue.message) for issue in check_host()]"
```

Set up the runtime and run the spike from the repository root on the worker:

```sh
cd runtimes/unsloth
uv sync --locked
uv run --locked python mf003a_spike.py environment
uv run --locked python mf003a_spike.py inspect
uv run --locked python mf003a_spike.py train
uv run --locked python mf003a_spike.py resume
uv run --locked python mf003a_spike.py reload
uv run --locked python mf003a_spike.py manifests
```

Outputs go to `runtimes/unsloth/out`, which is ignored by Git. A run never overwrites an existing run directory. Changing `runtimes/unsloth/uv.lock` changes the runtime ID, and the CPU tests fail until the recipe in `runtimes/unsloth/recipes` is re-verified on a GPU and updated.

## Legacy Streamlit application

Use a separate Python environment for `requirements.txt` and `streamlit run app.py`. Keep secrets out of Git and use `.streamlit/secrets.toml.example` as the configuration reference.

### Try a Hugging Face model on this machine

On **Start a run**, open **Add a Hugging Face model**, paste a public model ID in
`owner/model` format, then add it. That step fetches metadata and tokenizer files only.
It writes an untested recipe and displays the exact commit and the CLI command
to verify it. An untested local recipe cannot start regular training or evaluation.
After verification, refresh the recipe list on that page.

To add and verify from the terminal in one command:

```sh
modelforge recipe setup owner/model --runtime runtimes/unsloth
```

Use `recipe add` to prepare a recipe without a GPU, `recipe list` to find its
ID, and `recipe verify LOCAL_RECIPE_ID` to test or retest it. These commands
accept the same `--runtime` and `--data-dir` as `modelforge start`, or
`MODELFORGE_SFT_RUNTIME` and `MODELFORGE_DATA_DIR`. Use the same settings
for both. A controller refreshes local recipe entries without a restart.

For a gated repo, accept the repo's terms on Hugging Face and authenticate via
`hf auth login`. Add `--use-hf-token` to the CLI command to opt into using
the existing Hugging Face token for that command only. Do not paste a token
into the browser, recipe, or terminal command. Regular runs use cached pinned
files; if you clear the cache, run verification again.

The smoke test downloads the pinned safetensors snapshot, trains for three
steps on a small synthetic dataset, saves an adapter, then loads the pinned
base and adapter in a separate process and checks non-empty generation with
finite logits. It takes the same worker GPU lock as other runs. A passing
recipe means that workflow ran on this machine with that GPU and runtime; it
does not establish model quality, arbitrary dataset support, or the maximum
usable context in GPU memory. A runtime lock or trainer-source change, machine move,
or a changed or unreadable NVIDIA inventory, driver, or device selection removes
the verified badge. Existing records without GPU inventory evidence need one new
smoke test. Starting a retest clears its old result, even if the new test fails.
A new evaluation of an existing local adapter can use current verified evidence
when its recipe behavior still matches; the saved adapter and its training
lineage do not change. A previously queued run with stale evidence must be
resubmitted after the smoke test.

Import currently covers native causal-language-model architectures with a
known LoRA target, a fast tokenizer, and standard safetensors weights.
Unknown architectures, remote Python, pickle weights, adapter-only
repositories, and unsupported quantization are refused. The configured
GPU may still be unable to load a large model. Unsupported chat templates
are refused rather than silently dropping or training on user/tool context.
When whole-conversation masking cannot safely locate replies, ModelForge
tries one example per assistant reply using the standalone inference
prompt. Every context token stays masked, and a token that crosses a
prompt/reply boundary causes a refusal. The original dataset split is
preserved. Structured tool scoring supports the existing Llama format
and local recipes whose pinned template emits recognized Qwen JSON blocks.

See the [isolated recipe acceptance runbook](tasks/local-recipe-acceptance.md) for
checking a cold download and evaluating a saved adapter across two reviewed locks.

### Use the dashboard from another device

Open **Compute & Storage → Access ModelForge over your tailnet**. For full control, use an SSH local forward over your existing trusted connection to the training host; the remote operator controls the same dashboard under a loopback browser origin. Leave ModelForge bound to loopback. This works on a private network without changing a Tailscale Serve configuration and doesn't require enrolling a worker.

For a phone-friendly, read-only HTTPS view, run `modelforge share --port 8000` from a second terminal on the training host (substitute its actual controller port). This intentionally separate viewer exposes only the eight recent run IDs (shortened), type, state and recent sampled optimizer step. No log, dataset, model, credentials, admin API, or artifacts are proxied. The page refreshes every ten seconds. Serve supplies identity; only the signed-in user who owns the untagged node can view it. Other users of the tailnet aren't automatically authorized. Your normal tailnet policy remains in effect. Same-host processes are already part of the local trust boundary.

The CLI checks Tailscale login, a working ModelForge runs API and an empty Serve configuration before opening a **foreground** private HTTPS Serve session on port 8443; do not edit Serve configuration concurrently. Stop it with Ctrl+C. It will not reset other shares, use Funnel, elevate, or change ACLs. If Serve requests approval for HTTPS, review it yourself; the app cannot approve it. On WSL with a Windows-only Tailscale daemon, run the helper on the Windows side with ModelForge installed and confirm the local controller is reachable there, or use the SSH path. Do not blindly proxy port 8000 with Serve: the base controller's Host/Origin protections are designed for loopback and it has no user login.

References: [Tailscale Serve](https://tailscale.com/docs/reference/tailscale-cli/serve), [identity headers](https://tailscale.com/docs/features/tailscale-serve).
