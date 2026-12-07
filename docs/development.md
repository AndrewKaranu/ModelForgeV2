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

Training and evaluation stages run on the controller's machine, as child processes of the controller. The training runtime installs `modelforge` from the same checkout. Stages get shard files and their checksums, not manifests, so only the controller reads `schema_version`. ModelForge has no separate remote workers. `local_attempt_host.py` only marks where they would connect.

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
