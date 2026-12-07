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

Run the browser tests after building the frontend. They cover dataset import, [run views](tasks/mf-007c-run-views.md), the local request checks, and framing. The request and framing tests include the Vite proxy, `vite preview`, changed ports, pages on other ports, and DNS rebinding. The run tests restart the real controller during CPU test runs and during training with stand-in stages, so they don't need a GPU. They use temporary folders and their own ports, and never open `~/.modelforge`. GitHub Actions installs the Linux browser dependencies using `--with-deps`.

```sh
npm --prefix apps/web exec -- playwright-core install --only-shell chromium
npm --prefix apps/web run test:e2e
```

The workbench and CI can run on a machine without an NVIDIA GPU.

Use the [durable jobs API walkthrough](tasks/mf-006a-durable-jobs.md) to submit CPU test runs and inspect their events through the local controller.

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
