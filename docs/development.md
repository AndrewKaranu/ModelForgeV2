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

## CPU verification

Run the same checks defined in the GitHub Actions workflow.

```sh
uv run --locked python -m unittest discover -s tests -v
npm --prefix apps/web run typecheck
npm --prefix apps/web test
npm --prefix apps/web run build
```

Run the browser acceptance test after building the frontend. GitHub Actions installs the Linux browser dependencies using `--with-deps`.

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
