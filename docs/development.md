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

These checks use the controller and frontend dependencies. The workbench and CI can run on a machine without an NVIDIA GPU.

## GPU test host

Andrew has access to a PC with an NVIDIA GeForce RTX 3070 Ti. Use it as the first real training test target for MF-003a. Record the host OS, driver, usable VRAM, and CUDA/PyTorch compatibility during setup. The training runtime should be selected and pinned after those checks.

Start with a small Unsloth LoRA or QLoRA smoke run. Record the model revision, sequence length, supervised tokens, finite loss, and peak allocated VRAM. Save and reload an adapter, then demonstrate a restart from a compatible checkpoint. Track GPU execution evidence on the training task as it becomes available.

## Legacy Streamlit application

Use a separate Python environment for `requirements.txt` and `streamlit run app.py`. Keep secrets out of Git and use `.streamlit/secrets.toml.example` as the configuration reference.
