# ModelForge

ModelForge is being developed as a local browser workbench for preparing datasets, fine-tuning language models with Unsloth, and evaluating the results. The new workbench currently has a runnable browser shell and a local API. The Streamlit application is still available through `app.py`.

## Run the workbench locally

From a checkout of this repository, install [uv](https://docs.astral.sh/uv/getting-started/installation/) and
the [Node.js](https://nodejs.org/en/download) version in `.node-version`. Then run these commands from the repository root:

```sh
uv python install
uv sync --locked
npm --prefix apps/web ci
npm --prefix apps/web run build
uv run --locked modelforge check
uv run --locked modelforge start
```

Keep the terminal open. When it says **ModelForge is ready**, open **http://127.0.0.1:8000** (or the address it prints)
and choose **First run**. No ModelForge account is required. You can import and review datasets without a GPU.
For local training, see [Train with Unsloth](docs/development.md#train-with-unsloth); controller readiness isn’t proof that training works.

## More documentation

- [Setup and verification](docs/development.md)
- [Set up and troubleshoot an SSH worker](docs/ssh-workers.md)
- [Try and review model replies](docs/model-testing.md)
- [Architecture](docs/architecture.md)
- [Overhaul plan](docs/overhaul-plan.md)
- [First implementation cycle](docs/tasks/first-cycle.md)
- [Task and review template](docs/tasks/template.md)

The [original ModelForge repository](https://github.com/AndrewKaranu/ModelForge) is also a source for legacy workflows and migration requirements.
