# ModelForge architecture

The workbench runs locally in a browser. `apps/web` contains React and TypeScript. `packages/modelforge` contains the Python controller, which exposes a FastAPI HTTP boundary under `/api`. The browser uses a Vite proxy during development. A built frontend and the API can run from the same loopback origin.

The [overhaul plan](overhaul-plan.md) covers the target design, migration, and release milestones.

The current contract is `GET /api/health`. The next contract covers conversation import, validation feedback, immutable dataset versions, and reopening a saved version. Subsequent phases add a durable job coordinator backed by SQLite, versioned files for large artifacts, and independent execution runtimes. The first complete experiment uses Unsloth SFT and compares the adapter against the exact base model on held-out data.

The [dataset and artifact contracts](tasks/mf-002a-dataset-contracts.md) define the data shared by import, storage, and training. The [training and run contracts](tasks/mf-002c-training-contracts.md) define SFT requests, model recipes, resolved configurations, run events, checkpoints, and model artifacts.

Use a single integration owner for shared contracts. Data generation, training, evaluation, and executable tasks can have separate dependencies and environments. Keep Distilabel and Harbor feasibility work independent of the first SFT path. See the [initial task dependencies](tasks/first-cycle.md).

OpenRouter is the first hosted inference integration for synthetic generation. Distilabel composes recipes in the data runtime and calls it through a ModelForge adapter. Future hosted and local inference integrations can implement the same request and result contract. Unsloth continues to handle training.

The first adapter uses OpenRouter's Chat Completions API and model catalog. It stores the adapter identity separately from the full model ID, preflights required capabilities and routing, and normalizes usage and errors. ModelForge validates outputs before dataset publication and records the model, route, prompt version, and usage where reported. The controller resolves credentials from a protected store or `OPENROUTER_API_KEY`. Store run context, append history, and duplicate checks locally. [OpenRouter API reference](https://openrouter.ai/docs/api_reference/overview).

`app.py`, `src`, `requirements.txt`, and the Streamlit configuration belong to the legacy application. Inventory the behavior of both ModelForge versions before migration. Leave the legacy application available until the replacement passes the parity checks.
