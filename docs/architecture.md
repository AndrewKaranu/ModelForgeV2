# ModelForge architecture

The workbench runs locally in a browser. `apps/web` contains React and TypeScript. `packages/modelforge` contains the Python controller, which exposes a FastAPI HTTP boundary under `/api`. The browser uses a Vite proxy during development. A built frontend and the API can run from the same loopback origin.

The current contract is `GET /api/health`. The next contract covers conversation import, validation feedback, immutable dataset versions, and reopening a saved version. Subsequent phases add a durable job coordinator backed by SQLite, versioned files for large artifacts, and independent execution runtimes. The first complete experiment uses Unsloth SFT and compares the adapter against the exact base model on held-out data.

Use a single integration owner for shared contracts. Data generation, training, evaluation, and executable tasks can have separate dependencies and environments. Keep Distilabel and Harbor feasibility work independent of the first SFT path. See the [initial task dependencies](tasks/first-cycle.md).

`app.py`, `src`, `requirements.txt`, and the Streamlit configuration belong to the legacy application. Inventory the behavior of both ModelForge versions before migration. Leave the legacy application available until the replacement passes the parity checks.
