# ModelForge architecture

The workbench runs locally in a browser. `apps/web` contains React and TypeScript. `packages/modelforge` contains the Python controller, which exposes a FastAPI HTTP boundary under `/api`. The browser uses a Vite proxy during development. A built frontend and the API can run from the same loopback origin.

The [overhaul plan](overhaul-plan.md) covers the target design, migration, and release milestones.

The current contract is `GET /api/health`. The next contract covers conversation import, validation feedback, immutable dataset versions, and reopening a saved version. Subsequent phases add a durable job coordinator backed by SQLite, versioned files for large artifacts, and independent execution runtimes. The first complete experiment uses Unsloth SFT and compares the adapter against the exact base model on held-out data.

The [dataset and artifact contracts](tasks/mf-002a-dataset-contracts.md) define the data shared by import, storage, and training. The [training and run contracts](tasks/mf-002c-training-contracts.md) define SFT requests, model recipes, resolved configurations, run events, checkpoints, and model artifacts.

## Local request checks

Any website open in the user's browser can send requests to a loopback port. `packages/modelforge/local_requests.py` checks every request before routing, including requests for the API, `/openapi.json`, the docs pages, and the built frontend. Refused requests never reach a route handler, and their bodies are never read.

- **Host:** There must be exactly one `Host`, and it must be `localhost`, `127.0.0.1`, or `[::1]`, with an optional port from 1 to 65535. This stops DNS rebinding, where an attacker's domain resolves to loopback. Other names are refused, including `.localhost` subdomains and other ways to write a loopback address. Forwarding headers such as `X-Forwarded-Host` are ignored.
- **Origin:** If there is an `Origin`, it must be exactly `http://` followed by `Host`, whatever the method. The check compares the two headers instead of using a list of allowed origins or the listening port, so it still works when a tunnel changes the port. Pages on other loopback ports are refused, and so are pages that use a different loopback name. The check also covers reads, in case a proxy adds CORS headers. The controller sends no CORS headers.
- **`Origin: null`:** This is always refused, even if `Sec-Fetch-Site` is `same-origin`. Sandboxed frames and local files can send `null`, so it doesn't identify the app. The app's own requests never send it.
- **`Sec-Fetch-Site`:** If a state-changing request has this header, it must be `same-origin` or `none`. Browsers set it and pages can't change it, so it also catches cross-site requests that have no `Origin`. `none` means a website didn't start the request. The header doesn't affect reads, so links from other sites still open the app. It isn't required, because command-line clients and some browsers don't send it.

Every method except `GET`, `HEAD`, and `OPTIONS` counts as state-changing, so never use those three for actions such as submitting, cancelling, or deleting. WebSocket connections follow the state-changing rules. Requests with neither `Origin` nor `Sec-Fetch-Site` are allowed, so command-line clients still work.

Refusals use a fixed `code` and `message` and never include or log header values. `invalid_host` returns 400, and `cross_origin_request` returns 403. Uvicorn rejects some malformed requests before they reach these checks, such as HTTP/1.1 requests with a missing or duplicate `Host`. Those get a plain-text 400.

These checks are not authentication, and they have limits:

- Any program or user that can connect to the port can send any headers, so these checks don't make it safe to listen on other network interfaces. Keep the controller on loopback. Remote access needs authentication and encryption first.
- Only plain HTTP is supported. An HTTPS proxy in front of the controller would fail the `Origin` check.
- They don't stop another site from showing the app in a frame and tricking someone into clicking. They also don't block every cross-site read. Without CORS headers, browsers don't let other sites read the responses.
- `/docs` and `/redoc` load scripts from a CDN, and those scripts have the same access as the app.

## Ownership and integrations

Use a single integration owner for shared contracts. Data generation, training, evaluation, and executable tasks can have separate dependencies and environments. Keep synthetic data and Harbor feasibility work independent of the first SFT path. See the [initial task dependencies](tasks/first-cycle.md).

OpenRouter is the first hosted inference integration for synthetic generation. NVIDIA NeMo Data Designer is the default tool for running generation recipes, pending the MF-004b spike. It runs in its own data runtime and makes model calls through the ModelForge adapter. MF-004b first tests a local OpenAI-compatible endpoint backed by that adapter. It also compares DeepFabric on tool-calling data. Future hosted and local inference integrations can implement the same request and result contract. Unsloth continues to handle training.

ModelForge stores recipes and published datasets in its own formats, so the generation tool can be replaced. It also controls jobs, cache keys, validation, dataset versions, provenance, and rejected rows. Set `NEMO_TELEMETRY_ENABLED=false` before Data Designer is imported, because its telemetry is on by default. Keep its default `SECURE` template mode. Review imported agent sessions before sending them to a hosted model, because Data Designer doesn't redact them.

The first adapter uses OpenRouter's Chat Completions API and model catalog. It stores the adapter identity separately from the full model ID, preflights required capabilities and routing, and normalizes usage and errors. ModelForge validates outputs before dataset publication and records the model, route, prompt version, and usage where reported. The controller resolves credentials from a protected store or `OPENROUTER_API_KEY`. Store run context, append history, and duplicate checks locally. [OpenRouter API reference](https://openrouter.ai/docs/api_reference/overview).

`app.py`, `src`, `requirements.txt`, and the Streamlit configuration belong to the legacy application. Inventory the behavior of both ModelForge versions before migration. Leave the legacy application available until the replacement passes the parity checks.
