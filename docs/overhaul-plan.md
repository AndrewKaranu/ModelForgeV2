# ModelForge overhaul: product and engineering plan

Planning draft — November 4, 2026. The provider decision was updated November 27, 2026. This document describes the target workbench.

## 1. Direction and agreed constraints

Build ModelForge into a local-first, no-code workbench for improving language models through a traceable cycle: prepare data, establish a baseline, train, evaluate, inspect failures, and refine the next experiment. Its distinctive contribution should be making the relationship between data choices and measured model behavior understandable.

Confirmed decisions include a local application with a browser interface, Unsloth for training, and OpenRouter as the first hosted inference integration. Preserve and repair user workflows from both ModelForge repositories, integrate synthetic data pipelines and broad evaluation, and prepare executable environments for eventual RL.

The browser remains a good interface for this product. Replacing Streamlit with a React application gives us more control over persistent navigation, rich dataset inspection, comparisons, and pipeline editing. Separating jobs from UI request lifetimes addresses the more fundamental reliability limitation.

The initial supported training target should be a tested Linux NVIDIA GPU worker, local or remote. The controller should work without a GPU. macOS users can manage remote training; Windows/WSL2 support needs its own installation tests. Select exact model sizes and memory targets during the first compatibility spike, based on available hardware.

## 2. What to take from each reference

| Reference | Adopt or integrate | ModelForge's responsibility |
|---|---|---|
| [NeMo Data Designer](https://github.com/NVIDIA-NeMo/DataDesigner) | Use as the default generation tool, pending MF-004b. Run selected generation, validation, and judging steps in an isolated Python runtime. Route hosted inference through the ModelForge adapter. | A visual recipe specification, schema checks, review tools, provenance, budgets, and consistent recovery across the whole experiment. |
| [DeepFabric](https://github.com/nolabs-ai/deepfabric) | Compare with Data Designer on tool-calling data in MF-004b. Use it only for tool-calling recipes, and only if it is clearly better and meets the integration requirements. Run it in its own environment, and review its PostHog analytics before use. | The same recipe, adapter, validation, and dataset contracts as for Data Designer. |
| [Distilabel](https://github.com/argilla-io/distilabel) | Use its instruction and preference-data methods as references. Its latest release is from January 2025, so don't make it a default dependency. Consider it for preference data only if a Data Designer recipe doesn't work well. | Our own recipes, with attribution for any reused methods or code. |
| [OpenRouter](https://openrouter.ai/docs/api_reference/overview) | Use its model catalog and Chat Completions API for the first hosted generation adapter. Reuse the adapter for optional hosted inference and judges when those workflows are added. | Model selection, capability checks, explicit routing, credentials, usage, and stable request and result types so additional providers can be added later. |
| [Unsloth Studio](https://unsloth.ai/docs/new/studio) | Learn from guided setup, connected data/training/inference workflows, progress visibility, and accessible settings. Keep Unsloth itself as the training foundation. | An independently designed interface centered on experiment lineage, measured outcomes, and executable verification. Avoid embedding a second product's entire frontend. |
| [TMax](https://github.com/hamishivi/tmax) | Task/environment/verifier/trajectory structure and end-to-end experimentation discipline. | Generalize beyond terminal agents and expose the workflow without requiring shell scripts. Its open-instruct SFT/DPPO stack is a reference, not our training dependency. |
| [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) | Explicit capabilities, composable services, visible background work, and clear boundaries between tools and their execution environments. | Small, typed integration interfaces. Do not require its entire agent runtime or plugin framework for ordinary fine-tuning. |
| [Harbor](https://docs.harborframework.com/tasks/overview) | Integrate executable task packaging and trials through an adapter. Its task structure connects instructions, environments, and verification. | No-code environment/task creation, task validation, result normalization, and connection to training datasets. |
| [LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness) | A primary runner for general language-model benchmarks. | A curated catalog, compatibility checks, comparable configurations, reports, and resource scheduling. |
| [Axolotl](https://docs.axolotl.ai/docs/config-reference.html) and [LlamaFactory](https://llamafactory.readthedocs.io/en/latest/) | Declarative configuration, explicit data/model formatting, and a coherent path across preparation, training, evaluation, and export. | One resolved configuration shared by the UI, workers, and exported workflows; a smaller support matrix that is actually tested. |

Integration boundaries matter: Data Designer runs the steps in a generation recipe; the ModelForge coordinator manages durable experiment jobs; evaluation runners own benchmark protocols; Unsloth owns model training. Each adapter produces versioned artifacts instead of sharing mutable Python objects across libraries.

## 3. Product experience

### The default journey

1. **Choose a goal.** Improve a domain assistant, answer from documents, generate structured outputs, use tools, solve code tasks, or reproduce an existing experiment. Explain the required data and suggested evaluation for each.
2. **Connect compute and models.** Detect local resources or pair a remote worker. Show compatible training recipes, storage requirements, and an approximate resource budget. Separate generation/judge provider models from models supported for training.
3. **Prepare data.** Import data or start a generation recipe. Preview examples immediately, fix column mappings, inspect rejected examples, and freeze a dataset version with explicit splits.
4. **Define success and measure the base model.** Select a domain test suite plus optional general regression benchmarks. Record thresholds before looking at the final results.
5. **Train.** Choose a tested preset, inspect a few tokenized examples and supervised spans, run a small preflight, then launch. Advanced settings remain available with their resolved values visible.
6. **Compare.** Show exact-base versus tuned performance, training cost, latency, representative failures, and any regressions. Keep the existing exploratory arena as a separate view.
7. **Export or branch.** Export an artifact with its report, or clone the experiment with a clearly displayed change such as data filtering, LoRA rank, or learning rate.

A run can legitimately finish without improving the model. The product should report that result clearly and help diagnose it.

### Navigation and screens

Use a project sidebar containing **Experiments, Data, Models, Evaluations, Environments, Compute**. Put credentials, integrations, storage, and account settings outside the main workflow.

The experiment page is the main workspace: a stage timeline above tabs for overview, inputs/configuration, data, metrics, examples, logs, and artifacts. Show current stage, last worker contact, cost so far, and the next useful action. Refreshing or switching pages must not reset work.

The first data workflow editor should be a readable sequence of step cards. Add a [React Flow](https://reactflow.dev/learn) graph view when branching and merging recipes require it. Both views edit the same underlying specification; users should not need to understand graph terminology to prepare a dataset.

Provide actionable error messages: “37 records have no assistant response; review or exclude them” and “worker disconnected; training status last confirmed 2 minutes ago.” A disconnected worker must never be represented as a successful or failed training run without evidence.

### No-code acceptance

A new user should complete import → train → compare → export through the interface using a supported recipe. Environment templates should work without writing Dockerfiles. Advanced Python hooks, custom verifiers, and external benchmark integrations remain explicit extensions; arbitrary tasks cannot all be expressed through a handful of form controls.

## 4. Proposed stack and deployment

| Layer | Recommendation | Reason |
|---|---|---|
| Browser UI | React, TypeScript, Vite; accessible component system; TanStack Query for server data | Supports interactive datasets, persistent navigation, and detailed comparisons. Ship compiled assets with the controller. |
| API and domain services | Python FastAPI, Pydantic, generated TypeScript API client | Keeps ML integration natural and validates the same contracts at API and worker boundaries. [FastAPI documents OpenAPI and validation support.](https://fastapi.tiangolo.com/features/) |
| Local metadata | SQLite in WAL mode, SQLAlchemy and versioned migrations; one coordinator owns writes | Simple installation without a mandatory database service. Workers use the API rather than opening the database. |
| Large artifacts | Local immutable files/shards plus manifests and checksums | Datasets, checkpoints, sources, and logs do not belong inside metadata rows. Add an object-store implementation for existing cloud workflows. |
| Work execution | Supervised worker processes with a durable execution ledger; database-backed job queue | Browser requests submit work and return job IDs. Worker restarts and controller restarts have explicit recovery paths. |
| ML environments | Separately pinned data, training, evaluation, and executable-task environments | Data Designer, Unsloth/TRL, and evaluation dependencies need not resolve inside one Python environment. |
| Live updates | Structured events via server-sent events with persisted cursors; polling fallback | Reconnect without losing logs or reconstructing state from console text. |
| Optional cloud services | Existing Supabase integration behind storage/account adapters; Postgres for an eventual shared coordinator | Preserve cloud access without making every local user run a hosted service. |

Keep the API, scheduler, and domain services in one modular application initially. Separate worker runtimes because they have different resource and dependency needs. A desktop wrapper can be added later if users need native integration; it is outside the selected initial installation experience.

```mermaid
flowchart TD
    UI[Local browser interface] --> API[Local API and experiment coordinator]
    CLI[CLI and exported recipes] --> API
    API --> DB[(Metadata and durable jobs)]
    API --> STORE[(Versioned data and artifacts)]
    API --> WORKER[Local or securely connected remote worker]
    WORKER --> DATA[Data Designer data runtime]
    WORKER --> TRAIN[Unsloth training runtime]
    WORKER --> EVAL[Evaluation runners and model server]
    EVAL --> TASKS[Isolated executable tasks]
    TASKS --> VERIFY[Separate verification]
    WORKER --> STORE
```

The artifact arrow is conceptual: remote workers exchange scoped artifacts through the controller/storage API or stage them locally; they do not assume shared filesystem paths.

### Installation and remote compute

Package a controller launcher that starts a background service and opens its loopback browser URL. The basic UI and dataset inspection should not require Docker or CUDA. Install/download optional worker runtimes only when needed, with progress and a diagnostics page.

For the first remote workflow, use an authenticated worker connection over an SSH tunnel or a configured private network. A remote worker cannot connect to a loopback-only laptop merely because it has a pairing token. The connection wizard must establish a reachable, authenticated path. Give worker enrollment credentials short lifetimes and support revocation.

The remote worker persists its execution state, logs, and outputs independently. If the laptop sleeps, an already-started job can finish and synchronize later; scheduling subsequent stages waits until the coordinator returns. An always-on remote coordinator is a later deployment option. Never launch a replacement GPU run merely because a lease expired during a network partition: reconcile the existing attempt first, and use attempt/fencing tokens to reject stale finalization.

Bind local APIs to loopback by default, validate origins and hosts, protect state-changing requests, and keep provider tokens in an OS credential store or protected encrypted store. Remote execution and publishing receive scoped credentials. Task sandboxes do not receive the controller's credentials or Docker socket.

## 5. Core contracts and reliability guarantees

### Domain objects

| Object | Essential meaning |
|---|---|
| Project / Experiment | User intent, comparison group, success criteria, and experiment branches. |
| RecipeVersion | Versioned step graph with typed inputs/outputs and parameters. |
| DatasetVersion | Immutable manifest, shards, schema, provenance, splits, and validation summary. |
| ModelRecipe | Exact model/tokenizer references, template, supported methods, precision, and capabilities. |
| Run / StepRun / Attempt | Logical work, individual pipeline stages, and physical execution attempts. |
| EnvironmentVersion / TaskVersion | Reproducible execution environment, task inputs, and verifier definitions. |
| EvaluationSpec / Report | Frozen protocol, per-example results, aggregates, errors, and comparisons. |
| Artifact | Addressable output with checksum, producing attempt, and dependency references. |
| Worker | Capabilities, runtime versions, resource capacity, identity, and health. |

Use a common message-based SFT format with roles, content, tool schemas, tool calls/results, source IDs, and metadata. Keep preference pairs and RL trajectories as separate schemas with explicit conversions. Do not force all tasks through Alpaca. Preserve original imported records alongside normalized data.

### Invariants to implement before breadth

| Guarantee | Engineering requirement and acceptance evidence |
|---|---|
| Saved means committed | Stage artifact, verify checksum, then commit its manifest pointer. Inject write failures: no successful saved state, no dangling published version. Reconcile orphaned staging objects. |
| Revisions do not change | Editing produces a new version; stale writers receive a conflict. A run continues referencing the original bytes after later edits. |
| Retrying does not silently duplicate work | Idempotency keys for submissions and append operations; explicit attempt IDs; deduplication at commit. External generation calls may still incur duplicate spend if a provider lacks idempotency—record uncertainty. |
| Runs outlive the browser | Persist state transitions and events; reconcile supervised processes after restart; recover after refresh and controller restart. |
| Success requires usable outputs | A zero exit code is insufficient. Validate artifacts and perform a clean model reload before reporting a training artifact ready. |
| Configuration is truthful | Reject unknown or unsupported fields. Persist requested and resolved settings. Tests check that each advertised control reaches the runtime. |
| Recovery has defined limits | Save optimizer, scheduler, RNG and trainer state for supported resume. Distinguish resuming a checkpoint from restarting from adapter weights. Exact bitwise reproduction across hardware is not promised. |
| GPU resources are scheduled | Reserve devices and memory budgets. On one GPU, unload training state before evaluation/model serving. Do not let independent workers claim the same GPU. |
| Errors remain distinguishable | Validation, provider quota, authentication, OOM, worker disconnect, sandbox failure, and verifier failure have different codes and recovery actions. |

Suggested step states: queued, validating, running, finalizing, succeeded, failed, cancelled, partial, and interrupted. Track connection health separately. Graceful cancellation should save a checkpoint when supported and then stop the owned process group/container; forced termination is an explicit fallback. Retry only stages whose inputs and side effects permit it.

## 6. Data preparation and synthetic pipelines

Offer initial recipes for conversation synthesis, document-grounded QA, structured extraction, code examples, tool use, and reasoning examples. Preserve the five legacy modes through the OpenRouter adapter. ModelForge stores source snapshots, prompt versions, conversation context, and accepted rows locally. Dataset append checks previous versions for duplicate rows and uses the same validation rules as a new run. A lineage view shows the context and earlier data used during generation.

Start with an explicit OpenRouter model ID and a user-supplied API key (`OPENROUTER_API_KEY` or a local secret-store entry). Discover models and capabilities from the OpenRouter catalog. Store the adapter identifier separately from the full model ID, preserving slashes and suffixes. Keep a small ModelForge request and result contract so direct provider or local inference adapters can be added when needed. [Model catalog reference](https://openrouter.ai/docs/api/api-reference/models/list-all-models-and-their-properties).

Check required model capabilities before starting a recipe. Request JSON Schema for structured generation when supported and validate every accepted row in ModelForge. Record the model ID, requested routing, resolved model and upstream provider where reported, request IDs, token usage, and available cost. For controlled experiments, use a fixed model and explicit provider and fallback settings. For synthetic training data, check the selected route's terms for training on outputs and record the applicable data policy. [Structured outputs](https://openrouter.ai/docs/guides/features/structured-outputs) · [Provider routing](https://openrouter.ai/docs/guides/routing/provider-selection).

Build the data system in layers:

1. **Ingest and normalize:** JSON/JSONL/CSV and supported conversation formats; source-document extraction; URL/web-search snapshots; explicit column mapping and schema validation.
2. **Inspect:** role/turn visualization, tool-call linkage, length distributions, answer coverage, duplicate clusters, source balance, and supervised-token preview.
3. **Transform:** filter, map, chunk, deduplicate, mix datasets, allocate source-grouped splits, and preserve provenance through every transformation.
4. **Generate and judge:** teacher generation, candidate expansion, schema checks, rubric scoring, optional repair and human review. [Structured output support varies by model.](https://openrouter.ai/docs/guides/features/structured-outputs) Data Designer's built-in Python and SQL validators check code without running it, so execution checks belong in the next step.
5. **Verify:** deterministic format checks, document evidence checks, code execution, and tool/environment trials where applicable.
6. **Publish:** freeze accepted rows into an immutable version; retain rejected rows and their reasons separately.

Every step needs a preview, accepted/rejected counts, time/cost estimates where available, bounded retries, cancellation, and a cache key covering inputs, configuration, and implementation version. Data Designer can [resume from completed row groups](https://github.com/NVIDIA-NeMo/DataDesigner/blob/v1.0.1/fern/versions/latest/pages/concepts/architecture-and-performance.mdx), but ModelForge's job and artifact accounting stays authoritative. Don't use Data Designer's [config fingerprint](https://github.com/NVIDIA-NeMo/DataDesigner/blob/v1.0.1/packages/data-designer-config/src/data_designer/config/fingerprint.py) as the cache key. It can miss changes to custom code, such as values captured by a closure. Data Designer can also drop rows after some errors, so ModelForge must record every rejected or missing row and the reason. A cached response is reused evidence, not proof that a hosted model can regenerate the identical response.

Split source documents and task families before generating train/test derivatives. Detect exact and near-duplicate overlap across splits. Use development and validation failures for subsequent data generation and reserve a final test suite that stays outside the training loop. Include the local context snapshot and routing settings in generation cache keys. Disable reuse when the inputs cannot be identified reliably.

Document-grounded generation must fail or request an explicit mode change when sources are unavailable. Preserve extracted chunks and citations; use token-aware context selection. Offer separate objectives for learning facts and learning to answer using supplied evidence.

Advanced recipes should include candidate ranking → preference pairs, task generation → reference solution → verifier audit → successful trajectories, and validation-error selection → targeted generation. Keep spend ceilings visible throughout.

## 7. Unsloth training subsystem

Implement one maintained training entry point that accepts a validated specification. The UI, local/remote worker, Docker notebook, and Colab export must invoke this same implementation. Generated notebooks should serialize configuration as data instead of interpolating arbitrary strings into Python source.

Each tested model recipe defines model/tokenizer revisions, chat template, BOS/EOS handling, supported tool representation, LoRA modules, quantization, precision, context limits, and compatible library/image versions. Preserve custom model IDs through an advanced validation path; distinguish verified recipes from unverified configurations.

The first stable method is SFT with LoRA/QLoRA. Include validation loss, checkpoint retention, supported resume, gradient accumulation/checkpointing, seeds, and configurable assistant/completion loss. Packing must preserve the intended example boundaries and loss masks. Reject all-masked batches, inspect truncation, and test that tool observations and assistant actions receive the intended supervision.

Show trainable parameter count, actual supervised tokens, peak VRAM, throughput, loss/gradient diagnostics, data-loading time, and checkpoint locations. Estimates should be labeled estimates; a short preflight checks actual compatibility and memory usage. OOM recovery may propose a smaller microbatch or context length, but changes to training semantics require a visible new resolved configuration.

Start with a small model for fast smoke tests and a second architecture/template family to expose assumptions. Expand by passing a compatibility matrix covering data schemas, precision, save/reload, inference, and checkpoint recovery. Preserve prior model selections through explicit validation and repair rather than silently removing them.

Export adapter, exact base reference, tokenizer/template, manifest, and evaluation report. Add merged and quantized export formats only where tested; verify their inference behavior separately. Export packages must exclude API keys and private service credentials.

## 8. Evaluation that is broad and interpretable

TMax's documented evaluation focuses on Harbor-based terminal/software tasks. ModelForge should support several evaluation families through specialized adapters, each with a pinned protocol and capabilities. [TMax evaluation overview.](https://github.com/hamishivi/tmax)

| Family | Initial candidates | Rollout |
|---|---|---|
| User/domain tasks | Held-out examples, structured-output schemas, classification/extraction metrics, document QA with evidence checks | First useful release; these measure the intended use case. |
| Instruction following | IFEval | Initial general suite through a pinned LM Evaluation Harness integration. |
| Knowledge and general reasoning | ARC-Challenge, HellaSwag; MMLU-Pro after runtime validation | Initial small catalog, then expansion. |
| Mathematics | GSM8K; MATH-500 after answer-parser/protocol verification | Initial catalog plus later expansion. |
| Code generation | HumanEval+/MBPP+ via [EvalPlus](https://github.com/evalplus/evalplus); selected [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench) releases later | Requires the execution sandbox first. Pin release/time window and decoding budget. |
| Tool calling | A versioned [BFCL](https://gorilla.cs.berkeley.edu/leaderboard.html) subset initially, then supported full tracks | Requires tool-format/model-server compatibility work. Label subsets explicitly. |
| Terminal/software agents | Harbor-compatible Terminal-Bench/TB-Lite tasks; selected SWE-bench workflows later | Requires task environments, agent runner, and reproducible verification. |
| Long context, multilingual, multimodal | Goal-specific suites | Later additions with dedicated model/runtime support. |

These are proposed integrations, not a claim that every runner/task/model combination already works. Pin exact task IDs and versions during implementation. The [LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness) supplies configurable tasks and multiple model backends; ModelForge still needs a validated registry that records output type, log-probability requirements, tools, sandbox needs, and cost.

Offer **Quick check**, **Standard**, and **Full protocol** presets. Reduced samples or altered prompts must be labeled as diagnostic subsets, not comparable official scores. Avoid an overall average across unrelated benchmarks by default. Display results by capability, with example counts and uncertainty where meaningful.

For a clean fine-tuning comparison, fix the base revision, tokenizer, template, prompt, inference precision, decoding parameters, and budget. Evaluate the untuned model and adapter under the same settings. If comparing merged/quantized exports, report that as an additional deployment comparison. A model-serving change must be visible because it can change results.

Save every example's inputs, outputs, scores, and error classification. Follow each benchmark's rules for timeouts and failures; report infrastructure failures and denominators explicitly rather than silently discarding difficult cases. Record seeds, repetitions, pass@k settings, agent prompt/tools, environment digests, scorer versions, and judge rubric/model where applicable. Blind/randomize arena judgments and compare judge behavior with a human-reviewed sample.

Reports should answer: what improved, what regressed, which examples explain it, whether the comparison is valid, and what the run cost. Baselines can be reused only when their complete evaluation fingerprints match.

## 9. Executable environments and eventual RL

Separate three concepts in the UI: the **training runtime** that updates weights, the **model server** that generates actions, and the **task environment** in which those actions execute. A single-GPU user may need to run these phases sequentially.

### Environment and task builder

Start with Python execution, filesystem/terminal tasks, and mocked tool/API templates. A wizard selects a template, attaches fixtures, chooses dependencies and resource limits, defines expected outputs/tests, and runs validation. Repository-based tasks and multiple services come later.

An immutable environment version records the base image digest, dependency lockfiles, build context, OS/architecture, runtime network policy, CPU/RAM/disk/time limits, mounts, and reset procedure. A task version adds instructions, fixtures, allowed tools, verifier version, optional reference solution, and success criteria. Cache builds by these inputs; reset task state between trials.

Integrate Harbor through a narrow adapter rather than implementing every environment backend. Keep task-format and trajectory conversion explicit so exports remain portable. [Harbor task overview.](https://docs.harborframework.com/tasks/overview)

### Isolation and verification

For locally authored tasks, use constrained disposable containers or a dedicated VM-backed execution host. For downloaded or broadly untrusted tasks, require a stronger isolated remote/VM environment. Container isolation shares a kernel and should not be described as an absolute boundary.

Use non-root processes where supported, restricted mounts, resource limits, controlled egress, and no host credentials or Docker socket. Treat build-time package installation separately from runtime networking. The model server may hold provider credentials; the task environment should access only the specific tools it needs.

Keep hidden tests and reference solutions outside the agent-visible workspace. Transfer only declared output artifacts to a fresh verifier environment; validate paths and sizes. [Harbor supports separate verification environments](https://docs.harborframework.com/tasks/separate-verifier), but ModelForge must configure and test this boundary explicitly. Grade failures, timeouts, and malformed rewards distinctly. Test known-correct solutions, known-wrong solutions, and attempted reward-file tampering before approving a generated task.

DeepSeek's process sandbox is useful architectural inspiration, but its documentation explicitly describes shared host/kernel confinement. Whole-environment isolation requires an additional container, VM, or remote executor. [DeepSeek process sandbox contract.](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/sandbox/sandbox/README.md)

### Learning progression

1. Run task evaluations and collect real observations, tool calls, outputs, and verifier results.
2. Train SFT on selected successful trajectories; preserve failure traces for diagnosis.
3. Build reviewed preference pairs and add a supported Unsloth-compatible preference-training recipe.
4. Add small, verifiable single-turn RL experiments with explicit reward tests and held-out evaluation. [Unsloth documents GRPO training](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide).
5. Add multi-turn environment RL only after a compatibility spike proves rollout generation, action-token masking, observation handling, policy/log-probability consistency, reward attribution, and checkpoint recovery with the chosen Unsloth/TRL stack.

Harbor evaluation trajectories alone do not establish a correct RL training interface. TMax's distributed RL recipe cannot simply be dropped into an Unsloth worker. Keep Unsloth fixed; scope the first RL release to a verified compatible method. Record behavior-policy revisions and rollout settings now so future RL work has the required provenance.

## 10. Preserve both ModelForge versions

The [legacy parity inventory](parity.md) records the source snapshots, observed behavior, and acceptance cases for both ModelForge versions. Deployment, database, and GPU checks are recorded there as they are verified.

The original [training manager](https://github.com/AndrewKaranu/ModelForge/blob/617895e5b961308d13437d54d8d1caf47523a9f7/src/finetuning_manager.py) adds local Docker/Jupyter execution. It uses a fixed container name and password, an unpinned image, module-global status, and a daemon thread. Container startup stops the existing named container. Its script hardcodes target modules and Alpaca formatting; some declared configuration fields, including `max_steps`, do not reach that script. Preserve these user capabilities while replacing the implementation with isolated run directories, explicit process ownership, typed configuration, and persistent state.

The original [model registry](https://github.com/AndrewKaranu/ModelForge/blob/617895e5b961308d13437d54d8d1caf47523a9f7/src/model_registry.py) provides provider discovery/search, but uses global registry state, swallows HTTP errors into empty results, and assumes tool support when unspecified. Preserve discovery with credential-scoped caches, bounded/deduplicated pagination, expiration, explicit capability-unknown states, and distinguishable fetch errors.

| Existing capability | Required destination / repair |
|---|---|
| Five synthetic modes: chat, documents/RAG, code, agents/tools, reasoning | Typed recipe templates with schema-specific validators and faithful conversation/tool storage. |
| Hosted generation, model selection, and dataset append continuity | OpenRouter model catalog and adapter. Local context snapshots and deduplication across dataset versions preserve continuity. Import historical provider identifiers as provenance when available. |
| Document upload, URL/web-search context | Source library with snapshots, extraction versions, chunk provenance, and grounded-generation checks. |
| Generation progress, logs, and context inspection | Persistent run events and a lineage view showing local sources, prompt versions, and inputs used to continue an existing dataset. |
| Dataset import, browse/review, append, export, delete | Versioned dataset workspace; legacy import/export adapters; deletion respects referenced artifacts and retention. |
| Local Docker GPU training, notebook/Jupyter access, monitoring | Managed local worker, opt-in loopback notebook access with per-session credentials, persistent metrics. |
| Remote GPU/backend connection and discovery | Paired workers, compatibility handshake, authenticated job-scoped API; explicit legacy-backend migration. |
| Colab notebook download and Gist workflow | Same training specification/runner; compatible pinned dependencies; secret-free notebook export and deliberate publishing action. |
| LoRA/QLoRA, model choices, custom names and training controls | Tested recipes plus validated advanced configuration; no ignored fields. |
| Single-model inference and arena, human votes/optional judge | Saved inference sessions; exploratory arena retained; exact-base evaluations and blinded judgments added. |
| Hugging Face model and dataset publishing | Scoped upload jobs, explicit destination/privacy, manifests/model cards, and upload verification. |
| Local files, Supabase datasets/storage, profiles and Google login | Import both legacy stores; retain optional authenticated cloud profile/storage access. Local mode needs no account. Name entry must not grant access to existing cloud identities. |

This is the initial parity checklist. Before implementation, inventory every UI action and data format against both source snapshots and promote each to a tracked acceptance scenario. Parity includes fixing broken advertised behavior, not only reproducing successful demo paths.

### Migration and cutover

Keep the old application available while the replacement is developed. Import local JSONL/metadata files and cloud dataset objects into a separate workspace using a dry-run report. Preserve originals and IDs where possible, record mappings, compare row counts/checksums, and quarantine invalid records without dropping them. Do not invent missing historical lineage.

Import historical generation metadata with the dataset. Ask users to configure a new OpenRouter key. Skip legacy generation credentials during profile import and label historical provider IDs as provenance.

Make migrations idempotent and resumable; take metadata/artifact snapshots before cutover. Avoid simultaneous writes to old and new dataset formats. Existing models may be imported as legacy artifacts with unknown lineage and can acquire new evaluation reports. Retire the old UI only after the parity checklist and representative workflows pass. A rollback restores the legacy workspace rather than attempting a lossy reverse conversion.

## 11. Delivery phases and exit criteria

These are capability milestones, not promised dates. Estimate effort after the compatibility spike: GPU availability, legacy-backend source access, and the depth of custom task support materially affect scope.

| Phase | Concrete deliverables | Exit evidence |
|---|---|---|
| 0 — Contracts and compatibility | Parity inventory, UX flow prototype, domain and API schemas, and independent spikes for Unsloth save and resume, OpenRouter with Data Designer, one general evaluation, and one Harbor task | Two model and template families smoke-tested where hardware permits, pinned dependencies, and sample artifacts that round-trip. OpenRouter and Harbor feasibility do not gate the first SFT path. |
| 1 — Reliable end-to-end core | Local launcher, React shell, metadata/artifact stores, durable jobs, worker supervision, dataset import/validation, one SFT recipe, exact-base domain evaluation, export | Import → freeze → train → compare → reload exported model. Browser refresh and process interruption recover correctly. Duplicate submission does not create duplicate training. |
| 2 — Feature parity and usable beta | Remaining legacy flows, remote worker setup, cloud migration and profiles, notebook and Colab export, Gist, Hugging Face uploads, arena, and all five generation templates through OpenRouter | Every retained parity scenario has evidence. Old data migrates without silent loss. Generation uses credentials for the new integration. A fresh user completes the main flow without editing code. |
| 3 — Data and evaluation depth | Data Designer recipe integration, cached/resumable processing, richer inspection, general benchmark catalog, experiment branching/comparisons, benchmark reports | Interrupted generation resumes; quality/filter decisions are traceable; cached baselines require matching fingerprints; benchmark protocol changes are visible. |
| 4 — Verified tasks and trajectories | Environment wizard, sandbox executor, code/tool/terminal evaluation, verifier audit, trajectory viewer and SFT conversion | Correct solutions pass, known wrong solutions fail, hidden tests remain inaccessible, trials reset correctly, cancellation cleans up resources, verified trajectories train and evaluate end to end. |
| 5 — Preference training and RL | Preference-data review, supported preference tuning, simple verified-reward RL, then gated multi-turn RL | Reward tests and held-out gains/regressions reported; no observation-token training leakage; rollout policy identity and restart behavior verified. |

The first release boundary is Phase 2: dependable SFT plus complete repaired legacy functionality. Phase 3 establishes the broader workbench; Phase 4 supplies the most distinctive portfolio project. Phase 5 is a separate research and systems effort.

Some UI work can proceed alongside adapter development after contracts stabilize. The critical dependency chain is schemas/artifacts → durable workers → dependable training/evaluation → verified tasks → online RL.

### First implementation backlog

See the [first implementation cycle](tasks/first-cycle.md) for task scope and dependencies. Track assignments and status in [ModelForgeV2 Issues](https://github.com/AndrewKaranu/ModelForgeV2/issues).

## 12. Verification and project evidence

CPU checks should cover schemas, import/export fidelity, source provenance, generated notebook syntax, config mapping, migration idempotency, publication failures, stale writes, retry accounting, and authorization boundaries. Worker tests should deliberately restart processes and break connections. Sandbox checks need real resource limits, clean resets, hidden-test boundaries, and verifier tampering attempts.

GPU checks should exercise actual tiny training, nonempty/finite supervised loss, save/reload, checkpoint restoration, loss masks, memory use, and inference/evaluation compatibility. Schedule a small tested matrix and expand only when a new recipe/runtime is added. Mocked trainer tests cannot establish numerical or GPU correctness.

Add user testing with people who have not seen the code. Record whether they can choose a dataset format, understand invalid samples, connect compute, locate a failed run, compare models, and export without assistance. Use those observations to simplify the default workflow.

For a strong ML portfolio result, publish an experiment comparing baseline data, schema-cleaned/deduplicated data, verified synthetic data, and diversity/difficulty-selected data. Hold training-token or compute budgets comparable, separate task/source families across splits, report multiple seeds where affordable, and show capability gains alongside general regressions, throughput, peak memory, and generation cost. A credible negative result is useful evidence too.

Pair that research report with a reliability demonstration: interrupt a run, reconnect, resume from a valid checkpoint, and trace its exported artifact back to the dataset, model recipe, environment, and evaluation results. That demonstrates ML judgment and engineering depth together.

## 13. Remaining decisions and risks

The product direction and installation style are settled. Implementation still needs to establish available GPU hardware, exact supported model families, access to the V2 remote-backend source, and the size of existing data/model migrations. These do not block planning; they determine the first verified compatibility matrix.

The main risks are dependency drift between ML libraries, silent template/loss-mask errors, ambiguous remote-job ownership, expensive or contaminated evaluation, and reward/verifier bugs. The isolated runtimes, explicit contracts, frozen inputs, and phase gates above address these directly. Multi-GPU scheduling, a general plugin marketplace, unrestricted custom environments, and multi-turn distributed RL should remain later expansion work until the core acceptance criteria hold.
