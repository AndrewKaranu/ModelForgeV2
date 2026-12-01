# ModelForge first implementation cycle

Establish the collaboration workflow, deliver persistent dataset import and validation, then connect real Unsloth training. Dependencies below refer to completed, integrated outcomes.

Track live status and work ownership in [ModelForgeV2 Issues](https://github.com/AndrewKaranu/ModelForgeV2/issues). GitHub's Todo status is the ready queue. Use the [Dataset import](https://github.com/AndrewKaranu/ModelForgeV2/milestone/1) and [First SFT experiment](https://github.com/AndrewKaranu/ModelForgeV2/milestone/2) milestones to follow each delivery. The tables below explain the scope and order of the work.

## Wave A Establish the project

| Task | Proposed owner | Depends on | Outcome and acceptance |
|---|---|---|---|
| [MF-000a](https://github.com/AndrewKaranu/ModelForgeV2/issues/1) Repository bootstrap | Codex with Andrew | Confirm canonical checkout | Preserve the old app and add the web and Python scaffold, shared instructions, documented setup and checks, CPU CI, and a task queue. A clean checkout runs the documented CPU checks without a GPU. |
| [MF-001a](https://github.com/AndrewKaranu/ModelForgeV2/issues/2) Legacy parity inventory | Claude Code | Source snapshots available | Map both repositories' UI actions and data formats to acceptance cases. Identify missing remote-backend source. Preserve unknowns explicitly. Write docs/parity.md; no application changes. |
| [MF-001b](https://github.com/AndrewKaranu/ModelForgeV2/issues/3) First user journey | Andrew in Cursor | Source/plan available | The [dataset import journey](mf-001b-dataset-import-journey.md) specifies preview, invalid-row handling, save, and reopen states with conversation and legacy Alpaca examples. |

MF-001a and MF-001b may proceed while bootstrap runs because they do not require competing application implementations. One agent writes each document. Andrew identifies available GPU hardware and access during this wave; lack of a GPU does not block the CPU slice.

## Wave B Agree on the first contracts

| Task | Proposed owner | Depends on | Outcome and acceptance |
|---|---|---|---|
| [MF-002a](https://github.com/AndrewKaranu/ModelForgeV2/issues/4) Dataset and artifact contracts | Codex; Claude reviews | MF-000a, MF-001a, MF-001b | Canonical conversation rows, source IDs, validation errors, immutable dataset manifest, and artifact checksum. Valid, invalid, multi-turn and tool examples serialize without losing information. |
| [MF-002b](https://github.com/AndrewKaranu/ModelForgeV2/issues/5) Import API contract | Codex; Cursor consumer review | MF-002a | The [dataset import API](mf-002b-dataset-import-api.md) defines typed responses and errors and links to the generated client and fixtures. |
| [MF-002c](https://github.com/AndrewKaranu/ModelForgeV2/issues/6) Training and run contracts | Claude Code; Codex reviews | MF-002a | Minimal SFT training spec, model recipe, run states/events, checkpoint and model-artifact manifest. Define unknown/unsupported settings and requested/resolved config. Avoid designing all future RL schemas now. |

Shared contracts have one writer. Merge them before implementations depend on them. A schema fixture is a contract example, not a working backend.

## Wave C Implement two independent sides

| Task | Proposed owner | Depends on | Outcome and acceptance |
|---|---|---|---|
| [MF-005a](https://github.com/AndrewKaranu/ModelForgeV2/issues/7) Immutable artifact publication | Codex | MF-002a | Stage, checksum, atomic manifest publication, stale-parent rejection. Interrupted/failed publication never appears saved; dataset bytes remain unchanged across versions. |
| [MF-007a](https://github.com/AndrewKaranu/ModelForgeV2/issues/8) Import and preview UI | Andrew with Codex | MF-002b | Import mapping, conversation/tool rendering, validation errors, accepted/rejected counts, and save/reopen states against contract fixtures. Keep fixture mode explicit. |

Claude reviews these changes against the shared contract and meaningful failure cases. While either writer pauses for review, Claude may perform the bounded MF-003a spike below in its own worktree. Keep no more than two coding tasks active.

## Wave D Integrate the CPU slice

| Task | Proposed owner | Depends on | Outcome and acceptance |
|---|---|---|---|
| [MF-005b](https://github.com/AndrewKaranu/ModelForgeV2/issues/9) Dataset API and persistence | Codex | MF-005a, MF-002b | Implement real import/preview/publish/reopen endpoints and metadata migrations; verify API behavior against fixtures. |
| [MF-007b](https://github.com/AndrewKaranu/ModelForgeV2/issues/10) Connect UI to the real API | Codex; Claude reviews | MF-007a, MF-005b | Remove fixture dependence from the user flow. Browser test imports data, sees invalid rows, freezes valid rows, restarts the service, and reopens the same version. |

Demo gate: Andrew completes the flow without editing code. This is the first integrated capability, not a complete training release.

## Wave E Add real training and evaluation

| Task | Proposed owner | Depends on | Outcome and acceptance |
|---|---|---|---|
| [MF-003a](https://github.com/AndrewKaranu/ModelForgeV2/issues/11) Unsloth compatibility spike | Claude Code; Codex reviews | MF-002c and GPU access | Pin runtime, inspect supervised tokens, train a tiny fixture, save/reload, and demonstrate compatible checkpoint restore. Record model revision, hardware, dependencies, commands, loss and outputs. If GPU access is missing, leave GPU verification pending. |
| [MF-006a](https://github.com/AndrewKaranu/ModelForgeV2/issues/12) Durable jobs with a CPU executor | Codex | MF-005a, MF-002c | Submit job, persist states/events, cancel, recover after coordinator restart, reject stale finalization and deduplicate submission. The test executor is explicitly not training evidence. |
| [MF-002d](https://github.com/AndrewKaranu/ModelForgeV2/issues/27) Recipe template arguments | Claude Code; Codex reviews | MF-002c, MF-003a | Add `chat_template_kwargs` to `ModelRecipe` so rendering never depends on the wall clock (Llama `date_string`, Qwen3 `enable_thinking`). Include it in the config fingerprint. |
| [MF-006b](https://github.com/AndrewKaranu/ModelForgeV2/issues/13) Unsloth worker integration | Claude Code | MF-003a, MF-006a, MF-002d | Run the pinned trainer through the actual worker, stream persisted events, save owned checkpoints/artifacts, and validate restart/reconciliation on real training. Adopt the MF-003a findings: load the base at its pinned revision, mask from rendered prefixes, run dataset and worker preflight, and decide how tool results are encoded. |
| [MF-007c](https://github.com/AndrewKaranu/ModelForgeV2/issues/14) Run and model views | Claude Code; Codex reviews | MF-006a contract merged | Show status, logs, configuration, last contact, errors and produced artifacts; reconnect without losing the run. Integrate real training once MF-006b lands. |
| [MF-004a](https://github.com/AndrewKaranu/ModelForgeV2/issues/15) [Exact-base evaluation](mf-004a-evaluation.md) | Codex; Claude Code reviews | MF-003a | Run one small domain suite against the exact base and adapter with fixed inference settings. Save per-example outputs, protocol and metrics; verify result parsing with known cases. |
| [MF-008a](https://github.com/AndrewKaranu/ModelForgeV2/issues/16) First complete experiment | Codex integrates; Andrew accepts | MF-006b, MF-007b, MF-007c, MF-004a | Dataset → baseline → training → tuned evaluation → comparison → exported reloadable model. Evidence links every artifact to its inputs; exercise interruption/recovery. |

Take MF-006a and the GPU spike in parallel when possible. Andrew's RTX 3070 Ti PC is the first GPU test host. See the [GPU test notes](../development.md#gpu-test-host). Review and merge dependent changes before dispatching the next task.

## Follow-on work

- **MF-004b — OpenRouter and Data Designer spike, with a DeepFabric comparison.** Schedule this after MF-006b and MF-004a. This is a priority, not a dependency. Pin each tool in its own environment. Don't copy Unsloth Studio's setup, which pins Data Designer 0.5.4. Turn off Data Designer telemetry, and check what DeepFabric's PostHog analytics sends before running it. Finish both stages before expanding to all five legacy generation modes.
  1. **Integration.** Run one structured, multi-turn recipe with a few tool calls through the first provider adapter, and produce a validated dataset artifact. First, try a local OpenAI-compatible endpoint backed by that adapter. Verify full model IDs, model capabilities, routing, secret handling, usage, and preserved roles and tool calls. Include invalid rows. Keep each rejected or missing row with its reason, and publish only valid rows. Stop and resume a run. Then change the custom code, including a value captured by a closure, and confirm that ModelForge doesn't reuse old results. Use fixtures and one opt-in live request. If Data Designer can't meet these requirements, run the same checks with DeepFabric before choosing a tool.
  2. **Tool-calling comparison.** Get Andrew's approval and a spending limit before any more live requests. Check that DeepFabric meets the same integration requirements. Then run both tools with the same model, tool definitions, number of examples, and spending limit. Compare valid rows, correct tool calls and arguments, duplicates, variety, and cost per accepted row. Have a person review a sample without knowing which tool made each example. If the results are close, train the same base model on each dataset with the same settings and number of training tokens. Use several seeds, and evaluate on the same separate, human-checked examples. Get separate approval before this training.

  Keep Data Designer as the default if it meets the integration requirements. Use DeepFabric for tool-calling recipes only if it is clearly better and also meets them. Record the versions, results, and decision.
- **MF-004c — Harbor task and verifier spike.** Run one task with a separate verifier and export a normalized result.
- **[MF-003b](https://github.com/AndrewKaranu/ModelForgeV2/issues/28) — Second and third model families.** Verify Qwen3 and then Gemma 3 with the Unsloth runtime: template prefix stability and reasoning policy, system-role support, tool formats, special tokens, LoRA module names, precision, VRAM, reload, and resume. Multi-GPU waits for cloud workers.

These spikes can proceed independently of MF-008a. After the first experiment, decompose legacy parity into short tasks, then expand data recipes and benchmark coverage.

## First dispatch prompts

**Claude inventory** — “Read the architecture and both legacy repositories. Implement MF-001a. Produce a behavior-to-acceptance checklist in docs/parity.md, including local Docker/Jupyter, remote backend, Colab/Gist, providers, generation, datasets, arena, and publishing. Mark unverified backend behavior. Limit edits to the checklist.”

**Cursor journey** — “Read the architecture and MF-001b. Help me specify the import, preview, validate, save, and reopen journey using representative conversation and tool-call fixtures. Cover empty, invalid, loading, failed, and successful states. Start with a compact sketch. Implement API-dependent behavior after MF-002b.”
