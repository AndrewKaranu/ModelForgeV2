# ModelForge first implementation cycle

Establish the collaboration workflow, deliver persistent dataset import and validation, then connect real Unsloth training. Dependencies below refer to completed, integrated outcomes.

| Task | Status | Owner and next action |
|---|---|---|
| MF-000a | Review | Codex prepared the bootstrap branch. Andrew reviews and integrates it. |
| MF-001a | Ready | Claude Code audits the original and V2 repositories. |
| MF-001b | Ready | Andrew uses Cursor to sketch import, preview, save, and reopen. |

Use this table for live status until tasks are moved to GitHub Issues. Record issue links when migrating the queue.

## Wave A Establish the project

| Task | Proposed owner | Depends on | Outcome and acceptance |
|---|---|---|---|
| MF-000a Repository bootstrap | Codex with Andrew | Confirm canonical checkout | Preserve the old app and add the web and Python scaffold, shared instructions, documented setup and checks, CPU CI, and a task queue. A clean checkout runs the documented CPU checks without a GPU. |
| MF-001a Legacy parity inventory | Claude Code | Source snapshots available | Map both repositories' UI actions and data formats to acceptance cases. Identify missing remote-backend source. Preserve unknowns explicitly. Write docs/parity.md; no application changes. |
| MF-001b First user journey | Andrew in Cursor | Source/plan available | Specify import, preview, invalid-row handling, save, and reopen states with a small example dataset. A sketch is sufficient before contracts exist. |

MF-001a and MF-001b may proceed while bootstrap runs because they do not require competing application implementations. One agent writes each document. Andrew identifies available GPU hardware and access during this wave; lack of a GPU does not block the CPU slice.

## Wave B Agree on the first contracts

| Task | Proposed owner | Depends on | Outcome and acceptance |
|---|---|---|---|
| MF-002a Dataset and artifact contracts | Codex; Claude reviews | MF-000a, MF-001a, MF-001b | Canonical conversation rows, source IDs, validation errors, immutable dataset manifest, and artifact checksum. Valid, invalid, multi-turn and tool examples serialize without losing information. |
| MF-002b Import API contract | Codex; Cursor consumer review | MF-002a | Typed import/preview/publish/reopen responses, stable error codes, and generated client/fixtures. UI and backend use the same contract. |
| MF-002c Training and run contracts | Codex; Claude reviews | MF-002a | Minimal SFT training spec, model recipe, run states/events, checkpoint and model-artifact manifest. Define unknown/unsupported settings and requested/resolved config. Avoid designing all future RL schemas now. |

Shared contracts have one writer. Merge them before implementations depend on them. A schema fixture is a contract example, not a working backend.

## Wave C Implement two independent sides

| Task | Proposed owner | Depends on | Outcome and acceptance |
|---|---|---|---|
| MF-005a Immutable artifact publication | Codex | MF-002a | Stage, checksum, atomic manifest publication, stale-parent rejection. Interrupted/failed publication never appears saved; dataset bytes remain unchanged across versions. |
| MF-007a Import and preview UI | Andrew with Cursor | MF-002b | Import mapping, conversation/tool rendering, validation errors, accepted/rejected counts, and save/reopen states against contract fixtures. Keep fixture mode explicit. |

Claude reviews these changes against the shared contract and meaningful failure cases. While either writer pauses for review, Claude may perform the bounded MF-003a spike below in its own worktree. Keep no more than two coding tasks active.

## Wave D Integrate the CPU slice

| Task | Proposed owner | Depends on | Outcome and acceptance |
|---|---|---|---|
| MF-005b Dataset API and persistence | Codex | MF-005a, MF-002b | Implement real import/preview/publish/reopen endpoints and metadata migrations; verify API behavior against fixtures. |
| MF-007b Connect UI to the real API | Cursor; Claude reviews | MF-007a, MF-005b | Remove fixture dependence from the user flow. Browser test imports data, sees invalid rows, freezes valid rows, restarts the service, and reopens the same version. |

Demo gate: Andrew completes the flow without editing code. This is the first integrated capability, not a complete training release.

## Wave E Add real training and evaluation

| Task | Proposed owner | Depends on | Outcome and acceptance |
|---|---|---|---|
| MF-003a Unsloth compatibility spike | Claude Code; Codex reviews | MF-002c and GPU access | Pin runtime, inspect supervised tokens, train a tiny fixture, save/reload, and demonstrate compatible checkpoint restore. Record model revision, hardware, dependencies, commands, loss and outputs. If GPU access is missing, leave GPU verification pending. |
| MF-006a Durable jobs with a CPU executor | Codex | MF-005a, MF-002c | Submit job, persist states/events, cancel, recover after coordinator restart, reject stale finalization and deduplicate submission. The test executor is explicitly not training evidence. |
| MF-006b Unsloth worker integration | Claude Code | MF-003a, MF-006a | Run the pinned trainer through the actual worker, stream persisted events, save owned checkpoints/artifacts, and validate restart/reconciliation on real training. |
| MF-007c Run and model views | Cursor | MF-006a contract merged | Show status, logs, configuration, last contact, errors and produced artifacts; reconnect without losing the run. Integrate real training once MF-006b lands. |
| MF-004a First evaluation adapter | Codex | MF-003a | Run one small domain suite against the exact base and adapter with fixed inference settings. Save per-example outputs, protocol and metrics; verify result parsing with known cases. |
| MF-008a First complete experiment | Codex integrates; Andrew accepts | MF-006b, MF-007b, MF-007c, MF-004a | Dataset → baseline → training → tuned evaluation → comparison → exported reloadable model. Evidence links every artifact to its inputs; exercise interruption/recovery. |

Take MF-006a and the GPU spike in parallel when possible. Andrew's RTX 3070 Ti PC is the first GPU test host. See the [GPU test notes](../development.md#gpu-test-host). Review and merge dependent changes before dispatching the next task.

## Follow-on work

MF-004b is the Distilabel artifact-exchange spike; MF-004c is the Harbor task/verifier spike. Keep their runtimes separate and their scopes small. Neither blocks MF-008a. After the first complete experiment, decompose legacy parity into short tasks, then expand data recipes and benchmark coverage. Executable task builders and RL follow the gates in the overhaul plan.

## First dispatch prompts

**Claude inventory** — “Read the architecture and both legacy repositories. Implement MF-001a. Produce a behavior-to-acceptance checklist in docs/parity.md, including local Docker/Jupyter, remote backend, Colab/Gist, providers, generation, datasets, arena, and publishing. Mark unverified backend behavior. Limit edits to the checklist.”

**Cursor journey** — “Read the architecture and MF-001b. Help me specify the import, preview, validate, save, and reopen journey using representative conversation and tool-call fixtures. Cover empty, invalid, loading, failed, and successful states. Start with a compact sketch. Implement API-dependent behavior after MF-002b.”
