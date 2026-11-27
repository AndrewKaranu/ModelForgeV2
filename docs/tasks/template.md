# Task ID and concrete outcome

Status: Backlog / Ready / In progress / Review / Blocked / Done

Owner/tool:
Reviewer:
Milestone:
Dependencies:
Issue or PR:
Base commit:
Branch and absolute worktree path:

## Outcome

Describe one observable behavior and why it matters.

## Context to read

Link the relevant architecture section, decision, contract, and source files. Include only the context needed for this task.

## Scope and boundaries

Allowed implementation paths:
Shared contract/dependency/migration files and their current owner:
Explicit non-goals:
Runtime allocation: ports, database/artifact directory, worker ID, and GPU slot if needed.

## Acceptance evidence

- Normal behavior:
- Meaningful failure/recovery behavior:
- Compatibility or migration requirement:
- Exact checks to run, using documented repository commands:
- GPU/numerical evidence, if required:

## Implementation handoff

Commit SHA and PR/diff:
Changed behavior:
Commands run and observed results:
Evidence/artifact locations:
Checks not run and why:
Open issues and next action:

## Independent review

Reviewed base and head SHAs:
Acceptance criteria checked:
Reproduction attempts and results:
Findings with severity, location, and consequence:
Disposition and unresolved gaps:

## Reusable implementation prompt

Read AGENTS.md and this task's referenced context. Confirm your assigned worktree, base commit, and write scope. Implement this task only and run the relevant acceptance checks. If a shared contract must change, describe the needed change and coordinate with its owner before changing consumers. Keep unrelated work out of the diff. End with the implementation handoff above; distinguish verified results from untested assumptions. Do not mark the task Done until integration and required verification are complete.

## Reusable review prompt

Review the stated base-to-head diff against the task's acceptance criteria. Inspect the implementation and test evidence independently. Prioritize correctness, data loss, invalid ML assumptions, recovery, and missing integration. Try a relevant counterexample where practical. Report concrete findings with locations and consequences; distinguish blockers from optional improvements. Do not edit the author's working tree or rewrite the feature. State the exact head commit reviewed and checks you could not perform.
