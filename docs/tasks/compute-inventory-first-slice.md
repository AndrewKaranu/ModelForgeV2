# Compute & Storage inventory, first slice (#69/#70)

Status: Review

Owner/tool: Claude Code (worktree `compute-inventory`, branch `compute-local-inventory`)
Reviewer: Parent task
Issue or PR: #69, #70. The issue text was not read in this session (see Remaining uncertainty).
Base commit: `4d927e2`

## Outcome

A user on any machine can open **Settings → Compute & Storage**, see that CPU test runs work, see why training can or can't start, see one concrete next step, and recheck after changing the machine. The page separates what was observed now, what is only configured, and what only a run can show.

## Scope

Allowed paths: `packages/modelforge/compute_inventory.py`, `worker_preflight.py` (a timeout parameter), `api.py`, `cli.py` (shared constants), `scripts/export_run_openapi.py`, `contracts/runs.openapi.json`, `apps/web/src/api/generated/runs`, `apps/web/src/settings`, small edits in `main.tsx` and `start-run-page.tsx`.

Shared contract: `contracts/runs.openapi.json` gains `GET /api/compute/inventory` and `POST /api/compute/inventory/recheck`. Only the `runs` client was regenerated. `dataset-import` is unchanged.

Non-goals: installs, privilege escalation, system dependency changes, remote workers, provider calls, GPU runs, reading `~/.modelforge`.

## Design notes

- `check_host` gained `compile_timeout`. The inventory passes 8 seconds. The default for the worker is still 60.
- The probe runs `check_host` in a fixed child (`python -I -c …`) in its own session. The whole probe is limited to 20 seconds, then the child's process group is killed and the child is collected. The group is also killed after a normal exit, to catch a compiler helper that outlived a timeout. The child's answer goes to an unnamed temporary file, because a leftover helper can hold a pipe open. A child that can't be collected blocks new probes instead of piling up. The `probe=` seam is unchanged.
- `GET` returns the last host probe and probes once if there is none. `POST …/recheck` probes again, at most once every 5 seconds (`429`, `Retry-After`, `recheck_too_soon`). Storage is always measured again.
- Concurrent requests share one probe. The probe and the free-space read run in their own daemon threads, one at a time, not in the shared threadpool. The route dependency is `async` for the same reason, because FastAPI runs a plain `def` dependency in that pool.
- Probe messages are never copied. The inventory maps issue codes to fixed text. An unknown code gives `host_incomplete` with a `recheck` action and its own "Other host checks" row, not a compiler message.
- The build-tools check is the controller's Python. The runtime's own Python is only checked by its worker. `recreate_runtime_environment` and its `rm -rf` command are gone. `fix_python_headers` has no command.
- Low space is the next action only when the platform, driver and build tools are fine.
- Storage thresholds moved from `cli.py` to `compute_inventory.py`. `check` and the page share them.
- The inventory doesn't use the ledger, so it can't show that a past run's preflight succeeded. Using it to mark the runtime as demonstrated is a follow-up.

## Follow-up: app-managed runtime install

Not implemented. See [the development guide](../development.md#see-what-this-machine-can-do-in-the-browser).

## Verification

See the handoff report for commands and results.

## Remaining uncertainty

- Not run on Linux x86_64, with an NVIDIA driver, or in WSL2. The Linux compiler and driver paths were tested with scripted probes, and the real probe only ran on macOS, where it reports `unsupported_platform`.
- No GPU run was made, so nothing here shows trainer, checkpoint or numerical compatibility.
