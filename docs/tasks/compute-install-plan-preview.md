# Compute install plan preview (#69/#70, on top of #79)

Status: Review

Owner/tool: Claude Code (worktree `compute-install-plan`, branch `compute-install-plan`)
Reviewer: Parent task
Issue or PR: #69, #70, #79. The issue text could not be read in this session (see Remaining uncertainty).
Base commit: `f3c50c5`

## Outcome

On **Settings → Compute & Storage**, a user sees a read-only preview of the app-managed runtime install: which steps are already present, which are missing, which are theirs to do on the OS, the exact folder the app would own, the likely download size or that it is unknown, and the prerequisites. Nothing is installed, downloaded or run, and nothing can apply the plan.

## Scope

Allowed paths: `packages/modelforge/compute_install_plan.py` (new), small edits in `compute_inventory.py` (a `runtime_facts` seam), `api.py`, `scripts/export_run_openapi.py`, `contracts/runs.openapi.json`, `apps/web/src/api/generated/runs`, `apps/web/src/settings`, tests, `docs/development.md`.

Shared contract: `contracts/runs.openapi.json` gains `GET /api/compute/install-plan` and the components `InstallPlan`, `InstallStep`, `InstallScope` and `DownloadEstimate`. Only the `runs` client changed. `dataset-import` is unchanged.

Non-goals, kept: no apply route or button, no `uv` run, no model pull, no OS or `~/.modelforge` access, no GPU or remote host.

## Design notes

- The plan is a pure function of the inventory the controller already has and a few read-only facts (`RuntimeFacts`). The facts reader is injectable, so tests and the browser harness never touch a real runtime folder, `uv` or the network.
- The size comes from `runtimes/unsloth/uv.lock` (recorded file sizes). It is an upper bound, and any package without a size makes it unknown. Python and uv's cache are always unknown, because reading uv's shared folders is out of scope here.
- `REQUIRED_PYTHON` is checked by a test against the runtime's `pyproject.toml`, `uv.lock` and `.python-version`.
- A different Python in `.venv` is `blocked`, never repaired.
- The installer foundation (`AppCommand`, `CommandRunner`, `RecordingRunner`, `commands_for`, `apply_plan`) is not reachable from any route. The module imports no process API, and a test checks that no other module mentions `apply_plan`.
- `contracts/runs.openapi.json` was written by hand and the client was regenerated from it with `tools/api-codegen`, because Python could not be run in this session. `tests/test_run_contracts.py::test_exported_schema_matches_the_router` is the authority. If it fails, run `uv run --locked python scripts/export_run_openapi.py`, then `npm --prefix tools/api-codegen run generate`.

## Verification

Run in this session:

- `npm --prefix apps/web run typecheck`: passed.
- `npm --prefix apps/web test`: 155 passed, including the new `tests/compute-plan.test.mjs`.

Not run (Python and a controller could not be started here). The parent should run:

- `uv run --locked python -m unittest tests.test_compute_install_plan tests.test_compute_inventory tests.test_compute_gpu tests.test_run_contracts`
- `npm --prefix apps/web run test:e2e` (the four new tests are at the end of `e2e/compute-settings.mjs`, and the browser harness gained `facts.json` and `MODELFORGE_TEST_FREE_GIB` in `tests/compute_controller.py`).

## Review follow-up

- A `.venv` with a Python is `environment_unverified` ("Found, not verified"), never installed, current or green. Its Python version comes from `pyvenv.cfg` or is unknown, its platform is always unknown, and its download is unknown.
- A failed preview refresh clears the older plan and shows the error.
- The `git restore` command is gone. A missing runtime definition has no command.
- The size is a `lock_estimate` ("Lockfile package estimate"), unknown when wheels exist but none is known to fit, and it says it leaves out Python, source builds, base models and caches.
- The driver and build-tool text says they can block training and don't necessarily block every package install.
- Plan text is fixed copy. A test feeds probe messages that hold paths and tokens and checks none reach the plan.
- Exporter and codegen were run. Python (`test_compute_*`, `test_run_contracts`), web typecheck and unit tests, and `e2e/compute-settings.mjs` (16 tests) were run in this follow-up.

## Remaining uncertainty

- None of the new Python or Chromium tests have been run. Expect to fix small mistakes.
- The hand-written OpenAPI JSON may differ from the exporter's output in formatting.
- Issues #69, #70 and #79 were not read (`gh` needed approval), so the plan's wording follows the repository's docs and the existing inventory slice.
- On a real Linux host, whether `.venv/bin/python` and `pyvenv.cfg` show the Python as expected hasn't been seen.

## Next step

A separately reviewed apply slice: a bounded real `CommandRunner` (no shell, own process group, time limit, fixed environment, like the GPU test), a durable job, consent and progress in the page, and an apply route that accepts only the hash of the plan the user saw. Until then the page keeps showing the command for the user to run.
