# ModelForge contributor instructions

## Start with the assigned task

- Read the task and related sections of [the architecture](docs/architecture.md). Find setup and verification commands in [the development guide](docs/development.md).
- Check the branch, base commit, and write scope. Use one worktree per concurrent writer. Give each task separate ports and runtime directories, and coordinate access to the GPU separately.
- Coordinate shared schemas, migrations, lockfiles, and generated clients with the task that owns them. Raise proposed changes before updating dependent implementations.

## GitHub

- Use the GitHub CLI (`gh`) for all GitHub interactions, including reading and updating issues and pull requests, checking GitHub Actions, and calling GitHub APIs with `gh api`. Use Git for repository operations such as commits, fetches, and pushes, with `gh` for GitHub authentication.

## Product and engineering constraints

- Build a local application with a browser interface and local or remote workers. Use Unsloth for training.
- Use OpenRouter as the first hosted inference adapter. Keep provider credentials, model IDs, and routing behind the adapter boundary. Store generation context and dataset continuity in ModelForge.
- Preserve and repair legacy workflows as their acceptance cases are recorded. Keep the Streamlit entry point usable during the transition.
- Keep durable jobs independent of the browser. Validate and verify artifacts before publication. Preserve dataset versions, conversation roles, tool calls, and provenance.
- Surface unsupported configurations and verify that training settings reach the runtime. Keep credentials and private example data out of commits, logs, fixtures, and exported notebooks.

## Verify and hand off

- Exercise the task's acceptance cases with the relevant documented commands. Run a real GPU job before claiming trainer, checkpoint, or numerical compatibility.
- Report the task ID, commit or diff, observed verification, remaining uncertainty, and next action. Use the [task template](docs/tasks/template.md) for handoffs and independent review.
