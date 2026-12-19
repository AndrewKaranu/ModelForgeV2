# Configure Linux Browser Apply (#69)

**Off by default.** Both the normal `modelforge start` command and the local ASGI factory support explicit operator setup on Linux x86-64 (including supported WSL2). No Apply/activate route is mounted when it is turned off. Existing manual `--runtime` and `MODELFORGE_SFT_RUNTIME` still work. Nothing here installs drivers, system packages or remote runtimes.

## Independently pin the release

Prepare a reviewed, local release bundle, a runtime payload file tree, the payload manifest, and their canonical [release descriptor](compute-release-binding.md). The bundle layout is described in [the release bundle notes](compute-release-bundle.md); the stage files, lock and recipes in the payload must be named and hash-pinned in the payload manifest. Keep the whole input set outside managed runtime storage. Do not give the browser any of these paths.

From the release authority, obtain the descriptor SHA-256 **over a separate trusted channel**. Do not calculate or copy a pin from the same untrusted artifact download, config directory, payload or state directory. No default pin, automatic update channel or signature key is provided.

Create an operator-owned JSON file. All paths must be absolute and resolved (no symlinks); `uv` is the operator-installed executable, outside both release inputs and managed storage. Use a distinct name for each release.

```json
{
  "schema": 1,
  "name": "reviewed-linux-release",
  "bundle": "/srv/modelforge/releases/reviewed/bundle",
  "descriptor": "/srv/modelforge/releases/reviewed/descriptor.json",
  "payload_manifest": "/srv/modelforge/releases/reviewed/runtime-payload.json",
  "payload_members": "/srv/modelforge/releases/reviewed/payload",
  "uv": "/home/operator/.local/bin/uv"
}
```

In the launcher shell, set both values and run the ordinary commands:

```sh
export MODELFORGE_RUNTIME_APPLY_CONFIG=/path/to/operator-runtime-apply.json
export MODELFORGE_RUNTIME_DESCRIPTOR_SHA256='<64 lowercase hex from the release authority>'
uv run --locked modelforge check
uv run --locked modelforge start
```

`check` verifies the selected configuration, bundle and payload bytes without writing installer state or running the installer. If a configured pin is invalid, startup refuses: supply the correct operator configuration, or unset **both** values to resume without managed Apply.

## Apply, activate, then restart

1. Open **Settings → Compute & Storage → Apply locked runtime (preview)**. Review the operator-pinned release and confirm the install explicitly. The installer runs fixed, locked `uv sync` in a private per-job directory below `runtime-apply` in the selected data folder. uv may download pinned packages and managed Python; the installer does not share the user's usual uv cache or inherit credentials. The running controller and its runtime are not changed. Reloading Settings recovers the saved install for the same release. Use **Retry install** if the approval was recorded but the install never started.
2. An install that exits successfully may be activated with a **new confirmation for activation**. Activation verifies the pinned payload again, publishes it privately without replacing any existing release, verifies the candidate interface, then atomically updates the pointer. The prior runtime files are not overwritten. If the synchronous post-switch check fails, rollback only acts on the pointer the app just installed. It restores the earlier pointer’s original identity so its trusted activation remains usable after restarting. If saving the result fails after the pointer may have moved, status reports **unknown** and keeps the previous pointer's verified backup. A later status check or normal restart rechecks the pinned evidence and syncs the pointer and journal before reporting the switch as active. If rollback itself failed, status stays **unknown** and retains that backup for operator inspection; ModelForge does not silently retry the rollback or adopt the failed candidate.
3. Stop and restart the same launcher with the same configuration. It verifies the matching install record, trusted activation evidence, the pointer identity, payload bytes and exact assigned environment, and loads the *resolved release directory*, not the mutable pointer. The old controller never hot-swaps. If a restart finds the pointer had switched before the activation journal was finalized, it only confirms the already-completed switch when the same pinned evidence verifies; it does not switch again or roll it back automatically.
4. Install/activation status does **not** verify GPU training. The app continues to report GPU unverified for this operation. Verify the activated runtime separately with a local GPU training run and offline adapter reload.

Before rotating to a new pin when a previous managed runtime is active, explicitly start with the previously verified runtime directory using `--runtime` (or `MODELFORGE_SFT_RUNTIME` for the ASGI factory). This is a deliberate operator override while installing the new release. After activating it, remove that override and restart on the new pin. The launcher refuses to infer that an old pointer is trusted by a new pin. Preserve the prior release if you need to return to it. Default-off ignores managed state entirely; use an explicit manual runtime if desired.

## Faults and scope

Closing the browser does not stop an install. A normal controller shutdown asks only its own runner to stop outstanding installs; it does not signal a process based on a saved ID. After an abrupt stop, an install with uncertain process evidence is not relaunched or activated automatically. Inspect the saved job state before any operator recovery. A confirmed ordinary rollback removes only its own unchanged candidate directory, allowing a fresh attempt at the same release name. If evidence is incomplete or the candidate is no longer the same, it stays in place for operator inspection instead of being replaced. Use private state; the lock serializes cooperating ModelForge writers, not arbitrary programs running as the same user.

The normal-launcher regression uses actual local HTTP, Chromium and a disposable stand-in executable. It does not fetch packages, use a real GPU, verify distribution signing, or substitute for repeating the isolated real-browser locked install, restart, GPU training and independent reload on the integrated launcher.
