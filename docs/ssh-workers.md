# Set up and troubleshoot an SSH worker

A worker is a Linux or WSL2 machine you own, reached from the controller over SSH. This guide covers the part that works in this version: **pairing** (called enrollment in the app), the **saved worker list**, and the **read-only connection check**. Training dispatch and remote export are not wired yet.

Keep the controller on loopback. Enrolling a worker does not open the controller to the network, and it does not make the worker reachable from the browser.

## What works today, and what each result proves

| Feature | Status | What it shows | What it does not show |
|---|---|---|---|
| CLI enrollment (`modelforge worker enroll`) | Available | One handshake succeeded with the pre-pinned host key and dedicated key; a local profile was saved. | That training, evaluation, or export can run on the worker. |
| Browser enrollment (**Settings → Compute & Storage → Saved SSH workers**) | Available on a POSIX controller | The fingerprint you confirmed matches the configured pin, and one fixed handshake succeeded; a local profile was saved. | That the worker has a GPU, a runtime, data, or a route back to the controller. |
| Saved worker list | Available | The public facts saved at enrollment: worker ID, protocol version, agent version, and capabilities. | A current connection, current agent version, reachability, runtime, or GPU. |
| **Test connection** | Available | One fresh read-only handshake matched the saved profile, or failed in a named way. | Training readiness, or that the worker stayed reachable after the check. |
| Training and evaluation dispatch | **Not wired yet** | Nothing. No attempt is prepared or launched over SSH. | - |
| Journal, checkpoint, and artifact transfer over SSH | **Not wired yet** | Nothing. | - |
| Adapter export from a remote worker | **Not wired yet** | Nothing. **Download adapter ZIP** remains a local action on a completed run. | - |

The provenance is deliberately narrow:

- **Pairing evidence** is a successful handshake at one moment, saved in a profile on the controller.
- **Read-only status evidence** is either that saved handshake (the list) or one new handshake you asked for (**Test connection**).
- **Training and export** have no remote evidence in this version. Do not read a saved worker or a green **Matches enrollment** badge as training readiness.

## Supported setup

The supported configuration is bounded and explicit. Other setups may appear to work, but this version does not verify them.

**Controller**

- A POSIX controller account: Linux, macOS, or WSL2 Linux. On a native Windows controller, enrollment stays disabled and the saved list reads as unavailable.
- `/usr/bin/ssh` present. The client does not search `PATH` or accept another SSH binary.
- A local POSIX filesystem for the data directory. Keep it out of network shares and Windows-mounted paths such as `/mnt/c`.
- The controller still listens on `127.0.0.1`. Use the browser on the same machine, WSL2 localhost forwarding, or an SSH tunnel to the controller.

**Worker**

- Linux x86_64 or WSL2 Linux with a running OpenSSH server.
- The same ModelForge release installed on both sides. Enrollment compares the agent's installed package version with the controller's, and a mismatch is refused.
- `modelforge-agent` available to the forced command. Because the session is non-interactive, use an absolute path in the forced command if the program is not on the non-interactive `PATH`.
- A dedicated account and a private scratch root on a local POSIX filesystem. The scratch root, its `attempts` folder, and every attempt folder must be owned by that account and private to it. Do not use `/mnt/c` or a network share.
- Host key type Ed25519, RSA, or ECDSA NIST P-256, P-384, or P-521. One plain host key for the exact destination, with no wildcard or hashed hostname.
- Public-key authentication. The controller offers only the configured private key.
- The agent is started by a forced command. This example is for the **worker operator** to review and place in the worker account's `authorized_keys`; ModelForge never edits it:

  ```text
  restrict,command="modelforge-agent --host-id worker-1 --scratch-root /home/trainer/.modelforge-agent" ssh-ed25519 AAAA...controller-public-key
  ```

  `restrict` disables forwarding, agent forwarding, X11 forwarding, PTY allocation, and `~/.ssh/rc` where OpenSSH supports it, and `command=` forces the agent instead of a shell. On an older server, use the equivalent explicit `no-pty,no-port-forwarding,no-agent-forwarding,no-X11-forwarding,no-user-rc` options before `command=`. The `--host-id` value must match the ID you use in ModelForge.

**Not supported**

- A native Windows controller, or a worker that is not POSIX.
- Password or keyboard-interactive login, an `ssh-agent` key, a key that prompts for a passphrase, SSH certificates, or a jump host.

  The client runs with `BatchMode=yes` and `IdentityAgent=none`, ignores your SSH configuration with `-F /dev/null`, and sets `CertificateFile=none`. The dedicated key must therefore be usable without an interactive prompt.
- Trust-on-first-use. Do not accept a fingerprint from the same connection you are trying to trust, and do not derive it with `ssh-keyscan`.
- Hashed `known_hosts` names, wildcard patterns, multiple keys for one destination, or more than one pin line.
- A shared account, a world-writable scratch folder, symlinked parents, or a Windows-mounted scratch root.
- Training, evaluation, journal transfer, or export on an enrolled worker in this version.
- Exposing the controller on a public interface. The local request checks are not authentication.

## Step 1: obtain the host fingerprint independently

Get the worker's SSH host-key fingerprint from a source other than the connection you are about to trust:

- the worker operator, through a separate trusted channel;
- a provider console or physical console; or
- the worker's own console, where the operator reads the public host key file.

The value ModelForge accepts is the standard OpenSSH SHA256 fingerprint: `SHA256:` followed by 43 base64 characters, with no trailing `=`.

```text
SHA256:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA
```

On a machine that already has the trusted public key file, an operator can compare locally:

```sh
ssh-keygen -lf /absolute/path/to/preverified-known-hosts
```

The fingerprint field accepts only the `SHA256:` value, not a key or a value with a comment. In browser enrollment, a mismatch is refused before any SSH connection is made.

## Step 2: prepare the pin and the client key

The pin is a small `known_hosts`-format file containing exactly one plain public key for the exact destination:

- port 22: use the lowercase hostname or address, for example `worker.example ssh-ed25519 AAAA...`;
- another port: use `[host]:port`, for example `[worker.example]:2222 ssh-ed25519 AAAA...`.

The file must be owned by the controller account, writable only by that account, a regular single-link file, and at most 8 KiB. Comments after the key are allowed; a second key, a hashed host, a wildcard, or a marker is refused.

The client key must be:

- dedicated to this controller-to-worker relationship;
- owned by the controller account;
- a private regular single-link file, readable by that account and not accessible to group or others; and
- usable without an interactive passphrase, as explained above.

The private key stays local. ModelForge stores its path in the local profile, checks the file's ownership and permissions, and lets the local `ssh` client open it. The key bytes are not read by ModelForge, copied into the profile, returned in an API response, or sent to the worker.

Use absolute paths with no `~`, shell syntax, or parent traversal. Spaces are allowed by the parser, but simple canonical paths are easier to support.

## Step 3: enroll the worker

Enrollment writes a local profile only after a successful handshake. A failed handshake leaves no profile; if publication is interrupted, a retry either completes it or reports that a profile already exists. An existing ID is never overwritten.

### Option A: browser enrollment (recommended)

Browser enrollment needs an explicit allowlist. It starts disabled; setting an invalid allowlist makes it unavailable rather than partially open. The controller reads `MODELFORGE_SSH_ENROLLMENT` at startup, so set it before starting ModelForge and restart after changing it.

```sh
MODELFORGE_SSH_ENROLLMENT='{
  "worker-1": {
    "host": "worker.example",
    "port": 2222,
    "user": "trainer",
    "known_hosts": "/absolute/path/to/preverified-known-hosts",
    "identity_file": "/absolute/path/to/client-key"
  }
}' uv run --locked modelforge start
```

- The object is keyed by the exact agent IDs, up to 16 entries.
- `port` is optional and defaults to 22.
- IDs are reserved case-insensitively: `local` is refused, and IDs that differ only by case disable the allowlist.
- An unknown field, a malformed value, or malformed JSON makes the whole allowlist unavailable.

Then open **Settings → Compute & Storage → Saved SSH workers → Enroll an SSH worker**:

1. Choose the configured worker ID.
2. Paste the independently obtained `SHA256:` fingerprint.
3. Tick **I independently verified this fingerprint for the selected worker.**
4. Click **Verify and enroll**.

The controller compares the fingerprint with the one public key in the configured pin file. Only a match permits one fixed handshake with a five-second deadline. On success it writes `ssh-workers/<lowercase-id>.json` inside the data directory, in a private folder. The profile contains the endpoint, the verified public pin, the local key path, and the handshake facts.

The confirmation token is single-use. An accepted confirmation consumes it even when verification fails, so a retry needs a fresh page or a refreshed form. The controller allows one enrollment at a time and a five-second gap after an attempt finishes. A busy request is refused, not queued. The allowlist gates new browser enrollments only: if you remove it or change its IDs, saved profiles remain listed and testable, and the CLI can still enroll other IDs.

### Option B: CLI enrollment

From the controller checkout:

```sh
uv run --locked modelforge worker enroll \
  --host worker.example --port 2222 --user trainer --host-id worker-1 \
  --known-hosts /absolute/path/to/preverified-known-hosts \
  --identity-file /absolute/path/to/client-key \
  --data-dir /absolute/path/to/controller-data
```

The CLI **does not take a fingerprint**. It trusts the pin file you prepared in Step 2, so verify that file independently before running the command. It uses the same validation, the same five-second handshake, and the same profile publication as the browser. `--data-dir` defaults to `MODELFORGE_DATA_DIR`, then `~/.modelforge`.

On success it prints `SSH worker verified and enrolled.` and exits 0. On failure it prints a fixed reason and exits 1. The CLI never sends a command to the worker beyond the forced `modelforge-agent` handshake.

## Step 4: read the saved list and test the connection

### Saved worker list

The list is a local, read-only read of `<data-dir>/ssh-workers`. It does not connect, resolve a name, run `ssh`, create a folder, or repair anything.

- **Empty** means no saved entries were found.
- **Listed** means at least one entry was found. Invalid entries are counted and ignored, never shown.
- **Unavailable** means the profile folder could not be read safely.

The response is redacted: it omits the host, user, port, key path, pin, and transport text. It is safe to paste into a bug report.

### Test connection

**Test connection** on a saved worker sends one `POST` for that worker ID with no body and no query. The controller reads the saved profile itself and makes one fixed handshake using the saved pin and the saved local key.

- **Matches enrollment** means the worker answered and its protocol version, agent version, and capabilities match what was saved.
- **Changed** means it answered but those facts differ. The new answer is not shown or saved.
- **Unavailable** groups a missing or unusable profile, a failed verification, and a timeout under one badge. The API reports which of those fixed states applied; the page does not show transport detail.
- **Not tried** means the controller refused because another check is running or the five-second gap has not elapsed.
- **Not checked** means the request did not complete and the page has no result.

The check starts no training and changes nothing saved. It is never automatic: loading the page does not connect, and the page never retries by itself. Only one check runs at a time on the whole controller. A failed or timed-out check counts toward the five-second limit; a refused request does not. If you close the page while a check is running, the controller still finishes it and stays busy until it ends.

## Disconnects and failures

There is no persistent session and no heartbeat. Each enrollment or test is a separate, bounded one-shot SSH call. "Disconnected" therefore means the current call failed or timed out; it is not a stored connection state.

- A check that returns one of the unavailable states keeps **Unavailable**; a changed worker shows **Changed**; a request that never gets an answer shows **Not checked**. In every case the saved profile and the list are unchanged, and the button reads **Test again**; a later page load starts from **Saved, not connected**.
- A timeout means no verified acknowledgment arrived within the five-second deadline. The worker may still have received the handshake. ModelForge does not retry automatically.
- A WSL2 distro that has stopped can time out. Start the distro and its SSH server yourself; ModelForge does not wake it and does not launch a replacement.
- A controller restart keeps the profiles on disk. The browser confirmation token changes, in-memory test results are forgotten, and the page shows **Saved, not connected** again.
- A saved worker whose agent version or capabilities changed is reported as **Changed**. Nothing updates it. To enroll the same ID again, stop the controller, remove only `ssh-workers/<lowercase-id>.json` from the data directory, and enroll again with the new expected facts.
- Because training dispatch is not wired, a disconnect cannot interrupt a remote run. There is no remote run to reconcile.

## Troubleshooting

### Enrollment

| Symptom | Meaning | What to do |
|---|---|---|
| Enrollment says it is disabled. | `MODELFORGE_SSH_ENROLLMENT` is unset, empty, or the controller is not POSIX. | Set a valid allowlist and restart a POSIX controller. |
| Enrollment says the configuration needs checking (`unavailable`). | The allowlist is malformed, has an unknown field, exceeds 16 entries, uses `local`, or repeats an ID case-insensitively. | Fix the whole allowlist and restart. Nothing is partially enabled. |
| `invalid_request` | The ID is not in the allowlist, the fingerprint is not exactly `SHA256:` plus 43 base64 characters, confirmation was not literal `true`, or the request carried an extra field, query, or wrong content type. | Use the form; choose the ID from the list; paste only the fingerprint. |
| `confirmation_expired` | The token was used or the page is stale. | Reload the page and confirm again. |
| `enrollment_unavailable` | Enrollment is not configured, or a local pin, key, or profile path could not be used when confirming. Nothing was saved. | Check the allowlist, the pin and key files, and the data directory. |
| `fingerprint_mismatch` | The pasted fingerprint does not match the one key in the configured pin. No connection was made. | Recheck the independent fingerprint and the pin file. Do not weaken host-key checking. |
| `profile_exists` | That worker ID already has a profile. Existing profiles are never overwritten. | Use a different ID, or deliberately replace the old profile as described under disconnects. |
| `verification_failed` | SSH could not start, the host key did not verify, the key was refused, the agent ID differed, or the agent's version or capabilities did not match. | Check the pin destination, the dedicated key's authorization, the forced command and its `--host-id`, and that both sides run the same ModelForge release. |
| `timed_out` | The handshake did not complete within five seconds. | Check the network, the worker's `sshd`, and whether a WSL2 distro is running. |
| `enrollment_busy` or `enrollment_too_soon` | Another attempt is running, or the five-second gap has not elapsed. | Wait and try again. Nothing was queued. |

### CLI errors

| Message | Meaning | What to do |
|---|---|---|
| `Use an owned, private SSH identity file` | The key is not a regular single-link file you own, has group or other permissions, or could not be opened. | Create a dedicated key, set owner-only permissions, and use its absolute path. |
| `Use an owned known_hosts file with one preverified public key` | The pin file is not a regular single-link file you own, is group- or other-writable, is empty, or is over 8 KiB. | Recreate it with one key and owner-only write access. |
| `The pin must contain one plain public key for the exact SSH destination` | The destination is wrong, the line is not one plain key, or it uses a hashed name, wildcard, or marker. | Use the lowercase host for port 22 or `[host]:port` otherwise. |
| `The preverified SSH public key is malformed` | The base64 or key structure is invalid, or the key type is unsupported. | Copy the public key exactly, with no wrapping or edits. |
| `Enrollment paths must be absolute and contain no parent traversal` | A path is relative or contains `..`. | Use canonical absolute paths. |
| `Enrollment paths must have trusted parent directories` | A parent directory is not owned by you or root, or is group- or other-writable without the sticky bit. | Use a private controller folder with trusted parents. |
| `The SSH worker store requires owned, writable directories and a private profile folder` | The data directory or `ssh-workers` folder has unsafe ownership or modes. | Fix the data directory's ownership and permissions; do not share it. |
| `SSH worker agent did not match the expected ID` | The agent answered with a different configured ID. | Align `--host-id` in the forced command with the ID you enrolled. |
| `SSH worker returned an invalid or incompatible handshake` | The protocol envelope, version, or capabilities were wrong. | Use the same ModelForge release on both sides. |
| `SSH worker verification timed out` | The five-second deadline expired. | Check reachability and `sshd`; do not add a longer timeout, which this version does not support. |

### Saved list and Test connection

| Symptom | Meaning | What to do |
|---|---|---|
| The list says the folder could not be read safely. | The data directory or profile folder is unsafe, unreadable, or not local. | Fix ownership and modes; keep the data directory on a local POSIX filesystem. |
| Invalid entries were ignored. | Files in `ssh-workers` are not valid version 1 profiles. | Remove only the bad entries after stopping the controller; do not edit good profiles. |
| The list may be incomplete. | More than 64 entries were present. | Keep only the workers you use in this controller's data directory. |
| A worker stays **Saved, not connected**. | You have not tested it. This is not a live connection status. | Click **Test connection**. |
| **Changed** | The worker answered, but its agent version or capabilities differ from the saved profile. | Update the worker to the same release, then deliberately replace the profile. Nothing was changed automatically. |
| **Unavailable** | The profile is missing or unusable, verification failed, or the call timed out. | Check the pin, key authorization, forced command, version, network, and whether the worker is running. |
| **Not tried** | Another check is running, or five seconds have not passed. | Wait for the countdown or the other check. |
| **Not checked** | The request was lost or refused before a result. | Click again; nothing retries by itself. |

## Security boundaries

- **No permissive SSH options are exposed.** The client uses a fixed argument list: no shell, no PTY, no agent, no X11, no forwarding, no multiplexing, and no certificate file. It ignores `~/.ssh/config` with `-F /dev/null`. There is no place to add `-o` options in the allowlist, the profile, or the browser request.
- **The host key is pinned, not trusted on first use.** Each call uses a private snapshot of the validated pin. The original file cannot be swapped between the check and the connection. Strict host-key checking is mandatory.
- **The private key stays on the controller.** Only its local path is saved. The browser never sends a key, pin, host, user, or path during enrollment or a connection test.
- **The worker runs no arbitrary commands.** Enrollment and testing only start the forced `modelforge-agent` handshake. The production agent advertises `probe` and `request_stop` and refuses its internal preparation operations because no authorizer is configured. ModelForge does not open a shell, upload files, or run a training command on the worker in this version.
- **Credentials stay out of requests and logs.** The SSH environment is fixed to `LC_ALL=C`, and worker staging uses an allowlist that excludes provider and Hugging Face credentials. API responses contain fixed text and omit endpoint details, paths, key material, fingerprints, and transport errors.
- **The profile is local and private.** The profile folder is mode `0700` and each profile is mode `0600`. Keep the whole data directory private, because the profile names the local client key.

## Verify without training

These checks need no GPU, no worker login, and no training run.

1. `uv run --locked modelforge check` checks the controller and local training status. It does not enroll or test workers.
2. Follow Step 3 and Step 4. A successful enrollment and a **Matches enrollment** result prove the pinned, read-only path only.
3. To exercise the code's SSH path on CPU, run the SSH suite from the repository root:

   ```sh
   uv run --locked python -m unittest discover -s tests -p 'test_ssh_*.py' -v
   ```

   The suite uses fake exchanges and temporary profiles. It does not contact a worker or use a GPU.

4. An optional loopback test runs a disposable `sshd` as the current unprivileged account on `127.0.0.1`. It needs a host that permits that bind, and it creates and removes its own keys and folders:

   ```sh
   MODELFORGE_TEST_LOOPBACK_SSH=1 uv run --locked python -m unittest discover -s tests -p test_ssh_agent.py -v
   ```

## What is not wired yet

Enrolling a worker does not add it to **Start run**, training options, evaluation, run logs, checkpoints, artifacts, or adapter export. Those paths remain local to the controller. An off-by-default API preview (`MODELFORGE_SSH_LAUNCH_PREVIEW`) can reserve a run for a saved worker, but the production agent still refuses to prepare or launch it; see [Part L](tasks/remote-runner-design.md#part-l-71-browserapi-wiring-for-one-reserved-remote-attempt-preview-default-off). The design history and remaining work are recorded in [the remote runner design note](tasks/remote-runner-design.md).
