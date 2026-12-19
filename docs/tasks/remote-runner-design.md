# Remote runner (#71) and Runpod lifecycle seam (#72): design note

Status: Design draft for review. Parts C–H record the #71 implementation slices.

Owner/tool: Claude Code
Reviewer: unassigned
Milestone:
Dependencies: [MF-006a durable jobs](mf-006a-durable-jobs.md), [MF-006b worker](mf-006b-unsloth-worker.md), [overhaul plan, remote compute](../overhaul-plan.md#installation-and-remote-compute)
Issue or PR: #71 (remote runner), #72 (Runpod seam), #76 (draft design).
Base commit: `4d927e2`
Branch and worktree: `compute-remote-design`, `/Users/andrewkamami/.hermes/cache/scratch/mf008a.5ya3yVfK/compute-remote`
Write scope: this file only.

**Part A** describes the proposed feature. **Part B** records the evidence from the original design review. **Parts C–H** record the implementation slices.

---

# Part A. Feature design (proposed, unverified)

## A1. What the code does today

Taken from reading the source. Nothing was run.

- `LocalAttemptHost` (`local_attempt_host.py`) is the whole seam. Its docstring says a remote host "would offer the same methods over an authenticated connection" without shared paths. The controller-side methods are `prepare`, `launch`, `probe`, `has_started`, `request_stop`, `kill`, `last_contact`, `read_messages(after)`, `open_output_file`, `read_output(offset)`, `discard_checkpoint`, `discard_files` and `attempts_to_clean`.
- The messages are already transport-ready. `worker_protocol.py` has a numbered journal (`WorkerMessage`) with `attempt_id` and `fence`, and a `key` that pins a number to exact content. Files are named by relative path with a sha256.
- The controller already verifies what it pulls. `SftCoordinator._collect` streams outbox files into `artifacts.put(expected=...)`, which checks size and sha256. The ledger's `apply` is idempotent by message number and key, and rejects a wrong attempt or fence.
- `mark_launched` is written **before** the launch (`job_ledger.py:784`), so a stopped controller can't forget a launch. `mark_released` is written only after every process has exited.
- The coordinator reconciles by polling `probe`. It never sends a saved PID a signal.

## A2. Gaps the remote case exposes

These are the places where the local assumptions would be wrong over a network.

1. **No "can't tell" state.** `ProcessState` is `not_started | running | orphaned | exited`. An unreachable host must not map to any of them. If it mapped to `not_started`, the coordinator would relaunch. If it mapped to `exited`, `_manage` would record `_DISCONNECTED` and interrupt the run (`sft_jobs.py:352`). **Proposal:** add `unknown`. `_manage` does nothing for it: no launch, no interrupt, no release.
2. **The coordinator is typed to the local class.** `available` reads `host.command` and `host.evaluation_command` (`sft_jobs.py:165`, `:426`). `is_starting` and `kill_launched` only mean something for a child process of this controller. **Proposal:** extract an `AttemptHost` protocol. Replace the command attributes with `supports(kind)`. Remote implementations return `False` from `is_starting` and make `kill_launched` a no-op, because the remote agent owns its processes.
3. **`attempt_id` is not validated.** `_folder` is `self.root / attempt_id`. That's fine when the controller is the only caller. A remote agent must accept only a single safe path component, or a bad request could escape the attempts folder.
4. **`prepare` returns early if the folder exists** without comparing specs. A remote `prepare` must compare the stored `spec.json` bytes with the request and fail loudly on a difference.
5. **Kill timing is in controller memory.** The coordinator starts the monotonic grace period after `request_stop` returns. The SSH adapter must return only after it receives an acknowledgment. An ambiguous response must raise so the next tick can try again.
6. **`worker_id` is the string `"local"`.** The column exists in `run_attempts`, but nothing resolves a host from it. After a restart, an attempt must be reconciled against the host that launched it, never against whatever host is currently configured.

## A3. Smallest first remote: a user-owned WSL/Linux machine over SSH

**Scope:** one machine the user owns and controls, running Linux or WSL2 with the Unsloth runtime already installed. The user pairs it once. The controller then runs attempts on it through the same host protocol. No provisioning, no billing, no controller on the remote side.

**Transport (proposed): one-shot SSH exec of a forced-command agent.**

- Each host operation is one short `ssh` invocation of `modelforge-agent`. The JSON request names the operation. Future file transfers can also carry an input or output stream.
- The agent is a thin wrapper that calls a real `LocalAttemptHost` rooted at a private directory on the remote machine. So the remote semantics are the local semantics, already exercised by the existing tests.
- Every call is independent and all state is in the remote attempt folder. Reconnecting is therefore just the next call. There is no session to resume.
- The controller sends one batched `status(attempt_id, after, output_offset)` per tick (probe, journal messages after the cursor, heartbeat, output chunk) so polling at 0.5 s doesn't cost five handshakes. Connection reuse (`ControlPersist`) is an optional optimization, not a requirement.

**Why SSH rather than an HTTPS agent:** it adds no listening port and no enrollment-token store. It matches the overhaul plan's first workflow ("authenticated worker connection over an SSH tunnel"). The project already used SSH to the user's PC for earlier GPU sessions. The cost is process-per-call overhead and reliance on the user's `sshd` (see the WSL note below).

### Verified identity (three separate claims; don't merge them)

| Claim | Proposed mechanism |
|---|---|
| **Authenticated:** this controller may use the host | A dedicated key pair, restricted in the remote `authorized_keys` to a forced command (`command="modelforge-agent",restrict`): no shell, no forwarding. |
| **Verified identity:** the host is the one the user paired | The paired SSH host key is the root of trust. Pairing shows its fingerprint to the user and pins the key in a controller-owned `known_hosts` with `StrictHostKeyChecking=yes`. The agent's `host_id` serves only as a misrouting check once the dispatcher loads an independently stored ID, refuses mismatched requests before dispatch, and returns the stored ID. |
| **Capable:** the runtime can train | Not identity. It comes from the existing preflight and `RuntimeFingerprint` pinned in `ValuesPinned`. |

The controller never forwards its agent, tokens or environment. The worker environment stays the existing allowlist (`worker_environment()`), now built on the remote side. Provider and Hugging Face credentials never enter a spec.

### Scoped artifacts

- **Inputs, controller to host:** only the files named in the attempt's `AttemptSpec` are uploaded, each as `put_input(attempt_id, path, size, sha256)`. The agent writes with `copy_new`, checks size and sha256 (`measure_files`), and keeps the file only if they match. It has no access to the controller's artifact store and can't list anything.
- **Outputs, host to controller:** the controller pulls only paths a journal message named, through `open_output_file`'s existing no-links, regular-file check, under `outbox/`. The controller then verifies against the message's sha256 as it does today. The agent trusts nothing it is told about a size or hash.
- **Bounds:** per-file and per-message byte limits, an operation allowlist, `attempt_id` validation, and every request carries the attempt's `fence`. The agent refuses a mismatch with the stored spec.

### Reconnect and cancel

- **Reconnect:** the durable cursor is `journal_position` (already in the ledger). Output offsets are client-driven. After a drop, the next `status` call resumes. Messages are re-read from the cursor. Duplicates are no-ops in `apply`.
- **While unreachable:** the run keeps its state. The UI shows "host unreachable since T" from `last_contact_at`. There is no relaunch and no interrupt. This follows the overhaul plan: *never launch a replacement merely because a lease expired*.
- **Cancel:** the ledger records the cancel as it does today. The attempt stays `launched` and unreleased, so `worker_active` stays true. Reconciliation retries the idempotent `request_stop` when the host is observable. The coordinator releases after the stop is acknowledged and the process recheck confirms it is safe. The SSH adapter must preserve the acknowledgment timing in A2.5.
- **A running job with no controller:** the remote supervisor already outlives its parent. A job started before the laptop slept can finish, and the controller synchronizes on reconnect.

### Durable idempotency

| Operation | Why a repeat is safe (proposed) |
|---|---|
| `prepare` | Folder present means compare the stored spec hash, then succeed or raise. |
| `put_input` | Same path and sha256 succeeds. Different bytes for an existing path is a conflict. |
| `launch` | The agent verifies the spec checksum, as `LocalAttemptHost.launch` does. Only one start is recorded (`STARTED`), and the locks stop a second supervisor from running. A lost launch ack is retried. |
| `request_stop`, `kill` | File create that ignores `FileExistsError`. |
| journal apply | Existing: number plus content key. |

**Lost response is the case to test hardest:** the agent did the work and the ack never arrived. The controller's rule is *retry the same operation, never choose a different one*. A relaunch decision is only taken from a `probe` that actually returned `not_started`.

### WSL tradeoff worth deciding early

Earlier GPU sessions found that WSL stopped an idle distro and ended the controller; the fix was to hold a connection open with `sleep` ([MF-004a](mf-004a-evaluation.md)). One-shot SSH calls leave gaps with no connection. Training on the remote host could therefore die between polls. The documented outcome is safe: the next `probe` says `exited` without a terminal message, the run becomes a retryable `worker_disconnected`, and it resumes from the last checkpoint. It is still a bad experience. Options are a user-run keepalive step in the pairing wizard, or one long-lived multiplexed session. See decision D2.

## A4. #72: reuse the runner for a paid provider

**Split two concerns.**

- `AttemptHost`: operate attempts on a machine. That is A3, unchanged.
- `HostProvisioner`: obtain and release a machine. A user-owned host is a static provisioner with no lifecycle. A Runpod pod is a provisioner that yields an SSH endpoint, then hands it to the same remote host.

So #72 adds lifecycle (create, wait ready, terminate, list) in front of #71 and adds no new attempt protocol. Provider specifics stay behind the adapter, as AGENTS requires: credentials, IDs and routing in the adapter only.

### Non-duplicate spend

The goal is: **at most one billable instance per attempt, and no instance left running after the attempt ends.**

1. **Write-ahead intent.** Before any create call, insert a `provider_instances` row: `intent_id`, `attempt_id UNIQUE`, provider, state `intended`, a spend cap, and a deterministic tag derived from `intent_id` plus a controller install ID. `UNIQUE(attempt_id)` means a second create for the same attempt is refused by the database.
2. **Create carries the tag** (and a client token if the provider supports one). State goes `intended` to `requested` before the call, then `created(provider_id)` after.
3. **Crash or lost response while `requested`:** the next tick lists by tag. If an instance exists, adopt it. If the list shows none, retry only after a second list confirms. If the provider's listing is eventually consistent, the wait must outlast it. The provider's real consistency behavior is **unknown** and must be established in #72 before the retry rule is chosen.
4. **A retry attempt is a new attempt.** It gets a new instance only after the previous one is confirmed terminated or the user explicitly accepts the risk.
5. **Spend cap checked before create:** hourly rate times maximum duration must fit the run's budget. Both numbers are recorded in the row.
6. **Teardown is what stops billing,** so it's durable and retried: `terminating` until the provider confirms, then `terminated`. It triggers on release, cancel, budget exhaustion, and success once outputs are verified and saved. Collect artifacts before teardown. A forced teardown (cancel or cap) may lose uncollected output, and the UI must say so.
7. **Orphan sweep at startup:** list instances with this install's tag prefix. Show any without a live ledger row. Terminate automatically only those whose ledger row is already terminal.
8. **Unknown is a state.** If the provider can't be reached, spending is assumed to continue. The UI shows it as `unknown, possibly billing`.

### Identity for a fresh instance (the open problem)

A new machine has no host key the user could have confirmed. Trust-on-first-use over the internet is not acceptable for a host that will receive private data. One candidate is for the controller to pass a one-time secret to the instance through the provider's own API (TLS), and have the agent return an HMAC over its host-key fingerprint. That binds the key to the provider channel. This is a **candidate only**. Whether the provider exposes a trustworthy channel or a console-reported key is unknown. It needs #72 research before an approach is chosen.

## A5. Tests: fake transport first

No network and no real SSH. All of this runs in CI on CPU, using the existing stand-in stages (see `docs/development.md`, CPU verification).

**`FakeTransport`:** calls the agent's operation functions in process against a real `LocalAttemptHost` in a temp directory. Because it uses the real host, the journal, locks and file safety are exercised for real. Fault injection per call:

- drop the request before the agent runs;
- drop the response after the agent ran (lost ack);
- deliver the request twice;
- disconnect during an upload or download, or truncate the stream;
- return a changed `host_id`;
- go unreachable and later return;
- split a message batch mid-journal.

Cases to cover first:

1. Unreachable host never relaunches and never interrupts (`unknown` is a no-op).
2. Lost ack on `launch` and on `prepare`: retried, one supervisor, one `STARTED`.
3. Upload truncated or mismatched hash is refused. A partial draft is removed.
4. A pull with a bad hash is refused and never published. Path traversal and link names are refused.
5. The dispatcher refuses every request whose `host_id` differs from its stored ID. The controller rejects responses carrying a different ID.
6. Reconnect resumes from `journal_position` with no duplicate events.
7. Cancel during an outage delivers the stop after reconnect, with grace timing starting at the first ack, and the attempt releases only after `exited`.
8. A restart mid-attempt reconciles against the host recorded for that attempt.

**`FakeProvider` (#72):** scripted create, list, terminate, and cost. Fault injection: create succeeds but the response is lost; create returns a 5xx; list lags; terminate fails N times; the instance disappears. The key assertion is a crash-point sweep: restart the coordinator after each durable write and check that **creates per attempt never exceed 1** and **every created instance ends terminated or listed as orphaned**.

**Later, real SSH (not part of the first change):** a session run with the user's approval against their machine. Out of scope for this note and not yet planned in detail.

## A6. Proposed slices

1. Extract the `AttemptHost` protocol and the `unknown` state. Exercise coordinator recovery with an injected host in Part C.
2. Agent operations and an SSH transport. Fake-binary tests for command construction, forced command, pinning, and stop acknowledgment timing.
3. Host registry, pairing flow, host resolved by `worker_id`. This needs a ledger migration (a new table). Per AGENTS, raise it with the migration owner before building.
4. #72: `provider_instances` table, `HostProvisioner`, `FakeProvider` and the crash-point sweep. A real provider adapter comes after its API behavior is checked.

## A7. Tradeoffs

| Choice | Gain | Cost |
|---|---|---|
| SSH one-shot over a forced command | No new port or token store, stateless reconnect | Per-call handshake, depends on the user's `sshd`, can let WSL idle-stop |
| Agent wraps real `LocalAttemptHost` | Same semantics and tests as local | The agent needs `modelforge` installed on the remote machine |
| New `unknown` state | Can't relaunch or interrupt on a network error | Runs can sit in `running` while unreachable and need a user escape (cancel) |
| Write-ahead intent with `UNIQUE(attempt_id)` | Database-enforced single create | A crash can leave `requested` that needs a provider lookup to resolve |
| Teardown after verified outputs | No data loss on success | A stuck verification keeps an instance billing, so it needs a cap |
| Separate provisioner and host | #72 doesn't touch the attempt protocol | Two interfaces to maintain |

## A8. Decisions for review

| ID | Decision | Recommendation |
|---|---|---|
| D1 | Transport: SSH forced-command one-shot, or a long-lived channel, or an HTTPS agent | One-shot SSH for the first slice |
| D2 | WSL keepalive: user step in pairing, or a long-lived session | User step first. Revisit after seeing idle-stop in practice |
| D3 | Where the host registry lives: new ledger table, or a separate store | Ledger table via the migration owner |
| D4 | Grace for an unreachable host before the UI asks the user to act | Display only. No automatic action for user-owned hosts |
| D5 | `unknown` added to `ProcessState`, or a separate exception | Add `unknown` (explicit in every `match`) |
| D6 | Kill timer starts at the first ack | Yes |
| D7 | #72: auto-terminate orphans, or only report them | Report. Terminate only when a ledger row is terminal |
| D8 | #72: host identity for fresh instances | Open. Needs provider research. Don't use TOFU |
| D9 | Whether the remote needs the same checkout of `modelforge` | Yes, same version, checked at pairing |

## A9. Non-goals

No always-on remote coordinator. No browser access to remote hosts. No Docker or task sandboxes. No multi-host scheduling. No provider other than the first one. No change to the journal or spec contracts.

---

# Part B. Evidence and what wasn't checked

**Read (local files, read-only):** `AGENTS.md`, `docs/architecture.md`, `docs/development.md`, `docs/overhaul-plan.md` (remote compute and reliability sections), `docs/tasks/template.md`, `docs/tasks/mf-006a-durable-jobs.md`, `packages/modelforge/local_attempt_host.py`, `worker_protocol.py`, `sft_jobs.py` (coordinator), `job_ledger.py` (attempt ownership, `mark_launched`, `mark_released`, `apply`), the `run_attempts` table in `job_migrations.py`, and grep hits in `docs/` for WSL and remote hosts.

**Not done, and why:**

- **Issue scope:** The parent read #71 and #72 via `gh`. The proposed slices preserve the separation between a user-owned worker and paid provisioning. For #72, a deterministic tag and a database uniqueness constraint alone do not make provider create idempotent. If the provider cannot prove an ambiguous request had no effect, keep the attempt in reconciliation and do not automatically create another Pod. Require explicit launch consent, a maximum runtime, and visible cleanup or retained storage state.
- **No code was run and no tests were executed.** Every behavior claim in Part A about existing code comes from reading it. Claims about `fcntl`-based locks, `probe` on a missing folder, and `supports(kind)` impact on callers beyond `sft_jobs.py` and `eval_jobs.py` were not traced fully.
- **Not verified, external:** OpenSSH forced-command and `restrict` behavior, `sshd` under WSL, any Runpod API behavior (idempotency, listing consistency, billing, host-key availability), and whether `ControlPersist` is workable on the user's setup.
- **No hosts, providers, credentials, GPUs or real data were touched.** No commit or push.
- **No GPU evidence exists for any of this.** Per AGENTS, trainer, checkpoint and numerical compatibility over a remote host can't be claimed without a real GPU job in a later, approved session.

---

## Part C. #71 host interface and coordinator foundation

Andrew chose SSH as the first remote worker path and Runpod lifecycle as follow-up work. This slice uses one injected `AttemptHost` and leaves host selection to the registry slice.

- `supports(kind)` reports configured capabilities. `probe` returns `unknown` when the attempt's process state cannot be observed. The coordinator leaves that attempt alone until it has a confirmed observation. A lost release recheck also keeps the attempt unreleased and the queue blocked.
- The injected-host tests cover lost launch response, journal cursor recovery, cancellation while unreachable, and exit confirmation. The coordinator still takes its stop timestamp after `request_stop` returns. Verify ambiguous stop acknowledgments and escalation timing when the SSH adapter is built.

## Part D. #71 configured SSH client and framing

`SshWorkerTransport` issues `probe` and `request_stop` against an explicitly configured host, user, port, private key, host-key pin file, and agent host ID. It runs `/usr/bin/ssh` on POSIX with the fixed remote command `modelforge-agent`. The paired SSH host key is the root of trust. The controller-owned `known_hosts` file must contain only that key for the configured destination, using `[host]:port` for a nondefault port. SSH uses strict host-key checking and the explicitly configured client key. The client disables SSH configuration loading, inherited credentials and environment, forwarding, and multiplexing. The server is expected to enforce the forced command in its key policy.

- A call sends one frame on stdin and reads one frame on stdout. Each frame starts with a four-byte unsigned big-endian length and contains a UTF-8 JSON object of at most 4,096 bytes. Stdin closes after the request and the response must end at EOF with a zero SSH exit status.
- Requests carry `version` (integer `1`), `operation`, `host_id`, `attempt_id`, and `fence`. `host_id` serves only as a misrouting check once the dispatcher compares it with its independently stored ID and refuses a mismatch before dispatch. The dispatcher must also refuse a mismatch with the stored attempt fence. On success it returns its stored `host_id` and echoes the other envelope fields. `probe` adds `state` (`not_started`, `running`, `orphaned`, or `exited`). `request_stop` adds `acknowledged` (JSON `true` after the stop is recorded).
- The transport raises `SshWorkerError` subclasses for unavailable SSH, deadline expiry, invalid responses, and an agent host ID mismatch. The deadline spans request I/O, response I/O, and child exit. On abort the client kills and reaps its local SSH subprocess. A timeout means the controller received no verified acknowledgment. The worker may already have received and acted on the request. The future `AttemptHost` adapter maps an unverified probe to `unknown` and lets stop failures raise, so reconciliation can retry the same idempotent stop and start the grace period after a verified acknowledgment.

The client tests use a fake SSH executable and scripted frames. An offline test also runs `ssh -G` with the actual transport arguments when `/usr/bin/ssh` is available. It checks that OpenSSH parses both paths with spaces and reports the intended trust, authentication, and forwarding settings.

## Part E. #71 worker dispatcher

The `modelforge-agent` entry point takes the worker's own `--host-id` and an absolute, canonical `--scratch-root` from its forced-command configuration. It expects the exact SSH original command `modelforge-agent`. The dispatcher uses one five-second stdin deadline for the four-byte header, the payload of up to 4,096 bytes, and EOF. It refuses an incomplete frame, trailing bytes, or a missing EOF. The configured host ID check catches misrouting only. SSH host-key pinning authenticates the host, and the restricted SSH client key authorizes the controller.

Use a private local Linux filesystem, including the filesystem inside a WSL2 distro. The dispatcher relies on Unix ownership and modes, symlink protection, `flock`, and file and directory `fsync`. Network shares and Windows-mounted paths such as `/mnt/c` are outside the supported configuration. The operator must provide stable, trusted parent directories. The scratch root, its `attempts` directory, and each published attempt directory must be owned by the agent account and private to it. The dispatcher checks the entire request before looking up the attempt. It reads at most 1 MiB plus one byte from a regular, owned, single-link `spec.json` and refuses a spec over 1 MiB or one whose attempt ID or fence differs from the request. The stdin deadline covers the frame only. Local filesystem operations depend on the filesystem returning.

The attempt publisher must publish each directory with its complete spec and keep that directory and spec in place while the attempt is addressable or requests are in flight. The spec and its fence are immutable once published. Every replacement or retry of a run gets a new attempt ID, a new fence, and a fresh directory. An attempt ID stays retired even after its directory is removed. Never carry a stop marker into a new directory. The empty marker belongs to the immutable directory and spec that were checked before it was written. The dispatcher trusts the operator and other code running as the agent account to preserve this invariant across one-shot calls.

The dispatcher uses `LocalAttemptHost` to probe process locks. To record a stop it creates an empty `stop` marker or opens the existing marker without truncating it or following a link. It requires a regular, empty, single-link marker owned by the agent account with no group or other permissions. It syncs the marker and then the attempt directory before every ACK, including a repeat after a lost response. An ACK records durable receipt of the stop request. Process exit is checked separately by probing. A refusal exits nonzero with empty stdout.

The CPU suite exercises malformed frames, the stdin deadline, the spec cap, identity and scope refusal, local lock states, and a lost response followed by a successful retry while the attempt still holds its locks.

```sh
uv run --locked python -m unittest discover -s tests -p 'test_ssh_*.py' -v
```

To also check OpenSSH negotiation and the server's forced-command and `restrict` behavior, run the opt-in harness on a host that already supports running `sshd` as the current unprivileged account.

```sh
MODELFORGE_TEST_LOOPBACK_SSH=1 uv run --locked python -m unittest discover -s tests -p test_ssh_agent.py -v
```

The harness binds a temporary high port on `127.0.0.1` and creates test keys, pins, server configuration, authorization, and scratch in a temporary directory. It shuts down the test daemon and deletes that directory on completion.

## Part F. #71 controller-side observer for prepared attempts

Status is ready for independent review. The diff is based on `ef33210` (#82).

`SftCoordinator` accepts an explicit `observers` mapping keyed by attempt ID. Each `SshAttemptObserver` binds the run ID, attempt ID, original fence, and ledger worker ID to a configured `SshWorkerTransport`. Provide the binding for an already-prepared attempt with a launch record under that worker ID. Use a unique worker ID distinct from `local` and from the configured launch host's ID. Supply the same binding after a restart. The coordinator checks the recorded worker and attempt identity, and checks the fence while that attempt is current, including after cancellation. For a superseded attempt, the injected binding supplies its original fence and the agent checks it against the immutable spec. A missing or mismatched binding keeps the attempt owned. The coordinator uses a launch host only for launched attempts recorded under that host's worker ID.

An unverified probe leaves the run and its ownership alone. A stop refusal, invalid ACK, or lost response leaves the stop unacknowledged. If the process is still present, the next reachable poll retries the same fenced stop, and the first verified ACK starts the in-memory grace timer. A verified `exited` result can release an already-terminal attempt without a stop ACK; an ACK alone never releases an attempt. `not_started` keeps ownership even after an ACK. A restarted coordinator obtains a fresh ACK if stopping is still needed. The SSH client has no kill operation, so the controller continues probing after grace expires.

An injected `AttemptJournal` can supply the journal and the files named by its messages. The existing ledger resumes from its last committed `journal_position` and verifies journal identity and artifacts before saving results. With just probe and stop, a verified exit of an active attempt still leaves it owned because the terminal journal is unavailable. A cancelled attempt can release after verified exit without reading the journal.

The application entry point continues to create a local launch host. Remaining work includes enrollment and durable binding lookup, remote preparation and launch, SSH journal and artifact transfer, heartbeat, output, escalation, and remote cleanup.

The CPU conformance tests exercise the real client and dispatcher with an in-process exchange, temporary scratch, and no network. The focused run passed 113 tests across SSH, the ledger, attempt ownership and recovery, and evaluation. It skipped the opt-in loopback test because this sandbox refused a temporary loopback bind. Run the loopback SSH command in Part E on a host that permits it.

## Part G. #71 verified SSH worker profile

`SshWorkerTransport(config).verify_profile()` returns an immutable, in-memory profile for the supplied configuration after one successful exchange. SSH uses the host-key pin and dedicated client key from Part D. The controller checks the agent's independently configured routing ID, protocol version, and installed ModelForge package version. Package version equality checks release compatibility. Builds with the same version string can come from different commits.

The version 1 `handshake` operation uses the same frame, deadline, fixed command, and clean exit requirements as the attempt operations. Its request contains exactly `version`, `operation`, and `host_id`. The agent checks the request and echoes the envelope with its configured `host_id`, its `agent_version`, and the ordered `capabilities` array `["probe", "request_stop"]`. These capabilities describe the agent's attempt operations. Runtime and GPU readiness are checked separately. The agent serves the handshake without accessing attempt scratch. A failed exchange returns no profile. The library writes no enrollment record.

The SSH suite in Part E covers the profile exchange and its failure cases. To run just the profile case in the opt-in loopback harness, use temporary server and client keys on a host where an unprivileged test process can bind loopback.

```sh
MODELFORGE_TEST_LOOPBACK_SSH=1 uv run --locked python -m unittest discover -s tests -p test_ssh_agent.py -k LoopbackSshAgentTests.test_handshake_requires_pinned_host_key_and_configured_agent_id -v
```

## Part H. #71 operator enrollment

From the controller, enroll a worker after independently verifying its SSH host key and obtaining the expected ID from the worker's forced-command configuration. Use a dedicated client identity authorized for that command.

```sh
uv run --locked modelforge worker enroll \
  --host worker.example --port 2222 --user trainer --host-id worker-1 \
  --known-hosts /absolute/path/to/preverified-known-hosts \
  --identity-file /absolute/path/to/client-key \
  --data-dir /absolute/path/to/controller-data
```

The pin file must contain one literal destination and one plain Ed25519, RSA, or ECDSA public key in OpenSSH `known_hosts` format. Use the lowercase hostname or address for port 22 and `[host]:port` for other ports. The client key and pin file must be owned by the calling account, and the client key must be private. Supply canonical, symlink-free paths on a local POSIX filesystem. The data directory's parent must already exist, and the data directory defaults to `MODELFORGE_DATA_DIR` and then `~/.modelforge`.

The command uses a private copy of the preverified pin to make one bounded, read-only `handshake` call. When SSH and the agent checks succeed, it publishes a versioned JSON profile under `ssh-workers/<lowercase-worker-id>.json` inside the data directory. The original ID keeps its case on the wire. `local` is reserved. The profile directory uses mode `0700`, and the profile uses mode `0600`. The record contains the verified public pin, the local client-key path, and the handshake evidence. Any existing entry for the same ID causes a nonzero exit, including a concurrent enrollment race. A handshake failure creates no profile. If an I/O failure interrupts publication, a retry either enrolls or reports that a complete profile already exists.

The opt-in test uses the disposable loopback server from Part E.

```sh
MODELFORGE_TEST_LOOPBACK_SSH=1 uv run --locked python -m unittest discover -s tests -p test_ssh_agent.py -k test_enrollment_publishes -v
```

The next UI seam is a controller-side profile reader that presents the worker ID, endpoint, and saved handshake evidence in Compute & Storage. Keep the client-key reference in the controller. A future operator-initiated recheck can use the saved pin to refresh connection status. Runtime and GPU readiness need their own evidence.

#### Test connection for a saved worker (#71)

**Settings → Compute & Storage → Saved SSH workers** has a **Test connection** button on each listed worker. Loading the page never connects. A click sends `POST /api/compute/ssh-workers/{worker_id}/recheck` once, with no body and no query, and the controller runs `recheck_ssh_worker` for that ID. The page says that this starts no training and does not change the saved profile.

- **Input.** Only the worker ID in the path, matching `[A-Za-z0-9_-]{1,128}`. A body, a query, `Transfer-Encoding` or another ID shape gets `422` with `code: invalid_request` before anything runs. The controller reads the saved profile itself, so the browser never sends a host, user, key path or pin. The local request checks apply, and `Sec-Fetch-Site: cross-site` is refused as for any other write.
- **Limits.** One recheck runs at a time for the whole controller, in its own short-lived thread. A second request gets `409` with `code: ssh_recheck_running` and is not queued. After a check finishes, the controller refuses another for the same interval as the inventory recheck (5 seconds): `429` with `Retry-After`, `code: ssh_recheck_too_soon` and `retry_after_seconds`. Failed and timed-out checks count, and refused requests don't. A page that gives up doesn't stop the check, so the controller stays busy until it ends.
- **Answer.** `200` with `state` (`verified`, `verification_changed`, `profile_unavailable`, `verification_failed`, `timed_out`), the worker ID that was asked about, fixed text, and the saved summary only when `verified`. It never holds the host, user, key path, pin, the worker's own words or an error message. An unexpected failure is `503` with the usual fixed text.
- **Page.** Checking, **Matches enrollment**, **Unavailable** (not found, not verified or timed out), **Changed**, and the not-tried cases (busy, too soon) or a lost request. The button then reads **Test again**. The page never retries by itself, and the check never updates a changed worker.
- **Tests.** `tests/test_ssh_recheck_route.py` and the Chromium tests in `apps/web/e2e/compute-settings.mjs` use a fake recheck (`app.state.ssh_recheck`, scripted by `recheck.json` in `tests/compute_controller.py`). No test here reads a real profile, contacts a host or uses a GPU.

#### Browser enrollment (#71)

On a POSIX controller, set `MODELFORGE_SSH_ENROLLMENT` before starting ModelForge to make workers available in **Settings → Compute & Storage → Saved SSH workers**. The value is a JSON object keyed by the exact agent IDs. Each entry binds one SSH endpoint and login to its dedicated client identity and preverified `known_hosts` file. The CLI rules above apply to these files and to the controller data directory. For example:

```json
{
  "worker-1": {
    "host": "worker.example",
    "port": 2222,
    "user": "trainer",
    "known_hosts": "/absolute/path/to/preverified-known-hosts",
    "identity_file": "/absolute/path/to/client-key"
  }
}
```

The allowlist is loaded at startup, accepts up to 16 entries, and defaults to disabled. Omit `port` for port 22. Malformed configuration, case-insensitive ID duplicates, and the reserved ID `local` disable the whole allowlist. The browser reads only the eligible IDs and a confirmation token.

In Settings, choose the exact worker ID and paste the OpenSSH `SHA256:` fingerprint obtained independently from the worker operator or a trusted console. Check the confirmation box and click **Verify and enroll**. The controller compares the submitted fingerprint with the one public key in the configured pin file. It uses the same validated key for the private pin snapshot and the saved profile. Only a match permits one fixed `handshake` with a five-second SSH deadline. A successful handshake creates a new profile using the CLI's atomic publication. A fingerprint mismatch or refused handshake leaves the profile store untouched, and an existing ID cannot be overwritten.

`GET /api/compute/ssh-workers/enrollment` is a local, non-cacheable read. The POST at that path accepts only the worker ID, fingerprint, explicit `confirmed: true`, and the token in a JSON body up to 1 KiB, received within three seconds. The local request checks cover both methods. The controller allows one POST at a time and a five-second gap after an attempt finishes. An accepted confirmation consumes the token even when verification fails. Responses include fixed outcomes and exclude connection details, paths, key material, fingerprints, and transport diagnostics.

The API tests in `tests/test_ssh_enrollment_route.py` and the Chromium test in `apps/web/e2e/compute-settings.mjs` use temporary files and fake SSH exchanges. The browser test exercises explicit confirmation, mismatch, and the saved-list refresh after success.

## Part I. #71 worker-side fixed launch (capability off)

The agent has an internal `launch` operation. Its request is exactly `version`, `operation`, `host_id`, `attempt_id`, `fence`, and `spec_sha256`. It carries no command, argument, or path. It is not in the handshake capabilities. `serve_request` refuses it (status 2, no scratch access) unless it is given both the trusted `authorize` seam and an operator-configured `launch_command`. `main()` supplies neither, so production has no launch.

- The request digest must equal the digest the authorizer returns for the exact attempt and fence. The stored `spec.json` must hash to it, parse strictly, match the attempt and fence, and be in canonical encoding. Only a published attempt directory counts, never a receive draft.
- `attempt_launch.launch_attempt` runs under the attempt's existing prepare lock and starts the supervisor through `LocalAttemptHost.launch`. A `stop` or `kill` marker refuses it. Before the first launch it verifies the input tree and every input digest.
- Existing evidence decides repeats. A recorded `started.json` or a held supervisor lock (`running` or `exited`) acknowledges with `launched: true` and starts nothing. A launch intent (`launch.intent`, written durably before the spawn) with no recorded start is ambiguous, so repeats are refused. Orphaned locks without a start are refused. This fails closed: a crash between intent and spawn, or a supervisor that dies before recording a start, leaves the attempt unlaunchable, and the controller must retire it. The supervisor's own `started.json` exclusivity is a second guard.

`tests/test_ssh_launch.py` patches `Popen`, so no process, SSH or GPU is involved. Nothing here has run on a real worker. Wiring the controller-side client, the production authorizer, and the launch command is still open.

```sh
uv run --locked python -m unittest discover -s tests -p 'test_ssh_launch.py' -v
```

## Part J. #71 remote journal and artifact read path (capability off)

Two internal, read-only operations, `read_journal` and `read_artifact`. Neither is in the handshake capabilities, and `serve_request` refuses both (status 2, no scratch access) unless it is given the trusted `authorize` seam. `main()` supplies none, so production serves no reads. They write nothing and take no lock. The launch semantics are unchanged.

- **Authority.** A request carries `attempt_id`, `fence`, and `spec_sha256`. The digest must equal what the authorizer returns for that exact attempt and fence, and the stored `spec.json` must hash to it, parse strictly, be canonical, and name that attempt and fence. Only a published attempt directory counts.
- **Journal frames.** `read_journal` takes `after`, a message number, and nothing else. The agent re-reads the journal through `LocalAttemptHost.read_messages`, so numbering, order, and the rule that an unfinished last line is never returned are the existing ones. A response is one header frame (at most 4,096 bytes, repeating every request field plus `count`, `body_bytes`, `body_sha256`, `more`) followed by a body of canonical `WorkerMessage` lines. A response holds at most 256 messages and 256 KiB. A single message that can't fit is refused, not split. The controller repeats the call from the last number it received while `more` is true.
- **Artifacts.** `read_artifact` takes `folder` (`""`, `model`, or `checkpoints/<step>`), `path`, `size_bytes`, and `sha256`. The agent sends the file only if a validated journal message names exactly that folder, path, size, and digest. A message names its own report or manifest. The files in a model or checkpoint manifest are named by that manifest, which the agent first reads and checks against the digest in its message, and whose attempt and run must match the spec. Nothing else can be selected: not `spec.json`, the journal, inputs, logs, or other outbox files. The file is opened through `LocalAttemptHost.open_output_file` (no links, regular file) and must be owned by the agent account, have one link, and have the declared size. It is sent whole from byte 0.
- **No resume.** No request has an offset or range, and an interrupted transfer is repeated whole.
- **Controller.** `SshAttemptJournal` implements `AttemptJournal` for one attempt, fence, and digest, and can be given to `SshAttemptObserver(journal=...)`. It uses the pinned SSH argv and sends no command. A journal response must echo the request, match its declared length and digest, and contain canonical, contiguous messages for this attempt and fence. An artifact response is spooled to a private unlinked file, must match the declared size and digest exactly with nothing trailing, and is only then opened for the caller. Any failure raises an `SshWorkerError` (a `ConnectionError`) and returns nothing. Nothing wires the client into the coordinator or `main()`.

`tests/test_ssh_read.py` runs the real agent over a temporary scratch folder through an in-process transport that can damage responses. It also runs `exchange_spooled` against a local Python child in place of `ssh`. It covers reading by saved cursor, fixed batch bounds, authorization, no unauthorized files, tampered and interrupted output, and unchanged scratch after reads.

```sh
uv run --locked python -m unittest discover -s tests -p 'test_ssh_read.py' -v
```

Not run in the session that wrote this part. Nothing has run against a real worker, over real SSH, or with a GPU job. (Part K adds the coordinator's handling of a read failure.) Open: wiring the production authorizer, eval attempts (their spec doesn't parse as an `AttemptSpec`, so reads are refused), and the agent's cost of re-scanning the journal from the start on every call, because the cursor is a message number and not a byte offset.

## Part K. #71 coordinator integration for one remote SFT attempt

`SshAttemptHost` (`ssh_attempt_host.py`) implements `AttemptHost` by composing the existing fixed operations: `SshPreparationClient` for `put_spec`, `put_input` and `publish`, `SshWorkerTransport` for `launch`, `probe` and `request_stop`, and `SshAttemptJournal` for the journal and artifact reads. It adds no wire operation. A coordinator is given it through the existing `hosts` and `remote_ready` arguments.

- **Flow.** A run is submitted with `worker_id` (reservation), then trusted code calls `SftCoordinator.claim_assigned`. The next tick prepares the attempt on that host only, records `mark_launched`, then launches. An assigned attempt whose host is missing or not ready is still refused untouched, and the launch host is never used in its place.
- **Saved identity.** Before the first request, `prepare` writes `<state_dir>/<attempt_id>.json` (mode 0600, fsynced, atomically renamed) with the worker ID, run, attempt, fence and the SHA-256 of the exact spec bytes. Every later request, including after a restart, is built from that record. A record for another worker, or one that is unreadable or missing, makes `probe` return `unknown` and sends nothing. The digest has no ledger column, so this slice adds no migration. Whether it should move into the ledger is a question for the migration owner.
- **Transport loss.** An unverified `probe` is `unknown`, so the coordinator does nothing. A lost `launch` reply is not counted toward the three-launch limit and the same launch is repeated. The agent acknowledges a launch that already happened, or refuses one whose intent is recorded without a start, so a second supervisor can't start. A failed journal or file read leaves the attempt owned and reads again from the saved cursor, even when the probe said `exited`. A failed `prepare` marks nothing launched and is sent again.
- **Collection.** Messages and files go through the unchanged `_collect`, so the artifact store checks size and SHA-256 and the ledger applies each message by number and key. Nothing about the adapter is trusted from the wire.

`tests/test_ssh_controller.py` runs one controller test with the real coordinator, ledger, artifact store, client classes, `serve_request`, `launch_attempt`, supervisor and the CPU stand-in stage. A fake byte pipe replaces `/usr/bin/ssh`. It loses the `launch` reply after the agent acted, takes the link down while training runs and finishes, then starts a new controller from the saved record and checks that one supervisor ran, the run succeeded, the adapter files in the artifact store equal the worker's, and nothing ran locally. The agent's `authorize` seam is a test fake that vouches for the saved digest.

```sh
uv run --locked python -m unittest discover -s tests -p 'test_ssh_controller.py' -v
```

**Not run** in the session that wrote this part: the session had no shell, so neither this test nor the existing suites were executed. Treat the code as reviewed by reading only.

Gaps, none of which this part closes:

- **Production serves none of it.** `main()` supplies no authorizer or launch command, so a real agent refuses preparation, launch and reads. The production authorizer needs independent digest state on the worker.
- **Nothing claims a reserved run.** `claim_assigned` has no caller outside tests, and `tick()` only claims unassigned runs.
- **No readiness check.** `remote_ready` is whatever the caller injects. Nothing connects `verify_profile`, runtime preflight or GPU checks to it.
- **No wire operation for** kill, heartbeat (`last_contact` is `None`), terminal output (`read_output` raises), remote cleanup (`discard_files` and `discard_checkpoint` do nothing, so inputs, outbox and checkpoints stay on the worker), or reading a start checkpoint back. The `SftCoordinator.output` route reads only the launch host.
- **Ambiguous launch has no timer.** If a supervisor dies after the agent wrote its launch intent but before it recorded a start, the agent refuses every repeat and the probe stays `not_started`. The attempt stays owned until the user cancels it. The controller does not retire it by itself.
- **A damaged remote file never fails the run.** The read client raises `SshProtocolError`, which the coordinator treats as a lost transfer, so a worker that keeps sending bad bytes is retried and logged but the run is not interrupted.
- **Size and memory.** `prepare` reads each input fully into memory, and the preparation contract caps one input at 16 MiB. Start-checkpoint upload is implemented but untested. Evaluation attempts are refused.
- **No real SSH, no GPU.** Nothing here shows trainer, checkpoint or numerical behavior on a worker.

## Part L. #71 browser/API wiring for one reserved remote attempt (preview, default off)

`SftJobRequest` takes an optional `worker_id`, on SFT submission only (CPU and evaluation requests still reject it). It is saved as the run's requested worker and is not part of the stored request. The idempotent resend rules are the ledger's: the same key with the same request and worker returns the same run, and a different worker, or none, is `idempotency_conflict`. A resend is answered before recipes, datasets or the allowlist are checked.

- **Allowlist.** `MODELFORGE_SSH_LAUNCH_PREVIEW` is a JSON list of up to four worker IDs, read at startup. It is separate from `MODELFORGE_SSH_ENROLLMENT`, which only permits pairing. Unset, empty, malformed, containing `local`, or repeating an ID ignoring case, it disables the whole preview. An ID with no valid saved profile (`modelforge worker enroll` output, with a private owned identity file) is left out. A `worker_id` that is not a loaded target is `invalid_request` (422), and nothing is reserved or run locally.
- **Options.** `GET /api/training/options` lists `workers` (IDs only) when the preview is on and a recipe is usable. It never carries a host, user, key, pin, command or path, and listing is not a reachability check.
- **Grant.** A reserved run is claimed only while the operator has written `<data dir>/ssh-launch/grants/<lowercase worker ID>.json` as `{"worker_id": ..., "attempt_id": ...}` (owner-only file, owner-only folder, no links). It names one attempt, so a retry needs a new grant. It is read at each decision. Nothing in the controller writes it, and the browser cannot. Without it the run stays `queued` and reserved, and the local queue never takes it. Removing it after the claim leaves the attempt owned but unstarted until it is granted again or cancelled.
- **Wiring.** `ssh_launch_preview.py` builds one `SshAttemptHost` per target from the saved profile, with a private copy of its pin under `<data dir>/ssh-launch/pins` and attempt records under `ssh-launch/attempts`. `build_local_app` passes them to `SftCoordinator` as `hosts`, `remote_ready` and `remote_grant`. The existing `tick` then claims the reservation and runs the Part K flow. This changes nothing in the agent, the protocol or `main()` on the worker.

`tests/test_ssh_launch_preview.py` posts through the real app and reaches the simulated remote flow of Part K: waiting without a grant, a wrong grant, then the right one, then a succeeded run whose adapter files equal the worker's, nothing run locally, and an untargeted run unchanged.

```sh
uv run --locked python -m unittest discover -s tests -p 'test_ssh_launch_preview.py' -v
```

**Not run** in the session that wrote this part: the shell required approval for `uv run`, so no test, type check, or generator ran. `contracts/runs.openapi.json` and `apps/web/src/api/generated/runs` were not regenerated, so `tests/test_run_contracts.py` fails until `scripts/export_run_openapi.py` and `tools/api-codegen` (`npm run generate`) are run. The browser form has no worker picker yet.

Gaps:

- **The worker still refuses.** The production agent serves preparation, launch and reads only when started with its own operator grant and stage (`ssh_agent.main`). Nothing here provisions that, and the digest it trusts is independent of the controller's saved record. Against a real worker the run will wait or fail at `put_spec`.
- **Two grants.** The controller grant names the attempt before it exists, so the operator reads the attempt ID from the run, and separately provisions the worker's grant with the attempt's fence and spec digest, which are only known after preparation. There is no tool for that.
- **No readiness check.** `remote_ready` means the profile loaded. The handshake, runtime, GPU and version are not checked before the run is claimed.
- **No explanation in the browser.** A run waiting for a grant shows `queued`, with no reason.
- **Recipes come from the controller's own runtime** (`MODELFORGE_SFT_RUNTIME`), so a controller with no local runtime cannot submit a remote run. Policy and settings are validated against that runtime, not the worker's.
- **Revoking is not stopping.** A removed grant does not stop a launched attempt, and the preview has no kill, remote cleanup or terminal output (Part K).
