# Install restart while uv runs (#69): supervisor and identity design

Status: Review (design only)

Owner/tool: Claude Code
Reviewer: unassigned
Dependencies: `install_job_journal.py`, `install_runner.py`, `uv_install_process.py` (#100), [remote runner design](remote-runner-design.md) for the stop-marker and lock idioms
Issue or PR: #69. The issue text was not read (no network in this session).
Base commit: `a1e7d97`
Branch and worktree: `compute-install-restart-design`, `/Users/andrewkamami/.hermes/cache/scratch/mf008a.5ya3yVfK/compute-install-restart-design`
Write scope: this file only. Nothing was run and nothing was committed.

## Problem

`UvInstallProcessRunner` keeps the only handle to uv (`Popen`) and the time limit (`threading.Timer`) in the controller's memory. If the controller restarts while uv runs:

- uv keeps running in its own session. Nothing owns it, and its exit status goes to init, so it is lost.
- `poll` and `stop` return `unknown` for good (`_after_restart`). The job stays `running`, `cancel` raises `CancelUnconfirmed`, and the time limit is gone.
- A PID was deliberately never saved, which is correct. The fix must not add one as the way to signal.

## Proposal: one detached supervisor per job (Linux only)

The runner's `start` spawns `python -I -m modelforge.install_supervisor <root> <uv> <job_id>` with no shell, no stdio and its own session. It takes only these three values and recomputes `installer_plan(uv, root/runs/<job_id>)` itself, so it can't be handed another argv or environment. It refuses unless the root is private and owned by its user, and uv is a regular, executable, non-link file. This keeps today's checks.

The supervisor, in order:

1. Becomes a child subreaper (`prctl(PR_SET_CHILD_SUBREAPER)`), so every descendant that is orphaned reparents to it.
2. Starts uv as it does today (fixed argv and env, no stdin, no output capture, job `home` as cwd, own process group). The leader gets `PR_SET_PDEATHSIG=SIGKILL`, so uv can't outlive a killed supervisor. Set it in a single-threaded child.
3. Enforces the time limit from a monotonic deadline and handles stop requests. SIGTERM goes to the group, then SIGKILL after grace.
4. After the leader exits, SIGKILLs any remaining group members and then `waitpid(-1)` until `ECHILD`. That is the "nothing is left" proof.
5. Writes `<id>.exit` once (`write_new`, then directory fsync) with `exit_code`, `timed_out`, `launch_id` and `job_id`, then exits. Exit code and group-drain are recorded together or not at all.

### Liveness: an inherited lock, not a PID

This follows `process_lock.py`, but a free lock is not evidence of process exit. The WSL probe passed all six cases: inheritance kept the lock across controller exit, but a living descendant could close its descriptor, and `LOCK_UN` by one inheritor freed the shared lock while another stayed alive. Keep missing exit evidence `unknown`.

- Before spawning, the runner creates `<id>.alive` and takes `flock(LOCK_EX)`. It passes the descriptor to the supervisor with `pass_fds`, records the lock file's `(st_dev, st_ino)` in `<id>.started`, then closes its own copy. The lock is never free between "marker written" and "supervisor running", so a slow spawn can't read as "absent".
- The supervisor and uv inherit the descriptor. The lock stays held while any of them holds it.
- Assumption to test: uv and anything it spawns keep inherited descriptors. A descendant that closes it is still covered by the subreaper drain, but only while the supervisor lives.

### What `poll` answers after any restart

| Observed | Status | Orchestrator result (unchanged code) |
|---|---|---|
| `.exit` present, valid for this job and launch, lock free | `exited(code)` | succeeded on 0, failed otherwise |
| Lock held | `running` | nothing changes |
| Lock free, no `.exit`, `.started` present, lock inode matches | `unknown` | no terminal transition or reuse of the slot |
| Lock file missing, inode changed, `.exit` unreadable or for another launch | `unknown` | nothing changes, stays running for a human |
| No `.started` | `absent` | as today |

`.exit` alone never counts as confirmed: the lock must also be free. The supervisor writes `.exit` before it releases the lock, so a reader that sees the record and a held lock answers `running`.

### Stop

The runner's `stop` writes `<id>.stop` (create with `O_EXCL`, ignore `FileExistsError`, private directory) and polls. The supervisor checks for the marker about twice a second and escalates itself. `stop` returns `exited` only under the confirmed-exit rule above. Otherwise it returns `running` or `unknown`, and the orchestrator raises `CancelUnconfirmed` as it does now. A cancel never marks the job cancelled on an acknowledgment alone.

## Identity, ownership and PID reuse

| Claim | Mechanism |
|---|---|
| Which job | Journal: job ID, plan digest, bundle digest (exists). The supervisor and runner both recompute the plan from the job ID. |
| Which launch | `launch_id`: 128 random bits written by the runner in `.started`. The supervisor copies it into `.exit`. A record with another job ID or launch ID is rejected as `unknown`. |
| Which process holds it | The inherited `.alive` lock, plus the lock file's recorded inode. No PID is the source of truth. |
| Who may signal | Only the supervisor, and only what it parents. The controller never signals. |
| Who may write | The runner writes `.started` and `.stop`. The supervisor writes `.alive` contents (none), `.supervisor` and `.exit`. Everything sits in the `0700` records folder, owned by this user. A wrong owner, mode, link or extra hard link is refused. |

PID reuse:

- The controller reads no PID to act on. `.supervisor` records `{pid, starttime (field 22 of /proc/<pid>/stat), boot_id}` for display and diagnostics only. A mismatch can only make the answer `unknown`. It can never select a signal target.
- The supervisor signals the group only while it holds the unreaped leader, and orphaned descendants only as its own unreaped children (`pidfd_open`). After reaping, `killpg` is allowed only while the group is non-empty. Linux doesn't hand out a PID that is still in use as a process group ID. Confirm this with a test, because the design relies on it.
- If the supervisor itself dies, nothing is signalled. PDEATHSIG kills uv's leader. The lock then frees when the rest exits, and the job reads as `absent` and fails. No code path adopts an unowned process by PID.
- A reboot frees every lock. A different `boot_id` with a free lock reads as `absent`. A different `boot_id` with a held lock can't happen, and if it did it reads as `unknown`.

## Preserve the current runtime

- The supervisor writes only under `runs/<job_id>`, `uv-process/` and the lock file. It never touches the active runtime, `.venv`, the journal's job records or another job's folder.
- Failed, cancelled and lost jobs leave their per-job root for inspection. `_clear` still runs only when no launch intent exists, so recovery never deletes a root a supervisor might still use.
- Recovery and `recover()` launch nothing. `.started` still blocks a second launch (`already started once`) and the orchestrator's `intent` marker is unchanged.

## Activation and GPU admission are separate later steps

Install success means "uv exited 0 and nothing is left". It does not mean "this environment is the runtime" or "this GPU can train".

- **Activation (not here).** Its own durable intent and journal. It needs a succeeded job, a re-check of the venv against the plan and bundle digest, and no launched, unreleased attempt in the ledger, so a running attempt never has its runtime swapped. It switches one pointer atomically under a lock and keeps the previous target for rollback. `installed_environment` stays data only.
- **GPU admission (not here).** A runtime preflight and `RuntimeFingerprint` check on the activated runtime, then each training or evaluation run takes `gpu-0.lock` under the existing rules. The install supervisor never takes `gpu-0.lock`, imports no torch and claims no GPU, trainer or numerical compatibility. Per AGENTS, that needs a real GPU job in an approved session.

## Options compared (Unix socket and foreground service)

| Option | For | Against |
|---|---|---|
| **Detached supervisor with lock and marker files (recommended)** | No listener and no new interface. Reuses `flock`, `write_new`, and stop markers already used by workers. Lifetime ends with the job. Survives the controller. | Stop and status are by polling the filesystem (half a second of latency). |
| Unix socket on the supervisor (private `0700` folder, `SO_PEERCRED`) | Synchronous stop acknowledgment and richer progress. Not reachable from the network. | A new IPC surface and protocol to parse. Stale socket files. The 108-byte path limit is a risk under deep data directories. Still needs the lock for liveness after a crash. Defer until progress or phases are needed. |
| Foreground service owning all installs (the launcher, or a user systemd unit) | One owner for many jobs. systemd would give a cgroup and exact containment. | It has the same restart problem one level up. It needs a socket anyway to be controlled. systemd units live outside the app's root and aren't available on WSL2 by default or in containers. A new service lifecycle for a one-shot task. |

No option here adds a route, a TCP port or a public interface.

## Minimum failure-injection matrix

Run on Linux CPU CI with a fake uv script (and a stub runner for the orchestrator layer). macOS skips with a stated reason. Every row also asserts: no second launch for the job, and no change to the active runtime path.

| # | Injection | Expected status and outcome |
|---|---|---|
| 1 | Controller dies after `.started` and lock, before spawn | `absent`, job failed lost; never launched |
| 2 | Controller killed with uv running, then restarted | `running`; one uv process; time limit still enforced |
| 3 | Controller down while uv exits 0 | `exited(0)` from `.exit`; job succeeded |
| 4 | Same with exit 1 | `exited(1)`; job failed |
| 5 | Cancel after restart while running | stop marker honoured; cancelled only after `.exit` and a free lock |
| 6 | Supervisor ignores stop (SIGSTOP it) | `CancelUnconfirmed`; job stays running |
| 7 | Supervisor SIGKILLed with uv running | uv leader killed (PDEATHSIG); lock frees; no `.exit`; `absent`, failed |
| 8 | uv leader exits leaving a setsid descendant | no `.exit` until drained; `running` meanwhile; stop kills it |
| 9 | Time limit passes while controller is down | group killed; `.exit` has `timed_out`; failed |
| 10 | PID reuse: planted `.supervisor` naming an unrelated live process (sentinel) | sentinel never signalled and still alive; status from lock and records only |
| 11 | Lock file deleted or replaced, `.exit` truncated, or `.exit` with another launch ID | `unknown`; nothing changes; nothing signalled |
| 12 | `.exit` write fails (disk full or EIO) in the supervisor | lock frees without a record; `absent`, failed; never succeeded |
| 13 | Second `start` for the same job, or concurrent `recover` from two controllers | refused or serialised; one supervisor |
| 14 | Reboot simulation: records present, lock free, different `boot_id` | `absent`; no signal |
| 15 | Supervisor given a modified plan, a symlinked uv or a non-private root | refuses before anything starts |
| 16 | Journal transition fails after `.exit` is seen | job stays running; next `refresh` settles it the same way |

## Remaining uncertainty and next action

- Not read: issue #69 and the repository's other uses of `UvInstallProcessRunner` (grep found only tests, the runner and the orchestrator's duck-typed protocol).
- WSL 6.6.87.2: the opt-in subreaper probe passed three cases. It reaped an adopted orphan after the orphan closed its lock descriptor; without subreaping the supervisor falsely saw no remaining children; and simulated supervisor loss left a live orphan with a free lock and no exit record, correctly classified as `unknown`. This test uses `os._exit(137)`, not real SIGKILL or uv.
- Not verified: that uv keeps inherited descriptors, that PDEATHSIG works in the production process tree, and that Linux keeps a PGID's PID reserved as claimed. Rows 7, 8 and 10 still need production-shaped checks. Kernel 5.3 or later is needed for `pidfd_open`.
- Decision for the reviewer: file markers (recommended) or a Unix socket for stop acknowledgment. A lost exit record is `unknown`; neither a free lock nor a signal acknowledgment clears ownership.
- Next action: after review, one implementation task that owns `uv_install_process.py`, a new `install_supervisor.py` and their tests. The orchestrator, journal and release bundle stay unchanged. Activation and GPU admission are separate tasks.
