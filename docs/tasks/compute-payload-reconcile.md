# #69 Reconcile an intended runtime payload publication after restart

Status: Review (implementation written, **not run**: Bash was disabled in the authoring session)

Owner/tool: Claude Code
Reviewer: unassigned
Milestone: #69 compute install
Dependencies: `runtime_payload.py` (`recover_runtime_payload`, `_parse_manifest`), `worker_protocol.write_new`, [activation contract](compute-install-activation-contract.md)
Issue or PR: #69, stacked on #128
Base commit: `cc1400d`
Branch and absolute worktree path: `compute-installer-recovery-flow`, `/Users/andrewkamami/.hermes/cache/scratch/mf008a.5ya3yVfK/compute-installer-recovery-flow`

## Outcome

After a controller restart, a saved *intent* to publish a runtime payload can be reconciled into one of four states by re-verifying the exact payload and bundle digests against the bytes on disk: `verified`, `durability_unconfirmed`, `absent`, `corrupt`. Nothing is written, repaired, published or activated, and the old active runtime is never read or touched.

## Why a new record (existing durable types were not safe to reuse)

- `InstallJobJournal` stores identity only (`_KEYS` is fixed, no apply path). Adding payload fields would change a shared schema owned by the install task.
- The runner's `records/<id>.intent` is a launch marker with no payload fields.
- `PayloadIntent` is therefore a small separate record: `intent_id`, `release_name` (a validated name, **not a path**), `payload_sha256`, `bundle_sha256`. It reuses the journal's idioms (32-hex ID, `write_new`, private 0600, replay-same/refuse-different).

## Scope and boundaries

Allowed paths (all new): `packages/modelforge/runtime_payload_reconcile.py`, `tests/test_runtime_payload_reconcile.py`, this file. `runtime_payload.py`, `install_job_journal.py`, `install_runner.py`, `release_bundle.py` are unchanged.
Non-goals: Browser Apply, route, writing the intent from `materialize_runtime_payload` (caller wiring), repair or republish, pointer switch, activation, `load_training_setup`, GPU, network, SSH, commits.
Runtime allocation: temporary directories only.

## Trust rules the tests pin

1. The record holds no path. The folder is the caller's absolute releases folder plus the validated name. A planted `destination` field, `../` or absolute name makes the record `CorruptIntent`.
2. The caller re-supplies the manifest bytes and both digests. They must equal the saved ones (`IntentMismatch`, raised before the disk is read) and the bytes must hash to the payload digest.
3. `verified` is recomputed on every call, stored nowhere, and is not "activatable". Absent or damaged payloads are never `verified`. An abandoned `.draft` is left alone.
4. A payload published under a different name than the intent names is `absent`.

## Contract I did NOT implement (needs an owner decision)

**Gap T1: where does `trusted_payload_sha256` come from?** The release bundle (`release-bundle.json`) does not carry the payload manifest digest (this is B1 in the activation contract). Today the caller supplies it, so reconcile is only as trustworthy as that channel. Required contract: the bundle manifest (or a second manifest signed or pinned out of band, same channel as the bundle digest) binds the payload manifest sha256; `InstallOrchestrator` exposes it next to `_trusted_bundle_digest`. Owner: release-bundle task. Do not guess it here.

**Gap T2: a `verified` payload to a runtime that may be activated.** Required: an activation record (activation contract section 1) that names `job_id`, `plan_hash`, `bundle_digest`, `payload_sha256` and consumes a `PayloadReconciliation` with `state == "verified"` obtained *inside the activation lock*, then re-verifies it again before the pointer rename. Failing acceptance shape (belongs to the activation task, not written as code here):

- Given a `verified` reconciliation computed before the lock, then one member changed before the switch: activation refuses (`candidate_changed`), `readlink active`, its inode and the previous release tree hash are unchanged.
- Given `durability_unconfirmed`, `absent` or `corrupt`: activation refuses with no write other than a failed record.
- Given a `verified` result whose `payload_sha256` differs from the activation record's: refused.

## Acceptance evidence

Not observed. Written, never run. Review the assertions in `tests/test_runtime_payload_reconcile.py`:

- Intent log: private 0600/0700, replay returns the same record, same ID with other values refused, malformed values refused before any write, planted path/extra field/duplicate key/truncation/symlink are `CorruptIntent`.
- Reconcile: verified (no byte or inode changes, idempotent), `durability_unconfirmed` then `verified` on retry, absent (never published, leftover draft, missing releases folder, other name, other folder), corrupt (changed, missing or extra member, mode, symlink, hard link, link or file destination, open folder).
- Trust: mismatched digests raise before `recover_runtime_payload` is called; forged record refused.
- Old runtime: an `active` symlink and its target are byte, inode and link identical in every state; no `active` is created when none existed.
- Boundary: AST check that the reconcile functions use no write, rename, link, open, lock, activation or training-setup names and that the result has no activation field.

Commands (from the repository root):

```sh
# RED: before packages/modelforge/runtime_payload_reconcile.py exists, expect ImportError (ModuleNotFoundError)
uv run --locked python -m unittest discover -s tests -p 'test_runtime_payload_reconcile.py' -v
# GREEN: with the module present, expect all tests to pass
uv run --locked python -m unittest discover -s tests -p 'test_runtime_payload_reconcile.py' -v
# neighbours that must stay green
uv run --locked python -m unittest discover -s tests -p 'test_runtime_payload_*.py' -v
# full CPU suite from docs/development.md
uv run --locked python -m unittest discover -s tests -v
```

To reproduce RED exactly, move the module aside first: `mv packages/modelforge/runtime_payload_reconcile.py /tmp/` (and move it back for GREEN).

## Implementation handoff

Commit SHA and PR/diff: none (no commit requested). Working tree has three new untracked files.
Changed behavior: new internal module only; nothing imports it.
Commands run and observed results: **none**. The session had no shell, so neither RED nor GREEN was observed. The tests were reviewed by reading against `runtime_payload.py` only.
Checks not run and why: all of the above, no shell. No GPU, network, SSH or browser by design.
Open issues and next action: run the commands above and fix any failures, since the first run may well find a test or typo error. Then decide T1 (owner: release bundle) and write the activation record (T2).
Known risks to look at first: the AST boundary test lists names broadly (`open`, `link`, `replace`, `active`) and may need adjusting if the implementation changes; `snapshot()` is imported from `test_runtime_payload_recover`, so that test module must stay importable.

## Reusable implementation prompt

Read AGENTS.md and this task. Run the commands above, fix real failures without weakening the trust rules, and keep activation out. End with the implementation handoff, distinguishing observed from assumed.
