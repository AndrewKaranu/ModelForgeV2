# #69 Reconcile an intended runtime payload publication after restart

Status: Draft #131. Focused regression suite passed on macOS and WSL.

Owner/tool: Claude Code
Reviewer: unassigned
Milestone: #69 compute install
Dependencies: `runtime_payload.py` (`recover_runtime_payload`, `_parse_manifest`), `worker_protocol.write_new`, [activation contract](compute-install-activation-contract.md)
Issue or PR: #69, stacked on #128
Base commit: `cc1400d`
Branch: `compute-installer-recovery-flow`.

## Outcome

After a controller restart, a saved *intent* to publish a runtime payload can be reconciled into one of four states by re-verifying the exact payload and bundle digests against the bytes on disk: `verified`, `durability_unconfirmed`, `absent`, `corrupt`. Nothing is written, repaired, published or activated, and the old active runtime is never read or touched.

## Why a new record (existing durable types were not safe to reuse)

- `InstallJobJournal` stores identity only (`_KEYS` is fixed, no apply path). Adding payload fields would change a shared schema owned by the install task.
- The runner's `records/<id>.intent` is a launch marker with no payload fields.
- `PayloadIntent` is therefore a small separate record: `intent_id`, `release_name` (a validated name, **not a path**), `payload_sha256`, `bundle_sha256`. It reuses the journal's idioms (32-hex ID, `write_new`, private 0600, replay-same/refuse-different).

## Scope and boundaries

Adds `packages/modelforge/runtime_payload_reconcile.py`, `tests/test_runtime_payload_reconcile.py`, and this file. The existing payload boundary test permits the new internal verifier but still rejects normal-app callers. `runtime_payload.py`, `install_job_journal.py`, `install_runner.py`, and `release_bundle.py` are unchanged.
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

At `65f1054`, the focused payload, reconciliation, and bundle suites each produced 130 passes and three skips on macOS and WSL. The assertions in `tests/test_runtime_payload_reconcile.py` cover:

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

## Implementation handoff

Draft #131 contains the internal reconciliation module. Nothing in the normal app imports it. No GPU,
browser, or live install verification is claimed. The next step is to bind the trusted payload digest
to the verified bundle (T1), then use the reconciliation result inside the activation lock (T2).
