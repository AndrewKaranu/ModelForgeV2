# #69 Bind the release bundle manifest to the runtime payload manifest (gap T1)

Status: Draft. Implemented and written test-first, **not yet run** (Bash was unavailable in this session). No claim of a green suite.

Owner/tool: Claude Code
Reviewer: unassigned
Milestone: #69 compute install
Dependencies: `release_bundle.py` (`_record_findings`, unchanged), `runtime_payload.py` (`_parse_manifest`, unchanged), [reconcile task](compute-payload-reconcile.md) (T1, T2), [activation contract](compute-install-activation-contract.md) (B1)
Issue or PR: #69, on #131
Base commit: `e33b884`
Branch: `compute-installer-bundle-payload-binding`

## Outcome

`packages/modelforge/release_binding.py` adds `bind_release(descriptor, trusted_descriptor_sha256, bundle_manifest, payload_manifest) -> BoundRelease`. It accepts a bundle manifest and a payload manifest only as the pair named by a small **release descriptor** whose sha256 (the **descriptor pin**) the caller obtained from outside every artifact. The bundle schema (`RECORD_KEYS`) and the payload schema are unchanged. Nothing is activated, published, read from disk or sent anywhere.

## The descriptor

Exactly three fields, one canonical encoding (`json.dumps(indent=2, sort_keys=True) + "\n"`, UTF-8), at most 4096 bytes:

```json
{
  "bundle_manifest_sha256": "<64 lowercase hex>",
  "payload_manifest_sha256": "<64 lowercase hex>",
  "schema": 1
}
```

Refused: unknown/missing fields, duplicate keys, NaN/Infinity, non-object JSON, bool/float/other schema, upper-case or short digests, equal bundle and payload digests (inconsistent), and any byte sequence that is not the canonical encoding (so the pin covers exactly one parse).

## Check order in `bind_release`

1. All inputs are bytes within bounds (descriptor 4 KiB, bundle manifest 8 MiB = `MAX_TEXT`, payload manifest 1 MiB = `MAX_MANIFEST_BYTES`) before any hashing or parsing.
2. The pin is a lowercase sha256 and equals neither artifact's digest (a pin equal to an artifact digest was learned from the artifacts).
3. `sha256(descriptor) == pin`.
4. The descriptor parses to the exact schema.
5. `sha256(bundle_manifest)` and `sha256(payload_manifest)` equal the descriptor's values.
6. Each manifest passes its own existing validator, and the payload manifest's `bundle_manifest_sha256` equals the descriptor's bundle digest.

## Why the pin cannot be learned from disk

The function has no path, file, environment or network access (an AST test forbids those imports and names) and takes the pin only as an argument. The module cannot, however, stop a *caller* from computing the pin from the same directory it loaded the artifacts from. That is a contract on the caller, below. A forged, fully self-consistent triple (descriptor + both manifests rewritten) is refused because its descriptor hash is not the authority's pin.

## Contract for a future release authority

This is what must exist before any caller may treat a `BoundRelease` as trusted. None of it is implemented here.

1. **Publish three things per release:** the bundle manifest digest, the payload manifest digest, and the descriptor pin = `sha256(encode_descriptor(bundle_digest, payload_digest))`. The pin is the only value that must travel out of band. The bundle digest is already the trust anchor `release_bundle.py` documents; after this change it is derived from the descriptor and need not be passed separately.
2. **Channel:** the pin reaches the controller through something the artifact carrier cannot rewrite: a value compiled into or signed with the ModelForge application release, an operator typing/pasting it in a separate step, or a signed release index whose signature key is pinned in the application. A file next to the bundle, in the same download, the same cache directory, the same data directory, or the same install root is **not** a channel. A pin read back from a ModelForge database row the bundle's carrier can write is also not.
3. **One pin per Apply decision, bound early:** the pin is recorded in the install/activation record at creation (activation contract section 1 records `bundle_digest` and `payload_sha256`; add `descriptor_sha256`) and replay with a different pin is refused, as with the other bound values.
4. **Caller sequence:** read the bytes of the descriptor, bundle manifest and payload manifest once; call `bind_release`; use only the returned digests as `trusted_bundle_sha256` for `verify_bundle`/`stage_bundle` and `trusted_payload_sha256` for `recover_runtime_payload` and `reconcile_payload_publication`. Closes T1.
5. **Rotation and revocation:** a new release is a new descriptor and a new pin. Revoking a release is the authority withholding or replacing its pin; this module has no revocation list and does not know about release ordering or rollback protection.
6. **Open, owned by the authority task:** who signs, key storage and rotation, the exact transport, freshness/anti-rollback, and how the operator confirms the pin in the UI. Until these exist, the only safe pin source is a human-supplied value or a constant in the reviewed application source; do not wire a default.

## Not covered

Does not verify the bundle's files or the payload's members (that stays in `stage_bundle`/`recover_runtime_payload`), does not prove the pin is genuine, and does not address T2 (activation) or B1 (bundle completeness). No Browser Apply, route, remote write, network, SSH, GPU, commit or push.

## Verification

Written test-first: `tests/test_release_binding.py` was authored before the module. **Neither the RED nor the GREEN run was executed** because the shell was unavailable. Commands to run from the repository root:

```sh
# RED (before the module exists): ModuleNotFoundError
uv run --locked python -m unittest discover -s tests -p 'test_release_binding.py' -v
# GREEN
uv run --locked python -m unittest discover -s tests -p 'test_release_binding.py' -v
# neighbours
uv run --locked python -m unittest discover -s tests -p 'test_release_bundle*.py' -v
uv run --locked python -m unittest discover -s tests -p 'test_runtime_payload_*.py' -v
```

Tests cover: consistent bind; payload substitution refused; bundle substitution refused; payload naming another bundle refused even when pinned; fully forged triple refused without the authority pin; swapped manifests; bad and artifact-derived pins; descriptor shape, types, duplicates, NaN, canonical encoding, bounds; no-I/O boundary; existing schemas unchanged.

Unverified assumptions to check on first run: that `ArtifactRef` accepts the test fixture's `{"sha256", "size_bytes"}` entries, and that the existing payload boundary test (which restricts importers of `runtime_payload`) does not reject the new internal importer. If it does, add `release_binding` to its allow-list as the reconcile task did.

## Next action

Reviewer runs the commands above and fixes any test I mis-specified, then the release-authority task decides items 2 and 6 of the contract. Only after that should the activation task consume `BoundRelease`.
