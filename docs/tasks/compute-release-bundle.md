# Compute release bundle prototype (#69)

Status: Review (prototype; unit tests run and pass after the defensive-review changes; the synthetic uv proof and the Linux proof have NOT been run, see Handoff)

Owner/tool: Claude Code
Reviewer: Parent task
Milestone: app-managed runtime install (follows the install plan preview)
Dependencies: `docs/tasks/compute-install-plan-preview.md` (the preview and the unwired installer foundation)
Issue or PR: #69 (issue text not read: `gh issue view` needed approval in this session)
Base commit: `ef33210` (main)
Branch and absolute worktree path: `compute-release-bundle`, `/Users/andrewkamami/.hermes/cache/scratch/mf008a.5ya3yVfK/compute-release-bundle`

## Outcome

A release install needs inputs that don't depend on a checkout. Today `runtimes/unsloth` points `modelforge` at `../..` as an editable, so its lock can't be installed anywhere else. This prototype shows that a **release bundle** can be built and checked as plain files: a prebuilt ModelForge wheel, a release-only manifest and lock that name that wheel by path and sha256, and a record of every file's hash. It also shows where a future installer would put the final venv and uv's state so they share nothing with a developer checkout.

Nothing is installed, downloaded or run. The editable developer workflow, `uv.lock` and `runtimes/unsloth/*` are unchanged.

## Scope and boundaries

Allowed implementation paths: `packages/modelforge/release_bundle.py` (new), `tests/test_release_bundle.py` (new), this file. No change to any lock, manifest, route, contract or the web app.

Explicit non-goals, kept: no Apply route or button (`apply_available` stays false), no uv run, no real runtime install, no GPU, SSH, WSL, provider or credentials, no network, no commit. The module imports no process, socket or network API (a test checks the imports) and no other module imports it (a test checks that too).

## Design

- **Trust anchor (added after defensive review).** The hashes in `release-bundle.json` are NOT authenticity: anyone who can rewrite the bundle can rewrite them (a test does exactly that and the self-consistent forgery passes without the anchor). `verify_bundle` and `stage_bundle` therefore require a sha256 of `release-bundle.json` obtained through a separate trusted channel (CLI: `verify --trusted-sha256`). A missing, malformed or non-matching digest stops before any file other than `release-bundle.json` is read. `build` prints the digest of what it wrote; that is only an anchor once someone other than the bundle's carrier vouches for it (see "Policy not decided here").
- **Bundle layout** (one folder, nothing else allowed): `pyproject.toml`, `uv.lock`, `.python-version`, `wheels/<modelforge wheel>`, `release-bundle.json` (sha256 and size of the other four).
- **`inspect_wheel`** reads a wheel as data (never imports it): file name, pure `py3-none-any`, one `.dist-info`, METADATA agrees with the name, every member hashed in RECORD and matching, no unsafe paths, links or duplicates, size caps, and the dependency names from `Requires-Dist` (extras skipped).
- **`derive_release_manifest` / `derive_release_lock`** are exact text edits of the developer runtime files. They change one source line, the `modelforge` lock entry (editable becomes `path` plus the wheel's filename, sha256 and size) and one requirement. They refuse a file that doesn't have the exact shape they expect, rather than guess.
- **`manifest_findings` / `lock_findings`** are the validators and the real gate. Release rules: Linux x86_64 and Python 3.12 only; `modelforge` comes from exactly `{ path = "wheels/<wheel>" }`; its locked hash, size, version and dependency names equal the wheel's; every other package is from `https://pypi.org/simple` and every file has an https URL and a sha256; no editable, directory, git or url source; every other manifest dependency is `==` pinned. The developer files fail these rules, by test.
- **`build_bundle`** refuses a stale wheel (name, version, Requires-Python or dependency names differ from the checkout's root `pyproject.toml`), reads the wheel once and writes those same bytes, writes only into a new folder (never reuses one), then verifies what it wrote against the digest it returns in `BuildResult`.
- **`verify_bundle(root, trusted_sha256)`** checks the digest, then validates the manifest as untrusted data (exact keys, exact fixed file set, wheel path must match `wheels/<valid wheel name>` with no separators or `..`, each entry exactly a lowercase sha256 and an int size), rejects unlisted files and links, reads each fixed-path file exactly once into memory, compares hash and size on those bytes, and runs every other check on those same bytes. It never re-reads a file or uses a manifest key as a path unless it passed validation.
- **`stage_bundle(source, destination, trusted_sha256)`** takes that one snapshot, writes the snapshot bytes (not a second read of the source) into a private `mkdtemp` folder beside the destination, verifies the copy as written, and only then renames it into place. Any finding or error discards the staging folder and leaves nothing at the destination. Changing the source mid-staging cannot change what is staged (tests). The final rename refuses an existing destination but, being a rename, can still race another writer that creates an empty directory there; the installer must own the install root.
- **Fail closed on input shape.** Wrong TOML table or array types in the manifest or lock (`project`, `tool.uv`, `sources`, `dependencies`, `package`, `wheels`, `sdist`, `metadata`, ...) give `manifest_shape` / `lock_shape`, not a crash or a skipped check. Corrupt archives (bad zip, bad CRC, truncation, unsupported compression, encrypted members, non-UTF-8 metadata) raise `BundleError`, which `verify_bundle` reports as `bundle_unreadable`.
- **Pins.** A direct dependency counts as pinned only as `name==exact.version`; wildcards (`==1.*`), ranges, `===`, URLs and bare names are `manifest_unpinned`. Locked files must have a sha256 and a URL under `https://files.pythonhosted.org/packages/`.
- **`installer_plan`** returns, as data, the uv command and the whole child environment: the final venv, uv cache and uv-managed Python all under one install root, `UV_LINK_MODE=copy` (no hardlinks into a shared cache), `UV_NO_CONFIG=1`, a fixed `PATH`, and no variable inherited from the caller (a test sets `UV_INDEX_URL` and `UV_PROJECT_ENVIRONMENT` and sees no change). Command: `uv sync --project <staged bundle> --locked --no-config --no-editable --no-dev --no-build --python 3.12`. `--locked` means uv fails rather than rewrite the lock.

## Acceptance evidence

- Normal: the real `runtimes/unsloth` files plus a synthetic tiny wheel yield a bundle that verifies (`BuildTests`).
- Failure: a changed wheel byte, an edited lock, an unlisted file, a link, a missing file, a bad RECORD hash, a stale wheel, a git source, an unhashed file, and a wrong hash, size, version or dependency set each give a specific finding (`WheelTests`, `VerifyTests`).
- Compatibility: developer files are byte-identical after a build, and still contain the editable references.
- Check to run: `uv run --locked python -m unittest tests.test_release_bundle`

## Handoff

Commit SHA and PR/diff: none (uncommitted by instruction). Files: `packages/modelforge/release_bundle.py`, `tests/test_release_bundle.py`, this file.

Commands run (defensive-review pass, no network, no commit):

- `uv run --locked --offline python -m unittest tests.test_release_bundle`: baseline before the changes, 40 tests, OK (3 skipped).
- The same command after the changes: 56 tests, OK (3 skipped; the skips are `SyntheticUvProof`, which needs `MODELFORGE_TEST_UV` and `MODELFORGE_TEST_PYTHON312`).
- **Not run:** the synthetic uv proof. The command that sets those two variables (`env MODELFORGE_TEST_UV=/opt/homebrew/bin/uv MODELFORGE_TEST_PYTHON312=<python3.12> uv run --locked --offline python -m unittest -v tests.test_release_bundle.SyntheticUvProof`) needed an approval this session did not get. Parent: run it, or tell me to. `uv` and a `python3.12` exist on this host (macOS arm64), so only the non-Linux variant of the proof would run here.
- Not run: the Linux proof below, any `uv lock`/`uv sync`, any GPU job.

`gh issue view 69` was not run in this pass either; the issue text is unread.

Review items addressed: trusted digest required before any read of bundle content; manifest snapshot used (no re-read of untrusted keys); fixed validated paths; private staging, verification of the copied bytes, then rename; fail-closed table shapes and corrupt-archive reads; wildcard pins rejected; artifact origin pinned to `files.pythonhosted.org` for locked files. Regressions: `TrustAnchorTests`, `StagingRaceTests`, `MalformedInputTests`. `release_bundle` is still imported by nothing, `apply_available` is untouched and no browser Apply path exists.

Behaviour changes to be aware of: `verify_bundle` and `stage_bundle` take a required digest argument, `build_bundle` returns `BuildResult(manifest_sha256, findings)` instead of a list, `inspect_wheel_bytes` is new, and the lock now requires `https://files.pythonhosted.org/packages/` URLs (every file in the real runtime lock already does, by test).

Open uncertainty, in order of importance:

1. **The derived lock is a candidate.** The `path` plus `wheels = [{ filename, hash, size }]` shape and the root `{ name = "modelforge", path = ... }` requirement are written from memory of uv's format. I tried to check them against uv on a throwaway tiny wheel and couldn't run it. The verifier checks the lock for self-consistency, not for acceptance by uv.
2. `--no-build` may fail if any locked package has only a source archive; that would be a real finding, not a flaw in the check.
3. Reproducible wheel bytes (hatchling honors `SOURCE_DATE_EPOCH`) are not shown; the bundle pins whichever wheel it is given.
4. The uv flag spellings (`--no-config`, `--no-editable`, `--no-build`) should be confirmed with `uv sync --help` on the proof host.
5. Nothing here says the pinned CUDA/torch stack works on any Linux host.

## Parent verification on Linux x86_64

In a disposable WSL checkout, uv 0.13.10 built the actual ModelForge wheel offline. The source-wheel acceptance tests verified that its package files match the checkout, checked staging against the fixture digest, and rejected a wrong digest. With the production `requires-dist` metadata preserved in the derived lock, `uv lock --check` resolved 112 entries and left the lock bytes unchanged. This is not evidence of a successful dependency install, production digest authentication, or GPU execution.

## Synthetic proof vs full Linux proof

Two different claims; only the first is attempted by `SyntheticUvProof` in `tests/test_release_bundle.py`.

| | Synthetic proof | Full Linux release proof |
|---|---|---|
| Wheel | tiny pure wheel with no dependencies | real `uv build --wheel` of this checkout |
| Lock | hand-written, one local wheel and a virtual root | `derive_release_lock` of the real 110-package lock |
| Question answered | does uv take a locked relative `path` wheel with its sha256 and size, install it with `--locked --no-build --offline`, leave the lock unchanged, put the venv outside the source, and reject a wrong hash? | does uv accept the derived real lock, resolve every locked file with `--no-build`, and give a working Unsloth/CUDA environment? |
| Network | none: `UV_OFFLINE=1`, `UV_PYTHON_DOWNLOADS=never`, empty scratch cache, config off | needed to fetch about 110 locked packages |
| Host | any host with a Python 3.12 (a non-Linux host drops the Linux-only marker, so it says nothing about that shape) | Linux x86_64 only |
| Says nothing about | the real lock, sdists, torch/CUDA, training | n/a until run |

The synthetic test is skipped unless `MODELFORGE_TEST_UV=/abs/uv` and `MODELFORGE_TEST_PYTHON312=/abs/python3.12` are set. It never uses the checkout's lock, cache or environment. A passing run does not show the full bundle installs.

Verifier audit (this pass, by reading; not executed): the manifest check now refuses any `[tool.uv]` setting beyond `package`, `environments`, `python-preference` and `sources` (an `index-url` or `find-links` would redirect where packages come from), the lock check now requires exactly one virtual root that requires the wheel as exactly `{ name, path }`, the locked wheel entry must hold exactly `filename`, `hash` and `size`, and a malformed file entry in `release-bundle.json` is a finding rather than a crash. `main` prints "uv has not been asked" on success, and a test pins that wording.

## Linux proof command (parent to run, throwaway root, no GPU needed for steps 1-4)

Run from the repository root on a Linux x86_64 host with `uv` installed. Keep every path under one new folder.

```sh
R=$(mktemp -d) && export SOURCE_DATE_EPOCH=1700000000
# 1. Prebuilt wheel (needs hatchling from PyPI; builds from this checkout, installs nothing)
uv build --wheel --out-dir "$R/dist"
# 2. Build and self-check the bundle
uv run --locked python -I -m modelforge.release_bundle build --wheel "$R"/dist/modelforge-*.whl --out "$R/bundle"
# `build` printed the manifest digest. In a real release it comes from a trusted channel, not from the bundle folder.
uv run --locked python -I -m modelforge.release_bundle verify "$R/bundle" --trusted-sha256 "$(shasum -a 256 "$R/bundle/release-bundle.json" | cut -d' ' -f1)"
# 3. The decisive step: does uv accept the derived lock unchanged? (reads package metadata, installs nothing)
UV_NO_CONFIG=1 uv lock --check --project "$R/bundle" --python 3.12
# 4. Developer files untouched
git status --porcelain runtimes uv.lock pyproject.toml   # expect no output
```

Step 5, only after 1-4 pass and only where a multi-GB install is acceptable: run the `installer_plan(uv, root).argv` with exactly `.env` as the environment (`env -i` plus those variables) under a fresh root, then `"$ROOT/venv/bin/python" -I -c "import modelforge,sys; print(modelforge.__file__)"` and confirm the path is inside `$ROOT/venv`, not the checkout. This shows isolation, not that training works. Run a real GPU job before claiming trainer or CUDA compatibility.

## Opt-in Linux acceptance harness (`tests/test_linux_bundle_acceptance.py`)

Skipped by default, including in CI and `unittest discover`. It only runs on a disposable Linux x86_64 host, in one fresh temporary folder with its own HOME, uv cache, uv Python folder, bundle, staged copy and venv. It never reads the real home or `~/.modelforge`, starts no controller, calls no route and has no path to browser Apply (`apply_available` is untouched).

| Variable | Effect |
|---|---|
| `MODELFORGE_LINUX_PROOF=1` | Opt in. Without it everything is skipped. |
| `MODELFORGE_LINUX_PROOF_WHEEL=/abs/modelforge-*.whl` | The real `uv build --wheel` output of this checkout. The harness never builds one (that needs hatchling from PyPI). |
| `MODELFORGE_LINUX_PROOF_UV=/abs/uv` | uv binary, needed only for the install class. |
| `MODELFORGE_LINUX_PROOF_DOWNLOAD=1` | Explicit permission to fetch about 110 locked packages and uv's Python (multi-GB). Without it the install class is skipped and nothing touches the network; the plan's environment gets `UV_OFFLINE=1` and `UV_PYTHON_DOWNLOADS=never`. |

- **`LinuxBundleProof`** (no uv, no network): builds the bundle from the supplied wheel; checks the digest the build returned (the harness fixture) verifies and a wrong digest does not; checks every packaged `modelforge/` file equals this checkout's `packages/modelforge`; stages only against the right digest; checks the install plan's paths all sit under one root away from the real home.
- **`LinuxBundleInstallProof`** (needs wheel, uv and download opt-in): stage, then `uv lock --check`, then the plan's `uv sync --project <staged> --locked --no-editable --no-dev --no-build --python 3.12`; the staged lock and bundle must be unchanged; locked packages (`uv export --frozen`) must equal `uv pip freeze` of the venv exactly; then `python -I` from an empty directory must import `modelforge` from inside the venv and not the checkout.

How to run on the Linux host (a later task, not done here):

```sh
R=$(mktemp -d); uv build --wheel --out-dir "$R/dist"
MODELFORGE_LINUX_PROOF=1 MODELFORGE_LINUX_PROOF_WHEEL="$(echo $R/dist/modelforge-*.whl)" \
  uv run --locked python -m unittest -v tests.test_linux_bundle_acceptance              # offline classes only
# then, only where the multi-GB install is acceptable:
MODELFORGE_LINUX_PROOF_UV="$(command -v uv)" MODELFORGE_LINUX_PROOF_DOWNLOAD=1 ... same command
```

**Status: written, not executed.** On this macOS arm64 host the module imports and both classes skip (8 skips in the combined run with `tests.test_release_bundle`, which passes otherwise). Neither class has run on Linux, so nothing here shows uv accepts the derived lock, that `--no-build` works on the real lock, or that the frozen/freeze comparison matches (marker-conditional packages or uv's output format may need adjusting; a mismatch is a finding to read, not a reason to loosen the check).

What a pass would and would not show, precisely:

- **Linux gate:** `sys.platform == "linux"` and `x86_64`; WSL2 counts as Linux but the harness doesn't distinguish it. Python 3.12 is requested from uv; the host's own Python is not used.
- **Toolchain gate:** the uv version and flag spellings, and the hatchling that built the wheel, are whatever the host had and are not recorded or pinned. Wheel reproducibility is not checked.
- **Provenance gate:** the trusted digest is produced by the same harness that builds the bundle, so it proves self-consistency only. The wheel's source is compared with this checkout's files, not with a commit or a signed release. PyPI hashes remain trust-as-locked.
- **Not shown:** CUDA or torch working, GPU or training behaviour, a worker preflight, or any real install through the app.

## Go / no-go

- **Go** for continuing this design: keep the editable developer workflow, treat the release bundle as separate generated inputs, and have the future installer consume only a verified, staged bundle with the isolated environment above.
- **No-go** on wiring an installer or Apply route, and on claiming a release install works, until: the new tests pass; step 3 shows uv accepts the derived lock (if it doesn't, uv's own output is the source of truth and the derivation changes, or the lock is produced by `uv lock` from the release manifest with the verifier as the gate); `uv sync --locked --no-build` succeeds in step 5 on a real Linux host; and a real GPU job passes in the installed environment.
- **Not decided here:** where a release wheel comes from (built in CI or by the user), who signs or publishes bundles, and how the installer's consent and job handling work (the apply slice named in the install plan task).

## Policy not decided here, and what is not pinned

This prototype does not claim full pinning or provenance. Stated plainly:

- **Pinned by the checks:** each other file of the bundle, by the trusted manifest digest; modelforge, by the wheel's sha256 and size; direct runtime dependencies, by exact `==`; every locked file, by sha256 and a `files.pythonhosted.org` URL; Linux x86_64 and Python 3.12 only.
- **Artifact origin (deferred):** the digest's trust root is undecided: who computes it, signs it and publishes it (CI release job, a signed release asset, a key the app ships) and how the app learns it. Until then `verify` proves "matches the digest I was given", nothing about who made the digest. The wheel's source commit and builder are not recorded or checked either. PyPI hashes in the lock are trust-as-locked: the lock was resolved from PyPI once and nothing here re-attests it.
- **Requirements (deferred):** the wheel's `Requires-Dist` ranges are compared with the lock by package name only, not by whether each locked version satisfies the range. The runtime's transitive packages are pinned by the lock, not by this verifier re-resolving them. Extras are skipped.
- **Toolchain (deferred):** the uv binary, its version and flags, the uv-managed Python download, and the build backend (hatchling) that made the wheel are not pinned or verified by the bundle. `--no-build` means sdists fail rather than build, which keeps build tools out of the install but is untested on the real lock.
- **Other gates:** `release-bundle.json` carries no signature or expiry/rollback counter, so an older valid bundle with an older trusted digest is accepted.

Release gates still open: all of the above; the opt-in Linux harness run; the synthetic uv proof; the Linux proof steps 1-5; a real GPU job; issue #69 read against this design.
