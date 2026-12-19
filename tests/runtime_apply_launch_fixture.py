"""Build a disposable, synthetic signed-input fixture for the normal CLI/browser integration."""

import hashlib
import json
import shlex
import sys
from pathlib import Path

from modelforge.release_binding import encode_descriptor
from modelforge.release_bundle import build_bundle
from test_release_bundle import ROOT_PYPROJECT, RUNTIME, make_wheel
from test_runtime_payload_proof import payload_manifest

REPO = Path(__file__).resolve().parents[1]
RELEASE_NAME = "fixture-linux-release"
STANDIN = """#!/bin/sh
set -eu
test "$1" = sync
test "$2" = --project
test -f "$3/release-bundle.json"
test "$4" = --locked
test "$5" = --no-config
test "$6" = --no-editable
test "$7" = --no-dev
test "$8" = --no-build
test "$9" = --python
test "${10}" = 3.12
mkdir -p "$UV_PROJECT_ENVIRONMENT/bin"
printf '#!/bin/sh\\nexit 88\\n' > "$UV_PROJECT_ENVIRONMENT/bin/python"
chmod 700 "$UV_PROJECT_ENVIRONMENT/bin/python"
"""


def make_fixture(root: Path, *, name: str = RELEASE_NAME, fixture_exit: int = 88, pause_install: bool = False) -> dict:
    root = root.resolve()
    scratch = root / "inputs"
    scratch.mkdir()
    bundle = scratch / "bundle"
    wheel = scratch / "wheel"
    wheel.mkdir()
    built = build_bundle(make_wheel(wheel), ROOT_PYPROJECT, RUNTIME, bundle)
    if built.findings:
        raise RuntimeError("Synthetic bundle could not be built")
    payload = scratch / "payload"
    payload.mkdir(mode=0o700)
    runtime = REPO / "runtimes" / "unsloth"
    recipe = sorted((runtime / "recipes").glob("*.json"))[0].read_bytes()
    files = {"uv.lock": (runtime / "uv.lock").read_bytes(), "sft_stage.py": f"raise SystemExit({fixture_exit})\n".encode(),
             "eval_stage.py": b"raise SystemExit(88)\n", "recipes/fixture.json": recipe}
    for rel, raw in files.items():
        member = payload / rel
        member.parent.mkdir(mode=0o700, exist_ok=True)
        member.write_bytes(raw)
    manifest = scratch / "payload-manifest.json"
    raw = payload_manifest(files, built.manifest_sha256)
    manifest.write_bytes(raw)
    descriptor = scratch / "descriptor.json"
    descriptor_bytes = encode_descriptor(built.manifest_sha256, hashlib.sha256(raw).hexdigest())
    descriptor.write_bytes(descriptor_bytes)
    uv = scratch / "uv-fixture"
    standin = STANDIN
    if pause_install:
        gate = shlex.quote(str(root / "finish-install"))
        wait = f'for i in $(seq 1 300); do test ! -f {gate} || break; sleep 0.1; done\ntest -f {gate}\n'
        standin = standin.replace('set -eu\n', 'set -eu\n' + wait)
    uv.write_text(standin, encoding="utf-8")
    uv.chmod(0o700)
    config = root / "operator-config.json"
    config.write_text(json.dumps({
        "schema": 1, "name": name, "bundle": str(bundle), "descriptor": str(descriptor), "payload_manifest": str(manifest),
        "payload_members": str(payload), "uv": str(uv),
    }), encoding="utf-8")
    return {"MODELFORGE_RUNTIME_APPLY_CONFIG": str(config),
            "MODELFORGE_RUNTIME_DESCRIPTOR_SHA256": hashlib.sha256(descriptor_bytes).hexdigest()}


if __name__ == "__main__":
    print(json.dumps(make_fixture(Path(sys.argv[1]), pause_install="--pause-install" in sys.argv[2:])))
