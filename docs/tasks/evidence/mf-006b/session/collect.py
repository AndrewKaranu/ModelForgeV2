"""Copy the results that are safe to commit into a new folder.

    python collect.py TARGET_FOLDER

Run this with the controller's Python after the last check. It copies only the results, what the
API showed about each run, and checkpoint manifests. It never copies worker output, weights,
databases, or anything in evidence/private.
"""

import json
import os
import platform
import sys
from pathlib import Path

from modelforge.artifact_store import ArtifactStore
from modelforge.dataset_contracts import ArtifactRef

SESSION = Path(os.environ["SESSION"])
EVIDENCE, target = SESSION / "evidence", Path(sys.argv[1])
target.mkdir(parents=True)


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n")


for path in sorted((EVIDENCE / "results").glob("*.json")):
    write(target / "results" / path.name, read(path))
for name in ("held-out.json", "prompt.json", "browsers.json"):
    if (EVIDENCE / name).exists():
        write(target / name, read(EVIDENCE / name))

stores = {folder: ArtifactStore(folder) for folder in sorted(SESSION.glob("data*")) if (folder / "objects").is_dir()}
for folder in sorted((EVIDENCE / "runs").iterdir()):
    summary = {path.stem: read(path) for path in sorted(folder.glob("*.json")) if path.stem != "events"}
    events = read(folder / "events.json")
    manifests = {}
    for checkpoint in summary["checkpoints"]:
        reference = ArtifactRef.model_validate(checkpoint["manifest"])
        # Some runs used a copied data folder. The reference says exactly which bytes to read.
        for store in stores.values():
            try:
                with store.open(reference) as stream:
                    manifests[checkpoint["checkpoint_id"]] = json.loads(stream.read())
                break
            except FileNotFoundError:
                pass
        else:
            sys.exit(f"The manifest of {checkpoint['checkpoint_id']} wasn't found")
    write(target / "runs" / f"{folder.name}.json", {**summary, "checkpoint_manifests": manifests})
    # One event per line keeps these files small, and their changes easy to read.
    lines = "".join(json.dumps(event, separators=(",", ":"), sort_keys=True) + "\n" for event in events)
    (target / "runs" / f"{folder.name}.events.jsonl").write_text(lines)


write(target / "session.json", {
    "system": platform.system(), "kernel": platform.release(), "controller_python": platform.python_version(),
})
total = [path for path in target.rglob("*") if path.is_file()]
print(f"Collected {len(total)} files, {sum(path.stat().st_size for path in total) // 1024} KiB")
