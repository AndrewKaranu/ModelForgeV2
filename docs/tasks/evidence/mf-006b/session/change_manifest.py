"""G9: change a saved checkpoint's details in a copy of the data folder.

    python change_manifest.py DATA_FOLDER CHECKPOINT_ID

The new manifest is valid and stored correctly, so only the comparison with the attempt that
made the checkpoint can refuse it.
"""

import io
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

from modelforge.artifact_store import ArtifactStore
from modelforge.dataset_contracts import ArtifactRef
from modelforge.training_contracts import CheckpointManifest

data, checkpoint = Path(sys.argv[1]), sys.argv[2]
if not data.name.startswith("data-g9"):
    sys.exit("Only a G9 copy may be changed")
store = ArtifactStore(data)
with closing(sqlite3.connect(data / "runs.sqlite3")) as db, db:
    (saved,) = db.execute(
        "SELECT manifest_json FROM run_checkpoints WHERE checkpoint_id = ?", (checkpoint,)).fetchone()
    with store.open(ArtifactRef.model_validate_json(saved)) as stream:
        manifest = json.loads(stream.read())
    manifest["runtime"]["packages"]["peft"] = "0.0.1"
    content = CheckpointManifest.model_validate_json(json.dumps(manifest)).model_dump_json().encode("utf-8")
    reference = store.put(io.BytesIO(content))
    db.execute("UPDATE run_checkpoints SET manifest_json = ? WHERE checkpoint_id = ?",
               (reference.model_dump_json(), checkpoint))
