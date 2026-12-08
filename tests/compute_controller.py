"""A controller whose host probe is scripted by a file, so browser tests can show every state. Tests only.

MODELFORGE_TEST_CONTROL is a folder. `host.json` holds {"codes": [...]}, the issue codes the probe reports,
and is read at each probe. Every probe appends a line to `probes.log`. Set MODELFORGE_TEST_TRAINING to
`1` for a controller with the stand-in training stages, which counts as a configured runtime. Set
MODELFORGE_TEST_RECHECK_SECONDS to turn on the recheck limit, which is off here by default.
"""

import json
import os
from pathlib import Path

from sft_controller import setup

from modelforge.api import build_local_app
from modelforge.compute_inventory import ComputeInventoryService
from modelforge.training_contracts import WorkerIssue

MESSAGE = "Scripted by the test. /private/should-not-be-copied"


def create():
    control = Path(os.environ["MODELFORGE_TEST_CONTROL"])
    configured = os.environ.get("MODELFORGE_TEST_TRAINING") == "1"
    app = build_local_app(setup(control) if configured else None)

    def probe(**_):
        with (control / "probes.log").open("a", encoding="utf-8") as log:
            log.write("probe\n")
        codes = json.loads((control / "host.json").read_text(encoding="utf-8"))["codes"]
        return tuple(WorkerIssue(code=code, message=MESSAGE) for code in codes)

    data_dir = Path(os.environ["MODELFORGE_DATA_DIR"])
    # No limit unless a test asks for one, so tests that recheck back to back don't have to wait.
    interval = float(os.environ.get("MODELFORGE_TEST_RECHECK_SECONDS", "0"))
    app.state.compute = ComputeInventoryService(data_dir, app.state.training, probe=probe, recheck_interval=interval)
    return app
