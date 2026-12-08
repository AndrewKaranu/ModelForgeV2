"""A controller whose host probe is scripted by a file, so browser tests can show every state. Tests only.

MODELFORGE_TEST_CONTROL is a folder. `host.json` holds {"codes": [...]}, the issue codes the probe reports,
and is read at each probe. Every probe appends a line to `probes.log`. Set MODELFORGE_TEST_TRAINING to
`1` for a controller with the stand-in training stages, which counts as a configured runtime. Set
MODELFORGE_TEST_RECHECK_SECONDS to turn on the recheck limit, which is off here by default.

`gpus.json` holds {"status": "detected", "gpus": [{"name": ..., "memory_mib": ...}]} and is read at each probe. For
the GPU test, `gputest.json` holds {"status": ..., "name": ..., "delay": seconds} and is read when the test runs.
Each test appends a line to `gputests.log`. No real GPU, nvidia-smi or runtime Python is used.

`recheck.json` holds {"state": <a saved-worker recheck state>, "delay": seconds} and is read when a saved worker's
Test connection runs. It replaces the real recheck, so no profile is read and no host is contacted. Each run appends
the worker ID to `rechecks.log`.

SSH enrollment uses a fake exchange and writes the fixed handshake envelope to `enrollments.log`.

MODELFORGE_TEST_FREE_GIB fixes the free space the page sees.

`facts.json` holds the install preview's runtime facts (any of `definition_present`, `package_estimate`,
`env_python_present`, `env_python_version`, `uv_found`; `"fail": true` makes the read fail) and is read at each preview, which appends to `plans.log`.
No real runtime folder, uv or network is used.
"""

import json
import os
import time
from collections import namedtuple
from importlib.metadata import version
from pathlib import Path

from sft_controller import setup

from modelforge import compute_inventory, ssh_enrollment_api, ssh_worker
from modelforge.api import build_local_app
from modelforge.compute_install_plan import RuntimeFacts
from modelforge.compute_inventory import ComputeInventoryService, GpuDevice
from modelforge.compute_workers import SshWorkerSummary
from modelforge.ssh_recheck import SshWorkerRecheck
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
    free_gib = os.environ.get("MODELFORGE_TEST_FREE_GIB")
    if free_gib:
        # This process only exists for one browser test, so the real disk doesn't decide what the page shows.
        usage = namedtuple("Usage", "total used free")
        compute_inventory.shutil.disk_usage = lambda _path: usage(0, 0, int(float(free_gib) * compute_inventory.GIB))
    # No limit unless a test asks for one, so tests that recheck back to back don't have to wait.
    interval = float(os.environ.get("MODELFORGE_TEST_RECHECK_SECONDS", "0"))

    def gpu_detect():
        path = control / "gpus.json"
        if not path.exists():
            return "not_found", ()
        found = json.loads(path.read_text(encoding="utf-8"))
        return found["status"], tuple(GpuDevice(**gpu) for gpu in found["gpus"])

    def gpu_test(_python):
        with (control / "gputests.log").open("a", encoding="utf-8") as log:
            log.write("test\n")
        script = json.loads((control / "gputest.json").read_text(encoding="utf-8"))
        time.sleep(script.get("delay", 0))
        return script["status"], script.get("name")

    def runtime_facts():
        # Read at each preview. The defaults describe a runtime that isn't installed, with uv present.
        with (control / "plans.log").open("a", encoding="utf-8") as log:
            log.write("plan\n")
        path = control / "facts.json"
        found = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        if found.pop("fail", False):
            raise OSError("scripted failure of the runtime read")
        return RuntimeFacts(**{
            "definition_present": True, "package_estimate": 5 * 2**30, "env_python_present": False,
            "env_python_version": None, "uv_found": True, **found,
        })

    def ssh_recheck(_data_dir, worker_id):
        # Stands in for the saved-worker recheck, so no profile is read and no host is ever contacted.
        script = json.loads((control / "recheck.json").read_text(encoding="utf-8"))
        with (control / "rechecks.log").open("a", encoding="utf-8") as log:
            log.write(f"{worker_id}\n")
        time.sleep(script.get("delay", 0))
        summary = SshWorkerSummary(
            worker_id=worker_id, protocol_version=1, agent_version="1.2.3", capabilities=("probe", "request_stop"),
        )
        return SshWorkerRecheck(script["state"], summary if script["state"] == "verified" else None)

    app.state.ssh_recheck = ssh_recheck

    def ssh_exchange(_argv, frame, _timeout):
        fields = ssh_worker._decode(frame)
        if fields != {"version": 1, "operation": "handshake", "host_id": "Browser-Worker"}:
            raise AssertionError("Unexpected browser test handshake")
        with (control / "enrollments.log").open("a", encoding="utf-8") as log:
            log.write(json.dumps(fields) + "\n")
        return ssh_worker._encode(fields | {"agent_version": version("modelforge"), "capabilities": ["probe", "request_stop"]})

    ssh_worker._exchange = ssh_exchange
    ssh_enrollment_api._RETRY_SECONDS = 0
    app.state.compute = ComputeInventoryService(
        data_dir, app.state.training, probe=probe, recheck_interval=interval,
        gpu_detect=gpu_detect, gpu_test=gpu_test, gpu_test_python=control / "runtime-python",
        runtime_facts=runtime_facts,
    )
    return app
