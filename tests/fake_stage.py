"""Run the real training stages with stand-in ML libraries. Only tests use this.

    python fake_stage.py CONTROL_FOLDER STAGE ATTEMPT_FOLDER

Hardware checks and the Hugging Face download are replaced. The rest is the real stage code.
"""

import importlib.util
import json
import os
import sys
from functools import partial
from pathlib import Path

TESTS = Path(__file__).resolve().parent
STAGE = TESTS.parent / "runtimes/unsloth/sft_stage.py"


def load_stage():
    spec = importlib.util.spec_from_file_location("unsloth_sft_stage", STAGE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    control, stage = Path(sys.argv[1]), sys.argv[2]
    os.environ["MODELFORGE_FAKE_ML"] = str(control)
    sys.path.insert(0, str(TESTS / "fake_ml"))
    from _fake import plan, record

    from modelforge.training_contracts import RuntimeFingerprint, WorkerIssue
    from modelforge.worker_preflight import RuntimeCheck

    record("stage", name=stage, environment=dict(os.environ))

    def download(*, local_files_only, **arguments):
        record("snapshot", stage=stage, local_files_only=local_files_only, revision=arguments["revision"])
        if plan("no_download"):
            raise OSError("No network")
        return str(control / plan("snapshot"))

    def check_runtime(torch, recipe, runtime_dir):
        packages = {"stand-in": "1", **plan(f"packages_{stage}", {})}
        issues = tuple(WorkerIssue(**issue) for issue in plan("runtime_issues", ()))
        return RuntimeCheck(
            issues=issues,
            runtime=None if issues else RuntimeFingerprint(runtime_id=recipe.runtime_id, packages=packages),
            precision=None if issues else plan(f"precision_{stage}", plan("precision", "bf16")),
        )

    module = load_stage()
    module.check_host = lambda: tuple(WorkerIssue(**issue) for issue in plan("host_issues", ()))
    module.check_runtime = check_runtime
    module.download_base_snapshot = partial(module.download_base_snapshot, download=download)
    module.find_base_snapshot = partial(module.find_base_snapshot, download=download)
    if (wait := plan(f"wait_before_{stage}")) is not None:
        (control / f"{stage}.waiting").touch()
        import time
        while not (control / wait).exists():
            time.sleep(0.02)
    if plan(f"kill_{stage}"):
        os.kill(os.getpid(), 9)
    if stage == "check_export":
        sys.modules["sft_stage"] = module
        sys.path.insert(0, str(STAGE.parent))
        import check_export

        return check_export.main(sys.argv[3:])
    return module.main(sys.argv[2:])


if __name__ == "__main__":
    sys.exit(main())
