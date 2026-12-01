"""A controller that uses the stand-in stages and can kill itself at a chosen call. Tests only.

Set MODELFORGE_TEST_CRASH to CALL:before:N or CALL:after:N to kill it around the Nth call.
"""

import os
import signal
import sys
from pathlib import Path

from modelforge import checkpoint_store
from modelforge.api import build_local_app
from modelforge.artifact_store import ArtifactStore
from modelforge.checkpoint_store import CheckpointStore
from modelforge.job_ledger import JobLedger
from modelforge.local_attempt_host import LocalAttemptHost
from modelforge.sft_jobs import TrainingSetup
from modelforge.training_contracts import ModelRecipe

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ModelRecipe.model_validate_json(
    (ROOT / "runtimes/unsloth/recipes/llama-3.2-1b-instruct-qlora.json").read_text())
STAGE = Path(__file__).with_name("sft_stage.py")
EVAL_STAGE = Path(__file__).with_name("eval_stage.py")
CALLS = {
    "claim": (JobLedger, "claim_training"), "prepare": (LocalAttemptHost, "prepare"),
    "mark_launched": (JobLedger, "mark_launched"), "launch": (LocalAttemptHost, "launch"),
    "put": (ArtifactStore, "put"), "apply": (JobLedger, "apply"), "interrupt": (JobLedger, "interrupt"),
    "request_stop": (LocalAttemptHost, "request_stop"), "released": (JobLedger, "mark_released"),
    "discard": (LocalAttemptHost, "discard_files"), "cancel": (JobLedger, "cancel"),
    "copy": (checkpoint_store, "copy_new"), "publish": (CheckpointStore, "publish"), "remove": (CheckpointStore, "remove"),
    "discard_checkpoint": (LocalAttemptHost, "discard_checkpoint"),
}


def setup(control: Path) -> TrainingSetup:
    return TrainingSetup(
        command=(sys.executable, sys.executable, str(STAGE), str(control)), recipes={RECIPE.recipe_id: RECIPE},
        evaluation_command=(sys.executable, sys.executable, str(EVAL_STAGE), str(control)),
    )


def crash_at(point: str) -> None:
    name, when, number = point.split(":")
    owner, attribute = CALLS[name]
    real, calls = getattr(owner, attribute), []

    def call(*args, **kwargs):
        if name == "claim":
            # Only count claims that find a run.
            result = real(*args, **kwargs)
            calls.extend([None] * bool(result))
            if len(calls) == int(number) and result:
                os.kill(os.getpid(), signal.SIGKILL)
            return result
        calls.append(None)
        if when == "before" and len(calls) == int(number):
            os.kill(os.getpid(), signal.SIGKILL)
        result = real(*args, **kwargs)
        if when == "after" and len(calls) == int(number):
            os.kill(os.getpid(), signal.SIGKILL)
        return result

    setattr(owner, attribute, call)


def create():
    app = build_local_app(setup(Path(os.environ["MODELFORGE_TEST_CONTROL"])))
    if point := os.environ.get("MODELFORGE_TEST_CRASH"):
        crash_at(point)
    return app
