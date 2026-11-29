"""A stand-in for the training stages. It loads no model, and only tests can run it.

    python sft_stage.py CONTROL_FOLDER STAGE ATTEMPT_FOLDER

`plan.json` in the control folder says how each stage behaves.
"""

import json
import os
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from modelforge.training_contracts import (
    LogLine,
    MetricPoint,
    ReloadVerification,
    ResolvedSftConfig,
    RunError,
    RuntimeFingerprint,
    TrainingMetrics,
)
from modelforge.worker_protocol import (
    MODEL,
    OUTBOX,
    STAGE_CHANNEL,
    AttemptSpec,
    PreflightOutcome,
    StageChannel,
    StageFailed,
    TrainingDone,
    VerificationDone,
)


def main() -> None:
    control, stage, folder = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    plan = json.loads((control / "plan.json").read_text()).get(stage, {})
    if plan.get("ignore_term"):
        for ignored in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(ignored, signal.SIG_IGN)
    spec = AttemptSpec.model_validate_json((folder / "spec.json").read_bytes())
    journal = [json.loads(line)["body"] for line in (folder / "journal.jsonl").read_text().splitlines()] \
        if (folder / "journal.jsonl").exists() else []
    with (control / "stages.jsonl").open("a") as log:
        log.write(json.dumps({
            "stage": stage, "attempt": spec.attempt_id, "pid": os.getpid(), "parent": os.getppid(),
            "journal": [body["type"] for body in journal],
            "saved": sorted(name for name in ("resolved-config.json", "runtime.json") if (folder / name).exists()),
            "environment": dict(os.environ),
        }) + "\n")
    channel = StageChannel()
    (folder / OUTBOX / f"{stage}.created").touch()
    if text := plan.get("print"):
        sys.stdout.buffer.write(text.encode("utf-8"))
        sys.stdout.flush()
    if plan.get("leave_child"):
        # This process keeps the inherited locks after its parent exits.
        locks = [fd for fd in range(3, 64) if _is_lock(fd, folder)]
        subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], pass_fds=locks,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if wait := plan.get("wait_for"):
        (control / f"{stage}.waiting").touch()
        while not (control / wait).exists():
            time.sleep(0.02)
    if "raw" in plan:
        os.write(int(os.environ[STAGE_CHANNEL]), plan["raw"].encode("utf-8"))
    if "fail" in plan:
        channel.send(StageFailed(error=RunError(**plan["fail"])))
    if plan.get("kill"):
        os.kill(os.getpid(), signal.SIGKILL)
    if "exit" in plan:
        sys.exit(plan["exit"])
    for _ in range(plan.get("results", 1)):
        send_result(stage, plan, spec, folder, channel)
    sys.exit(plan.get("exit_after", 0))


def _is_lock(descriptor: int, folder: Path) -> bool:
    try:
        return os.path.samestat(os.fstat(descriptor), os.stat(folder / "attempt.lock"))
    except OSError:
        return False


def send_result(stage, plan, spec, folder, channel) -> None:
    model = folder / OUTBOX / MODEL
    if stage == "preflight":
        channel.send(PreflightOutcome.model_validate_json(json.dumps({
            "worker_issues": plan.get("worker_issues", []), "dataset_issues": plan.get("dataset_issues", []),
            "precision": plan.get("precision", "bf16"),
            "runtime": RuntimeFingerprint(
                runtime_id=plan.get("runtime_id", spec.config.recipe.runtime_id), packages={"stand-in": "1"},
            ).model_dump(),
        })))
    elif stage == "train":
        config = ResolvedSftConfig.model_validate_json((folder / "resolved-config.json").read_bytes())
        channel.send(LogLine(type="log", stream="system", text="Training started"))
        for step in range(1, plan.get("steps", 3) + 1):
            channel.send(MetricPoint(type="metric", step=step, epoch=float(step), loss=1.0 / step))
            time.sleep(plan.get("step_seconds", 0))
        model.mkdir()
        for name, text in plan.get("files", {
            "adapter_config.json": "{}", "adapter_model.safetensors": spec.attempt_id, "tokenizer/tokenizer.json": "{}",
        }).items():
            (model / name).parent.mkdir(exist_ok=True)
            (model / name).write_text(text)
        if plan.get("link"):
            (model / "linked.json").symlink_to(folder / "spec.json")
        channel.send(TrainingDone(metrics=TrainingMetrics(
            global_steps=3, supervised_tokens=10, final_train_loss=0.5,
            final_eval_loss=None if config.validation_dataset is None else 0.6,
        )))
    else:
        if plan.get("change_model"):
            (model / "adapter_model.safetensors").write_text("changed")
        channel.send(VerificationDone(verification=ReloadVerification(
            verified_at=datetime.now(UTC), method="clean_reload_generate", passed=True,
            prompt_sha256="a" * 64, output_sha256="b" * 64,
        )))


if __name__ == "__main__":
    main()
