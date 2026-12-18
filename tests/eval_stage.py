"""CPU stand-in for the evaluation stages. Raw outputs still go through the real scorer."""

import json
import os
import signal
import sys
import time
from pathlib import Path

from modelforge.dataset_contracts import ArtifactRef, ConversationRow
from modelforge.eval_scoring import case_from_row
from modelforge.evaluation_contracts import EvalProtocol
from modelforge.training_contracts import ArtifactFile, EvalProgress, RunError, RuntimeFingerprint
from modelforge.worker_protocol import (
    CONFIG, EVAL_ADAPTER, EVAL_DIAGNOSTICS, EVAL_OUTPUT, OUTBOX, SPEC, EvalAttemptSpec, EvalRawCase, EvaluationDone,
    PreflightOutcome, StageChannel, StageFailed, evaluation_trace, write_new,
)

PRIVATE_OUTPUT = "SYNTHETIC CONFIDENTIAL OUTPUT"


def main() -> None:
    control, stage, folder = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    plan = json.loads((control / "plan.json").read_text()).get("evaluate", {})
    spec = EvalAttemptSpec.model_validate_json((folder / SPEC).read_bytes())
    channel = StageChannel()
    if stage == "preflight":
        if spec.config.model.kind == "adapter":
            assert (folder / EVAL_ADAPTER / "adapter_model.safetensors").is_file()
        channel.send(PreflightOutcome(
            runtime=RuntimeFingerprint(runtime_id=spec.config.recipe.runtime_id, packages={"torch": "fake"}),
            precision=spec.config.precision or "bf16",
        ))
        return
    assert stage == "evaluate" and os.environ["HF_HUB_OFFLINE"] == "1"
    protocol = EvalProtocol.model_validate_json((folder / CONFIG).read_bytes())
    assert protocol == spec.config.protocol(protocol.precision)
    assert protocol.scorer_version == plan.get("scorer_version", 2)
    rows = [ConversationRow.model_validate_json(line) for file in spec.suite
            for line in (folder / file.path).read_bytes().splitlines()]
    outputs = []
    wrap_call = plan.get("wrap_call") and spec.config.model.kind == "base"
    for index, row in enumerate(rows, 1):
        case = case_from_row(row)
        output = case.expected.content or ""
        if case.kind == "tool_call":
            call, = case.expected.tool_calls
            output = json.dumps({"name": call.name, "parameters": call.arguments})
            if wrap_call:
                output = json.dumps({"type": "function", "function": {
                    "name": call.name, "arguments": json.dumps({"order_id": str(call.arguments["order_id"])}),
                }})
                wrap_call = False
        if spec.config.model.kind == "base" and index == 1:
            output = PRIVATE_OUTPUT
        failed = index == plan.get("fail_base_case") and spec.config.model.kind == "base"
        raw = EvalRawCase(
            row_id=row.row_id, prompt_sha256=ArtifactRef.from_bytes(row.row_id.encode()).sha256, prompt_tokens=24,
            output_tokens=0 if failed else 4, output="" if failed else output, finish="error" if failed else "stop",
            error_code="generation_failed" if failed else None,
        )
        outputs.append(raw.model_dump_json())
        channel.send(EvalProgress(type="eval_progress", done=index, total=len(rows)))
        if index == 1 and (wait := plan.get("wait_for")):
            # Worker terminal output, like some library warnings, is private in evaluation.
            print(PRIVATE_OUTPUT, file=sys.stderr, flush=True)
            (control / "evaluate.waiting").touch()
            while not (control / wait).exists():
                time.sleep(0.02)
        if index == 1 and plan.get("kill"):
            os.kill(os.getpid(), signal.SIGKILL)
        if index == 1 and plan.get("runtime_fault"):
            try:
                raise RuntimeError(PRIVATE_OUTPUT)
            except RuntimeError as error:
                with os.fdopen(int(os.environ[EVAL_DIAGNOSTICS]), "w") as log:
                    log.write(evaluation_trace(error))
                channel.send(StageFailed(error=RunError(
                    code="runtime_error", retryable=True, message="The evaluation worker stopped unexpectedly.",
                )))
                sys.exit(1)
    if plan.get("missing"):
        outputs.pop()
    data = ("\n".join(outputs) + "\n").encode()
    write_new(folder / OUTBOX / EVAL_OUTPUT, data)
    channel.send(EvaluationDone(output=ArtifactFile(path=EVAL_OUTPUT, artifact=ArtifactRef.from_bytes(data))))


if __name__ == "__main__":
    main()
