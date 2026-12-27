"""Standalone Hugging Face Transformers + PEFT greedy evaluation stage for `runtimes/hf-trl/`."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from modelforge.base_snapshot import BaseModelUnavailableError, download_base_snapshot, find_base_snapshot
from modelforge.chat_rendering import prompt_sha256, render_chat
from modelforge.dataset_contracts import ArtifactRef, ConversationRow
from modelforge.eval_scoring import case_from_row
from modelforge.greedy_decode import decode_greedy
from modelforge.training_contracts import ArtifactFile, EvalProgress, Precision, RunError, RuntimeFingerprint
from modelforge.worker_protocol import (
    EVAL_ADAPTER,
    EVAL_OUTPUT,
    OUTBOX,
    SPEC,
    EvalAttemptSpec,
    EvalRawCase,
    EvaluationDone,
    PreflightOutcome,
    StageChannel,
    StageFailed,
    open_worker_file,
    write_new,
)


def _read_suite(folder: Path, spec: EvalAttemptSpec) -> list[ConversationRow]:
    rows: list[ConversationRow] = []
    for f in spec.suite:
        with open_worker_file(folder, f.path) as stream:
            content = stream.read()
        if ArtifactRef.from_bytes(content) != f.artifact:
            raise ValueError("Suite checksum mismatch.")
        rows.extend(ConversationRow.model_validate_json(line) for line in content.splitlines() if line.strip())
    return rows


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2 or args[0] not in {"preflight", "evaluate"}:
        return 2
    stage, folder = args[0], Path(args[1]).resolve()
    spec = EvalAttemptSpec.model_validate_json((folder / SPEC).read_bytes())

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    recipe = spec.config.recipe
    precision: Precision = "bf16" if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else "fp16"

    channel = StageChannel()
    try:
        try:
            snapshot = find_base_snapshot(recipe)
        except BaseModelUnavailableError:
            snapshot = download_base_snapshot(recipe)
        tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True, trust_remote_code=False, token=False)
        rows = _read_suite(folder, spec)
        if stage == "preflight":
            fp = RuntimeFingerprint(
                runtime_id=recipe.runtime_id,
                packages={"torch": torch.__version__},
                cuda_version=torch.version.cuda if torch.cuda.is_available() else None,
            )
            channel.send(PreflightOutcome(worker_issues=(), dataset_issues=(), runtime=fp, precision=precision))
            return 0

        dtype = torch.bfloat16 if precision == "bf16" else torch.float16
        kwargs: dict[str, Any] = {
            "local_files_only": True,
            "trust_remote_code": False,
            "token": False,
            "dtype": dtype,
            "device_map": "auto" if torch.cuda.is_available() else "cpu",
        }
        if spec.config.quantization == "4bit":
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=dtype)
        model = AutoModelForCausalLM.from_pretrained(str(snapshot), **kwargs)
        if spec.config.model.kind == "adapter":
            model = PeftModel.from_pretrained(model, str(folder / EVAL_ADAPTER), local_files_only=True)
        model.eval()

        out_lines: list[str] = []
        for idx, row in enumerate(rows, start=1):
            case = case_from_row(row)
            prompt = render_chat(tokenizer, recipe, case.messages, case.tools, add_generation_prompt=True)
            decoded = decode_greedy(model, tokenizer, prompt, max_new_tokens=spec.config.max_new_tokens)
            raw = EvalRawCase(
                row_id=case.row_id,
                prompt_sha256=prompt_sha256(prompt),
                prompt_tokens=decoded.prompt_tokens,
                output_tokens=decoded.output_tokens,
                output=decoded.output,
                finish=decoded.finish,
            )
            out_lines.append(raw.model_dump_json())
            channel.send(EvalProgress(type="eval_progress", done=idx, total=len(rows)))

        payload = ("\n".join(out_lines) + "\n").encode("utf-8")
        out_rel = f"{OUTBOX}/{EVAL_OUTPUT}"
        write_new(folder / out_rel, payload)
        channel.send(EvaluationDone(output=ArtifactFile(path=out_rel, artifact=ArtifactRef.from_bytes(payload))))
        return 0
    except Exception as exc:
        channel.send(StageFailed(error=RunError(
            code="runtime_error",
            message=f"HF TRL evaluation `{stage}` failed ({type(exc).__name__}).",
            retryable=False,
        )))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
