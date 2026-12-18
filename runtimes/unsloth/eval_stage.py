"""Run evaluation preflight or greedy generation in the pinned Unsloth runtime."""

import os
import sys
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any

from modelforge.base_snapshot import BaseModelUnavailableError, download_base_snapshot, find_base_snapshot
from modelforge.chat_rendering import RecipeRefusedError, RenderError, prompt_sha256, render_chat, template_arguments
from modelforge.checkpoint_store import matches
from modelforge.dataset_contracts import ArtifactRef, ConversationRow
from modelforge.eval_scoring import case_from_row, supports_tool_calls
from modelforge.evaluation_contracts import EvalCase, EvalProtocol
from modelforge.sft_preflight import check_row_support
from modelforge.training_contracts import (
    ArtifactFile, ConfigIssue, EvalProgress, IssueRow, RowIssueReason, RunError, RuntimeFingerprint, WorkerIssue,
)
from modelforge.unsloth_loading import load_adapter, load_base, load_tokenizer
from modelforge.worker_preflight import check_host, check_runtime
from modelforge.worker_protocol import (
    CONFIG, EVAL_ADAPTER, EVAL_DIAGNOSTICS, EVAL_OUTPUT, OUTBOX, RUNTIME, SPEC, EvalAttemptSpec, EvalRawCase,
    EvaluationDone, PreflightOutcome, StageChannel, StageFailed, UnsafeFileError, evaluation_trace,
    open_worker_file, sync_directory,
)

RUNTIME_DIR = Path(__file__).resolve().parent


class EvalStageError(Exception):
    def __init__(self, code: str, message: str, *, retryable: bool):
        super().__init__(message)
        self.error = RunError(code=code, message=message, retryable=retryable)


def _read_suite(folder: Path, spec: EvalAttemptSpec) -> list[ConversationRow]:
    rows = []
    for file in spec.suite:
        try:
            with open_worker_file(folder, file.path) as stream:
                content = stream.read()
        except UnsafeFileError:
            content = b""
        if ArtifactRef.from_bytes(content) != file.artifact:
            raise EvalStageError("dataset_checksum_mismatch", "The worker's suite copy is missing or damaged.",
                                 retryable=True)
        rows.extend(ConversationRow.model_validate_json(line) for line in content.splitlines())
    if len(rows) != spec.config.case_count or len({row.row_id for row in rows}) != len(rows):
        raise EvalStageError("dataset_incompatible", "The suite does not contain the expected unique rows.",
                             retryable=False)
    return rows


def _adapter_folder(folder: Path, spec: EvalAttemptSpec) -> Path | None:
    if spec.config.model.kind == "base":
        return None
    files = tuple(ArtifactFile(path=file.path.removeprefix(f"{EVAL_ADAPTER}/"), artifact=file.artifact)
                  for file in spec.adapter_files)
    if not files or not matches(folder, EVAL_ADAPTER, files):
        raise EvalStageError("artifact_invalid", "The worker's adapter copy is missing or damaged.", retryable=True)
    return folder / EVAL_ADAPTER


def _issue(row: ConversationRow, reason: RowIssueReason, message: str) -> ConfigIssue:
    return ConfigIssue(code="dataset_incompatible", message=message,
                       row=IssueRow(split="evaluation", row_id=row.row_id, reason=reason))


def _prepare(
    folder: Path, spec: EvalAttemptSpec, tokenizer: Any,
) -> tuple[list[tuple[EvalCase, str, int]], tuple[ConfigIssue, ...]]:
    config = spec.config
    prepared = []
    issues = []
    for row in _read_suite(folder, spec):
        unsupported = check_row_support(config.recipe, "evaluation", row)
        if unsupported:
            issues.extend(unsupported)
            continue
        try:
            case = case_from_row(row)
        except ValueError:
            issues.append(_issue(row, "template_error", "An evaluation row must end in a scorable assistant turn."))
            continue
        if case.kind == "tool_call" and not supports_tool_calls(config.recipe.chat_template_sha256, config.recipe.tool_format):
            issues.append(_issue(row, "tools_unsupported", "The recipe has no supported tool-call parser."))
            continue
        try:
            # Check that the template can render the expected answer as well as the prompt.
            render_chat(tokenizer, config.recipe, row.messages, row.tools)
            prompt = render_chat(tokenizer, config.recipe, case.messages, case.tools, add_generation_prompt=True)
        except RenderError as error:
            issues.append(_issue(row, error.reason, "The recipe cannot render this evaluation row."))
            continue
        count = len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
        if not count or count + config.request.max_new_tokens > config.recipe.max_seq_length_limit:
            issues.append(_issue(row, "too_long", "The rendered prompt and requested reply do not fit this recipe."))
            continue
        prepared.append((case, prompt, count))
    return prepared, tuple(issues)


def preflight(folder: Path, spec: EvalAttemptSpec, channel: StageChannel) -> None:
    recipe = spec.config.recipe
    template_arguments(recipe)
    if issues := check_host():
        channel.send(PreflightOutcome(worker_issues=issues))
        return
    import torch

    found = check_runtime(torch, recipe, RUNTIME_DIR)
    if found.issues:
        channel.send(PreflightOutcome(worker_issues=found.issues))
        return
    precision = spec.config.precision or found.precision
    if precision == "bf16" and found.precision != "bf16":
        channel.send(PreflightOutcome(worker_issues=(WorkerIssue(
            code="runtime_mismatch", message="This evaluation requires a GPU with native bf16 support.",
        ),)))
        return
    _adapter_folder(folder, spec)
    snapshot = find_base_snapshot(recipe) if recipe.recipe_id.startswith("local-hf-") else download_base_snapshot(recipe)
    tokenizer = load_tokenizer(snapshot, recipe)
    _, dataset_issues = _prepare(folder, spec, tokenizer)
    channel.send(PreflightOutcome(dataset_issues=dataset_issues, runtime=found.runtime, precision=precision))


def _generate(model: Any, tokenizer: Any, torch: Any, protocol: EvalProtocol,
              case: EvalCase, prompt: str, prompt_tokens: int) -> EvalRawCase:
    data = dict(row_id=case.row_id, prompt_sha256=prompt_sha256(prompt), prompt_tokens=prompt_tokens)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    if inputs["input_ids"].shape[1] != prompt_tokens:
        raise EvalStageError("runtime_error", "The tokenizer changed the preflight prompt length.", retryable=True)
    inputs = inputs.to("cuda")
    with torch.no_grad():
        result = model.generate(
            **inputs, max_new_tokens=protocol.max_new_tokens, do_sample=False, num_beams=1,
            temperature=None, top_p=None, pad_token_id=tokenizer.pad_token_id,
            return_dict_in_generate=True,
        )
    tokens = result.sequences[0, prompt_tokens:]
    if len(tokens) == 0:
        return EvalRawCase(**data, output="", output_tokens=0, finish="error", error_code="generation_failed")
    if len(tokens) > protocol.max_new_tokens:
        raise EvalStageError("runtime_error", "Generation exceeded the pinned token limit.", retryable=True)
    eos = model.generation_config.eos_token_id
    stop_ids = (eos,) if isinstance(eos, int) else eos or ()
    finish = "length" if len(tokens) == protocol.max_new_tokens and int(tokens[-1]) not in stop_ids else "stop"
    output = tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return EvalRawCase(**data, output=output, output_tokens=len(tokens), finish=finish)


def evaluate(folder: Path, spec: EvalAttemptSpec, channel: StageChannel) -> None:
    from unsloth import FastLanguageModel
    import torch

    recipe = spec.config.recipe
    protocol = EvalProtocol.model_validate_json((folder / CONFIG).read_bytes())
    runtime = RuntimeFingerprint.model_validate_json((folder / RUNTIME).read_bytes())
    measured = check_runtime(torch, recipe, RUNTIME_DIR)
    if (measured.issues or measured.runtime != runtime
            or protocol.fingerprint() != spec.config.protocol(protocol.precision).fingerprint()
            or (protocol.precision == "bf16" and measured.precision != "bf16")):
        raise EvalStageError("worker_incompatible", "The worker or its pinned settings changed after preflight.",
                             retryable=True)
    adapter = _adapter_folder(folder, spec)
    snapshot = find_base_snapshot(recipe)
    tokenizer = load_tokenizer(snapshot, recipe)
    prepared, issues = _prepare(folder, spec, tokenizer)
    if issues:
        raise EvalStageError("dataset_incompatible", "The evaluation suite no longer passes preflight.", retryable=False)
    model = load_base(recipe, snapshot, quantization=protocol.quantization, precision=protocol.precision,
                      max_seq_length=protocol.max_seq_length)
    if adapter is not None:
        model = load_adapter(model, adapter)
    FastLanguageModel.for_inference(model)
    if getattr(model, "max_seq_length", 0) < protocol.max_seq_length:
        raise EvalStageError("settings_not_applied", "The loaded model cannot use the pinned sequence limit.",
                             retryable=False)
    outbox = folder / OUTBOX
    with (outbox / EVAL_OUTPUT).open("xb") as stream:
        for index, (case, prompt, tokens) in enumerate(prepared, 1):
            raw = _generate(model, tokenizer, torch, protocol, case, prompt, tokens)
            stream.write(raw.model_dump_json().encode("utf-8") + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
            channel.send(EvalProgress(type="eval_progress", done=index, total=len(prepared)))
    sync_directory(outbox)
    with open_worker_file(outbox, EVAL_OUTPUT) as stream:
        ref = ArtifactRef.from_bytes(stream.read())
    channel.send(EvaluationDone(output=ArtifactFile(path=EVAL_OUTPUT, artifact=ref)))


def _log_error(stage: str, error: Exception) -> None:
    if (fd := os.environ.get(EVAL_DIAGNOSTICS)) is not None:
        # Failure reporting still works if the private output cannot be written.
        with suppress(OSError):
            with os.fdopen(int(fd), "w", closefd=False) as log:
                log.write(f"Evaluation {stage}\n{evaluation_trace(error)}")


def main(arguments: Sequence[str]) -> int:
    stages = {"preflight": preflight, "evaluate": evaluate}
    if len(arguments) != 2 or arguments[0] not in stages:
        return 2
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    folder = Path(arguments[1])
    channel = StageChannel()
    try:
        spec = EvalAttemptSpec.model_validate_json((folder / SPEC).read_bytes())
        stages[arguments[0]](folder, spec, channel)
    except (EvalStageError, BaseModelUnavailableError, RecipeRefusedError) as error:
        _log_error(arguments[0], error)
        channel.send(StageFailed(error=error.error))
        return 1
    except Exception as error:
        _log_error(arguments[0], error)
        if isinstance(error, getattr(sys.modules.get("torch"), "OutOfMemoryError", ())):
            failure = RunError(
                code="out_of_memory", retryable=True,
                message="The GPU ran out of memory during evaluation. Free GPU memory, then retry the run.",
            )
        else:
            failure = RunError(
                code="runtime_error", retryable=True,
                message="The evaluation worker encountered an unexpected problem. See the worker output, then retry.",
            )
        channel.send(StageFailed(error=failure))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
