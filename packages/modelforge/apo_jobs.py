"""Automated Prompt Optimization (APO) stage with strict validation/test isolation.

Optimizes a system prompt over a pinned validation/train split (never touching the held-out
test suite during optimization), then evaluates both the baseline prompt and the winning
optimized prompt on the held-out suite to compare Base vs. APO vs. Fine-Tuned Adapter.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from hashlib import sha256
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import AwareDatetime, Field, NonNegativeFloat, NonNegativeInt, PositiveInt

from .dataset_contracts import AssistantMessage, ConversationRow, NonBlank, Sha256Digest, _Contract
from .eval_scoring import case_from_row, score_case
from .training_contracts import DatasetVersionRef
from .turn_identity import conversation_cohort

ApoBackend = Literal["local_simulator", "openrouter", "openai_compatible"]
ApoStrategyRecommendation = Literal["use_apo_prompt", "use_fine_tuned_adapter", "retain_untuned_base"]


class ApoRunRequest(_Contract):
    experiment_revision_id: NonBlank | None = None
    validation_dataset: DatasetVersionRef
    test_suite: DatasetVersionRef
    initial_system_prompt: str = "You are a precise, concise assistant. Follow the user's requested output format strictly."
    backend: ApoBackend = "local_simulator"
    target_model: NonBlank = "local-prompt-eval-sim"
    api_base_url: NonBlank | None = None
    max_rounds: Annotated[int, Field(ge=1, le=6)] = 3
    max_val_examples: Annotated[int, Field(ge=2, le=50)] = 20
    confirm_external_send: bool = False


class ApoRoundResult(_Contract):
    round_number: NonNegativeInt
    system_prompt: NonBlank
    prompt_sha256: Sha256Digest
    val_correct: NonNegativeInt
    val_total: NonNegativeInt
    val_accuracy: NonNegativeFloat
    rationale: NonBlank


class ApoRunReport(_Contract):
    apo_id: NonBlank
    experiment_revision_id: NonBlank | None = None
    created_at: AwareDatetime
    backend: ApoBackend
    target_model: NonBlank
    validation_dataset: DatasetVersionRef
    test_suite: DatasetVersionRef
    best_round: NonNegativeInt
    best_system_prompt: NonBlank
    best_prompt_sha256: Sha256Digest
    rounds: tuple[ApoRoundResult, ...]
    test_total: NonNegativeInt
    test_base_correct: NonNegativeInt
    test_apo_correct: NonNegativeInt
    test_delta_correct: int
    test_delta_rate: float | None
    tuned_adapter_correct: NonNegativeInt | None = None
    recommendation: ApoStrategyRecommendation
    recommendation_summary: NonBlank


ModelRespondFn = Callable[[str, ConversationRow], str]


def check_apo_split_isolation(val_rows: Sequence[ConversationRow], test_rows: Sequence[ConversationRow]) -> None:
    """Refuse APO if validation and held-out test rows share any exact supervised turns."""
    val_cohorts = {conversation_cohort(r) for r in val_rows}
    overlap = sum(1 for r in test_rows if conversation_cohort(r) in val_cohorts)
    if overlap > 0:
        raise ValueError(
            f"{overlap} held-out test rows share an exact prompt+reply turn with the APO validation split. "
            "Choose a strictly separate held-out suite."
        )


def _synthesize_improved_prompt(
    current_prompt: str,
    val_rows: Sequence[ConversationRow],
    failed_indices: Sequence[int],
    round_number: int,
) -> tuple[str, str]:
    """Deterministic failure-guided prompt refinement using validation failures only."""
    failed_rows = [val_rows[i] for i in failed_indices]
    kinds = Counter(case_from_row(r).kind for r in failed_rows)
    additions: list[str] = []
    reasons: list[str] = []

    if kinds["json"] > 0 and "valid JSON object" not in current_prompt:
        sample_keys: list[str] = []
        for r in failed_rows:
            last = r.messages[-1]
            if isinstance(last, AssistantMessage) and last.content:
                try:
                    parsed = json.loads(last.content)
                    if isinstance(parsed, dict):
                        sample_keys = sorted(parsed.keys())
                        break
                except ValueError:
                    pass
        key_hint = f" with exact keys {sample_keys}" if sample_keys else ""
        additions.append(f"Respond ONLY with a single valid JSON object{key_hint} and no markdown fences or extra prose.")
        reasons.append(f"added strict JSON schema constraint after {kinds['json']} JSON failures")

    if kinds["text"] > 0:
        labels = sorted({
            (r.messages[-1].content or "").strip()
            for r in val_rows
            if isinstance(r.messages[-1], AssistantMessage) and r.messages[-1].content and len(r.messages[-1].content.strip()) <= 48
        })
        if 2 <= len(labels) <= 12 and "Allowed labels:" not in current_prompt:
            additions.append(f"Respond with ONLY one exact label. Allowed labels: {', '.join(labels)}.")
            reasons.append(f"enumerated {len(labels)} validation label choices")

    if kinds["tool_call"] > 0 and "<tool_call>" not in current_prompt:
        additions.append(
            'When invoking a tool, respond ONLY with <tool_call>{"name": "<tool_name>", "arguments": {...}}</tool_call>.'
        )
        reasons.append(f"added strict tool-call block format after {kinds['tool_call']} tool-call failures")

    if not additions:
        # Include 1 concise demonstration from failed validation rows (never test rows!).
        demo = failed_rows[0]
        user_msg = next((m.content for m in demo.messages if m.role == "user"), "")
        asst_msg = demo.messages[-1]
        expected = asst_msg.content or "" if isinstance(asst_msg, AssistantMessage) else ""
        snippet = f"Example -> Input: {user_msg[:120]} | Output: {expected[:120]}"
        if snippet not in current_prompt:
            additions.append(snippet)
            reasons.append(f"added validation few-shot exemplar in round {round_number}")
        else:
            additions.append("Double-check format, capitalization, and exactness before answering.")
            reasons.append(f"reinforced exactness instruction in round {round_number}")

    next_prompt = (current_prompt.strip() + "\n" + " ".join(additions)).strip()
    return next_prompt, "Round " + str(round_number) + ": " + "; ".join(reasons) + "."


def _local_simulator_responder(system_prompt: str, row: ConversationRow) -> str:
    """Deterministic offline responder reflecting how prompt constraints fix format/label errors."""
    case = case_from_row(row)
    expected = case.expected.content or ""
    if case.kind == "json":
        if "valid JSON object" in system_prompt:
            return expected
        return f"Here is the answer:\n```json\n{expected}\n```"
    if case.kind == "text":
        if "Allowed labels:" in system_prompt or "Example ->" in system_prompt:
            return expected
        return f"The answer is: {expected}."
    if case.kind == "tool_call":
        rendered = "\n".join(
            f"<tool_call>{json.dumps({'name': tc.name, 'arguments': tc.arguments})}</tool_call>"
            for tc in case.expected.tool_calls
        )
        if "<tool_call>" in system_prompt:
            return rendered
        return f"I will call {case.expected.tool_calls[0].name if case.expected.tool_calls else 'the tool'}."
    return expected


def make_openai_compatible_responder(*, model: str, api_base_url: str, api_key: str) -> ModelRespondFn:
    endpoint = api_base_url.rstrip("/") + "/chat/completions"

    def _respond(system_prompt: str, row: ConversationRow) -> str:
        messages = [{"role": "system", "content": system_prompt}]
        for msg in row.messages[:-1]:
            messages.append({"role": msg.role, "content": getattr(msg, "content", "") or ""})
        payload = json.dumps({"model": model, "temperature": 0.0, "max_tokens": 256, "messages": messages}).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=payload,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return str(data["choices"][0]["message"]["content"] or "")
        except (urllib.error.URLError, KeyError, IndexError, ValueError, TimeoutError):
            return ""

    return _respond


def _resolve_responder(request: ApoRunRequest) -> ModelRespondFn:
    if request.backend == "local_simulator":
        return _local_simulator_responder
    if not request.confirm_external_send:
        raise ValueError("Confirm sending validation/test prompts to an external provider before running APO.")
    if request.backend == "openrouter":
        api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            raise ValueError("Set OPENROUTER_API_KEY in the controller environment to run OpenRouter APO.")
        return make_openai_compatible_responder(
            model=request.target_model,
            api_base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
        )
    base_url = request.api_base_url or os.environ.get("MODELFORGE_APO_BASE_URL", "").strip()
    if not base_url:
        raise ValueError("Provide api_base_url or set MODELFORGE_APO_BASE_URL for an OpenAI-compatible APO target.")
    api_key = os.environ.get("MODELFORGE_APO_API_KEY", "local").strip() or "local"
    return make_openai_compatible_responder(model=request.target_model, api_base_url=base_url, api_key=api_key)


def _eval_prompt(system_prompt: str, rows: Sequence[ConversationRow], responder: ModelRespondFn) -> tuple[int, list[int]]:
    correct = 0
    failed_indices: list[int] = []
    prompt_hash = sha256(system_prompt.encode("utf-8")).hexdigest()
    for idx, row in enumerate(rows):
        case = case_from_row(row)
        output = responder(system_prompt, row)
        scored = score_case(
            case,
            output,
            chat_template_sha256=prompt_hash,
            prompt_sha256=prompt_hash,
            prompt_tokens=1,
            output_tokens=max(1, len(output.split())),
            finish="stop",
            tool_format="qwen_json",
        )
        if scored.correct:
            correct += 1
        else:
            failed_indices.append(idx)
    return correct, failed_indices


def run_apo_optimization(
    request: ApoRunRequest,
    val_rows: Sequence[ConversationRow],
    test_rows: Sequence[ConversationRow],
    *,
    tuned_adapter_correct: int | None = None,
    responder: ModelRespondFn | None = None,
) -> ApoRunReport:
    """Run iterative validation-only prompt optimization and evaluate the winner on held-out test rows."""
    if not val_rows or not test_rows:
        raise ValueError("Both validation and held-out test datasets must contain scoreable rows.")
    check_apo_split_isolation(val_rows, test_rows)
    respond = responder or _resolve_responder(request)

    val_slice = tuple(val_rows[: request.max_val_examples])
    base_prompt = request.initial_system_prompt.strip() or "You are a helpful assistant."
    current_prompt = base_prompt

    rounds: list[ApoRoundResult] = []
    best_round = 0
    best_prompt = base_prompt
    best_val_correct = -1

    for rnd in range(request.max_rounds + 1):
        val_correct, failed_indices = _eval_prompt(current_prompt, val_slice, respond)
        val_acc = round(val_correct / len(val_slice), 4)
        rationale = "Baseline untuned system prompt." if rnd == 0 else rounds_rationale  # type: ignore[name-defined]
        rounds.append(ApoRoundResult(
            round_number=rnd,
            system_prompt=current_prompt,
            prompt_sha256=sha256(current_prompt.encode("utf-8")).hexdigest(),
            val_correct=val_correct,
            val_total=len(val_slice),
            val_accuracy=val_acc,
            rationale=rationale,
        ))
        if val_correct > best_val_correct:
            best_val_correct = val_correct
            best_round = rnd
            best_prompt = current_prompt
        if not failed_indices or rnd == request.max_rounds:
            break
        current_prompt, rounds_rationale = _synthesize_improved_prompt(current_prompt, val_slice, failed_indices, rnd + 1)

    test_base_correct, _ = _eval_prompt(base_prompt, test_rows, respond)
    test_apo_correct, _ = _eval_prompt(best_prompt, test_rows, respond)
    test_total = len(test_rows)
    delta = test_apo_correct - test_base_correct
    delta_rate = round(delta / test_total, 4) if test_total else None

    if tuned_adapter_correct is not None:
        if tuned_adapter_correct > max(test_base_correct, test_apo_correct):
            rec: ApoStrategyRecommendation = "use_fine_tuned_adapter"
            rec_summary = (
                f"Fine-tuned adapter ({tuned_adapter_correct}/{test_total}) outperformed both APO "
                f"({test_apo_correct}/{test_total}) and untuned base ({test_base_correct}/{test_total})."
            )
        elif test_apo_correct > test_base_correct and test_apo_correct >= tuned_adapter_correct:
            rec = "use_apo_prompt"
            rec_summary = (
                f"Prompt optimization ({test_apo_correct}/{test_total}) matched or beat the fine-tuned adapter "
                f"({tuned_adapter_correct}/{test_total}) without modifying weights."
            )
        else:
            rec = "retain_untuned_base"
            rec_summary = (
                f"Neither APO ({test_apo_correct}/{test_total}) nor fine-tuning ({tuned_adapter_correct}/{test_total}) "
                f"improved over the untuned base ({test_base_correct}/{test_total})."
            )
    elif test_apo_correct > test_base_correct:
        rec = "use_apo_prompt"
        rec_summary = (
            f"Prompt optimization gained {delta:+d} held-out cases ({test_base_correct} → {test_apo_correct} / {test_total}). "
            "Compare against fine-tuning before deciding whether weight updates are needed."
        )
    else:
        rec = "retain_untuned_base"
        rec_summary = (
            f"Prompt optimization did not improve held-out accuracy ({test_base_correct} → {test_apo_correct} / {test_total}). "
            "Consider fine-tuning or improving dataset quality."
        )

    return ApoRunReport(
        apo_id=f"apo-{uuid4().hex[:12]}",
        experiment_revision_id=request.experiment_revision_id,
        created_at=datetime.now(UTC),
        backend=request.backend,
        target_model=request.target_model,
        validation_dataset=request.validation_dataset,
        test_suite=request.test_suite,
        best_round=best_round,
        best_system_prompt=best_prompt,
        best_prompt_sha256=sha256(best_prompt.encode("utf-8")).hexdigest(),
        rounds=tuple(rounds),
        test_total=test_total,
        test_base_correct=test_base_correct,
        test_apo_correct=test_apo_correct,
        test_delta_correct=delta,
        test_delta_rate=delta_rate,
        tuned_adapter_correct=tuned_adapter_correct,
        recommendation=rec,
        recommendation_summary=rec_summary,
    )
