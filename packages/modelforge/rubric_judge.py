"""Opt-in position-swapped Rubric Judge calibrated against saved Blind Review human votes.

Every pair is judged twice: forward (A=base, B=tuned) and swapped (A=tuned, B=base).
Any disagreement between the two orders is recorded explicitly as `position_biased` (`inconclusive`)
so position bias is measured rather than hidden.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from hashlib import sha256
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import AwareDatetime, Field, NonNegativeFloat, NonNegativeInt, PositiveInt

from .blind_review_store import ResolvedPreference, SavedBlindVote
from .dataset_contracts import AssistantMessage, ConversationRow, NonBlank, Sha256Digest, _Contract
from .evaluation_contracts import EvalCaseResult, EvalReport

JudgeVerdict = Literal["base", "tuned", "tie", "neither", "inconclusive", "error"]
JudgeBackend = Literal["local_heuristic", "openrouter", "openai_compatible"]
CalibrationTier = Literal["strong", "moderate", "weak", "uncalibrated"]

DEFAULT_RUBRIC = (
    "Compare Response A and Response B against the prompt and expected reference answer. "
    "Prefer factual accuracy, exact format/schema compliance, and conciseness over verbosity. "
    "Reply with JSON: {\"winner\": \"A\" | \"B\" | \"TIE\" | \"NEITHER\", \"reason\": \"brief justification\"}."
)


class RubricJudgeRequest(_Contract):
    base_run_id: NonBlank
    tuned_run_id: NonBlank
    backend: JudgeBackend = "local_heuristic"
    judge_model: NonBlank = "local-deterministic-rubric-v1"
    rubric_id: NonBlank = "default-accuracy-format"
    rubric_version: PositiveInt = 1
    rubric_text: NonBlank = DEFAULT_RUBRIC
    api_base_url: NonBlank | None = None
    max_cases: Annotated[int, Field(ge=1, le=200)] = 50
    confirm_external_send: bool = False


class RubricCaseVerdict(_Contract):
    row_id: NonBlank
    forward_winner: Literal["base", "tuned", "tie", "neither", "unparsed", "error"]
    swapped_winner: Literal["base", "tuned", "tie", "neither", "unparsed", "error"]
    consistent: bool
    verdict: JudgeVerdict
    rationale: str | None = None
    human_preference: ResolvedPreference | None = None
    agrees_with_human: bool | None = None


class JudgeCalibration(_Contract):
    tier: CalibrationTier
    overlap_cases: NonNegativeInt
    agreed_cases: NonNegativeInt
    agreement_rate: NonNegativeFloat | None
    cohen_kappa: float | None
    note: NonBlank


class RubricJudgeReport(_Contract):
    judge_run_id: NonBlank
    created_at: AwareDatetime
    base_run_id: NonBlank
    tuned_run_id: NonBlank
    protocol_sha256: Sha256Digest
    backend: JudgeBackend
    judge_model: NonBlank
    rubric_id: NonBlank
    rubric_version: PositiveInt
    rubric_sha256: Sha256Digest
    total_cases: NonNegativeInt
    consistent_cases: NonNegativeInt
    position_consistency_rate: NonNegativeFloat
    tuned_wins: NonNegativeInt
    base_wins: NonNegativeInt
    ties: NonNegativeInt
    neither: NonNegativeInt
    inconclusive: NonNegativeInt
    errors: NonNegativeInt
    tuned_win_rate: NonNegativeFloat | None
    calibration: JudgeCalibration
    cases: tuple[RubricCaseVerdict, ...]


PairJudgeFn = Callable[[str, str, str, str, str], tuple[Literal["A", "B", "TIE", "NEITHER", "UNPARSED", "ERROR"], str]]


def _prompt_text(row: ConversationRow | None) -> str:
    if row is None:
        return ""
    return "\n".join(f"{m.role}: {getattr(m, 'content', '') or ''}" for m in row.messages[:-1])


def _expected_text(row: ConversationRow | None) -> str:
    if row is None:
        return ""
    last = row.messages[-1]
    return last.content or "" if isinstance(last, AssistantMessage) else ""


def _token_f1(expected: str, candidate: str) -> float:
    exp_tokens = re.findall(r"\w+", expected.lower())
    cand_tokens = re.findall(r"\w+", candidate.lower())
    if not exp_tokens or not cand_tokens:
        return 1.0 if expected.strip() == candidate.strip() else 0.0
    exp_set = set(exp_tokens)
    cand_set = set(cand_tokens)
    overlap = len(exp_set & cand_set)
    if overlap == 0:
        return 0.0
    prec = overlap / len(cand_set)
    rec = overlap / len(exp_set)
    return 2 * prec * rec / (prec + rec)


def local_heuristic_judge(
    prompt: str,
    expected: str,
    response_a: str,
    response_b: str,
    rubric: str,
) -> tuple[Literal["A", "B", "TIE", "NEITHER", "UNPARSED", "ERROR"], str]:
    """Order-invariant deterministic local rubric scorer (exact + token-F1 overlap against reference)."""
    _ = (prompt, rubric)
    if not response_a.strip() and not response_b.strip():
        return "NEITHER", "Both responses were empty."
    score_a = 1.0 if expected.strip() and response_a.strip() == expected.strip() else _token_f1(expected, response_a)
    score_b = 1.0 if expected.strip() and response_b.strip() == expected.strip() else _token_f1(expected, response_b)
    if score_a < 0.05 and score_b < 0.05:
        return "NEITHER", "Neither response matched key reference terms."
    if abs(score_a - score_b) < 0.03:
        return "TIE", f"Similar reference overlap (A={score_a:.2f}, B={score_b:.2f})."
    if score_a > score_b:
        return "A", f"Higher reference overlap (A={score_a:.2f} vs B={score_b:.2f})."
    return "B", f"Higher reference overlap (B={score_b:.2f} vs A={score_a:.2f})."


def _parse_llm_verdict(raw: str) -> tuple[Literal["A", "B", "TIE", "NEITHER", "UNPARSED"], str]:
    text = raw.strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and isinstance(obj.get("winner"), str):
            winner = obj["winner"].strip().upper()
            if winner in ("A", "B", "TIE", "NEITHER"):
                reason = str(obj.get("reason") or "")[:240]
                return winner, reason  # type: ignore[return-value]
    except ValueError:
        pass
    match = re.search(r'"winner"\s*:\s*"(A|B|TIE|NEITHER)"', text, re.IGNORECASE)
    if match:
        return match.group(1).upper(), text[:200]  # type: ignore[return-value]
    match2 = re.search(r"\bWINNER\s*:\s*(A|B|TIE|NEITHER)\b", text, re.IGNORECASE)
    if match2:
        return match2.group(1).upper(), text[:200]  # type: ignore[return-value]
    return "UNPARSED", "Judge response did not contain a parseable winner."


def make_openai_compatible_judge(
    *,
    model: str,
    api_base_url: str,
    api_key: str,
    timeout_seconds: float = 30.0,
) -> PairJudgeFn:
    endpoint = api_base_url.rstrip("/") + "/chat/completions"

    def _call(prompt: str, expected: str, response_a: str, response_b: str, rubric: str):
        payload = json.dumps({
            "model": model,
            "temperature": 0.0,
            "max_tokens": 200,
            "messages": [
                {"role": "system", "content": rubric},
                {
                    "role": "user",
                    "content": (
                        f"Prompt:\n{prompt}\n\nExpected reference:\n{expected}\n\n"
                        f"Response A:\n{response_a}\n\nResponse B:\n{response_b}"
                    ),
                },
            ],
        }).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            content = data["choices"][0]["message"]["content"]
            return _parse_llm_verdict(content)
        except (urllib.error.URLError, KeyError, IndexError, ValueError, TimeoutError):
            return "ERROR", "Hosted judge request failed."

    return _call


def resolve_judge_caller(request: RubricJudgeRequest) -> PairJudgeFn:
    if request.backend == "local_heuristic":
        return local_heuristic_judge
    if not request.confirm_external_send:
        raise ValueError("Confirm sending evaluation prompts and replies to an external judge before running.")
    if request.backend == "openrouter":
        api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            raise ValueError("Set OPENROUTER_API_KEY in the controller environment to use an OpenRouter judge.")
        return make_openai_compatible_judge(
            model=request.judge_model,
            api_base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
        )
    base_url = request.api_base_url or os.environ.get("MODELFORGE_JUDGE_BASE_URL", "").strip()
    if not base_url:
        raise ValueError("Provide api_base_url or set MODELFORGE_JUDGE_BASE_URL for an OpenAI-compatible judge.")
    api_key = os.environ.get("MODELFORGE_JUDGE_API_KEY", "local").strip() or "local"
    return make_openai_compatible_judge(model=request.judge_model, api_base_url=base_url, api_key=api_key)


def _map_order(
    raw: Literal["A", "B", "TIE", "NEITHER", "UNPARSED", "ERROR"],
    *,
    a_is_base: bool,
) -> Literal["base", "tuned", "tie", "neither", "unparsed", "error"]:
    if raw == "TIE":
        return "tie"
    if raw == "NEITHER":
        return "neither"
    if raw == "UNPARSED":
        return "unparsed"
    if raw == "ERROR":
        return "error"
    return "base" if (raw == "A") == a_is_base else "tuned"


def compute_calibration(cases: Sequence[RubricCaseVerdict]) -> JudgeCalibration:
    """Compute exact agreement rate and Cohen's kappa between consistent judge verdicts and human blind votes."""
    paired = [
        (c.verdict, c.human_preference)
        for c in cases
        if c.human_preference is not None and c.verdict in ("base", "tuned", "tie", "neither")
    ]
    n = len(paired)
    if n == 0:
        return JudgeCalibration(
            tier="uncalibrated",
            overlap_cases=0,
            agreed_cases=0,
            agreement_rate=None,
            cohen_kappa=None,
            note="No overlapping human Blind Review votes yet. Cast 5+ blind votes to calibrate this rubric.",
        )
    agreed = sum(1 for j, h in paired if j == h)
    p_o = agreed / n
    categories = ("base", "tuned", "tie", "neither")
    p_e = sum(
        (sum(1 for j, _ in paired if j == cat) / n) * (sum(1 for _, h in paired if h == cat) / n)
        for cat in categories
    )
    kappa = round((p_o - p_e) / (1.0 - p_e), 4) if p_e < 1.0 else (1.0 if p_o == 1.0 else 0.0)
    if n < 5:
        tier: CalibrationTier = "uncalibrated"
        note = f"Matched {agreed}/{n} human votes ({p_o * 100:.0f}%). Cast at least 5 blind votes for a reliable kappa."
    elif kappa >= 0.70:
        tier = "strong"
        note = f"Strong calibration against {n} human blind votes (agreement {p_o * 100:.1f}%, κ={kappa:.2f})."
    elif kappa >= 0.40:
        tier = "moderate"
        note = f"Moderate calibration against {n} human blind votes (agreement {p_o * 100:.1f}%, κ={kappa:.2f})."
    else:
        tier = "weak"
        note = f"Weak calibration against {n} human blind votes (agreement {p_o * 100:.1f}%, κ={kappa:.2f}). Refine the rubric."
    return JudgeCalibration(
        tier=tier,
        overlap_cases=n,
        agreed_cases=agreed,
        agreement_rate=round(p_o, 4),
        cohen_kappa=kappa,
        note=note,
    )


def run_rubric_judge(
    request: RubricJudgeRequest,
    base: EvalReport,
    tuned: EvalReport,
    expected_rows: Mapping[str, ConversationRow],
    human_votes: Sequence[SavedBlindVote] = (),
    caller: PairJudgeFn | None = None,
) -> RubricJudgeReport:
    """Execute position-swapped rubric judgments and calibrate against saved Blind Review votes."""
    if base.protocol_sha256 != tuned.protocol_sha256:
        raise ValueError("Cannot judge two evaluations with different protocols.")
    judge_fn = caller or resolve_judge_caller(request)
    tuned_by_id: dict[str, EvalCaseResult] = {r.row_id: r for r in tuned.results}
    human_by_id: dict[str, ResolvedPreference] = {v.row_id: v.preference for v in human_votes}

    cases: list[RubricCaseVerdict] = []
    consistent_count = 0
    counts = {"base": 0, "tuned": 0, "tie": 0, "neither": 0, "inconclusive": 0, "error": 0}

    for base_case in base.results[: request.max_cases]:
        tuned_case = tuned_by_id.get(base_case.row_id)
        if tuned_case is None or base_case.finish == "error" or tuned_case.finish == "error":
            continue
        row = expected_rows.get(base_case.row_id)
        prompt = _prompt_text(row)
        expected = _expected_text(row)

        raw_fwd, reason_fwd = judge_fn(prompt, expected, base_case.output, tuned_case.output, request.rubric_text)
        raw_swp, reason_swp = judge_fn(prompt, expected, tuned_case.output, base_case.output, request.rubric_text)
        fwd = _map_order(raw_fwd, a_is_base=True)
        swp = _map_order(raw_swp, a_is_base=False)

        if fwd == "error" or swp == "error":
            consistent = False
            verdict: JudgeVerdict = "error"
            rationale = reason_fwd or reason_swp
        elif fwd == "unparsed" or swp == "unparsed":
            consistent = False
            verdict = "inconclusive"
            rationale = "One or both orderings could not be parsed."
        elif fwd == swp:
            consistent = True
            consistent_count += 1
            verdict = fwd  # type: ignore[assignment]
            rationale = reason_fwd
        else:
            consistent = False
            verdict = "inconclusive"
            rationale = f"Position-order disagreement (forward={fwd}, swapped={swp}); marked inconclusive."

        counts[verdict] += 1
        human_pref = human_by_id.get(base_case.row_id)
        agrees = (verdict == human_pref) if (human_pref is not None and verdict in ("base", "tuned", "tie", "neither")) else None
        cases.append(RubricCaseVerdict(
            row_id=base_case.row_id,
            forward_winner=fwd,
            swapped_winner=swp,
            consistent=consistent,
            verdict=verdict,
            rationale=rationale,
            human_preference=human_pref,
            agrees_with_human=agrees,
        ))

    total = len(cases)
    decisive = counts["base"] + counts["tuned"]
    return RubricJudgeReport(
        judge_run_id=f"judge-{uuid4().hex[:12]}",
        created_at=datetime.now(UTC),
        base_run_id=base.run_id,
        tuned_run_id=tuned.run_id,
        protocol_sha256=base.protocol_sha256,
        backend=request.backend,
        judge_model=request.judge_model,
        rubric_id=request.rubric_id,
        rubric_version=request.rubric_version,
        rubric_sha256=sha256(request.rubric_text.encode("utf-8")).hexdigest(),
        total_cases=total,
        consistent_cases=consistent_count,
        position_consistency_rate=round(consistent_count / total, 4) if total else 0.0,
        tuned_wins=counts["tuned"],
        base_wins=counts["base"],
        ties=counts["tie"],
        neither=counts["neither"],
        inconclusive=counts["inconclusive"],
        errors=counts["error"],
        tuned_win_rate=round(counts["tuned"] / decisive, 4) if decisive > 0 else None,
        calibration=compute_calibration(cases),
        cases=tuple(cases),
    )
