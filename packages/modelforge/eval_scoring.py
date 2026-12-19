"""Deterministic scoring of raw evaluation outputs, without GPU or model dependencies."""

import json
import math
import re
from collections import Counter
from collections.abc import Iterable
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

from .dataset_contracts import (
    ArtifactRef, AssistantMessage, ConversationRow, DatasetManifest, Message, ToolCall, ToolDefinition,
)
from .evaluation_contracts import (
    CASE_KINDS,
    SCORER_VERSION,
    ComparableEval,
    EvalAdapterModel,
    EvalBaseModel,
    EvalCase,
    EvalCaseResult,
    EvalComparison,
    EvalCountDelta,
    EvalFieldResult,
    EvalReport,
    EvalRowChange,
    EvalToolDiagnostics,
    IncomparableEval,
    ScorerVersion,
)
from .training_contracts import _canonical_sha256


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _finite_float(text: str) -> Decimal:
    if not math.isfinite(float(text)):
        raise ValueError("Non-finite JSON value")
    try:
        return Decimal(text)
    except InvalidOperation:
        raise ValueError("Unsupported JSON number") from None


_STRICT_JSON = json.JSONDecoder(object_pairs_hook=_unique_object, parse_float=_finite_float, parse_constant=_finite_float)


def _strict_json(output: str) -> Any:
    return _STRICT_JSON.decode(output)


def _object(output: str) -> dict[str, Any] | None:
    try:
        result = _strict_json(output.strip())
    except (ValueError, RecursionError):
        return None
    return result if isinstance(result, dict) else None


_JSON_NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")


def _same_json(left: Any, right: Any, *, relax_numbers: bool = False) -> bool:
    # Python normally considers True, 1 and 1.0 equal. They are distinct here.
    stack = [(left, right)]
    while stack:
        a, b = stack.pop()
        # Canonical tool arguments already went through the dataset contract's float parser.
        if type(a) is float:
            a = Decimal(str(a))
        if type(b) is float:
            b = Decimal(str(b))
        if relax_numbers and type(a) in (int, Decimal):
            if isinstance(b, str) and _JSON_NUMBER.fullmatch(b):
                try:
                    b = Decimal(b)
                except InvalidOperation:
                    return False
            if type(b) in (int, Decimal):
                if a != b:
                    return False
                continue
        if type(a) is not type(b):
            return False
        if isinstance(a, dict):
            if a.keys() != b.keys():
                return False
            stack.extend((value, b[key]) for key, value in a.items())
        elif isinstance(a, list):
            if len(a) != len(b):
                return False
            stack.extend(zip(a, b))
        elif a != b:
            return False
    return True


def case_from_row(row: ConversationRow) -> EvalCase:
    """Score the final turn, using all preceding messages as context."""
    expected = row.messages[-1]
    if not isinstance(expected, AssistantMessage):
        raise ValueError("An evaluation row must end with an assistant message")
    prompt = row.messages[:-1]
    if not any(message.role == "user" for message in prompt):
        raise ValueError("An evaluation case needs a user turn before the expected assistant turn")
    if expected.tool_calls:
        kind = "tool_call"
    elif _object(expected.content or "") is not None:
        kind = "json"
    else:
        kind = "text"
    return EvalCase(row_id=row.row_id, kind=kind, messages=prompt, tools=row.tools, expected=expected)


ParsedCall = tuple[str, dict[str, Any]]


def _parse_calls(output: str, *, allow_wrapped: bool = False) -> list[ParsedCall] | None:
    text = output.strip().removeprefix("<|python_tag|>").strip()
    try:
        value = _strict_json(text)
    except (ValueError, RecursionError):
        return None
    records = value if isinstance(value, list) else [value]
    calls = []
    for record in records:
        if not isinstance(record, dict):
            return None
        if allow_wrapped and record.keys() in ({"type", "function"}, {"type", "function", "id"}):
            if record["type"] != "function" or not isinstance(record["function"], dict):
                return None
            if "id" in record and (not isinstance(record["id"], str) or not record["id"].strip()):
                return None
            record = record["function"]
        if record.keys() == {"name", "parameters"}:
            name, arguments = record["name"], record["parameters"]
        elif allow_wrapped and record.keys() == {"name", "arguments"}:
            name, arguments = record["name"], record["arguments"]
            if isinstance(arguments, str):
                arguments = _object(arguments)
        else:
            return None
        if not isinstance(name, str) or not name.strip() or not isinstance(arguments, dict):
            return None
        calls.append((name, arguments))
    return calls


_QWEN_TOOL_OPEN, _QWEN_TOOL_CLOSE = "<tool_call>", "</tool_call>"


def parse_qwen_tool_calls(output: str) -> list[ParsedCall] | None:
    """Parse complete Qwen-style tool blocks only; never treat free-form text as a call."""
    remaining = output.strip()
    results = []
    while remaining:
        if not remaining.startswith(_QWEN_TOOL_OPEN):
            return None
        remaining = remaining[len(_QWEN_TOOL_OPEN):].lstrip()
        try:
            record, end = _STRICT_JSON.raw_decode(remaining)
        except (ValueError, RecursionError):
            return None
        remaining = remaining[end:].lstrip()
        if (not remaining.startswith(_QWEN_TOOL_CLOSE) or not isinstance(record, dict)
                or record.keys() != {"name", "arguments"}):
            return None
        name, arguments = record["name"], record["arguments"]
        if not isinstance(name, str) or not name.strip() or not isinstance(arguments, dict):
            return None
        results.append((name, arguments))
        remaining = remaining[len(_QWEN_TOOL_CLOSE):].lstrip()
    return results or None


def _tool_parser(chat_template_sha256: str, tool_format: str | None):
    if tool_format == "qwen_json":
        return parse_qwen_tool_calls
    return _TOOL_PARSERS.get(chat_template_sha256)


# Register the parser against the exact Unsloth chat template.
_TOOL_PARSERS = {
    "5816fce10444e03c2e9ee1ef8a4a1ea61ae7e69e438613f3b17b69d0426223a4": _parse_calls,
}


def supports_tool_calls(chat_template_sha256: str, tool_format: str | None = None) -> bool:
    return _tool_parser(chat_template_sha256, tool_format) is not None


def _text(output: str) -> str:
    return output.replace("\r\n", "\n").replace("\r", "\n").strip()


def _tool_diagnostics(
    output: str, native_calls: list[ParsedCall] | None, expected: tuple[ToolCall, ...],
) -> EvalToolDiagnostics:
    calls = native_calls if native_calls is not None else _parse_calls(output, allow_wrapped=True)
    if calls is None:
        return EvalToolDiagnostics(format="unparsed", names_match=None, argument_names_match=None,
                                   relaxed_argument_values_match=None)
    same_count = len(calls) == len(expected)
    return EvalToolDiagnostics(
        format="exact" if native_calls is not None else "other_known_format",
        names_match=same_count and all(name == call.name for (name, _), call in zip(calls, expected)),
        argument_names_match=same_count and all(args.keys() == call.arguments.keys()
                                               for (_, args), call in zip(calls, expected)),
        relaxed_argument_values_match=same_count and all(_same_json(call.arguments, args, relax_numbers=True)
                                                        for (_, args), call in zip(calls, expected)),
    )


def score_case(
    case: EvalCase, output: str, *, chat_template_sha256: str, prompt_sha256: str,
    prompt_tokens: int, output_tokens: int, finish: Literal["stop", "length", "error"],
    error_code: str | None = None, scorer_version: ScorerVersion = SCORER_VERSION,
    tool_format: str | None = None,
) -> EvalCaseResult:
    """Score one completion. A limit hit is incorrect even if the text looks complete."""
    parse: Literal["parsed", "unparsed", "not_applicable"] = "not_applicable"
    correct: bool | None = None
    fields: tuple[EvalFieldResult, ...] = ()
    tool_diagnostics = None
    if finish == "length":
        correct = False
    elif finish == "stop":
        if case.kind == "json":
            expected = _object(case.expected.content or "")
            if expected is None:
                raise ValueError("The expected JSON answer must be an object")
            actual = _object(output)
            parse = "parsed" if actual is not None else "unparsed"
            correct = actual is not None and _same_json(expected, actual)
            if actual is not None:
                fields = tuple(EvalFieldResult(field=key, correct=key in actual and _same_json(value, actual[key]))
                               for key, value in expected.items())
        elif case.kind == "tool_call":
            parser = _tool_parser(chat_template_sha256, tool_format)
            if parser is None:
                raise ValueError("The chat template has no supported tool-call parser")
            actual_calls = parser(output)
            expected_calls = case.expected.tool_calls
            parse = "parsed" if actual_calls is not None else "unparsed"
            correct = actual_calls is not None and len(actual_calls) == len(expected_calls) and all(
                name == expected.name and _same_json(args, expected.arguments)
                for (name, args), expected in zip(actual_calls, expected_calls)
            )
            if scorer_version == 2:
                tool_diagnostics = _tool_diagnostics(output, actual_calls, expected_calls)
        else:
            correct = _text(output) == _text(case.expected.content or "")
    return EvalCaseResult(
        row_id=case.row_id, kind=case.kind, prompt_sha256=prompt_sha256,
        prompt_tokens=prompt_tokens, output_tokens=output_tokens, output=output,
        finish=finish, parse=parse, correct=correct, fields=fields, error_code=error_code,
        tool_diagnostics=tool_diagnostics,
    )


def _turn_fingerprint(
    messages: tuple[Message, ...], tools: tuple[ToolDefinition, ...], expected: AssistantMessage,
) -> str:
    return _canonical_sha256({
        "messages": [message.model_dump(mode="json") for message in messages],
        "tools": [tool.model_dump(mode="json") for tool in tools],
        "expected": expected.model_dump(mode="json"),
    })


def count_overlap(suite: Iterable[EvalCase], training_or_validation: Iterable[ConversationRow]) -> int:
    """Count each suite case once if its context and answer match any prior assistant turn."""
    unmatched = Counter(_turn_fingerprint(case.messages, case.tools, case.expected) for case in suite)
    if not unmatched:
        return 0
    overlap = 0
    for row in training_or_validation:
        for index, message in enumerate(row.messages):
            if isinstance(message, AssistantMessage):
                overlap += unmatched.pop(_turn_fingerprint(row.messages[:index], row.tools, message), 0)
                if not unmatched:
                    return overlap
    return overlap


def validate_report_suite(report: EvalReport, manifest_bytes: bytes, rows: Iterable[ConversationRow]) -> None:
    """Publication guard. Supply all canonical rows from the verified pinned manifest's shards."""
    ref = report.protocol.suite
    if ArtifactRef.from_bytes(manifest_bytes) != ref.manifest:
        raise ValueError("The suite manifest does not match its pinned bytes")
    manifest = DatasetManifest.model_validate_json(manifest_bytes)
    if (manifest.dataset_id, manifest.version_id) != (ref.dataset_id, ref.version_id):
        raise ValueError("The suite manifest does not match its pinned identity")
    expected: dict[str, str] = {}
    for row in rows:
        case = case_from_row(row)
        if case.row_id in expected:
            raise ValueError("The suite contains a duplicate row ID")
        expected[case.row_id] = case.kind
    actual = {result.row_id: result.kind for result in report.results}
    if len(expected) != manifest.validation.accepted_rows or actual != expected:
        raise ValueError("The report must contain exactly one result for every pinned suite row")


def compare_reports(base: EvalReport, tuned: EvalReport) -> EvalComparison:
    reasons = []
    if not isinstance(base.model, EvalBaseModel) or not isinstance(tuned.model, EvalAdapterModel):
        reasons.append("Choose a base evaluation followed by an adapter evaluation.")
    elif base.model.base_model != tuned.model.base_model or base.protocol.recipe != tuned.model.recipe:
        reasons.append("The adapter was trained with a different base model revision or recipe.")
    if base.protocol.suite != tuned.protocol.suite:
        reasons.append("The evaluations use different pinned suite versions.")
    if base.protocol_sha256 != tuned.protocol_sha256:
        reasons.append("The evaluation protocols differ.")
    base_rows = {case.row_id: (case.kind, case.prompt_sha256) for case in base.results}
    tuned_rows = {case.row_id: (case.kind, case.prompt_sha256) for case in tuned.results}
    if base_rows != tuned_rows:
        reasons.append("The evaluations do not cover the same cases and rendered prompts.")
    if reasons:
        return IncomparableEval(reasons=tuple(reasons))

    tuned_by_id = {case.row_id: case for case in tuned.results}
    changes = {
        (False, True): "fixed", (True, False): "regressed",
        (True, True): "still_correct", (False, False): "still_wrong",
    }
    rows = []
    paired: dict[str, Counter[str]] = {kind: Counter() for kind in ("overall", *CASE_KINDS)}
    for case in base.results:
        after = tuned_by_id[case.row_id]
        if case.correct is None or after.correct is None:
            change = "not_paired"
        else:
            change = changes[(case.correct, after.correct)]
            for kind in ("overall", case.kind):
                counts = paired[kind]
                counts["total"] += 1
                counts["base"] += case.correct
                counts["tuned"] += after.correct
        rows.append(EvalRowChange(row_id=case.row_id, kind=case.kind, change=change))

    compared = []
    for kind in ("overall", *CASE_KINDS):
        before = base.metrics.overall if kind == "overall" else base.metrics.for_kind(kind)
        after = tuned.metrics.overall if kind == "overall" else tuned.metrics.for_kind(kind)
        counts = paired[kind]
        compared.append(EvalCountDelta(
            kind=kind, base=before, tuned=after, delta_correct=after.correct - before.correct,
            paired_total=counts["total"], paired_base_correct=counts["base"],
            paired_tuned_correct=counts["tuned"], paired_delta_correct=counts["tuned"] - counts["base"],
        ))
    return ComparableEval(counts=tuple(compared), rows=tuple(rows), tuned_overlap=tuned.overlap)
