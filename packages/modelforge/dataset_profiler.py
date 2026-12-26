"""Deterministic dataset profiling ("Data Doctor") without GPU or ML dependencies.

Computes token-length distributions, truncation risk against a context limit, row-kind and
short-label class balance, turn depth, exact duplicates, and shared-turn cohorts.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat, NonNegativeInt, PositiveInt

from .dataset_contracts import AssistantMessage, ConversationRow, NonBlank, ToolResult
from .eval_scoring import case_from_row
from .evaluation_contracts import CASE_KINDS, CaseKind
from .training_contracts import DatasetVersionRef, _canonical_sha256
from .turn_identity import conversation_cohort

_MIN_HELD_OUT_ROWS = 10


def _conversation_sha256(row: ConversationRow) -> str:
    return _canonical_sha256({
        "messages": [message.model_dump(mode="json") for message in row.messages],
        "tools": [tool.model_dump(mode="json") for tool in row.tools],
    })


def _held_out_target(total_rows: int) -> int:
    return (total_rows + 5) // 10

_TOKEN_CHUNK = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_MAX_LABEL_CHARS = 64
_MAX_LABEL_WORDS = 8
_MAX_DISTINCT_LABELS = 30
_IMBALANCE_SHARE_THRESHOLD = 0.75
_DEFAULT_HISTOGRAM_EDGES = (64, 128, 256, 512, 1024, 2048, 4096, 8192)


class _ProfileModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)


class ProfileKindCount(_ProfileModel):
    kind: CaseKind | Literal["not_scoreable"]
    rows: NonNegativeInt


class ProfileDuplicateSummary(_ProfileModel):
    groups: NonNegativeInt
    rows: NonNegativeInt


class ProfileSharedTurnSummary(_ProfileModel):
    groups: NonNegativeInt
    rows: NonNegativeInt


class HistogramBucket(_ProfileModel):
    label: NonBlank
    min_tokens: NonNegativeInt
    max_tokens: NonNegativeInt | None
    rows: NonNegativeInt


class TokenLengthStats(_ProfileModel):
    estimation_method: Literal["tokenizer", "char_estimate"]
    min_tokens: NonNegativeInt
    p50_tokens: NonNegativeInt
    p90_tokens: NonNegativeInt
    p95_tokens: NonNegativeInt
    p99_tokens: NonNegativeInt
    max_tokens: NonNegativeInt
    mean_tokens: NonNegativeFloat
    total_tokens: NonNegativeInt
    context_limit: PositiveInt | None
    rows_over_limit: NonNegativeInt
    estimated_truncated_tokens: NonNegativeInt
    histogram: tuple[HistogramBucket, ...]


class AssistantTokenStats(_ProfileModel):
    p50_tokens: NonNegativeInt
    p90_tokens: NonNegativeInt
    max_tokens: NonNegativeInt
    empty_assistant_rows: NonNegativeInt


class TurnStats(_ProfileModel):
    min_turns: NonNegativeInt
    median_turns: NonNegativeInt
    max_turns: NonNegativeInt
    multi_turn_rows: NonNegativeInt
    system_prompt_rows: NonNegativeInt
    tool_rows: NonNegativeInt


class LabelCount(_ProfileModel):
    label: NonBlank
    rows: NonNegativeInt
    share: NonNegativeFloat


class LabelDistribution(_ProfileModel):
    evaluated_rows: NonNegativeInt
    distinct_labels: NonNegativeInt
    majority_share: NonNegativeFloat
    imbalanced: bool
    labels: tuple[LabelCount, ...]


class ProfileWarning(_ProfileModel):
    code: Literal[
        "truncation_risk",
        "class_imbalance",
        "duplicate_rows",
        "shared_turns",
        "small_dataset",
        "non_scoreable_rows",
        "empty_assistant_replies",
    ]
    severity: Literal["info", "warn", "error"]
    title: NonBlank
    detail: NonBlank


class DatasetProfile(_ProfileModel):
    parent: DatasetVersionRef
    total_rows: NonNegativeInt
    scoreable_rows: NonNegativeInt
    not_scoreable_rows: NonNegativeInt
    kinds: tuple[ProfileKindCount, ...]
    duplicates: ProfileDuplicateSummary
    shared_turns: ProfileSharedTurnSummary
    turn_stats: TurnStats
    token_stats: TokenLengthStats
    assistant_token_stats: AssistantTokenStats
    label_distribution: LabelDistribution | None = None
    warnings: tuple[ProfileWarning, ...]


def estimate_text_tokens(text: str) -> int:
    """Fast deterministic token estimate (~4 chars/token blended with punctuation/word pieces)."""
    if not text:
        return 0
    char_est = math.ceil(len(text) / 4)
    piece_est = math.ceil(len(_TOKEN_CHUNK.findall(text)) * 1.15)
    return max(1, round((char_est + piece_est) / 2))


def estimate_row_tokens(
    row: ConversationRow,
    token_counter: Callable[[str], int] | None = None,
) -> tuple[int, int, bool]:
    """Return (total_tokens, assistant_tokens, has_empty_assistant) for one conversation row."""
    counter = token_counter or estimate_text_tokens
    total = 4  # BOS/EOS & template framing overhead
    assistant_total = 0
    has_empty_assistant = False

    if row.tools:
        tools_payload = json.dumps(
            [tool.model_dump(mode="json", exclude_none=True) for tool in row.tools],
            separators=(",", ":"),
            ensure_ascii=False,
        )
        total += counter(tools_payload) + 8

    for message in row.messages:
        total += 4  # role header + end-of-turn marker
        if isinstance(message, AssistantMessage):
            msg_tokens = counter(message.content or "")
            if message.tool_calls:
                calls_payload = json.dumps(
                    [{"name": call.name, "arguments": call.arguments} for call in message.tool_calls],
                    separators=(",", ":"),
                    ensure_ascii=False,
                )
                msg_tokens += counter(calls_payload) + 4 * len(message.tool_calls)
            if msg_tokens == 0:
                has_empty_assistant = True
            assistant_total += msg_tokens
            total += msg_tokens
        elif isinstance(message, ToolResult):
            total += counter(message.content) + 4
        else:
            total += counter(message.content)

    return total, assistant_total, has_empty_assistant


def _percentile(sorted_values: Sequence[int], pct: float) -> int:
    if not sorted_values:
        return 0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = max(0, min(len(sorted_values) - 1, math.ceil((pct / 100.0) * len(sorted_values)) - 1))
    return sorted_values[rank]


def _build_histogram(values: Sequence[int], context_limit: int | None) -> tuple[HistogramBucket, ...]:
    edges = sorted({*(_DEFAULT_HISTOGRAM_EDGES), *([context_limit] if context_limit else [])})
    max_val = max(values, default=0)
    # Trim unused upper edges so histograms stay compact and readable.
    active_edges: list[int] = []
    for edge in edges:
        active_edges.append(edge)
        if edge >= max(max_val, context_limit or 0) and len(active_edges) >= 4:
            break

    buckets: list[HistogramBucket] = []
    lower = 0
    for upper in active_edges:
        count = sum(1 for v in values if lower <= v < upper)
        buckets.append(HistogramBucket(label=f"{lower}–{upper - 1}", min_tokens=lower, max_tokens=upper - 1, rows=count))
        lower = upper
    overflow = sum(1 for v in values if v >= lower)
    buckets.append(HistogramBucket(label=f"{lower}+", min_tokens=lower, max_tokens=None, rows=overflow))
    return tuple(buckets)


def _row_kind(row: ConversationRow) -> CaseKind | Literal["not_scoreable"]:
    if not isinstance(row.messages[-1], AssistantMessage):
        return "not_scoreable"
    try:
        return case_from_row(row).kind
    except ValueError:
        return "not_scoreable"


def _label_distribution(text_replies: Sequence[str]) -> LabelDistribution | None:
    """Detect classification-like short labels among text rows."""
    if len(text_replies) < 5:
        return None
    normalized: list[str] = []
    for reply in text_replies:
        cleaned = " ".join(reply.strip().split())
        if not cleaned or len(cleaned) > _MAX_LABEL_CHARS or len(cleaned.split()) > _MAX_LABEL_WORDS:
            continue
        normalized.append(cleaned)
    if len(normalized) < max(5, math.ceil(len(text_replies) * 0.6)):
        return None
    counts = Counter(normalized)
    if not (2 <= len(counts) <= _MAX_DISTINCT_LABELS):
        return None
    total = len(normalized)
    ordered = counts.most_common(12)
    majority_share = round(ordered[0][1] / total, 4)
    return LabelDistribution(
        evaluated_rows=total,
        distinct_labels=len(counts),
        majority_share=majority_share,
        imbalanced=majority_share >= _IMBALANCE_SHARE_THRESHOLD,
        labels=tuple(LabelCount(label=label, rows=rows, share=round(rows / total, 4)) for label, rows in ordered),
    )


def profile_dataset(
    parent: DatasetVersionRef,
    rows: Iterable[ConversationRow],
    *,
    context_limit: int | None = 2048,
    token_counter: Callable[[str], int] | None = None,
) -> DatasetProfile:
    """Compute a deterministic Data Doctor profile for a saved dataset version."""
    kind_counts: Counter[str] = Counter()
    exact_by_row: list[str] = []
    exact_counts: Counter[str] = Counter()
    cohorts: dict[str, list[int]] = {}
    row_tokens: list[int] = []
    assistant_tokens: list[int] = []
    turns: list[int] = []
    text_replies: list[str] = []

    empty_assistant_rows = 0
    multi_turn_rows = 0
    system_prompt_rows = 0
    tool_rows = 0

    for index, row in enumerate(rows):
        kind = _row_kind(row)
        kind_counts[kind] += 1
        exact = _conversation_sha256(row)
        exact_by_row.append(exact)
        exact_counts[exact] += 1
        cohorts.setdefault(conversation_cohort(row), []).append(index)

        total_tok, asst_tok, has_empty = estimate_row_tokens(row, token_counter)
        row_tokens.append(total_tok)
        assistant_tokens.append(asst_tok)
        if has_empty:
            empty_assistant_rows += 1

        turns.append(len(row.messages))
        assistant_turns = sum(1 for msg in row.messages if isinstance(msg, AssistantMessage))
        if assistant_turns > 1:
            multi_turn_rows += 1
        if any(msg.role == "system" for msg in row.messages):
            system_prompt_rows += 1
        if row.tools or any(isinstance(msg, AssistantMessage) and msg.tool_calls for msg in row.messages):
            tool_rows += 1
        if kind == "text":
            final_msg = row.messages[-1]
            if isinstance(final_msg, AssistantMessage) and final_msg.content:
                text_replies.append(final_msg.content)

    total_rows = len(row_tokens)
    scoreable_rows = sum(kind_counts[k] for k in CASE_KINDS)
    not_scoreable_rows = kind_counts["not_scoreable"]

    sorted_tokens = sorted(row_tokens)
    sorted_asst = sorted(assistant_tokens)
    sorted_turns = sorted(turns)
    rows_over_limit = sum(1 for v in row_tokens if context_limit is not None and v > context_limit)
    truncated_tokens = sum(max(0, v - context_limit) for v in row_tokens) if context_limit is not None else 0

    duplicates = [count for count in exact_counts.values() if count > 1]
    linked = [
        len(members)
        for members in cohorts.values()
        if any(exact_by_row[idx] != exact_by_row[members[0]] for idx in members[1:])
    ]

    labels = _label_distribution(text_replies)
    warnings = _build_warnings(
        total_rows=total_rows,
        not_scoreable_rows=not_scoreable_rows,
        empty_assistant_rows=empty_assistant_rows,
        rows_over_limit=rows_over_limit,
        context_limit=context_limit,
        duplicate_rows=sum(duplicates),
        duplicate_groups=len(duplicates),
        shared_turn_rows=sum(linked),
        shared_turn_groups=len(linked),
        labels=labels,
    )

    return DatasetProfile(
        parent=parent,
        total_rows=total_rows,
        scoreable_rows=scoreable_rows,
        not_scoreable_rows=not_scoreable_rows,
        kinds=tuple(ProfileKindCount(kind=kind, rows=kind_counts[kind]) for kind in (*CASE_KINDS, "not_scoreable")),
        duplicates=ProfileDuplicateSummary(groups=len(duplicates), rows=sum(duplicates)),
        shared_turns=ProfileSharedTurnSummary(groups=len(linked), rows=sum(linked)),
        turn_stats=TurnStats(
            min_turns=sorted_turns[0] if sorted_turns else 0,
            median_turns=_percentile(sorted_turns, 50),
            max_turns=sorted_turns[-1] if sorted_turns else 0,
            multi_turn_rows=multi_turn_rows,
            system_prompt_rows=system_prompt_rows,
            tool_rows=tool_rows,
        ),
        token_stats=TokenLengthStats(
            estimation_method="tokenizer" if token_counter is not None else "char_estimate",
            min_tokens=sorted_tokens[0] if sorted_tokens else 0,
            p50_tokens=_percentile(sorted_tokens, 50),
            p90_tokens=_percentile(sorted_tokens, 90),
            p95_tokens=_percentile(sorted_tokens, 95),
            p99_tokens=_percentile(sorted_tokens, 99),
            max_tokens=sorted_tokens[-1] if sorted_tokens else 0,
            mean_tokens=round(sum(row_tokens) / total_rows, 1) if total_rows else 0.0,
            total_tokens=sum(row_tokens),
            context_limit=context_limit,
            rows_over_limit=rows_over_limit,
            estimated_truncated_tokens=truncated_tokens,
            histogram=_build_histogram(row_tokens, context_limit),
        ),
        assistant_token_stats=AssistantTokenStats(
            p50_tokens=_percentile(sorted_asst, 50),
            p90_tokens=_percentile(sorted_asst, 90),
            max_tokens=sorted_asst[-1] if sorted_asst else 0,
            empty_assistant_rows=empty_assistant_rows,
        ),
        label_distribution=labels,
        warnings=warnings,
    )


def _build_warnings(
    *,
    total_rows: int,
    not_scoreable_rows: int,
    empty_assistant_rows: int,
    rows_over_limit: int,
    context_limit: int | None,
    duplicate_rows: int,
    duplicate_groups: int,
    shared_turn_rows: int,
    shared_turn_groups: int,
    labels: LabelDistribution | None,
) -> tuple[ProfileWarning, ...]:
    items: list[ProfileWarning] = []
    if rows_over_limit > 0 and context_limit is not None:
        share = (rows_over_limit / total_rows) * 100 if total_rows else 0.0
        severity: Literal["warn", "error"] = "error" if share >= 15.0 else "warn"
        items.append(ProfileWarning(
            code="truncation_risk",
            severity=severity,
            title=f"{rows_over_limit} rows exceed {context_limit:,} tokens",
            detail=(
                f"{share:.1f}% of conversations are estimated above the {context_limit:,}-token context limit "
                "and may lose supervised assistant tokens during training."
            ),
        ))
    if labels is not None and labels.imbalanced:
        top = labels.labels[0]
        items.append(ProfileWarning(
            code="class_imbalance",
            severity="warn",
            title=f"Class imbalance detected ({top.share * 100:.1f}% majority)",
            detail=(
                f"Label \"{top.label}\" accounts for {top.rows} of {labels.evaluated_rows} classified rows across "
                f"{labels.distinct_labels} classes. Raw accuracy may be misleading; inspect per-class results."
            ),
        ))
    if duplicate_rows > 0:
        items.append(ProfileWarning(
            code="duplicate_rows",
            severity="warn",
            title=f"{duplicate_rows} exact duplicate conversations",
            detail=(
                f"Found {duplicate_groups} duplicate groups. ModelForge keeps all duplicate copies in train "
                "during splitting to avoid train/test leakage."
            ),
        ))
    if shared_turn_rows > 0:
        items.append(ProfileWarning(
            code="shared_turns",
            severity="warn",
            title=f"{shared_turn_rows} rows share exact supervised turns",
            detail=(
                f"Found {shared_turn_groups} cohorts of distinct conversations sharing an identical prompt+reply turn. "
                "Splitting keeps entire cohorts in train."
            ),
        ))
    if total_rows > 0 and _held_out_target(total_rows) < _MIN_HELD_OUT_ROWS:
        items.append(ProfileWarning(
            code="small_dataset",
            severity="info",
            title=f"Small dataset ({total_rows} rows)",
            detail="Automatic 80/10/10 splitting requires at least 95 rows so validation and test each get 10+ examples.",
        ))
    if not_scoreable_rows > 0:
        items.append(ProfileWarning(
            code="non_scoreable_rows",
            severity="info",
            title=f"{not_scoreable_rows} rows cannot be scored for evaluation",
            detail="Rows that do not end with an assistant reply after a user message stay in train only.",
        ))
    if empty_assistant_rows > 0:
        items.append(ProfileWarning(
            code="empty_assistant_replies",
            severity="warn",
            title=f"{empty_assistant_rows} rows contain an empty assistant turn",
            detail="Empty assistant turns contribute zero supervised tokens and may reduce training quality.",
        ))
    return tuple(items)
