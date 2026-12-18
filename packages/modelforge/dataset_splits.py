"""Seeded train, validation, and test plans for a saved dataset version.

Preview and publication both call plan_split, so a saved split always matches the preview with the same settings.
"""

from collections import Counter, deque
from collections.abc import Iterable
from dataclasses import dataclass
from hashlib import sha256

from .dataset_contracts import SPLIT_ROLES, AssistantMessage, ConversationRow, SplitRole
from .dataset_import_api import (
    DuplicateSummary,
    SharedTurnSummary,
    SplitFailure,
    SplitKindCount,
    SplitPreview,
    SplitSettings,
    SplitSummary,
)
from .eval_scoring import case_from_row
from .evaluation_contracts import CASE_KINDS
from .training_contracts import DatasetVersionRef, _canonical_sha256
from .turn_identity import conversation_cohort


SPLITTER_VERSION = 2
MIN_HELD_OUT_ROWS = 10
_HELD_OUT: tuple[SplitRole, ...] = ("validation", "test")


@dataclass(frozen=True)
class SplitPlan:
    preview: SplitPreview
    roles: tuple[SplitRole, ...]
    """The split for each input row, in input order."""


def conversation_sha256(row: ConversationRow) -> str:
    """Identify the conversation itself. Row IDs and source lines differ between exact duplicates."""
    return _canonical_sha256({
        "messages": [message.model_dump(mode="json") for message in row.messages],
        "tools": [tool.model_dump(mode="json") for tool in row.tools],
    })


def _kind(row: ConversationRow) -> str:
    if not isinstance(row.messages[-1], AssistantMessage):
        return "not_scoreable"
    try:
        return case_from_row(row).kind
    except ValueError:
        return "not_scoreable"


def held_out_target(total_rows: int) -> int:
    """Ten percent of the rows, rounding halves up."""
    return (total_rows + 5) // 10


def plan_split(
    parent: DatasetVersionRef, rows: Iterable[ConversationRow], settings: SplitSettings, *, derived: bool = False,
) -> SplitPlan:
    row_ids: list[str] = []
    kinds: list[str] = []
    exact_by_row: list[str] = []
    exact_counts: Counter[str] = Counter()
    cohorts: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        row_ids.append(row.row_id)
        kinds.append(_kind(row))
        exact = conversation_sha256(row)
        exact_by_row.append(exact)
        exact_counts[exact] += 1
        cohorts.setdefault(conversation_cohort(row), []).append(index)

    total = len(row_ids)
    target = held_out_target(total)
    # Keep entire shared-turn cohorts in train, including non-scoreable fragments. Once
    # screened for leakage, preserve the previous seeded ordering for eligible rows.
    candidates = sorted(
        (group[0] for group in cohorts.values() if len(group) == 1 and kinds[group[0]] != "not_scoreable"),
        key=lambda index: sha256(f"{settings.seed}:{exact_by_row[index]}".encode()).hexdigest(),
    )
    sizes = dict.fromkeys(_HELD_OUT, 0)
    roles_by_row: list[SplitRole] = ["train"] * total

    def take(role: SplitRole, index: int) -> bool:
        if roles_by_row[index] != "train" or sizes[role] >= target:
            return False
        roles_by_row[index] = role
        sizes[role] += 1
        return True

    if settings.balance_test_kinds:
        queues = {kind: deque(index for index in candidates if kinds[index] == kind) for kind in CASE_KINDS}
        while sizes["test"] < target and any(queues.values()):
            for kind in CASE_KINDS:
                if queues[kind]:
                    take("test", queues[kind].popleft())
        for index in candidates:
            take("validation", index)
    else:
        for index in candidates:
            first, second = ("validation", "test") if sizes["validation"] <= sizes["test"] else ("test", "validation")
            take(first, index) or take(second, index)

    counted = {role: Counter() for role in SPLIT_ROLES}
    for kind, role in zip(kinds, roles_by_row):
        counted[role][kind] += 1
    splits = tuple(
        SplitSummary(
            role=role,
            target_rows=total - 2 * target if role == "train" else target,
            rows=sum(counted[role].values()),
            kinds=tuple(SplitKindCount(kind=kind, rows=counted[role][kind]) for kind in (*CASE_KINDS, "not_scoreable")),
        )
        for role in SPLIT_ROLES
    )
    scoreable_rows = sum(1 for kind in kinds if kind != "not_scoreable")
    failures = _failures(total, target, len(candidates), sizes, derived)
    duplicates = [count for count in exact_counts.values() if count > 1]
    linked = [len(members) for members in cohorts.values()
              if any(exact_by_row[index] != exact_by_row[members[0]] for index in members[1:])]

    plan_sha256 = None if failures else _canonical_sha256({
        "splitter_version": SPLITTER_VERSION,
        "parent": parent.model_dump(mode="json"),
        "seed": settings.seed,
        "balance_test_kinds": settings.balance_test_kinds,
        "rows": [[row_id, role] for row_id, role in zip(row_ids, roles_by_row)],
    })
    preview = SplitPreview(
        parent=parent, splitter_version=SPLITTER_VERSION, seed=settings.seed,
        balance_test_kinds=settings.balance_test_kinds, total_rows=total, scoreable_rows=scoreable_rows,
        held_out_eligible_rows=len(candidates), not_scoreable_rows=total - scoreable_rows,
        duplicates=DuplicateSummary(groups=len(duplicates), rows=sum(duplicates)),
        shared_turns=SharedTurnSummary(groups=len(linked), rows=sum(linked)),
        splits=splits, failures=failures, plan_sha256=plan_sha256,
    )
    return SplitPlan(preview=preview, roles=tuple(roles_by_row))


def _failures(
    total: int, target: int, candidates: int, sizes: dict[SplitRole, int], derived: bool,
) -> tuple[SplitFailure, ...]:
    if derived:
        return (SplitFailure(
            code="already_split",
            message="This version is already a split. Split the version it came from instead.",
        ),)
    if target < MIN_HELD_OUT_ROWS:
        return (SplitFailure(
            code="too_few_rows",
            message=(
                f"Validation and test each get 10% of the {total} rows, which is {target}. Each needs at least "
                f"{MIN_HELD_OUT_ROWS} rows, so the version needs at least 95 rows."
            ),
        ),)
    return tuple(
        SplitFailure(
            code="too_few_scoreable_rows", role=role,
            message=(
                f"The {role} split has {sizes[role]} distinct conversations that can be scored, and needs at least "
                f"{MIN_HELD_OUT_ROWS}. Only {candidates} of {total} rows end with an assistant reply "
                "and don't share an exact supervised turn. Repeated conversations stay in train, as do "
                "rows that share an assistant reply with the same preceding messages and tools."
            ),
        )
        for role in _HELD_OUT if sizes[role] < MIN_HELD_OUT_ROWS
    )
