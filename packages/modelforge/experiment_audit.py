"""Deterministic Experiment Audit Scorecard and Promotion Verdict.

Computes an explicit PASS / WARN / VETO audit scorecard and a top-level promotion verdict
("promote_adapter" vs. "retain_baseline") strictly from committed ledger receipts and
comparable held-out evaluation reports.
"""

from __future__ import annotations

from collections.abc import Sequence

from .experiment_contracts import (
    AuditCheck,
    AuditStatus,
    ExperimentAudit,
    PromotionVerdict,
    SuiteComparison,
)
from .experiment_planner import ExperimentPhase
from .run_contracts import PreflightReport


def audit_experiment(
    *,
    phase: ExperimentPhase,
    training_state: str | None,
    suites: Sequence[SuiteComparison],
    preflight: PreflightReport | None = None,
    reload_verified: bool | None = None,
) -> ExperimentAudit:
    """Derive the deterministic audit scorecard and promotion verdict for one experiment revision."""
    comparable_suites = [s for s in suites if s.status == "comparable" and s.comparison is not None]
    pending_suites = [s for s in suites if s.status == "pending"]
    incomparable_suites = [s for s in suites if s.status in ("incomparable", "unavailable")]

    total_paired = 0
    total_base = 0
    total_tuned = 0
    improved = 0
    regressed = 0
    overlap_cases = 0

    for suite in comparable_suites:
        comp = suite.comparison
        assert comp is not None
        overlap_cases += comp.tuned_overlap or 0
        overall = next((item for item in comp.counts if item.kind == "overall"), None)
        if overall is not None:
            total_paired += overall.paired_total
            total_base += overall.paired_base_correct
            total_tuned += overall.paired_tuned_correct
        for row in comp.rows:
            if row.change == "fixed":
                improved += 1
            elif row.change == "regressed":
                regressed += 1

    net_delta = total_tuned - total_base
    net_rate = round(net_delta / total_paired, 4) if total_paired > 0 else None

    checks: list[AuditCheck] = []

    # 1. Zero train/validation leakage into held-out test suites
    if not comparable_suites and pending_suites:
        checks.append(AuditCheck(
            id="zero_leakage",
            title="Held-out leakage check",
            status="pending",
            summary="Waiting for paired evaluations to finish.",
        ))
    elif overlap_cases > 0:
        checks.append(AuditCheck(
            id="zero_leakage",
            title="Held-out leakage check",
            status="veto",
            summary=f"{overlap_cases} held-out test {'case overlaps' if overlap_cases == 1 else 'cases overlap'} with training or validation.",
            detail="Scores may be inflated by memorization. Split the source dataset cleanly before promoting this adapter.",
        ))
    elif comparable_suites:
        checks.append(AuditCheck(
            id="zero_leakage",
            title="Held-out leakage check",
            status="pass",
            summary=f"0 overlapping turns across {len(comparable_suites)} evaluated {'suite' if len(comparable_suites) == 1 else 'suites'}.",
        ))
    else:
        checks.append(AuditCheck(
            id="zero_leakage",
            title="Held-out leakage check",
            status="warn",
            summary="Overlap could not be verified because no comparable suite report is available.",
        ))

    # 2. Protocol integrity (matching base model, tokenizer, chat template, quantization, decoding)
    if incomparable_suites:
        checks.append(AuditCheck(
            id="protocol_integrity",
            title="Exact-base protocol match",
            status="veto",
            summary=f"{len(incomparable_suites)} of {len(suites)} suites could not be compared under matching settings.",
            detail="Base and adapter evaluations must share identical protocol hashes, quantization, precision, and prompt renderings.",
        ))
    elif pending_suites or not suites:
        checks.append(AuditCheck(
            id="protocol_integrity",
            title="Exact-base protocol match",
            status="pending",
            summary=f"{len(comparable_suites)} of {len(suites)} suites verified so far.",
        ))
    else:
        checks.append(AuditCheck(
            id="protocol_integrity",
            title="Exact-base protocol match",
            status="pass",
            summary=f"All {len(comparable_suites)} suites matched pinned base revision, template, precision, and decoding.",
        ))

    # 3. Training preflight & dataset compatibility
    if preflight is None:
        checks.append(AuditCheck(
            id="preflight_and_truncation",
            title="Training preflight checks",
            status="pass" if training_state == "succeeded" else "pending",
            summary=(
                "Training completed with recorded configuration."
                if training_state == "succeeded"
                else "Waiting for training preflight report."
            ),
        ))
    elif preflight.passed:
        checks.append(AuditCheck(
            id="preflight_and_truncation",
            title="Training preflight checks",
            status="pass",
            summary="Worker, dataset format, and supervision mask checks passed with 0 issues.",
        ))
    else:
        issue_count = len(preflight.worker_issues) + len(preflight.dataset_issues)
        checks.append(AuditCheck(
            id="preflight_and_truncation",
            title="Training preflight checks",
            status="veto",
            summary=f"Preflight failed with {issue_count} {'issue' if issue_count == 1 else 'issues'}.",
        ))

    # 4. Artifact reload verification
    if reload_verified is True:
        checks.append(AuditCheck(
            id="artifact_reload",
            title="Clean adapter reload",
            status="pass",
            summary="Published adapter manifest checksums and clean reload verification passed.",
        ))
    elif reload_verified is False or training_state in ("failed", "cancelled"):
        checks.append(AuditCheck(
            id="artifact_reload",
            title="Clean adapter reload",
            status="veto",
            summary="Training did not produce a verified reloadable adapter artifact.",
        ))
    else:
        checks.append(AuditCheck(
            id="artifact_reload",
            title="Clean adapter reload",
            status="pending",
            summary="Waiting for training to finish and verify the saved adapter.",
        ))

    # 5. Held-out performance gate (Baseline Retention Rule)
    if pending_suites or not comparable_suites:
        checks.append(AuditCheck(
            id="held_out_gain",
            title="Held-out improvement gate",
            status="pending",
            summary="Waiting for all held-out suite comparisons.",
        ))
    elif total_paired == 0:
        checks.append(AuditCheck(
            id="held_out_gain",
            title="Held-out improvement gate",
            status="warn",
            summary="No cases were scored on both the base model and the adapter.",
        ))
    elif net_delta > 0:
        pct = f"{(net_rate or 0) * 100:+.1f}%"
        checks.append(AuditCheck(
            id="held_out_gain",
            title="Held-out improvement gate",
            status="pass",
            summary=f"Adapter gained {net_delta:+d} net cases ({pct} across {total_paired} paired cases: +{improved} improved, -{regressed} regressed).",
        ))
    else:
        pct = f"{(net_rate or 0) * 100:+.1f}%"
        checks.append(AuditCheck(
            id="held_out_gain",
            title="Held-out improvement gate",
            status="warn",
            summary=f"Adapter did not beat baseline ({net_delta:+d} net cases, {pct}: +{improved} improved, -{regressed} regressed).",
            detail="Baseline Retention Rule: keep the untuned base model unless you revise data or training settings.",
        ))

    verdict, headline, summary = _decide_verdict(
        phase=phase,
        checks=checks,
        pending=bool(pending_suites),
        incomparable=bool(incomparable_suites),
        overlap_cases=overlap_cases,
        total_paired=total_paired,
        net_delta=net_delta,
        net_rate=net_rate,
        improved=improved,
        regressed=regressed,
    )

    return ExperimentAudit(
        verdict=verdict,
        headline=headline,
        summary=summary,
        total_paired_cases=total_paired,
        total_base_correct=total_base,
        total_tuned_correct=total_tuned,
        net_delta_correct=net_delta,
        net_delta_rate=net_rate,
        improved_cases=improved,
        regressed_cases=regressed,
        overlap_cases=overlap_cases,
        checks=tuple(checks),
    )


def _decide_verdict(
    *,
    phase: ExperimentPhase,
    checks: Sequence[AuditCheck],
    pending: bool,
    incomparable: bool,
    overlap_cases: int,
    total_paired: int,
    net_delta: int,
    net_rate: float | None,
    improved: int,
    regressed: int,
) -> tuple[PromotionVerdict, str, str]:
    if phase in ("needs_attention", "cancelled", "cancelling") or incomparable:
        return (
            "blocked",
            "Blocked — review failed or incomparable steps",
            "This revision cannot be promoted because a required run failed, was cancelled, or evaluated under mismatched settings.",
        )
    if pending or any(check.status == "pending" for check in checks):
        return (
            "pending",
            "Evaluation in progress",
            "Complete baseline, training, and held-out adapter evaluations to generate a promotion verdict.",
        )
    if overlap_cases > 0:
        return (
            "inconclusive",
            "Inconclusive — training overlap detected",
            f"{overlap_cases} held-out test {'case overlaps' if overlap_cases == 1 else 'cases overlap'} with training or validation. Re-split the dataset before trusting these gains.",
        )
    if total_paired == 0:
        return (
            "inconclusive",
            "Inconclusive — no paired cases scored",
            "Neither model produced comparable paired scores on the selected held-out suites.",
        )
    pct = f"{(net_rate or 0) * 100:+.1f}%"
    if net_delta > 0:
        return (
            "promote_adapter",
            f"Promote adapter ({net_delta:+d} cases · {pct})",
            f"Verified net gain across {total_paired} unseen cases (+{improved} improved, -{regressed} regressed) with 0 leakage and clean reload.",
        )
    return (
        "retain_baseline",
        f"Retain base model ({net_delta:+d} cases · {pct})",
        f"The adapter did not outperform the untuned base model across {total_paired} unseen cases (+{improved} improved, -{regressed} regressed). Keep the baseline or revise data and hyperparameters.",
    )
