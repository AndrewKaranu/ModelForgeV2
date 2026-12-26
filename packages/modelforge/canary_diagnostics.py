"""UI-facing Public Regression Canary diagnostics (ARC-Challenge + IFEval frozen subsets).

Builds directly on the frozen protocol constants in `benchmark_canary.py` so the workbench
can report canary readiness, store opt-in experiment regression toggles, and validate/attach
paired diagnostic reports clearly labeled as non-leaderboard regression checks.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import AwareDatetime, Field, NonNegativeFloat, NonNegativeInt

from .benchmark_canary import ARC, HARNESS_COMMIT, HARNESS_VERSION, IFEVAL, PROTOCOL, SAMPLE_SIZE
from .dataset_contracts import NonBlank, _Contract


class CanaryStatus(_Contract):
    protocol: NonBlank
    sample_size: NonNegativeInt
    harness_version: NonBlank
    harness_commit: NonBlank
    configured: bool
    python_configured: bool
    arc_configured: bool
    ifeval_configured: bool
    cli_command: NonBlank
    notice: NonBlank


class CanaryTaskRegression(_Contract):
    task: Literal["arc_challenge", "ifeval"]
    metric_name: NonBlank
    sample_size: NonNegativeInt
    base_score: NonNegativeFloat
    tuned_score: NonNegativeFloat
    delta: float
    regressed: bool


class CanaryImportRequest(_Contract):
    revision_id: NonBlank | None = None
    adapter_run_id: NonBlank | None = None
    report: dict[str, Any]


class CanaryDiagnosticRecord(_Contract):
    record_id: NonBlank
    revision_id: NonBlank | None = None
    adapter_run_id: NonBlank | None = None
    created_at: AwareDatetime
    protocol: NonBlank
    diagnostic_notice: NonBlank
    any_regression: bool
    tasks: tuple[CanaryTaskRegression, ...]


class CanaryPreferenceRequest(_Contract):
    revision_id: NonBlank
    enabled: bool


class CanaryPreferenceResponse(_Contract):
    revision_id: NonBlank
    enabled: bool


_DIAGNOSTIC_NOTICE = (
    "Diagnostic regression subset (32 frozen ARC-Challenge + 32 frozen IFEval cases). "
    "Not a leaderboard score or substitute for held-out domain evaluation."
)


def inspect_canary_status() -> CanaryStatus:
    """Read-only check for optional local canary environment variables without executing code."""
    py = os.environ.get("MODELFORGE_CANARY_PYTHON", "").strip()
    arc = os.environ.get("MODELFORGE_CANARY_ARC", "").strip()
    ifeval = os.environ.get("MODELFORGE_CANARY_IFEVAL", "").strip()
    py_ok = bool(py) and Path(py).is_file()
    arc_ok = bool(arc) and Path(arc).is_file()
    ifeval_ok = bool(ifeval) and Path(ifeval).is_file()
    configured = py_ok and arc_ok and ifeval_ok
    cmd = (
        '"$CANARY_PYTHON" -I -m modelforge.benchmark_canary run '
        "--arc /path/to/arc.parquet --ifeval /path/to/ifeval.jsonl "
        "--adapter /path/to/modelforge-adapter.zip --runtime-lock runtimes/unsloth/uv.lock "
        "--output /path/to/canary-report.json"
    )
    notice = (
        "Local canary inputs and interpreter are configured."
        if configured
        else (
            f"Run the frozen {SAMPLE_SIZE}-case {ARC.source} + {IFEVAL.source} canary locally via CLI "
            "or attach a generated canary report JSON below."
        )
    )
    return CanaryStatus(
        protocol=PROTOCOL,
        sample_size=SAMPLE_SIZE,
        harness_version=HARNESS_VERSION,
        harness_commit=HARNESS_COMMIT,
        configured=configured,
        python_configured=py_ok,
        arc_configured=arc_ok,
        ifeval_configured=ifeval_ok,
        cli_command=cmd,
        notice=notice,
    )


def validate_and_build_canary_record(request: CanaryImportRequest) -> CanaryDiagnosticRecord:
    """Validate a benchmark_canary JSON report against the frozen diagnostic protocol."""
    raw = request.report
    if raw.get("protocol") != PROTOCOL:
        raise ValueError(f"Canary report must match frozen protocol {PROTOCOL!r}.")
    tasks_raw = raw.get("tasks")
    if not isinstance(tasks_raw, dict):
        raise ValueError("Canary report is missing a valid 'tasks' mapping.")

    regressions: list[CanaryTaskRegression] = []
    for task_id, metric_key in (("arc_challenge", "acc_norm"), ("ifeval", "prompt_level_strict_acc")):
        task_data = tasks_raw.get(task_id)
        if not isinstance(task_data, dict):
            continue
        base_metrics = task_data.get("base")
        tuned_metrics = task_data.get("adapter") or task_data.get("tuned")
        if not isinstance(base_metrics, dict) or not isinstance(tuned_metrics, dict):
            raise ValueError(f"Canary task {task_id} must include both base and adapter scores.")
        base_val = base_metrics.get(metric_key)
        tuned_val = tuned_metrics.get(metric_key)
        if not isinstance(base_val, (int, float)) or not isinstance(tuned_val, (int, float)):
            raise ValueError(f"Canary task {task_id} is missing numeric {metric_key} scores.")
        if not (0.0 <= float(base_val) <= 1.0 and 0.0 <= float(tuned_val) <= 1.0):
            raise ValueError(f"Canary task {task_id} scores must be between 0.0 and 1.0.")
        sample_count = int(task_data.get("sample_size", SAMPLE_SIZE))
        if sample_count != SAMPLE_SIZE:
            raise ValueError(f"Canary task {task_id} must evaluate the frozen {SAMPLE_SIZE}-case slice.")
        delta = round(float(tuned_val) - float(base_val), 4)
        regressions.append(CanaryTaskRegression(
            task=task_id,
            metric_name=metric_key,
            sample_size=sample_count,
            base_score=round(float(base_val), 4),
            tuned_score=round(float(tuned_val), 4),
            delta=delta,
            regressed=delta < -0.02,
        ))

    if not regressions:
        raise ValueError("Canary report must contain verified arc_challenge and/or ifeval results.")

    return CanaryDiagnosticRecord(
        record_id=f"canary-{uuid4().hex[:12]}",
        revision_id=request.revision_id,
        adapter_run_id=request.adapter_run_id,
        created_at=datetime.now(UTC),
        protocol=PROTOCOL,
        diagnostic_notice=_DIAGNOSTIC_NOTICE,
        any_regression=any(t.regressed for t in regressions),
        tasks=tuple(regressions),
    )
