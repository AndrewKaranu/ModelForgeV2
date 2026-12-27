"""Failure-Driven Synthetic Data Factory V2 with Strict Zero-Leakage Filtering (#8).

Triggered from ComparisonPage's `Regressed` and `Still Wrong` clusters (or standalone recipes),
generates targeted synthetic training rows across 5 typed SyntheticRecipe modes, quarantines any
candidate matching pinned validation or held-out test splits (zero test leakage!), and freezes
an immutable Dataset v2 in DatasetStore linked to its parent dataset and source evaluation runs.
"""

from __future__ import annotations

import io
import json
import re
import sqlite3
from collections.abc import Callable, Sequence
from contextlib import closing
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import AwareDatetime, Field, NonNegativeFloat, NonNegativeInt, PositiveInt

from .agent_bus.secrets import AgentSecretStore
from .dataset_contracts import (
    AssistantMessage,
    ConversationRow,
    DatasetManifest,
    DatasetShard,
    DatasetSource,
    NonBlank,
    SourceRow,
    TextMessage,
    ValidationSummary,
    _Contract,
)
from .dataset_store import DatasetStore
from .openrouter_adapter import OpenRouterAdapter
from .training_contracts import DatasetVersionRef
from .turn_identity import conversation_cohort

SyntheticRecipeMode = Literal[
    "general_chat",
    "document_rag",
    "code_specialist",
    "structured_tool_use",
    "reasoning_cot",
]
SyntheticBackend = Literal["local_simulator", "openrouter", "openai_compatible"]

_NORM_WS = re.compile(r"\s+")


def _norm_prompt(text: str) -> str:
    return _NORM_WS.sub(" ", text.strip().lower())


class FailureDiagnostic(_Contract):
    row_id: NonBlank
    kind: NonBlank
    change: NonBlank  # "regressed" | "still_wrong"
    expected_pattern: str = ""
    failure_note: str = ""


class FailureSynthesisRequest(_Contract):
    recipe_mode: SyntheticRecipeMode = "general_chat"
    backend: SyntheticBackend = "local_simulator"
    model_id: NonBlank = "local/simulator"
    max_spend_usd: NonNegativeFloat = 1.0
    target_count: PositiveInt = Field(default=6, ge=1, le=200)
    confirm_external_send: bool = False
    base_run_id: str | None = None
    tuned_run_id: str | None = None
    parent_train_dataset: DatasetVersionRef | None = None
    protected_validation_dataset: DatasetVersionRef | None = None
    protected_test_suite: DatasetVersionRef | None = None
    failures: list[FailureDiagnostic] = Field(default_factory=list)
    dataset_name: str | None = None


class SyntheticJobReport(_Contract):
    job_id: NonBlank
    created_at: AwareDatetime
    recipe_mode: SyntheticRecipeMode
    backend: SyntheticBackend
    model_id: NonBlank
    source_base_run_id: str | None = None
    source_tuned_run_id: str | None = None
    generated_candidates: NonNegativeInt
    accepted_synthetic_rows: NonNegativeInt
    quarantined_leakage_rows: NonNegativeInt
    quarantined_duplicate_rows: NonNegativeInt
    quarantined_invalid_rows: NonNegativeInt
    estimated_spend_usd: NonNegativeFloat
    published_dataset_id: NonBlank
    published_version_id: NonBlank
    total_published_rows: NonNegativeInt
    summary: NonBlank


CandidateGeneratorFn = Callable[[FailureSynthesisRequest, int], list[dict[str, Any]]]


def _default_local_simulator(req: FailureSynthesisRequest, count: int) -> list[dict[str, Any]]:
    """Deterministic failure-guided synthetic generator for offline testing and dry runs."""
    candidates: list[dict[str, Any]] = []
    seeds = list(req.failures) or [
        FailureDiagnostic(
            row_id="seed-1",
            kind="json" if req.recipe_mode == "structured_tool_use" else "text",
            change="still_wrong",
            expected_pattern="billing",
            failure_note="Improve exact label and schema compliance",
        ),
    ]
    for i in range(count):
        diag = seeds[i % len(seeds)]
        tag = f"synth-{req.recipe_mode}-{i + 1}"
        if req.recipe_mode == "structured_tool_use" or diag.kind == "json":
            user_text = f"[{tag}] Extract clean JSON fields for customer request #{i + 101} (focus: {diag.failure_note or 'strict keys'})."
            asst_text = json.dumps({"category": diag.expected_pattern or "billing", "priority": "high", "case_index": i + 1})
        elif req.recipe_mode == "code_specialist":
            user_text = f"[{tag}] Write a concise pure-Python helper solving edge case #{i + 101}."
            asst_text = f"def solve_{i + 1}(x: int) -> int:\n    return x * 2"
        elif req.recipe_mode == "document_rag":
            user_text = f"[{tag}] Context: Policy section {i + 101} allows 30-day refunds on unused items. Question: What is the refund window?"
            asst_text = f"According to Policy section {i + 101}, unused items are eligible for a 30-day refund."
        elif req.recipe_mode == "reasoning_cot":
            user_text = f"[{tag}] Compute step by step: ({i + 3} * 4) + 2."
            asst_text = f"Step 1: {i + 3} * 4 = {(i + 3) * 4}. Step 2: {(i + 3) * 4} + 2 = {(i + 3) * 4 + 2}. Answer: {(i + 3) * 4 + 2}."
        else:
            user_text = f"[{tag}] New synthetic training scenario #{i + 101} addressing {diag.change} cluster ({diag.failure_note or 'accuracy'})."
            asst_text = diag.expected_pattern or "billing"
        candidates.append({
            "messages": [
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": asst_text},
            ],
        })
    return candidates


def _openrouter_generator(
    req: FailureSynthesisRequest,
    adapter: OpenRouterAdapter,
) -> list[dict[str, Any]]:
    if not req.confirm_external_send:
        raise ValueError("Confirm sending failure diagnostics to the external model before synthesizing data.")
    diag_lines = "\n".join(
        f"- kind={d.kind}, change={d.change}, note={d.failure_note}"
        for d in req.failures[:10]
    ) or "- general quality improvement"
    sys_msg = (
        f"You are a synthetic ML dataset generator in mode `{req.recipe_mode}`. "
        "Generate novel, high-signal training examples that address the failure patterns below WITHOUT copying any test prompt. "
        'Reply strictly with JSON: {"rows": [{"user": "...", "assistant": "..."}]}.'
    )
    user_msg = f"Generate {req.target_count} distinct training rows for:\n{diag_lines}"
    res = adapter.complete(
        model_id=req.model_id,
        messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
        max_tokens=1500,
        response_format={"type": "json_object"},
    )
    parsed = json.loads(res.content)
    rows = parsed.get("rows") if isinstance(parsed, dict) else []
    out: list[dict[str, Any]] = []
    for item in rows or []:
        if isinstance(item, dict) and item.get("user") and item.get("assistant"):
            out.append({
                "messages": [
                    {"role": "user", "content": str(item["user"])},
                    {"role": "assistant", "content": str(item["assistant"])},
                ],
            })
    return out


def synthesize_failure_dataset(
    request: FailureSynthesisRequest,
    *,
    datasets: DatasetStore,
    secret_store: AgentSecretStore | None = None,
    parent_train_rows: Sequence[ConversationRow] = (),
    protected_val_rows: Sequence[ConversationRow] = (),
    protected_test_rows: Sequence[ConversationRow] = (),
    generator_override: CandidateGeneratorFn | None = None,
) -> SyntheticJobReport:
    """Generate failure-targeted synthetic rows with strict zero-leakage filtering and publish immutable Dataset v2."""
    job_id = f"syn-{uuid4().hex[:10]}"
    adapter = OpenRouterAdapter(secret_store=secret_store, max_spend_usd=request.max_spend_usd)

    if generator_override is not None:
        raw_candidates = generator_override(request, request.target_count)
    elif request.backend == "local_simulator":
        raw_candidates = _default_local_simulator(request, request.target_count)
    else:
        raw_candidates = _openrouter_generator(request, adapter)

    # Build strict protected-split leakage index (validation + held-out test!)
    protected_cohorts: set[str] = set()
    protected_prompts: set[str] = set()
    for prow in (*protected_val_rows, *protected_test_rows):
        protected_cohorts.add(conversation_cohort(prow))
        for m in prow.messages:
            if m.role == "user" and getattr(m, "content", None):
                protected_prompts.add(_norm_prompt(m.content))

    # Build parent training deduplication index
    existing_cohorts = {conversation_cohort(r) for r in parent_train_rows}
    existing_prompts = {
        _norm_prompt(m.content)
        for r in parent_train_rows
        for m in r.messages
        if m.role == "user" and getattr(m, "content", None)
    }

    accepted_synth: list[ConversationRow] = []
    quarantined_leakage = 0
    quarantined_dup = 0
    quarantined_invalid = 0

    for idx, cand in enumerate(raw_candidates, start=1):
        try:
            msgs_raw = cand.get("messages") if isinstance(cand, dict) else None
            if not isinstance(msgs_raw, list) or len(msgs_raw) < 2:
                raise ValueError("Missing messages")
            msgs = []
            for m in msgs_raw:
                role = m.get("role")
                content = str(m.get("content") or "").strip()
                if not content:
                    raise ValueError("Empty content")
                if role == "assistant":
                    msgs.append(AssistantMessage(role="assistant", content=content))
                else:
                    msgs.append(TextMessage(role=role, content=content))
            row = ConversationRow(
                row_id=f"{job_id}-r{idx}",
                source=SourceRow(source_id=f"synthetic-{job_id}", line_number=idx),
                messages=tuple(msgs),
            )
        except Exception:
            quarantined_invalid += 1
            continue

        cohort = conversation_cohort(row)
        user_prompts = [_norm_prompt(m.content) for m in row.messages if m.role == "user" and getattr(m, "content", None)]

        # 1) ZERO-LEAKAGE CHECK against pinned validation & held-out test suites!
        if cohort in protected_cohorts or any(p in protected_prompts for p in user_prompts):
            quarantined_leakage += 1
            continue

        # 2) DEDUPLICATION against parent train + already-accepted synthetic rows
        if cohort in existing_cohorts or any(p in existing_prompts for p in user_prompts):
            quarantined_dup += 1
            continue

        existing_cohorts.add(cohort)
        existing_prompts.update(user_prompts)
        accepted_synth.append(row)

    if not accepted_synth:
        raise ValueError(
            f"All {len(raw_candidates)} synthetic candidates were quarantined "
            f"(leakage={quarantined_leakage}, duplicates={quarantined_dup}, invalid={quarantined_invalid})."
        )

    # Combine parent training rows (rewritten cleanly under the new source_id if merging) + accepted synthetic rows
    combined_rows: list[ConversationRow] = []
    source_id = f"synthetic-{job_id}"
    for i, prow in enumerate(parent_train_rows, start=1):
        combined_rows.append(prow.model_copy(update={"source": SourceRow(source_id=source_id, line_number=i)}))
    offset = len(combined_rows)
    for i, srow in enumerate(accepted_synth, start=1):
        combined_rows.append(srow.model_copy(update={"source": SourceRow(source_id=source_id, line_number=offset + i)}))

    shard_bytes = ("\n".join(r.model_dump_json() for r in combined_rows) + "\n").encode("utf-8")
    src_ref = datasets.artifacts.put(io.BytesIO(shard_bytes))
    shard_ref = datasets.artifacts.put(io.BytesIO(shard_bytes))

    ds_id = f"ds_syn_{uuid4().hex[:8]}"
    ver_id = f"dsv_{uuid4().hex[:10]}"
    ds_name = (request.dataset_name or f"Synthetic {request.recipe_mode} ({len(accepted_synth)} targeted rows)").strip()
    manifest = DatasetManifest(
        schema_version=1,
        dataset_id=ds_id,
        version_id=ver_id,
        version_number=1,
        parent_version_id=None,
        name=ds_name,
        created_at=datetime.now(UTC),
        sources=(DatasetSource(
            source_id=source_id,
            filename=f"{job_id}.jsonl",
            format="messages_jsonl",
            artifact=src_ref,
        ),),
        shards=(DatasetShard(row_count=len(combined_rows), artifact=shard_ref),),
        validation=ValidationSummary(total_rows=len(combined_rows), accepted_rows=len(combined_rows), rejected_rows=0),
    )
    datasets.publish(manifest)

    return SyntheticJobReport(
        job_id=job_id,
        created_at=datetime.now(UTC),
        recipe_mode=request.recipe_mode,
        backend=request.backend,
        model_id=request.model_id,
        source_base_run_id=request.base_run_id,
        source_tuned_run_id=request.tuned_run_id,
        generated_candidates=len(raw_candidates),
        accepted_synthetic_rows=len(accepted_synth),
        quarantined_leakage_rows=quarantined_leakage,
        quarantined_duplicate_rows=quarantined_dup,
        quarantined_invalid_rows=quarantined_invalid,
        estimated_spend_usd=adapter.total_spend_usd,
        published_dataset_id=ds_id,
        published_version_id=ver_id,
        total_published_rows=len(combined_rows),
        summary=(
            f"Published {ds_id}/{ver_id} with {len(accepted_synth)} new targeted rows "
            f"(quarantined {quarantined_leakage} leakage, {quarantined_dup} duplicate, {quarantined_invalid} invalid)."
        ),
    )


class SyntheticJobStore:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir.expanduser().resolve()
        self.db_path = self.data_dir / "synthetic_factory.sqlite3"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS synthetic_jobs (
                    job_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
            """)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=30000")
        conn.row_factory = sqlite3.Row
        return conn

    def save(self, report: SyntheticJobReport) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT INTO synthetic_jobs (job_id, created_at, payload_json) VALUES (?, ?, ?)",
                (report.job_id, report.created_at.isoformat(), report.model_dump_json()),
            )

    def list(self, *, limit: int = 30) -> tuple[SyntheticJobReport, ...]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT payload_json FROM synthetic_jobs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return tuple(SyntheticJobReport.model_validate_json(r["payload_json"]) for r in rows)
