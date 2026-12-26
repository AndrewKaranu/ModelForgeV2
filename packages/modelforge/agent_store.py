"""SQLite WAL store for Agent Studio sessions, turns, permissions, scripts, and auditor verdicts.

Stored in `<data_dir>/agent_studio.sqlite3` so existing `runs.sqlite3` ledger triggers remain untouched.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import AwareDatetime, Field, NonNegativeInt

from .agent_bus.protocol import AgentBackendId, AgentRole, PermissionStatus, utc_now
from .dataset_contracts import NonBlank, Sha256Digest, _Contract

MAX_REPAIR_ITERATIONS = 2


class ArtifactCitation(_Contract):
    kind: NonBlank  # "dataset" | "experiment" | "script" | "eval_case" | "audit"
    label: NonBlank
    href: NonBlank
    ref_id: NonBlank


class ExperimentProposal(_Contract):
    proposal_id: NonBlank
    recommended_engine: NonBlank
    method: NonBlank  # "classical_ml" | "apo" | "sft_lora" | "dpo" | "scripted_train"
    primary_metric: NonBlank
    split_plan: NonBlank
    justification: NonBlank
    risks: tuple[NonBlank, ...] = ()
    approved: bool = False


class ScriptArtifact(_Contract):
    script_id: NonBlank
    job_type: NonBlank  # "dataset_transform" | "custom_eval" | "ml_baseline" | "scripted_train"
    filename: NonBlank
    source_code: str
    sha256: Sha256Digest
    diff_summary: NonBlank
    sandbox_permissions: tuple[NonBlank, ...] = (
        "No network (--unshare-net)",
        "Read-only dataset mount (--ro-bind)",
        "Output to outbox/ only",
    )
    approved_by_user: bool = False


class AuditClaim(_Contract):
    claim: NonBlank
    receipt_source: NonBlank
    verified: bool


class AuditVerdict(_Contract):
    verdict_id: NonBlank
    created_at: AwareDatetime
    session_id: NonBlank
    experiment_revision_id: str | None = None
    status: NonBlank  # "pass" | "warn" | "veto"
    recommendation: NonBlank  # "promote" | "retain_baseline" | "repair"
    promotion_blocked: bool
    summary: NonBlank
    grounded_claims: tuple[AuditClaim, ...] = ()
    issues: tuple[NonBlank, ...] = ()
    repair_iteration: NonNegativeInt = 0
    max_repair_iterations: NonNegativeInt = MAX_REPAIR_ITERATIONS
    isolated_session: bool = True


class AgentPermissionRequest(_Contract):
    permission_id: NonBlank
    session_id: NonBlank
    kind: NonBlank  # "proposal_approval" | "script_execution"
    title: NonBlank
    summary: NonBlank
    status: PermissionStatus
    created_at: AwareDatetime
    resolved_at: AwareDatetime | None = None
    proposal: ExperimentProposal | None = None
    script: ScriptArtifact | None = None
    user_note: str | None = None


class AgentTurn(_Contract):
    turn_id: NonBlank
    session_id: NonBlank
    role: AgentRole
    backend_id: AgentBackendId
    model: NonBlank
    created_at: AwareDatetime
    user_prompt: NonBlank
    response_text: str
    citations: tuple[ArtifactCitation, ...] = ()
    proposal: ExperimentProposal | None = None
    script: ScriptArtifact | None = None
    verdict: AuditVerdict | None = None
    isolated_history: bool = False


class AgentSession(_Contract):
    session_id: NonBlank
    title: NonBlank
    goal: NonBlank
    backend_id: AgentBackendId
    active_role: AgentRole
    dataset_id: str | None = None
    version_id: str | None = None
    experiment_revision_id: str | None = None
    created_at: AwareDatetime
    updated_at: AwareDatetime
    repair_iterations: NonNegativeInt = 0
    promotion_blocked: bool = False
    turns: tuple[AgentTurn, ...] = ()
    permissions: tuple[AgentPermissionRequest, ...] = ()
    verdicts: tuple[AuditVerdict, ...] = ()


class AgentStudioStore:
    """Thread-safe SQLite WAL persistence for Agent Studio."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir.expanduser().resolve()
        self.db_path = self.data_dir / "agent_studio.sqlite3"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=30000")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn, conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS agent_sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    goal TEXT NOT NULL,
                    backend_id TEXT NOT NULL,
                    active_role TEXT NOT NULL,
                    dataset_id TEXT,
                    version_id TEXT,
                    experiment_revision_id TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    repair_iterations INTEGER NOT NULL DEFAULT 0,
                    promotion_blocked INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS agent_turns (
                    turn_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_agent_turns_session
                    ON agent_turns(session_id, created_at);
                CREATE TABLE IF NOT EXISTS agent_permissions (
                    permission_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_agent_permissions_session
                    ON agent_permissions(session_id, created_at);
                CREATE TABLE IF NOT EXISTS audit_verdicts (
                    verdict_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    experiment_revision_id TEXT,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_audit_verdicts_session
                    ON audit_verdicts(session_id, created_at);
            """)

    def create_session(self, session: AgentSession) -> AgentSession:
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO agent_sessions (
                    session_id, title, goal, backend_id, active_role,
                    dataset_id, version_id, experiment_revision_id,
                    created_at, updated_at, repair_iterations, promotion_blocked
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session.session_id,
                    session.title,
                    session.goal,
                    session.backend_id,
                    session.active_role,
                    session.dataset_id,
                    session.version_id,
                    session.experiment_revision_id,
                    session.created_at.isoformat(),
                    session.updated_at.isoformat(),
                    session.repair_iterations,
                    1 if session.promotion_blocked else 0,
                ),
            )
        return self.get_session(session.session_id)  # type: ignore[return-value]

    def update_session_state(
        self,
        session_id: str,
        *,
        active_role: AgentRole | None = None,
        repair_iterations: int | None = None,
        promotion_blocked: bool | None = None,
        experiment_revision_id: str | None = None,
    ) -> None:
        fields: list[str] = ["updated_at = ?"]
        values: list[Any] = [utc_now().isoformat()]
        if active_role is not None:
            fields.append("active_role = ?")
            values.append(active_role)
        if repair_iterations is not None:
            fields.append("repair_iterations = ?")
            values.append(repair_iterations)
        if promotion_blocked is not None:
            fields.append("promotion_blocked = ?")
            values.append(1 if promotion_blocked else 0)
        if experiment_revision_id is not None:
            fields.append("experiment_revision_id = ?")
            values.append(experiment_revision_id)
        values.append(session_id)
        with closing(self._connect()) as conn, conn:
            conn.execute(f"UPDATE agent_sessions SET {', '.join(fields)} WHERE session_id = ?", values)

    def append_turn(self, turn: AgentTurn) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT INTO agent_turns (turn_id, session_id, created_at, payload_json) VALUES (?, ?, ?, ?)",
                (turn.turn_id, turn.session_id, turn.created_at.isoformat(), turn.model_dump_json()),
            )
            conn.execute(
                "UPDATE agent_sessions SET updated_at = ? WHERE session_id = ?",
                (utc_now().isoformat(), turn.session_id),
            )

    def save_permission(self, permission: AgentPermissionRequest) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO agent_permissions (permission_id, session_id, created_at, payload_json)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(permission_id) DO UPDATE SET payload_json = excluded.payload_json
                """,
                (
                    permission.permission_id,
                    permission.session_id,
                    permission.created_at.isoformat(),
                    permission.model_dump_json(),
                ),
            )
            conn.execute(
                "UPDATE agent_sessions SET updated_at = ? WHERE session_id = ?",
                (utc_now().isoformat(), permission.session_id),
            )

    def save_verdict(self, verdict: AuditVerdict) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO audit_verdicts (verdict_id, session_id, experiment_revision_id, created_at, payload_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    verdict.verdict_id,
                    verdict.session_id,
                    verdict.experiment_revision_id,
                    verdict.created_at.isoformat(),
                    verdict.model_dump_json(),
                ),
            )
            conn.execute(
                "UPDATE agent_sessions SET updated_at = ?, promotion_blocked = ? WHERE session_id = ?",
                (utc_now().isoformat(), 1 if verdict.promotion_blocked else 0, verdict.session_id),
            )

    def get_session(self, session_id: str) -> AgentSession | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM agent_sessions WHERE session_id = ?", (session_id,)).fetchone()
            if row is None:
                return None
            turns = tuple(
                AgentTurn.model_validate_json(r["payload_json"])
                for r in conn.execute(
                    "SELECT payload_json FROM agent_turns WHERE session_id = ? ORDER BY created_at ASC",
                    (session_id,),
                ).fetchall()
            )
            permissions = tuple(
                AgentPermissionRequest.model_validate_json(r["payload_json"])
                for r in conn.execute(
                    "SELECT payload_json FROM agent_permissions WHERE session_id = ? ORDER BY created_at ASC",
                    (session_id,),
                ).fetchall()
            )
            verdicts = tuple(
                AuditVerdict.model_validate_json(r["payload_json"])
                for r in conn.execute(
                    "SELECT payload_json FROM audit_verdicts WHERE session_id = ? ORDER BY created_at DESC",
                    (session_id,),
                ).fetchall()
            )
        return AgentSession(
            session_id=row["session_id"],
            title=row["title"],
            goal=row["goal"],
            backend_id=row["backend_id"],
            active_role=row["active_role"],
            dataset_id=row["dataset_id"],
            version_id=row["version_id"],
            experiment_revision_id=row["experiment_revision_id"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            repair_iterations=row["repair_iterations"],
            promotion_blocked=bool(row["promotion_blocked"]),
            turns=turns,
            permissions=permissions,
            verdicts=verdicts,
        )

    def list_sessions(self, *, limit: int = 25) -> tuple[AgentSession, ...]:
        with closing(self._connect()) as conn:
            ids = [
                r["session_id"]
                for r in conn.execute(
                    "SELECT session_id FROM agent_sessions ORDER BY updated_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            ]
        sessions = [self.get_session(sid) for sid in ids]
        return tuple(s for s in sessions if s is not None)
