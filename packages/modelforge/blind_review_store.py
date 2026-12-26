"""SQLite persistence for blind-review ballots, rubric judge reports, APO runs, and canary records.

Stored in a dedicated WAL database (`eval_intelligence.sqlite3`) so M3 evaluation intelligence
never mutates the core run ledger schema or existing dataset manifests.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import AwareDatetime, NonNegativeInt

from .dataset_contracts import NonBlank, Sha256Digest, _Contract

BlindChoice = Literal["a", "b", "tie", "neither"]
ResolvedPreference = Literal["base", "tuned", "tie", "neither"]


class BlindVoteRequest(_Contract):
    base_run_id: NonBlank
    tuned_run_id: NonBlank
    protocol_sha256: Sha256Digest
    row_id: NonBlank
    a_is_base: bool
    choice: BlindChoice


class SavedBlindVote(_Contract):
    base_run_id: NonBlank
    tuned_run_id: NonBlank
    protocol_sha256: Sha256Digest
    row_id: NonBlank
    a_is_base: bool
    choice: BlindChoice
    preference: ResolvedPreference
    voted_at: AwareDatetime


class BlindVoteTally(_Contract):
    total: NonNegativeInt
    base: NonNegativeInt
    tuned: NonNegativeInt
    tie: NonNegativeInt
    neither: NonNegativeInt


class BlindVotesResponse(_Contract):
    base_run_id: NonBlank
    tuned_run_id: NonBlank
    votes: tuple[SavedBlindVote, ...]
    tally: BlindVoteTally


def resolve_preference(choice: BlindChoice, a_is_base: bool) -> ResolvedPreference:
    if choice in ("tie", "neither"):
        return choice
    return "base" if (choice == "a") == a_is_base else "tuned"


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


class EvalIntelligenceStore:
    """Durable SQLite WAL store for M3 evaluation intelligence artifacts."""

    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.db_path = self.data_dir / "eval_intelligence.sqlite3"
        self._initialized = False

    def ensure_schema(self) -> None:
        if self._initialized:
            return
        self.data_dir.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS blind_votes (
                    base_run_id TEXT NOT NULL,
                    tuned_run_id TEXT NOT NULL,
                    protocol_sha256 TEXT NOT NULL,
                    row_id TEXT NOT NULL,
                    a_is_base INTEGER NOT NULL CHECK (a_is_base IN (0, 1)),
                    choice TEXT NOT NULL CHECK (choice IN ('a', 'b', 'tie', 'neither')),
                    preference TEXT NOT NULL CHECK (preference IN ('base', 'tuned', 'tie', 'neither')),
                    voted_at TEXT NOT NULL,
                    PRIMARY KEY (base_run_id, tuned_run_id, protocol_sha256, row_id)
                );

                CREATE TABLE IF NOT EXISTS rubric_judgments (
                    judge_run_id TEXT PRIMARY KEY NOT NULL,
                    base_run_id TEXT NOT NULL,
                    tuned_run_id TEXT NOT NULL,
                    rubric_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    report_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS rubric_judgments_pair
                    ON rubric_judgments (base_run_id, tuned_run_id, created_at DESC);

                CREATE TABLE IF NOT EXISTS apo_runs (
                    apo_id TEXT PRIMARY KEY NOT NULL,
                    experiment_revision_id TEXT,
                    created_at TEXT NOT NULL,
                    report_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS apo_runs_revision
                    ON apo_runs (experiment_revision_id, created_at DESC);

                CREATE TABLE IF NOT EXISTS canary_records (
                    record_id TEXT PRIMARY KEY NOT NULL,
                    revision_id TEXT,
                    adapter_run_id TEXT,
                    created_at TEXT NOT NULL,
                    record_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS canary_records_lookup
                    ON canary_records (revision_id, adapter_run_id, created_at DESC);

                CREATE TABLE IF NOT EXISTS canary_preferences (
                    revision_id TEXT PRIMARY KEY NOT NULL,
                    enabled INTEGER NOT NULL CHECK (enabled IN (0, 1)),
                    updated_at TEXT NOT NULL
                );
            """)
        self._initialized = True

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            yield conn
            conn.commit()
        finally:
            conn.close()

    # ==================== Blind Review Votes ====================

    def save_blind_vote(self, request: BlindVoteRequest) -> SavedBlindVote:
        """Record a blind ballot once per (pair, protocol, row). Subsequent calls return the original ballot."""
        self.ensure_schema()
        pref = resolve_preference(request.choice, request.a_is_base)
        now = _now()
        with self._connect() as db:
            db.execute("""
                INSERT OR IGNORE INTO blind_votes (
                    base_run_id, tuned_run_id, protocol_sha256, row_id, a_is_base, choice, preference, voted_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                request.base_run_id,
                request.tuned_run_id,
                request.protocol_sha256,
                request.row_id,
                1 if request.a_is_base else 0,
                request.choice,
                pref,
                now,
            ))
            row = db.execute("""
                SELECT * FROM blind_votes
                WHERE base_run_id = ? AND tuned_run_id = ? AND protocol_sha256 = ? AND row_id = ?
            """, (request.base_run_id, request.tuned_run_id, request.protocol_sha256, request.row_id)).fetchone()
        assert row is not None
        return self._row_to_vote(row)

    def list_blind_votes(self, base_run_id: str, tuned_run_id: str) -> BlindVotesResponse:
        self.ensure_schema()
        with self._connect() as db:
            rows = db.execute("""
                SELECT * FROM blind_votes
                WHERE base_run_id = ? AND tuned_run_id = ?
                ORDER BY voted_at ASC
            """, (base_run_id, tuned_run_id)).fetchall()
        votes = tuple(self._row_to_vote(row) for row in rows)
        counts = {"base": 0, "tuned": 0, "tie": 0, "neither": 0}
        for v in votes:
            counts[v.preference] += 1
        return BlindVotesResponse(
            base_run_id=base_run_id,
            tuned_run_id=tuned_run_id,
            votes=votes,
            tally=BlindVoteTally(
                total=len(votes),
                base=counts["base"],
                tuned=counts["tuned"],
                tie=counts["tie"],
                neither=counts["neither"],
            ),
        )

    @staticmethod
    def _row_to_vote(row: sqlite3.Row) -> SavedBlindVote:
        return SavedBlindVote(
            base_run_id=row["base_run_id"],
            tuned_run_id=row["tuned_run_id"],
            protocol_sha256=row["protocol_sha256"],
            row_id=row["row_id"],
            a_is_base=bool(row["a_is_base"]),
            choice=row["choice"],
            preference=row["preference"],
            voted_at=datetime.fromisoformat(row["voted_at"]),
        )

    # ==================== Generic JSON Artifact Tables ====================

    def save_rubric_judgment(self, judge_run_id: str, base_run_id: str, tuned_run_id: str, rubric_id: str,
                             created_at: str, report_json: str) -> None:
        self.ensure_schema()
        with self._connect() as db:
            db.execute("""
                INSERT INTO rubric_judgments (judge_run_id, base_run_id, tuned_run_id, rubric_id, created_at, report_json)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (judge_run_id, base_run_id, tuned_run_id, rubric_id, created_at, report_json))

    def list_rubric_judgments(self, base_run_id: str, tuned_run_id: str) -> tuple[str, ...]:
        self.ensure_schema()
        with self._connect() as db:
            rows = db.execute("""
                SELECT report_json FROM rubric_judgments
                WHERE base_run_id = ? AND tuned_run_id = ?
                ORDER BY created_at DESC LIMIT 20
            """, (base_run_id, tuned_run_id)).fetchall()
        return tuple(row["report_json"] for row in rows)

    def save_apo_run(self, apo_id: str, experiment_revision_id: str | None, created_at: str, report_json: str) -> None:
        self.ensure_schema()
        with self._connect() as db:
            db.execute("""
                INSERT INTO apo_runs (apo_id, experiment_revision_id, created_at, report_json)
                VALUES (?, ?, ?, ?)
            """, (apo_id, experiment_revision_id, created_at, report_json))

    def get_apo_run(self, apo_id: str) -> str | None:
        self.ensure_schema()
        with self._connect() as db:
            row = db.execute("SELECT report_json FROM apo_runs WHERE apo_id = ?", (apo_id,)).fetchone()
        return row["report_json"] if row is not None else None

    def list_apo_runs(self, experiment_revision_id: str | None = None) -> tuple[str, ...]:
        self.ensure_schema()
        with self._connect() as db:
            if experiment_revision_id is not None:
                rows = db.execute("""
                    SELECT report_json FROM apo_runs
                    WHERE experiment_revision_id = ?
                    ORDER BY created_at DESC LIMIT 25
                """, (experiment_revision_id,)).fetchall()
            else:
                rows = db.execute("SELECT report_json FROM apo_runs ORDER BY created_at DESC LIMIT 50").fetchall()
        return tuple(row["report_json"] for row in rows)

    def save_canary_record(self, record_id: str, revision_id: str | None, adapter_run_id: str | None,
                           created_at: str, record_json: str) -> None:
        self.ensure_schema()
        with self._connect() as db:
            db.execute("""
                INSERT INTO canary_records (record_id, revision_id, adapter_run_id, created_at, record_json)
                VALUES (?, ?, ?, ?, ?)
            """, (record_id, revision_id, adapter_run_id, created_at, record_json))

    def list_canary_records(self, *, revision_id: str | None = None,
                            adapter_run_id: str | None = None) -> tuple[str, ...]:
        self.ensure_schema()
        with self._connect() as db:
            if revision_id is not None and adapter_run_id is not None:
                rows = db.execute("""
                    SELECT record_json FROM canary_records
                    WHERE revision_id = ? OR adapter_run_id = ?
                    ORDER BY created_at DESC LIMIT 20
                """, (revision_id, adapter_run_id)).fetchall()
            elif revision_id is not None:
                rows = db.execute("""
                    SELECT record_json FROM canary_records WHERE revision_id = ? ORDER BY created_at DESC LIMIT 20
                """, (revision_id,)).fetchall()
            elif adapter_run_id is not None:
                rows = db.execute("""
                    SELECT record_json FROM canary_records WHERE adapter_run_id = ? ORDER BY created_at DESC LIMIT 20
                """, (adapter_run_id,)).fetchall()
            else:
                rows = db.execute("SELECT record_json FROM canary_records ORDER BY created_at DESC LIMIT 25").fetchall()
        return tuple(row["record_json"] for row in rows)

    def set_canary_preference(self, revision_id: str, enabled: bool) -> bool:
        self.ensure_schema()
        with self._connect() as db:
            db.execute("""
                INSERT INTO canary_preferences (revision_id, enabled, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(revision_id) DO UPDATE SET enabled = excluded.enabled, updated_at = excluded.updated_at
            """, (revision_id, 1 if enabled else 0, _now()))
        return enabled

    def get_canary_preference(self, revision_id: str) -> bool:
        self.ensure_schema()
        with self._connect() as db:
            row = db.execute("SELECT enabled FROM canary_preferences WHERE revision_id = ?", (revision_id,)).fetchone()
        return bool(row["enabled"]) if row is not None else False
