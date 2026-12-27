"""CPU-only Classical ML / Tabular Baseline Engine (#12).

Trains fast, deterministic text-classification / tabular baselines (TF-IDF + LogisticRegression,
LinearSVC, or Gradient Boosted Trees via `runtimes/tabular-ml/` when installed, with a pure-Python
TF-IDF Multinomial Naive Bayes / Centroid fallback when the optional venv is not synced yet),
enforces strict train/test split isolation, computes exact Accuracy + Macro-F1 + Confusion Matrix,
and persists reports & artifacts in SQLite WAL (`tabular_baselines.sqlite3`).
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from contextlib import closing
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import AwareDatetime, NonNegativeFloat, NonNegativeInt

from .dataset_contracts import AssistantMessage, ConversationRow, NonBlank, Sha256Digest, _Contract
from .eval_advanced_metrics import ClassificationMetrics, ClassMetric, ConfusionMatrix
from .runtime_registry import RuntimeRegistry
from .training_contracts import DatasetVersionRef
from .turn_identity import conversation_cohort

TabularPreset = Literal["tfidf_logreg", "tfidf_linearsvc", "tfidf_gbm"]
_TOKEN_RE = re.compile(r"[a-z0-9_]+")


class TabularBaselineRequest(_Contract):
    experiment_revision_id: NonBlank | None = None
    train_dataset: DatasetVersionRef
    test_suite: DatasetVersionRef
    preset: TabularPreset = "tfidf_logreg"


class TabularBaselineReport(_Contract):
    baseline_id: NonBlank
    experiment_revision_id: NonBlank | None = None
    created_at: AwareDatetime
    preset: TabularPreset
    backend_used: Literal["sklearn", "builtin_tfidf_nb"]
    train_dataset: DatasetVersionRef
    test_suite: DatasetVersionRef
    train_rows: NonNegativeInt
    test_total: NonNegativeInt
    test_correct: NonNegativeInt
    accuracy: NonNegativeFloat
    macro_f1: NonNegativeFloat
    weighted_f1: NonNegativeFloat
    duration_ms: NonNegativeInt
    artifact_sha256: Sha256Digest
    classification: ClassificationMetrics


def _extract_xy(rows: Sequence[ConversationRow]) -> tuple[list[str], list[str]]:
    xs: list[str] = []
    ys: list[str] = []
    for row in rows:
        expected = row.messages[-1]
        if not isinstance(expected, AssistantMessage) or not (expected.content or "").strip():
            continue
        prompt_parts = [
            (getattr(m, "content", "") or "").strip()
            for m in row.messages[:-1]
            if getattr(m, "content", None)
        ]
        xs.append(" ".join(prompt_parts))
        ys.append((expected.content or "").strip())
    return xs, ys


def _builtin_tfidf_predict(x_train: Sequence[str], y_train: Sequence[str], x_test: Sequence[str]) -> tuple[list[str], bytes]:
    """Deterministic zero-dependency TF-IDF + Laplace-smoothed Multinomial Naive Bayes fallback."""
    t0 = time.perf_counter()
    class_counts = Counter(y_train)
    vocab: set[str] = set()
    token_counts_by_class: dict[str, Counter[str]] = defaultdict(Counter)
    total_tokens_by_class: Counter[str] = Counter()
    doc_freq: Counter[str] = Counter()

    for text, label in zip(x_train, y_train, strict=True):
        toks = _TOKEN_RE.findall(text.lower())
        bigrams = [f"{toks[i]}_{toks[i + 1]}" for i in range(len(toks) - 1)]
        feats = toks + bigrams
        for f in set(feats):
            doc_freq[f] += 1
        for f in feats:
            vocab.add(f)
            token_counts_by_class[label][f] += 1
            total_tokens_by_class[label] += 1

    n_docs = len(x_train)
    v_size = max(1, len(vocab))
    classes = sorted(class_counts.keys())

    preds: list[str] = []
    for text in x_test:
        toks = _TOKEN_RE.findall(text.lower())
        bigrams = [f"{toks[i]}_{toks[i + 1]}" for i in range(len(toks) - 1)]
        feats = toks + bigrams
        best_label = classes[0]
        best_score = -1e18
        for cls in classes:
            score = math.log(class_counts[cls] / n_docs)
            denom = total_tokens_by_class[cls] + v_size
            cls_counts = token_counts_by_class[cls]
            for f in feats:
                if f in vocab:
                    idf = math.log((1 + n_docs) / (1 + doc_freq[f])) + 1.0
                    score += idf * math.log((cls_counts[f] + 1.0) / denom)
            if score > best_score:
                best_score = score
                best_label = cls
        preds.append(best_label)

    model_blob = json.dumps({
        "kind": "builtin_tfidf_nb",
        "classes": classes,
        "vocab_size": len(vocab),
        "duration_ms": int((time.perf_counter() - t0) * 1000),
    }, sort_keys=True).encode("utf-8")
    return preds, model_blob


def _compute_classification(y_true: Sequence[str], y_pred: Sequence[str]) -> ClassificationMetrics:
    labels = sorted(set(y_true) | set(y_pred))
    idx_map = {lbl: i for i, lbl in enumerate(labels)}
    matrix = [[0 for _ in labels] for _ in labels]
    for yt, yp in zip(y_true, y_pred, strict=True):
        matrix[idx_map[yt]][idx_map[yp]] += 1

    per_class: list[ClassMetric] = []
    total = len(y_true)
    correct_total = 0
    for i, lbl in enumerate(labels):
        tp = matrix[i][i]
        fp = sum(matrix[r][i] for r in range(len(labels)) if r != i)
        fn = sum(matrix[i][c] for c in range(len(labels)) if c != i)
        support = tp + fn
        correct_total += tp
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        per_class.append(ClassMetric(
            label=lbl,
            support=support,
            precision=round(prec, 4),
            recall=round(rec, 4),
            f1=round(f1, 4),
        ))

    evaluated_classes = [c for c in per_class if c.support > 0]
    macro_f1 = sum(c.f1 for c in evaluated_classes) / len(evaluated_classes) if evaluated_classes else 0.0
    weighted_f1 = sum(c.f1 * c.support for c in evaluated_classes) / total if total else 0.0
    micro_f1 = correct_total / total if total else 0.0
    return ClassificationMetrics(
        evaluated_cases=total,
        unmatched_predictions=0,
        accuracy=round(micro_f1, 4),
        macro_f1=round(macro_f1, 4),
        weighted_f1=round(weighted_f1, 4),
        micro_f1=round(micro_f1, 4),
        per_class=tuple(per_class),
        confusion_matrix=ConfusionMatrix(
            labels=tuple(labels),
            predicted_labels=tuple(labels),
            counts=tuple(tuple(r) for r in matrix),
        ),
    )


def run_tabular_baseline(
    request: TabularBaselineRequest,
    train_rows: Sequence[ConversationRow],
    test_rows: Sequence[ConversationRow],
    *,
    data_dir: Path,
    registry: RuntimeRegistry | None = None,
) -> TabularBaselineReport:
    """Train and evaluate a deterministic Classical ML baseline with strict split isolation."""
    if not train_rows or not test_rows:
        raise ValueError("Both train and held-out test datasets must contain rows.")
    train_cohorts = {conversation_cohort(r) for r in train_rows}
    overlap = sum(1 for r in test_rows if conversation_cohort(r) in train_cohorts)
    if overlap > 0:
        raise ValueError(
            f"{overlap} held-out test rows share an exact turn with the training dataset. "
            "Choose a strictly disjoint held-out suite."
        )

    x_train, y_train = _extract_xy(train_rows)
    x_test, y_test = _extract_xy(test_rows)
    if len(set(y_train)) < 2:
        raise ValueError("Classical ML classification requires at least 2 distinct assistant target labels in the training set.")
    if not x_test:
        raise ValueError("Held-out test suite has no text-classification rows.")

    baseline_id = f"ml-{uuid4().hex[:10]}"
    out_dir = data_dir.expanduser().resolve() / "tabular-baselines" / baseline_id
    out_dir.mkdir(parents=True, exist_ok=True)

    reg = registry or RuntimeRegistry()
    py = reg.python_for("tabular_ml")
    runner_dir = reg.runtime_dir("tabular_ml")
    runner = runner_dir / "runner.py" if runner_dir is not None else None

    backend_used: Literal["sklearn", "builtin_tfidf_nb"] = "builtin_tfidf_nb"
    t0 = time.perf_counter()
    preds: list[str]
    artifact_bytes: bytes

    if py is not None and runner is not None and runner.is_file():
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            inp_file = tmp_dir / "input.json"
            out_file = tmp_dir / "output.json"
            model_file = out_dir / "pipeline.joblib"
            inp_file.write_text(json.dumps({"x_train": x_train, "y_train": y_train, "x_test": x_test}), encoding="utf-8")
            proc = subprocess.run(
                [str(py), str(runner), request.preset, str(inp_file), str(model_file), str(out_file)],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if proc.returncode == 0 and out_file.is_file() and model_file.is_file():
                res = json.loads(out_file.read_text(encoding="utf-8"))
                preds = list(res["predictions"])
                duration_ms = int(res.get("duration_ms", int((time.perf_counter() - t0) * 1000)))
                artifact_bytes = model_file.read_bytes()
                backend_used = "sklearn"
            else:
                preds, artifact_bytes = _builtin_tfidf_predict(x_train, y_train, x_test)
                (out_dir / "pipeline.json").write_bytes(artifact_bytes)
                duration_ms = int((time.perf_counter() - t0) * 1000)
    else:
        preds, artifact_bytes = _builtin_tfidf_predict(x_train, y_train, x_test)
        (out_dir / "pipeline.json").write_bytes(artifact_bytes)
        duration_ms = int((time.perf_counter() - t0) * 1000)

    classification = _compute_classification(y_test, preds)
    correct = sum(1 for yt, yp in zip(y_test, preds, strict=True) if yt == yp)
    acc = round(correct / len(y_test), 4) if y_test else 0.0

    return TabularBaselineReport(
        baseline_id=baseline_id,
        experiment_revision_id=request.experiment_revision_id,
        created_at=datetime.now(UTC),
        preset=request.preset,
        backend_used=backend_used,
        train_dataset=request.train_dataset,
        test_suite=request.test_suite,
        train_rows=len(x_train),
        test_total=len(y_test),
        test_correct=correct,
        accuracy=acc,
        macro_f1=classification.macro_f1,
        weighted_f1=classification.weighted_f1,
        duration_ms=duration_ms,
        artifact_sha256=sha256(artifact_bytes).hexdigest(),
        classification=classification,
    )


class TabularBaselineStore:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir.expanduser().resolve()
        self.db_path = self.data_dir / "tabular_baselines.sqlite3"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS tabular_baselines (
                    baseline_id TEXT PRIMARY KEY,
                    experiment_revision_id TEXT,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_tabular_baselines_rev
                    ON tabular_baselines(experiment_revision_id, created_at);
            """)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=30000")
        conn.row_factory = sqlite3.Row
        return conn

    def save(self, report: TabularBaselineReport) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO tabular_baselines (baseline_id, experiment_revision_id, created_at, payload_json)
                VALUES (?, ?, ?, ?)
                """,
                (report.baseline_id, report.experiment_revision_id, report.created_at.isoformat(), report.model_dump_json()),
            )

    def list(self, experiment_revision_id: str | None = None) -> tuple[TabularBaselineReport, ...]:
        with closing(self._connect()) as conn:
            if experiment_revision_id:
                rows = conn.execute(
                    "SELECT payload_json FROM tabular_baselines WHERE experiment_revision_id = ? ORDER BY created_at DESC",
                    (experiment_revision_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT payload_json FROM tabular_baselines ORDER BY created_at DESC LIMIT 30",
                ).fetchall()
        return tuple(TabularBaselineReport.model_validate_json(r["payload_json"]) for r in rows)
