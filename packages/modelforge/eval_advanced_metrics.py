"""Expanded deterministic evaluation metrics: Classification (Macro-F1, Confusion Matrix) & JSON Field Accuracy.

Works cleanly on any committed EvalReport (v1 or v2) without altering historical protocol checksums.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from typing import Literal

from pydantic import NonNegativeFloat, NonNegativeInt

from .dataset_contracts import AssistantMessage, ConversationRow, NonBlank, _Contract
from .evaluation_contracts import EvalReport

_MAX_CLASS_LABEL_LEN = 64
_MAX_CLASS_LABEL_WORDS = 8
_MAX_DISTINCT_CLASSES = 32


class ClassMetric(_Contract):
    label: NonBlank
    precision: NonNegativeFloat
    recall: NonNegativeFloat
    f1: NonNegativeFloat
    support: NonNegativeInt


class ConfusionMatrix(_Contract):
    labels: tuple[NonBlank, ...]
    # rows = true label index, cols = predicted label index (last col may be "<other>" when needed)
    predicted_labels: tuple[NonBlank, ...]
    counts: tuple[tuple[NonNegativeInt, ...], ...]


class ClassificationMetrics(_Contract):
    evaluated_cases: NonNegativeInt
    accuracy: NonNegativeFloat
    macro_f1: NonNegativeFloat
    weighted_f1: NonNegativeFloat
    micro_f1: NonNegativeFloat
    unmatched_predictions: NonNegativeInt
    per_class: tuple[ClassMetric, ...]
    confusion_matrix: ConfusionMatrix


class FieldAccuracy(_Contract):
    field: NonBlank
    correct: NonNegativeInt
    total: NonNegativeInt
    accuracy: NonNegativeFloat


class StructuredFieldMetrics(_Contract):
    total_json_cases: NonNegativeInt
    parsed_json_cases: NonNegativeInt
    schema_valid_rate: NonNegativeFloat
    overall_field_accuracy: NonNegativeFloat
    macro_field_accuracy: NonNegativeFloat
    fields: tuple[FieldAccuracy, ...]


class ComparisonAdvancedMetrics(_Contract):
    base_run_id: NonBlank
    tuned_run_id: NonBlank
    classification_applicable: bool
    base_classification: ClassificationMetrics | None = None
    tuned_classification: ClassificationMetrics | None = None
    macro_f1_delta: float | None = None
    structured_applicable: bool
    base_structured: StructuredFieldMetrics | None = None
    tuned_structured: StructuredFieldMetrics | None = None
    overall_field_accuracy_delta: float | None = None


def _normalize_label(text: str) -> str:
    return " ".join(text.strip().split())


def _is_short_label(text: str) -> bool:
    cleaned = _normalize_label(text)
    return bool(cleaned) and len(cleaned) <= _MAX_CLASS_LABEL_LEN and len(cleaned.split()) <= _MAX_CLASS_LABEL_WORDS


def compute_structured_field_metrics(report: EvalReport) -> StructuredFieldMetrics | None:
    """Aggregate per-field JSON accuracy across all json cases in an EvalReport."""
    json_results = [res for res in report.results if res.kind == "json"]
    if not json_results:
        return None
    parsed = sum(1 for res in json_results if res.parse == "parsed")
    totals: Counter[str] = Counter()
    corrects: Counter[str] = Counter()
    for res in json_results:
        for field in res.fields:
            totals[field.field] += 1
            if field.correct:
                corrects[field.field] += 1

    field_items = tuple(
        FieldAccuracy(
            field=name,
            correct=corrects[name],
            total=totals[name],
            accuracy=round(corrects[name] / totals[name], 4) if totals[name] else 0.0,
        )
        for name in sorted(totals)
    )
    sum_total = sum(totals.values())
    sum_correct = sum(corrects.values())
    overall_acc = round(sum_correct / sum_total, 4) if sum_total else 0.0
    macro_acc = round(sum(f.accuracy for f in field_items) / len(field_items), 4) if field_items else 0.0
    return StructuredFieldMetrics(
        total_json_cases=len(json_results),
        parsed_json_cases=parsed,
        schema_valid_rate=round(parsed / len(json_results), 4),
        overall_field_accuracy=overall_acc,
        macro_field_accuracy=macro_acc,
        fields=field_items,
    )


def compute_classification_metrics(
    report: EvalReport,
    expected_rows: Mapping[str, ConversationRow],
) -> ClassificationMetrics | None:
    """Compute Macro-F1, Weighted-F1, per-class P/R/F1, and confusion matrix for short-label text suites."""
    pairs: list[tuple[str, str]] = []
    for res in report.results:
        if res.kind != "text" or res.finish == "error":
            continue
        row = expected_rows.get(res.row_id)
        if row is None:
            continue
        expected_msg = row.messages[-1]
        if not isinstance(expected_msg, AssistantMessage) or not expected_msg.content:
            continue
        truth = _normalize_label(expected_msg.content)
        if not _is_short_label(truth):
            continue
        pred = _normalize_label(res.output)
        pairs.append((truth, pred))

    if len(pairs) < 2:
        return None
    true_counts = Counter(t for t, _ in pairs)
    if not (2 <= len(true_counts) <= _MAX_DISTINCT_CLASSES):
        return None

    labels = tuple(label for label, _ in true_counts.most_common())
    label_set = set(labels)
    lower_lookup = {label.lower(): label for label in labels}

    canonical_pairs: list[tuple[str, str]] = []
    unmatched = 0
    for truth, raw_pred in pairs:
        mapped = raw_pred if raw_pred in label_set else lower_lookup.get(raw_pred.lower())
        if mapped is None:
            unmatched += 1
            canonical_pairs.append((truth, "<other>"))
        else:
            canonical_pairs.append((truth, mapped))

    pred_labels = (*labels, "<other>") if unmatched > 0 else labels
    row_index = {label: i for i, label in enumerate(labels)}
    col_index = {label: i for i, label in enumerate(pred_labels)}
    matrix = [[0 for _ in pred_labels] for _ in labels]

    tp: Counter[str] = Counter()
    fp: Counter[str] = Counter()
    fn: Counter[str] = Counter()
    exact_correct = 0

    for truth, pred in canonical_pairs:
        matrix[row_index[truth]][col_index[pred]] += 1
        if truth == pred:
            tp[truth] += 1
            exact_correct += 1
        else:
            fn[truth] += 1
            if pred in label_set:
                fp[pred] += 1

    per_class: list[ClassMetric] = []
    total = len(canonical_pairs)
    weighted_f1_sum = 0.0
    for label in labels:
        support = true_counts[label]
        prec = tp[label] / (tp[label] + fp[label]) if (tp[label] + fp[label]) > 0 else 0.0
        rec = tp[label] / (tp[label] + fn[label]) if (tp[label] + fn[label]) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        weighted_f1_sum += f1 * support
        per_class.append(ClassMetric(
            label=label,
            precision=round(prec, 4),
            recall=round(rec, 4),
            f1=round(f1, 4),
            support=support,
        ))

    macro_f1 = round(sum(c.f1 for c in per_class) / len(per_class), 4)
    weighted_f1 = round(weighted_f1_sum / total, 4) if total else 0.0
    accuracy = round(exact_correct / total, 4) if total else 0.0
    return ClassificationMetrics(
        evaluated_cases=total,
        accuracy=accuracy,
        macro_f1=macro_f1,
        weighted_f1=weighted_f1,
        micro_f1=accuracy,
        unmatched_predictions=unmatched,
        per_class=tuple(per_class),
        confusion_matrix=ConfusionMatrix(
            labels=labels,
            predicted_labels=pred_labels,
            counts=tuple(tuple(row) for row in matrix),
        ),
    )


def compare_advanced_metrics(
    base: EvalReport,
    tuned: EvalReport,
    expected_rows: Mapping[str, ConversationRow],
) -> ComparisonAdvancedMetrics:
    base_cls = compute_classification_metrics(base, expected_rows)
    tuned_cls = compute_classification_metrics(tuned, expected_rows)
    cls_ok = base_cls is not None and tuned_cls is not None
    macro_delta = round(tuned_cls.macro_f1 - base_cls.macro_f1, 4) if cls_ok else None

    base_struct = compute_structured_field_metrics(base)
    tuned_struct = compute_structured_field_metrics(tuned)
    struct_ok = base_struct is not None and tuned_struct is not None
    field_delta = (
        round(tuned_struct.overall_field_accuracy - base_struct.overall_field_accuracy, 4)
        if struct_ok
        else None
    )

    return ComparisonAdvancedMetrics(
        base_run_id=base.run_id,
        tuned_run_id=tuned.run_id,
        classification_applicable=cls_ok,
        base_classification=base_cls,
        tuned_classification=tuned_cls,
        macro_f1_delta=macro_delta,
        structured_applicable=struct_ok,
        base_structured=base_struct,
        tuned_structured=tuned_struct,
        overall_field_accuracy_delta=field_delta,
    )
