import { useEffect, useState } from 'react';
import { getComparisonMetrics } from '../api/generated/runs';
import type { ComparisonAdvancedMetrics } from '../api/generated/runs';
import type { Client as RunClient } from '../api/generated/runs/client';
import { request } from '../runs/run-data';

function pct(value: number) {
  return `${(value * 100).toFixed(1)}%`;
}

function deltaPct(delta: number | null | undefined) {
  if (delta == null) return '—';
  const sign = delta >= 0 ? '+' : '';
  return `${sign}${(delta * 100).toFixed(1)} pts`;
}

export function AdvancedMetricsPanel({
  runClient,
  baseRunId,
  tunedRunId,
}: {
  runClient: RunClient;
  baseRunId: string;
  tunedRunId: string;
}) {
  const [metrics, setMetrics] = useState<ComparisonAdvancedMetrics | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    void request(
      controller.signal,
      'Expanded evaluation metrics could not be loaded.',
      signal => getComparisonMetrics({
        client: runClient,
        signal,
        path: { base_run_id: baseRunId, tuned_run_id: tunedRunId },
      }),
    ).then(
      data => { if (!controller.signal.aborted) setMetrics(data); },
      () => {},
    );
    return () => controller.abort();
  }, [runClient, baseRunId, tunedRunId]);

  if (!metrics || (!metrics.classification_applicable && !metrics.structured_applicable)) {
    return null;
  }

  return (
    <section className="panel detail-panel evaluation-panel" aria-labelledby="advanced-metrics-heading" data-testid="advanced-metrics">
      <div className="section-heading">
        <div>
          <h2 id="advanced-metrics-heading">Expanded scoring breakdown</h2>
          <p>Classification Macro-F1, confusion matrices, and field-level JSON accuracy computed deterministically.</p>
        </div>
      </div>

      {metrics.classification_applicable && metrics.base_classification && metrics.tuned_classification && (
        <div style={{ marginTop: 14 }}>
          <h3>Classification metrics (Macro-F1 &amp; per-class)</h3>
          <dl className="doctor-kpis" style={{ marginTop: 10 }}>
            <div className="doctor-kpi">
              <dt>Macro-F1</dt>
              <dd>{pct(metrics.base_classification.macro_f1)} → {pct(metrics.tuned_classification.macro_f1)}</dd>
              <small>Δ {deltaPct(metrics.macro_f1_delta)}</small>
            </div>
            <div className="doctor-kpi">
              <dt>Weighted-F1</dt>
              <dd>{pct(metrics.base_classification.weighted_f1)} → {pct(metrics.tuned_classification.weighted_f1)}</dd>
              <small>{metrics.tuned_classification.evaluated_cases} classified cases</small>
            </div>
            <div className="doctor-kpi">
              <dt>Unmatched predictions</dt>
              <dd>{metrics.base_classification.unmatched_predictions} → {metrics.tuned_classification.unmatched_predictions}</dd>
              <small>Replies outside known label set</small>
            </div>
          </dl>

          <div className="table-scroll" style={{ marginTop: 12 }}>
            <table className="diff-table">
              <thead>
                <tr>
                  <th scope="col">Class</th>
                  <th scope="col">Support</th>
                  <th scope="col">Base F1</th>
                  <th scope="col">Tuned Precision</th>
                  <th scope="col">Tuned Recall</th>
                  <th scope="col">Tuned F1</th>
                </tr>
              </thead>
              <tbody>
                {metrics.tuned_classification.per_class.map(cls => {
                  const baseCls = metrics.base_classification?.per_class.find(item => item.label === cls.label);
                  return (
                    <tr key={cls.label}>
                      <th scope="row"><code>{cls.label}</code></th>
                      <td>{cls.support}</td>
                      <td>{baseCls ? pct(baseCls.f1) : '—'}</td>
                      <td>{pct(cls.precision)}</td>
                      <td>{pct(cls.recall)}</td>
                      <td><strong>{pct(cls.f1)}</strong></td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <details className="audit-drawer" style={{ marginTop: 12 }}>
            <summary>
              <span>Tuned model confusion matrix</span>
              <small>{metrics.tuned_classification.confusion_matrix.labels.length} classes</small>
            </summary>
            <div className="audit-drawer-body table-scroll">
              <table className="diff-table">
                <thead>
                  <tr>
                    <th scope="col">True \ Predicted</th>
                    {metrics.tuned_classification.confusion_matrix.predicted_labels.map(label => (
                      <th key={label} scope="col"><code>{label}</code></th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {metrics.tuned_classification.confusion_matrix.labels.map((label, rIdx) => (
                    <tr key={label}>
                      <th scope="row"><code>{label}</code></th>
                      {metrics.tuned_classification!.confusion_matrix.counts[rIdx].map((count, cIdx) => (
                        <td key={cIdx} className={rIdx === cIdx && count > 0 ? 'diff-row-fixed' : undefined}>
                          {count}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </details>
        </div>
      )}

      {metrics.structured_applicable && metrics.base_structured && metrics.tuned_structured && (
        <div style={{ marginTop: 18 }}>
          <h3>Structured JSON field accuracy</h3>
          <dl className="doctor-kpis" style={{ marginTop: 10 }}>
            <div className="doctor-kpi">
              <dt>Overall field accuracy</dt>
              <dd>{pct(metrics.base_structured.overall_field_accuracy)} → {pct(metrics.tuned_structured.overall_field_accuracy)}</dd>
              <small>Δ {deltaPct(metrics.overall_field_accuracy_delta)}</small>
            </div>
            <div className="doctor-kpi">
              <dt>JSON parse rate</dt>
              <dd>{pct(metrics.base_structured.schema_valid_rate)} → {pct(metrics.tuned_structured.schema_valid_rate)}</dd>
              <small>{metrics.tuned_structured.parsed_json_cases} / {metrics.tuned_structured.total_json_cases} parsed</small>
            </div>
          </dl>

          {metrics.tuned_structured.fields.length > 0 && (
            <div className="table-scroll" style={{ marginTop: 12 }}>
              <table className="diff-table">
                <thead>
                  <tr>
                    <th scope="col">Field</th>
                    <th scope="col">Base accuracy</th>
                    <th scope="col">Tuned accuracy</th>
                    <th scope="col">Tuned matched</th>
                  </tr>
                </thead>
                <tbody>
                  {metrics.tuned_structured.fields.map(field => {
                    const baseField = metrics.base_structured?.fields.find(f => f.field === field.field);
                    return (
                      <tr key={field.field}>
                        <th scope="row"><code>{field.field}</code></th>
                        <td>{baseField ? pct(baseField.accuracy) : '—'}</td>
                        <td><strong>{pct(field.accuracy)}</strong></td>
                        <td>{field.correct} / {field.total}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </section>
  );
}
