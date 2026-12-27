import { useEffect, useState } from 'react';
import { listTabularBaselines, runTabularBaseline } from '../api/generated/runs';
import type { ExperimentView, TabularBaselineReport } from '../api/generated/runs';
import type { Client as RunClient } from '../api/generated/runs/client';
import { problemFrom, request } from '../runs/run-data';
import { Badge, Time } from '../runs/status';

type Preset = 'tfidf_logreg' | 'tfidf_linearsvc' | 'tfidf_gbm';

export function TabularBaselinePanel({
  runClient,
  view,
}: {
  runClient: RunClient;
  view: ExperimentView;
}) {
  const [baselines, setBaselines] = useState<TabularBaselineReport[]>([]);
  const [preset, setPreset] = useState<Preset>('tfidf_logreg');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    const controller = new AbortController();
    void request(
      controller.signal,
      'Could not load classical ML baselines.',
      signal => listTabularBaselines({
        client: runClient,
        signal,
        query: { experiment_revision_id: view.revision_id },
      }),
    ).then(
      data => { if (!controller.signal.aborted) setBaselines(data.baselines); },
      () => {},
    );
    return () => controller.abort();
  }, [runClient, view.revision_id]);

  async function launch() {
    if (busy) return;
    setBusy(true);
    setError('');
    try {
      const created = await request(
        AbortSignal.timeout(60000),
        'Classical ML baseline failed.',
        signal => runTabularBaseline({
          client: runClient,
          signal,
          body: {
            experiment_revision_id: view.revision_id,
            train_dataset: view.inputs.training.train_dataset,
            test_suite: view.inputs.suites[0],
            preset,
          },
        }),
      );
      setBaselines(prev => [created, ...prev]);
    } catch (err) {
      setError(problemFrom(err, 'Classical ML baseline failed.').message);
    } finally {
      setBusy(false);
    }
  }

  const latest = baselines[0] ?? null;

  return (
    <section className="panel detail-panel" aria-labelledby="tabular-baseline-heading" data-testid="tabular-baseline-panel">
      <div className="section-heading">
        <div>
          <h2 id="tabular-baseline-heading">Classical ML / Tabular Baseline (CPU)</h2>
          <p>Benchmark a fast CPU-only classifier on the exact same pinned train and held-out splits before committing GPU budget.</p>
        </div>
      </div>

      <div className="doctor-controls" style={{ marginTop: 12 }}>
        <label>
          Model preset
          <select value={preset} onChange={event => setPreset(event.target.value as Preset)}>
            <option value="tfidf_logreg">TF-IDF + Logistic Regression</option>
            <option value="tfidf_linearsvc">TF-IDF + LinearSVC</option>
            <option value="tfidf_gbm">TF-IDF + Gradient Boosted Trees (LightGBM)</option>
          </select>
        </label>
        <button type="button" className="button button-secondary" disabled={busy} onClick={() => void launch()}>
          {busy ? 'Training baseline…' : 'Run Classical ML baseline'}
        </button>
      </div>

      {error && <p className="error-banner" role="alert">{error}</p>}

      {latest && (
        <div style={{ marginTop: 14 }} data-testid="tabular-baseline-result">
          <div className="verdict-header">
            <h3>Latest CPU baseline · <code>{latest.preset}</code></h3>
            <Badge label={latest.backend_used === 'sklearn' ? 'scikit-learn' : 'built-in TF-IDF'} tone="good" />
          </div>
          <p className="detail-note">
            Ran <Time at={latest.created_at} /> in {latest.duration_ms} ms · Artifact <code>{latest.artifact_sha256.slice(0, 12)}</code>
          </p>
          <dl className="doctor-kpis" style={{ marginTop: 10 }}>
            <div className="doctor-kpi">
              <dt>Held-out accuracy</dt>
              <dd>{(latest.accuracy * 100).toFixed(1)}%</dd>
              <small>{latest.test_correct} / {latest.test_total} exact matches</small>
            </div>
            <div className="doctor-kpi">
              <dt>Macro-F1</dt>
              <dd>{(latest.macro_f1 * 100).toFixed(1)}%</dd>
              <small>Weighted-F1 {(latest.weighted_f1 * 100).toFixed(1)}%</small>
            </div>
            <div className="doctor-kpi">
              <dt>Training rows</dt>
              <dd>{latest.train_rows}</dd>
              <small>Strictly disjoint from test</small>
            </div>
          </dl>
        </div>
      )}
    </section>
  );
}
