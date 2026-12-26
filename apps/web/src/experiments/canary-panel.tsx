import { useEffect, useState } from 'react';
import {
  getCanaryStatus,
  importCanaryReport,
  listCanaryRecords,
  setExperimentCanaryPreference,
} from '../api/generated/runs';
import type { CanaryDiagnosticRecord, CanaryStatus } from '../api/generated/runs';
import type { Client as RunClient } from '../api/generated/runs/client';
import { problemFrom, request } from '../runs/run-data';
import { Badge, Time } from '../runs/status';

const taskLabels: Record<string, string> = {
  arc_challenge: 'ARC-Challenge (32-case frozen slice)',
  ifeval: 'IFEval (32-prompt frozen slice)',
};

export function CanaryPanel({
  runClient,
  revisionId,
  adapterRunId,
}: {
  runClient: RunClient;
  revisionId: string;
  adapterRunId: string | null;
}) {
  const [status, setStatus] = useState<CanaryStatus | null>(null);
  const [records, setRecords] = useState<CanaryDiagnosticRecord[]>([]);
  const [enabled, setEnabled] = useState(false);
  const [jsonInput, setJsonInput] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    const controller = new AbortController();
    void Promise.all([
      request(controller.signal, 'Canary status unavailable.', signal => getCanaryStatus({ client: runClient, signal })),
      request(
        controller.signal,
        'Canary records unavailable.',
        signal => listCanaryRecords({
          client: runClient,
          signal,
          query: { revision_id: revisionId, adapter_run_id: adapterRunId ?? undefined },
        }),
      ),
    ]).then(([st, list]) => {
      if (controller.signal.aborted) return;
      setStatus(st);
      setRecords(list.records);
      if (list.preference_enabled != null) setEnabled(list.preference_enabled);
    }, () => {});
    return () => controller.abort();
  }, [runClient, revisionId, adapterRunId]);

  async function toggleCanary(next: boolean) {
    setEnabled(next);
    try {
      await request(
        AbortSignal.timeout(10000),
        'Could not save canary toggle.',
        signal => setExperimentCanaryPreference({
          client: runClient,
          signal,
          body: { revision_id: revisionId, enabled: next },
        }),
      );
    } catch {
      setEnabled(!next);
    }
  }

  async function attachReport() {
    if (busy || !jsonInput.trim()) return;
    setBusy(true);
    setError('');
    try {
      const parsed = JSON.parse(jsonInput);
      const saved = await request(
        AbortSignal.timeout(15000),
        'Canary report could not be attached.',
        signal => importCanaryReport({
          client: runClient,
          signal,
          body: {
            revision_id: revisionId,
            adapter_run_id: adapterRunId ?? null,
            report: parsed,
          },
        }),
      );
      setRecords(prev => [saved, ...prev]);
      setJsonInput('');
    } catch (err) {
      setError(err instanceof SyntaxError ? 'Paste valid JSON from benchmark_canary.' : problemFrom(err, 'Canary report rejected.').message);
    } finally {
      setBusy(false);
    }
  }

  const latest = records[0] ?? null;

  return (
    <section className="panel detail-panel" aria-labelledby="canary-heading" data-testid="canary-panel">
      <div className="section-heading">
        <div>
          <h2 id="canary-heading">Public regression canary (ARC-Challenge + IFEval)</h2>
          <p>Diagnostic regression check on frozen 32-case slices. Not a leaderboard score or substitute for domain suites.</p>
        </div>
        {latest ? (
          <Badge label={latest.any_regression ? 'Regression flagged' : 'No regression'} tone={latest.any_regression ? 'warning' : 'good'} />
        ) : (
          <Badge label={status?.configured ? 'Ready locally' : 'Optional diagnostic'} tone="neutral" />
        )}
      </div>

      <label className="exclusion" style={{ marginTop: 12 }}>
        <input type="checkbox" checked={enabled} onChange={event => void toggleCanary(event.target.checked)} />
        Track general regression canary (ARC-Challenge + IFEval) for this experiment revision
      </label>

      {latest && (
        <div style={{ marginTop: 14 }} data-testid="canary-report">
          <p className="detail-note">{latest.diagnostic_notice} · Attached <Time at={latest.created_at} /></p>
          <div className="doctor-bars" style={{ marginTop: 10 }}>
            {latest.tasks.map(task => {
              const sign = task.delta >= 0 ? '+' : '';
              return (
                <div key={task.task} className="doctor-bar-row" style={{ gridTemplateColumns: '220px minmax(0, 1fr) 140px' }}>
                  <span className="doctor-bar-label">{taskLabels[task.task] ?? task.task}</span>
                  <div className="doctor-bar-track">
                    <div
                      className={`doctor-bar-fill${task.regressed ? ' over-limit' : ''}`}
                      style={{ width: `${Math.round(task.tuned_score * 100)}%` }}
                    />
                  </div>
                  <span className="doctor-bar-count">
                    {(task.base_score * 100).toFixed(1)}% → {(task.tuned_score * 100).toFixed(1)}% ({sign}{(task.delta * 100).toFixed(1)})
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      )}

      <details className="audit-drawer" style={{ marginTop: 12 }}>
        <summary>
          <span>Run CLI canary or attach diagnostic report JSON</span>
          <small>{status?.protocol ?? 'modelforge-public-diagnostic-v1'}</small>
        </summary>
        <div className="audit-drawer-body">
          {status && (
            <>
              <p className="detail-note">{status.notice}</p>
              <pre className="compute-command" style={{ marginTop: 8 }}><code>{status.cli_command}</code></pre>
            </>
          )}
          <div style={{ marginTop: 10, display: 'grid', gap: 8 }}>
            <textarea
              rows={3}
              placeholder='Paste benchmark_canary JSON report here to attach to this revision…'
              style={{ width: '100%', fontFamily: 'ui-monospace, monospace', fontSize: 12, padding: 8, borderRadius: 6, border: '1px solid var(--line)' }}
              value={jsonInput}
              onChange={event => setJsonInput(event.target.value)}
            />
            <div>
              <button type="button" className="button button-secondary" disabled={busy || !jsonInput.trim()} onClick={() => void attachReport()}>
                {busy ? 'Validating report…' : 'Attach canary report'}
              </button>
            </div>
            {error && <p className="error-banner" role="alert">{error}</p>}
          </div>
        </div>
      </details>
    </section>
  );
}
