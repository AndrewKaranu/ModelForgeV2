import { useEffect, useState } from 'react';
import { listApoRuns, runApoOptimization } from '../api/generated/runs';
import type { ApoRunReport, ExperimentView } from '../api/generated/runs';
import type { Client as RunClient } from '../api/generated/runs/client';
import { problemFrom, request } from '../runs/run-data';
import { Badge, Time } from '../runs/status';

const strategyBadge: Record<ApoRunReport['recommendation'], { label: string; tone: 'good' | 'warning' | 'neutral' }> = {
  use_apo_prompt: { label: 'APO prompt wins', tone: 'good' },
  use_fine_tuned_adapter: { label: 'Fine-tuning wins', tone: 'good' },
  retain_untuned_base: { label: 'Retain untuned base', tone: 'warning' },
};

export function ApoPanel({
  runClient,
  view,
}: {
  runClient: RunClient;
  view: ExperimentView;
}) {
  const [runs, setRuns] = useState<ApoRunReport[]>([]);
  const [backend, setBackend] = useState<'local_simulator' | 'openrouter' | 'openai_compatible'>('local_simulator');
  const [targetModel, setTargetModel] = useState('local-prompt-eval-sim');
  const [maxRounds, setMaxRounds] = useState(3);
  const [confirmExternal, setConfirmExternal] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    const controller = new AbortController();
    void request(
      controller.signal,
      'Saved APO runs could not be loaded.',
      signal => listApoRuns({
        client: runClient,
        signal,
        query: { experiment_revision_id: view.revision_id },
      }),
    ).then(
      data => { if (!controller.signal.aborted) setRuns(data.runs); },
      () => {},
    );
    return () => controller.abort();
  }, [runClient, view.revision_id]);

  async function startApo() {
    if (busy) return;
    setBusy(true);
    setError('');
    const valDataset = view.inputs.training.validation_dataset ?? view.inputs.training.train_dataset;
    const testSuite = view.inputs.suites[0];
    try {
      const created = await request(
        AbortSignal.timeout(60000),
        'Automated prompt optimization failed.',
        signal => runApoOptimization({
          client: runClient,
          signal,
          body: {
            experiment_revision_id: view.revision_id,
            validation_dataset: valDataset,
            test_suite: testSuite,
            backend,
            target_model: targetModel.trim() || 'local-prompt-eval-sim',
            max_rounds: maxRounds,
            confirm_external_send: backend === 'local_simulator' ? false : confirmExternal,
          },
        }),
      );
      setRuns(prev => [created, ...prev]);
    } catch (err) {
      setError(problemFrom(err, 'Automated prompt optimization failed.').message);
    } finally {
      setBusy(false);
    }
  }

  const latest = runs[0] ?? null;

  return (
    <section className="panel detail-panel" aria-labelledby="apo-heading" data-testid="apo-panel">
      <div className="section-heading">
        <div>
          <h2 id="apo-heading">Automated Prompt Optimization (APO)</h2>
          <p>Optimize a system prompt on validation data only, then compare Untuned Base vs. APO vs. Fine-Tuned Adapter on the held-out suite.</p>
        </div>
      </div>

      <div className="doctor-controls" style={{ marginTop: 12 }}>
        <label>
          APO target
          <select
            value={backend}
            onChange={event => {
              const next = event.target.value as 'local_simulator' | 'openrouter' | 'openai_compatible';
              setBackend(next);
              setTargetModel(next === 'local_simulator' ? 'local-prompt-eval-sim' : next === 'openrouter' ? 'meta-llama/llama-3.2-1b-instruct' : 'local-model');
            }}
          >
            <option value="local_simulator">Local deterministic simulator (offline dry-run)</option>
            <option value="openrouter">OpenRouter model (opt-in)</option>
            <option value="openai_compatible">Local OpenAI-compatible server</option>
          </select>
        </label>
        <label>
          Rounds
          <select value={maxRounds} onChange={event => setMaxRounds(Number(event.target.value))}>
            {[1, 2, 3, 4, 5].map(n => <option key={n} value={n}>{n} rounds</option>)}
          </select>
        </label>
        <button
          type="button"
          className="button button-secondary"
          disabled={busy || (backend !== 'local_simulator' && !confirmExternal)}
          onClick={() => void startApo()}
        >
          {busy ? 'Optimizing prompt…' : 'Run APO comparison'}
        </button>
      </div>

      {backend !== 'local_simulator' && (
        <label className="exclusion" style={{ marginTop: 10 }}>
          <input type="checkbox" checked={confirmExternal} onChange={event => setConfirmExternal(event.target.checked)} />
          I confirm sending validation and held-out prompts to the selected external model endpoint.
        </label>
      )}

      {error && <p className="error-banner" role="alert">{error}</p>}

      {latest && (
        <div style={{ marginTop: 16 }} data-testid="apo-result">
          <div className="verdict-header">
            <h3>Strategy comparison · <code>{latest.apo_id}</code></h3>
            <Badge {...strategyBadge[latest.recommendation]} />
          </div>
          <p style={{ marginTop: 4 }}>{latest.recommendation_summary}</p>
          <p className="detail-note">Ran <Time at={latest.created_at} /> · Best round #{latest.best_round}</p>

          <div className="table-scroll" style={{ marginTop: 10 }}>
            <table className="diff-table">
              <thead>
                <tr>
                  <th scope="col">Strategy</th>
                  <th scope="col">Held-out correct</th>
                  <th scope="col">Accuracy</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <th scope="row">Untuned base prompt</th>
                  <td>{latest.test_base_correct} / {latest.test_total}</td>
                  <td>{latest.test_total ? `${((latest.test_base_correct / latest.test_total) * 100).toFixed(1)}%` : '—'}</td>
                </tr>
                <tr className={latest.test_apo_correct > latest.test_base_correct ? 'diff-row-fixed' : undefined}>
                  <th scope="row">Prompt-optimized (APO)</th>
                  <td><strong>{latest.test_apo_correct} / {latest.test_total}</strong></td>
                  <td>{latest.test_total ? `${((latest.test_apo_correct / latest.test_total) * 100).toFixed(1)}%` : '—'}</td>
                </tr>
                {latest.tuned_adapter_correct != null && (
                  <tr>
                    <th scope="row">Fine-tuned adapter</th>
                    <td><strong>{latest.tuned_adapter_correct} / {latest.test_total}</strong></td>
                    <td>{latest.test_total ? `${((latest.tuned_adapter_correct / latest.test_total) * 100).toFixed(1)}%` : '—'}</td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>

          <details className="audit-drawer" style={{ marginTop: 10 }}>
            <summary>
              <span>Winning system prompt &amp; round trajectory</span>
              <small>{latest.rounds.length} rounds · {latest.best_prompt_sha256.slice(0, 10)}</small>
            </summary>
            <div className="audit-drawer-body">
              <pre className="compute-command"><code>{latest.best_system_prompt}</code></pre>
              <ul className="doctor-warnings" style={{ marginTop: 10 }}>
                {latest.rounds.map(r => (
                  <li key={r.round_number} className="doctor-warning severity-info">
                    <strong>Round {r.round_number} · Val {(r.val_accuracy * 100).toFixed(1)}% ({r.val_correct}/{r.val_total})</strong>
                    <span>{r.rationale}</span>
                  </li>
                ))}
              </ul>
            </div>
          </details>
        </div>
      )}
    </section>
  );
}
