import { useEffect, useState } from 'react';
import { listRubricJudgments, runRubricJudge } from '../api/generated/runs';
import type { RubricJudgeReport } from '../api/generated/runs';
import type { Client as RunClient } from '../api/generated/runs/client';
import { problemFrom, request } from '../runs/run-data';
import { Badge, Time } from '../runs/status';

const defaultRubric =
  'Compare Response A and Response B against the prompt and expected reference answer. '
  + 'Prefer factual accuracy, exact format/schema compliance, and conciseness over verbosity. '
  + 'Reply with JSON: {"winner": "A" | "B" | "TIE" | "NEITHER", "reason": "brief justification"}.';

const calibrationBadge: Record<RubricJudgeReport['calibration']['tier'], { label: string; tone: 'good' | 'warning' | 'bad' | 'neutral' }> = {
  strong: { label: 'Strong human calibration', tone: 'good' },
  moderate: { label: 'Moderate calibration', tone: 'warning' },
  weak: { label: 'Weak calibration', tone: 'bad' },
  uncalibrated: { label: 'Needs blind votes', tone: 'neutral' },
};

export function RubricJudgePanel({
  runClient,
  baseRunId,
  tunedRunId,
}: {
  runClient: RunClient;
  baseRunId: string;
  tunedRunId: string;
}) {
  const [reports, setReports] = useState<RubricJudgeReport[]>([]);
  const [backend, setBackend] = useState<'local_heuristic' | 'openrouter' | 'openai_compatible'>('local_heuristic');
  const [judgeModel, setJudgeModel] = useState('local-deterministic-rubric-v1');
  const [rubricText, setRubricText] = useState(defaultRubric);
  const [confirmExternal, setConfirmExternal] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    const controller = new AbortController();
    void request(
      controller.signal,
      'Saved rubric judgments could not be loaded.',
      signal => listRubricJudgments({
        client: runClient,
        signal,
        path: { base_run_id: baseRunId, tuned_run_id: tunedRunId },
      }),
    ).then(
      data => { if (!controller.signal.aborted) setReports(data.reports); },
      () => {},
    );
    return () => controller.abort();
  }, [runClient, baseRunId, tunedRunId]);

  async function runJudge() {
    if (busy) return;
    setBusy(true);
    setError('');
    try {
      const created = await request(
        AbortSignal.timeout(60000),
        'Rubric judge failed.',
        signal => runRubricJudge({
          client: runClient,
          signal,
          body: {
            base_run_id: baseRunId,
            tuned_run_id: tunedRunId,
            backend,
            judge_model: judgeModel.trim() || 'local-deterministic-rubric-v1',
            rubric_text: rubricText.trim() || defaultRubric,
            confirm_external_send: backend === 'local_heuristic' ? false : confirmExternal,
          },
        }),
      );
      setReports(prev => [created, ...prev]);
    } catch (err) {
      setError(problemFrom(err, 'Rubric judge failed.').message);
    } finally {
      setBusy(false);
    }
  }

  const latest = reports[0] ?? null;

  return (
    <section className="panel detail-panel evaluation-panel" aria-labelledby="rubric-judge-heading" data-testid="rubric-judge-panel">
      <div className="section-heading">
        <div>
          <h2 id="rubric-judge-heading">Calibrated position-swapped rubric judge</h2>
          <p>Judges every pair in both orders (A/B and B/A), flags position bias as inconclusive, and calibrates against your Blind Review votes.</p>
        </div>
      </div>

      <div className="doctor-controls" style={{ marginTop: 12 }}>
        <label>
          Judge backend
          <select
            value={backend}
            onChange={event => {
              const next = event.target.value as 'local_heuristic' | 'openrouter' | 'openai_compatible';
              setBackend(next);
              if (next === 'local_heuristic') setJudgeModel('local-deterministic-rubric-v1');
              else if (next === 'openrouter') setJudgeModel('anthropic/claude-sonnet-4');
              else setJudgeModel('local-judge');
            }}
          >
            <option value="local_heuristic">Local deterministic rubric (offline)</option>
            <option value="openrouter">OpenRouter LLM judge (opt-in)</option>
            <option value="openai_compatible">Local OpenAI-compatible server</option>
          </select>
        </label>
        <label>
          Model ID
          <input value={judgeModel} onChange={event => setJudgeModel(event.target.value)} />
        </label>
        <button
          type="button"
          className="button button-primary"
          disabled={busy || (backend !== 'local_heuristic' && !confirmExternal)}
          onClick={() => void runJudge()}
        >
          {busy ? 'Judging both orders…' : 'Run position-swapped judge'}
        </button>
      </div>

      {backend !== 'local_heuristic' && (
        <label className="exclusion" style={{ marginTop: 10 }}>
          <input type="checkbox" checked={confirmExternal} onChange={event => setConfirmExternal(event.target.checked)} />
          I confirm sending this comparison’s prompts and replies to the configured judge endpoint.
        </label>
      )}

      <details className="audit-drawer" style={{ marginTop: 10 }}>
        <summary>
          <span>Edit rubric prompt</span>
          <small>Pinned by SHA-256 on each run</small>
        </summary>
        <div className="audit-drawer-body">
          <textarea
            rows={3}
            style={{ width: '100%', fontFamily: 'inherit', padding: 8, borderRadius: 6, border: '1px solid var(--line)' }}
            value={rubricText}
            onChange={event => setRubricText(event.target.value)}
          />
        </div>
      </details>

      {error && <p className="error-banner" role="alert">{error}</p>}

      {latest && (
        <div style={{ marginTop: 16 }} data-testid="rubric-judge-report">
          <div className="verdict-header">
            <h3>Latest judge report · <code>{latest.judge_model}</code></h3>
            <Badge {...calibrationBadge[latest.calibration.tier]} />
          </div>
          <p className="detail-note" style={{ marginTop: 4 }}>
            Ran <Time at={latest.created_at} /> · {latest.calibration.note}
          </p>
          <dl className="doctor-kpis" style={{ marginTop: 10 }}>
            <div className="doctor-kpi">
              <dt>Tuned vs. Base wins</dt>
              <dd>{latest.tuned_wins} vs. {latest.base_wins}</dd>
              <small>{latest.ties} ties · {latest.neither} neither · {latest.inconclusive} biased/inconclusive</small>
            </div>
            <div className="doctor-kpi">
              <dt>Position consistency</dt>
              <dd>{(latest.position_consistency_rate * 100).toFixed(1)}%</dd>
              <small>{latest.consistent_cases} / {latest.total_cases} order-invariant</small>
            </div>
            <div className="doctor-kpi">
              <dt>Human agreement</dt>
              <dd>
                {latest.calibration.agreement_rate != null
                  ? `${(latest.calibration.agreement_rate * 100).toFixed(1)}%`
                  : '—'}
              </dd>
              <small>
                {latest.calibration.cohen_kappa != null
                  ? `Cohen’s κ = ${latest.calibration.cohen_kappa.toFixed(2)} (${latest.calibration.overlap_cases} votes)`
                  : 'Vote in Blind Review to calibrate'}
              </small>
            </div>
          </dl>
        </div>
      )}
    </section>
  );
}
