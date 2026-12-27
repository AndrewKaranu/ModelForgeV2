import { useEffect, useState } from 'react';
import { listSyntheticJobs, synthesizeFailureBatch } from '../api/generated/runs';
import type { ComparableEval, FailureDiagnostic, SyntheticJobReport } from '../api/generated/runs';
import type { Client as RunClient } from '../api/generated/runs/client';
import { versionPath } from '../data/dataset-ui';
import { newExperimentPath } from '../experiments/experiment-data';
import { problemFrom, request } from '../runs/run-data';
import { Badge, Time } from '../runs/status';

type RecipeMode = 'general_chat' | 'document_rag' | 'code_specialist' | 'structured_tool_use' | 'reasoning_cot';
type SynthBackend = 'local_simulator' | 'openrouter' | 'openai_compatible';

const recipeLabels: Record<RecipeMode, string> = {
  general_chat: 'General chat & instruction',
  document_rag: 'Document / RAG grounded Q&A',
  code_specialist: 'Code specialist & helpers',
  structured_tool_use: 'Structured JSON / tool use',
  reasoning_cot: 'Reasoning & chain-of-thought',
};

export function FailureSynthesisPanel({
  runClient,
  baseRunId,
  tunedRunId,
  changes,
}: {
  runClient: RunClient;
  baseRunId: string;
  tunedRunId: string;
  changes: ComparableEval['rows'];
}) {
  const failureRows = changes.filter(row => row.change === 'regressed' || row.change === 'still_wrong');
  const defaultMode: RecipeMode = failureRows.some(row => row.kind === 'json' || row.kind === 'tool_call')
    ? 'structured_tool_use'
    : 'general_chat';

  const [jobs, setJobs] = useState<SyntheticJobReport[]>([]);
  const [recipeMode, setRecipeMode] = useState<RecipeMode>(defaultMode);
  const [backend, setBackend] = useState<SynthBackend>('local_simulator');
  const [modelId, setModelId] = useState('local/simulator');
  const [targetCount, setTargetCount] = useState(6);
  const [maxSpendUsd, setMaxSpendUsd] = useState(1.0);
  const [confirmExternal, setConfirmExternal] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    const controller = new AbortController();
    void request(
      controller.signal,
      'Saved synthetic factory jobs could not be loaded.',
      signal => listSyntheticJobs({ client: runClient, signal }),
    ).then(
      data => {
        if (!controller.signal.aborted) {
          setJobs(
            data.jobs.filter(
              job =>
                (job.source_base_run_id === baseRunId && job.source_tuned_run_id === tunedRunId)
                || (!job.source_base_run_id && !job.source_tuned_run_id),
            ),
          );
        }
      },
      () => {},
    );
    return () => controller.abort();
  }, [runClient, baseRunId, tunedRunId]);

  async function runSynthesis() {
    if (busy) return;
    setBusy(true);
    setError('');
    try {
      const diagnostics: FailureDiagnostic[] = failureRows.slice(0, 25).map(row => ({
        row_id: row.row_id,
        kind: row.kind,
        change: row.change,
        expected_pattern: '',
        failure_note: `${row.change} on ${row.kind} case ${row.row_id}`,
      }));
      const created = await request(
        AbortSignal.timeout(60000),
        'Failure-driven synthesis failed.',
        signal => synthesizeFailureBatch({
          client: runClient,
          signal,
          body: {
            recipe_mode: recipeMode,
            backend,
            model_id: modelId.trim() || 'local/simulator',
            max_spend_usd: maxSpendUsd,
            target_count: targetCount,
            confirm_external_send: backend === 'local_simulator' ? false : confirmExternal,
            base_run_id: baseRunId,
            tuned_run_id: tunedRunId,
            failures: diagnostics,
          },
        }),
      );
      setJobs(prev => [created, ...prev]);
    } catch (err) {
      setError(problemFrom(err, 'Failure-driven synthesis failed.').message);
    } finally {
      setBusy(false);
    }
  }

  const latest = jobs[0] ?? null;

  return (
    <section
      className="panel detail-panel evaluation-panel"
      aria-labelledby="failure-synthesis-heading"
      data-testid="failure-synthesis-panel"
    >
      <div className="section-heading">
        <div>
          <h2 id="failure-synthesis-heading">Failure-driven synthetic data factory</h2>
          <p>
            Turn {failureRows.length} regressed or still-wrong case{failureRows.length === 1 ? '' : 's'} into
            targeted training rows. Every candidate is screened against this held-out test suite before publishing
            an immutable Dataset v2 (zero test leakage).
          </p>
        </div>
        <Badge label="Zero-leakage quarantine active" tone="good" />
      </div>

      <div className="doctor-controls" style={{ marginTop: 12 }}>
        <label>
          Recipe mode
          <select
            value={recipeMode}
            onChange={event => setRecipeMode(event.target.value as RecipeMode)}
            data-testid="synth-recipe-select"
          >
            {(Object.keys(recipeLabels) as RecipeMode[]).map(mode => (
              <option key={mode} value={mode}>{recipeLabels[mode]}</option>
            ))}
          </select>
        </label>
        <label>
          Generator backend
          <select
            value={backend}
            onChange={event => {
              const next = event.target.value as SynthBackend;
              setBackend(next);
              if (next === 'local_simulator') setModelId('local/simulator');
              else if (next === 'openrouter') setModelId('anthropic/claude-sonnet-4');
              else setModelId('local/openai-compatible');
            }}
          >
            <option value="local_simulator">Local deterministic simulator (offline)</option>
            <option value="openrouter">OpenRouter teacher model (opt-in)</option>
            <option value="openai_compatible">Local OpenAI-compatible server</option>
          </select>
        </label>
        <label>
          Model ID
          <input value={modelId} onChange={event => setModelId(event.target.value)} />
        </label>
        <label>
          Target rows
          <input
            type="number"
            min={1}
            max={200}
            value={targetCount}
            onChange={event => setTargetCount(Math.max(1, Math.min(200, Number(event.target.value) || 1)))}
          />
        </label>
        <label>
          Max spend (USD)
          <input
            type="number"
            min={0}
            step={0.25}
            value={maxSpendUsd}
            onChange={event => setMaxSpendUsd(Math.max(0, Number(event.target.value) || 0))}
          />
        </label>
        <button
          type="button"
          className="button button-primary"
          disabled={busy || (backend !== 'local_simulator' && !confirmExternal)}
          onClick={() => void runSynthesis()}
          data-testid="synth-failures-btn"
        >
          {busy ? 'Synthesizing & screening…' : 'Synthesize targeted data for these failures'}
        </button>
      </div>

      {backend !== 'local_simulator' && (
        <label className="exclusion" style={{ marginTop: 10 }}>
          <input
            type="checkbox"
            checked={confirmExternal}
            onChange={event => setConfirmExternal(event.target.checked)}
          />
          I confirm sending summarized failure notes (never raw test rows) to the selected external teacher endpoint.
        </label>
      )}

      {error && <p role="alert" style={{ marginTop: 10 }}>{error}</p>}

      {latest && (
        <div className="notice" style={{ marginTop: 14 }} data-testid="synth-latest-result">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
            <div>
              <strong>Published immutable Dataset v2: </strong>
              <code>{latest.published_dataset_id}</code> / <code>{latest.published_version_id}</code>
              {' · '}<Time at={latest.created_at} />
            </div>
            <Badge label={`${latest.accepted_synthetic_rows} rows accepted`} tone="good" />
          </div>
          <p className="detail-note" style={{ marginTop: 6 }}>{latest.summary}</p>
          <dl className="summary-metrics" style={{ marginTop: 8 }}>
            <div><dt>Generated</dt><dd>{latest.generated_candidates}</dd></div>
            <div><dt>Accepted</dt><dd>{latest.accepted_synthetic_rows}</dd></div>
            <div><dt>Quarantined (leakage)</dt><dd>{latest.quarantined_leakage_rows}</dd></div>
            <div><dt>Quarantined (dup)</dt><dd>{latest.quarantined_duplicate_rows}</dd></div>
            <div><dt>Est. spend</dt><dd>${latest.estimated_spend_usd.toFixed(4)}</dd></div>
          </dl>
          <div style={{ display: 'flex', gap: 12, marginTop: 12, flexWrap: 'wrap' }}>
            <a
              className="button button-secondary"
              href={versionPath({ dataset_id: latest.published_dataset_id, version_id: latest.published_version_id })}
              data-testid="synth-view-dataset-link"
            >
              Inspect published dataset →
            </a>
            <a
              className="button button-primary"
              href={newExperimentPath}
              data-testid="synth-launch-revision-link"
            >
              Launch Experiment Revision 2 →
            </a>
          </div>
        </div>
      )}
    </section>
  );
}
