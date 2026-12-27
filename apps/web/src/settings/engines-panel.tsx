import { useEffect, useState } from 'react';
import { listRuntimes, recommendRuntime } from '../api/generated/runs';
import type { EngineRecommendation, RuntimeCatalogResponse } from '../api/generated/runs';
import type { Client } from '../api/generated/runs/client';
import { request } from '../runs/run-data';
import { Badge } from '../runs/status';

type MethodChoice = 'sft' | 'dpo' | 'orpo' | 'grpo' | 'classical_ml';

export function EnginesPanel({ client }: { client: Client }) {
  const [catalog, setCatalog] = useState<RuntimeCatalogResponse | null>(null);
  const [method, setMethod] = useState<MethodChoice>('sft');
  const [requireDense, setRequireDense] = useState(false);
  const [rec, setRec] = useState<EngineRecommendation | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    void request(
      controller.signal,
      'Could not load training engines.',
      signal => listRuntimes({ client, signal }),
    ).then(
      data => { if (!controller.signal.aborted) setCatalog(data); },
      () => {},
    );
    return () => controller.abort();
  }, [client]);

  useEffect(() => {
    const controller = new AbortController();
    void request(
      controller.signal,
      'Could not compute engine recommendation.',
      signal => recommendRuntime({
        client,
        signal,
        query: {
          method,
          require_dense_export: requireDense,
          has_gpu: method !== 'classical_ml',
          dataset_rows: 500,
          num_gpus: 1,
        },
      }),
    ).then(
      data => { if (!controller.signal.aborted) setRec(data); },
      () => {},
    );
    return () => controller.abort();
  }, [client, method, requireDense]);

  return (
    <section className="panel" aria-labelledby="engines-heading" data-testid="engines-panel" style={{ marginTop: 18 }}>
      <div className="section-heading">
        <div>
          <h2 id="engines-heading">Pluggable Training Engines &amp; Recipes</h2>
          <p>
            ModelForge supports multiple isolated runtimes behind a single worker protocol.
            {catalog ? <> Host platform: <code>{catalog.platform}</code>.</> : null}
          </p>
        </div>
      </div>

      <div className="doctor-controls" style={{ marginTop: 12 }}>
        <label>
          Goal method
          <select value={method} onChange={event => setMethod(event.target.value as MethodChoice)}>
            <option value="sft">Supervised Fine-Tuning (SFT)</option>
            <option value="dpo">Direct Preference Optimization (DPO)</option>
            <option value="orpo">Odds Ratio Preference Optimization (ORPO)</option>
            <option value="grpo">Verifiable RL (GRPO)</option>
            <option value="classical_ml">Classical ML / Tabular Baseline (CPU)</option>
          </select>
        </label>
        <label className="exclusion" style={{ alignSelf: 'end', marginBottom: 4 }}>
          <input type="checkbox" checked={requireDense} onChange={event => setRequireDense(event.target.checked)} />
          Require direct Merged / GGUF / Ollama export
        </label>
      </div>

      {rec && (
        <div className="notice" style={{ marginTop: 10 }} data-testid="engine-recommendation">
          <strong>Recommended engine: <code>{rec.engine_id}</code></strong> ({rec.method}) — {rec.rationale}
        </div>
      )}

      {catalog && (
        <ul className="compute-list" style={{ marginTop: 14 }} data-testid="engines-list">
          {catalog.engines.map(eng => (
            <li key={eng.manifest.engine_id} data-engine={eng.manifest.engine_id}>
              <div className="compute-row">
                <strong>{eng.manifest.display_name}</strong>
                <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                  <Badge
                    label={eng.usable ? 'Ready' : eng.installed ? 'Installed (other OS)' : 'Not installed'}
                    tone={eng.usable ? 'good' : eng.installed ? 'warning' : 'neutral'}
                  />
                  <Badge label={eng.manifest.requires_gpu ? 'GPU' : 'CPU'} tone="neutral" />
                </div>
              </div>
              <p>{eng.manifest.description}</p>
              <small className="muted">
                Methods: <code>{eng.manifest.supported_methods.join(', ')}</code> · Exports:{' '}
                <code>{eng.manifest.supported_export_targets.join(', ')}</code> · Recipes: {eng.recipe_count}
              </small>
              <p className="detail-note" style={{ marginTop: 4 }}>{eng.detail}</p>
              {!eng.usable && (
                <pre className="compute-command"><code>{eng.manifest.install_hint}</code></pre>
              )}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
