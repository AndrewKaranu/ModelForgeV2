import { useEffect, useState } from 'react';
import { listDatasets } from '../api/generated/dataset-import';
import type { DatasetListItem } from '../api/generated/dataset-import';
import type { Client as DatasetClient } from '../api/generated/dataset-import/client';
import { listExperiments } from '../api/generated/runs';
import type { ExperimentSummary } from '../api/generated/runs';
import type { Client as RunClient } from '../api/generated/runs/client';
import { dataPath, importPath, versionPath } from '../data/dataset-ui';
import { experimentPath, experimentsPath, modeName, newExperimentPath, phaseStatus } from '../experiments/experiment-data';
import { firstRunPath } from '../onboarding/first-run';
import { Badge, Time } from '../runs/status';
import { CodeDiffDrawer } from '../scripts/code-diff-drawer';
import { computePath } from '../settings/compute-data';
import { modelsPath } from '../models/models-page';

export const studioPath = '#/studio';

export function StudioHome({
  client,
  runClient,
  controller,
}: {
  client: DatasetClient;
  runClient: RunClient;
  controller: 'checking' | 'connected' | 'unavailable';
}) {
  const [datasets, setDatasets] = useState<DatasetListItem[]>([]);
  const [experiments, setExperiments] = useState<ExperimentSummary[]>([]);

  useEffect(() => {
    const abort = new AbortController();
    void listDatasets({ client, signal: abort.signal, query: { offset: 0, limit: 5 } }).then(res => {
      if (!abort.signal.aborted && res.data?.datasets) setDatasets(res.data.datasets);
    }, () => {});
    void listExperiments({ client: runClient, signal: abort.signal, query: { offset: 0, limit: 5 } }).then(res => {
      if (!abort.signal.aborted && res.data?.experiments) setExperiments(res.data.experiments);
    }, () => {});
    return () => abort.abort();
  }, [client, runClient]);

  return (
    <>
      <section className="studio-hero" aria-labelledby="studio-heading">
        <div>
          <h1 id="studio-heading">ModelForge Studio</h1>
          <p>
            Local-first, glass-box model specialization. Profile datasets with Data Doctor, inspect supervised loss
            masks, run paired exact-base experiments, and verify promotion verdicts before shipping weights.
          </p>
        </div>
        <div className="studio-actions">
          <a className="button button-primary" href={newExperimentPath}>+ Start an experiment</a>
          <a className="button button-secondary" href={importPath}>+ Import dataset</a>
          <a className="button button-secondary" href={firstRunPath}>First-run checklist</a>
        </div>
      </section>

      {controller === 'unavailable' && (
        <p className="error-banner" role="alert">
          Local controller is offline. Start it with <code>uv run --locked modelforge start</code> to load datasets and experiments.
        </p>
      )}

      <section className="studio-grid" aria-label="Workflow quickstarts">
        <a className="studio-card" href={importPath}>
          <span className="studio-card-kicker">Step 1 · Data</span>
          <h2>Import &amp; Data Doctor</h2>
          <p>Bring JSONL, CSV, Hugging Face, or Kaggle datasets. Check token truncation, class balance, and leakage-safe splits.</p>
        </a>
        <a className="studio-card" href={newExperimentPath}>
          <span className="studio-card-kicker">Step 2 · Specialize</span>
          <h2>Run Paired Experiment</h2>
          <p>Inspect supervised token masks, establish an exact-base floor, train an adapter, and verify an Audit Scorecard.</p>
        </a>
        <a className="studio-card" href={modelsPath}>
          <span className="studio-card-kicker">Step 3 · Verify &amp; Ship</span>
          <h2>Models &amp; Exports</h2>
          <p>Compare replies in the Prompt Playground, run blind reviews, and package adapters or local GGUF/Ollama exports.</p>
        </a>
        <a className="studio-card" href={computePath}>
          <span className="studio-card-kicker">Infrastructure</span>
          <h2>Compute &amp; Agents</h2>
          <p>Inspect local GPU readiness, manage enrolled SSH workers, and verify runtime lockfiles.</p>
        </a>
      </section>

      <div className="studio-columns">
        <section className="panel detail-panel" aria-labelledby="studio-recent-exp">
          <div className="section-heading">
            <h2 id="studio-recent-exp">Recent experiments</h2>
            <a className="dataset-link" href={experimentsPath}>All experiments →</a>
          </div>
          {experiments.length ? (
            <ul className="run-list" style={{ marginTop: 12 }}>
              {experiments.map(item => (
                <li key={item.revision_id}>
                  <a href={experimentPath(item.revision_id)}>
                    <span className="run-identity">
                      <strong>Experiment <code>{item.experiment_id.slice(0, 8)}</code></strong>
                      <small>Rev {item.number} · {modeName(item.mode)}</small>
                    </span>
                    <span className="run-statuses"><Badge {...phaseStatus(item.phase)} /></span>
                    <span className="run-updated"><Time at={item.created_at} /></span>
                  </a>
                </li>
              ))}
            </ul>
          ) : (
            <p className="detail-note" style={{ marginTop: 12 }}>No experiments yet. Start one once you have saved training and held-out datasets.</p>
          )}
        </section>

        <section className="panel detail-panel" aria-labelledby="studio-recent-data">
          <div className="section-heading">
            <h2 id="studio-recent-data">Recent datasets</h2>
            <a className="dataset-link" href={dataPath}>All datasets →</a>
          </div>
          {datasets.length ? (
            <ul className="dataset-list" style={{ marginTop: 12 }}>
              {datasets.map(ds => (
                <li key={ds.dataset_id}>
                  <a href={versionPath({ dataset_id: ds.dataset_id, version_id: ds.latest_version_id })}>
                    <span className="file-icon" aria-hidden="true">{'{ }'}</span>
                    <span className="dataset-identity">
                      <strong>{ds.name}</strong>
                      <small><code>{ds.latest_version_id.slice(0, 10)}</code></small>
                    </span>
                    <span className="dataset-link">Open →</span>
                  </a>
                </li>
              ))}
            </ul>
          ) : (
            <p className="detail-note" style={{ marginTop: 12 }}>No datasets saved yet. Import a JSONL, CSV, Hugging Face, or Kaggle source.</p>
          )}
        </section>
      </div>
      <CodeDiffDrawer runClient={runClient} />
    </>
  );
}
