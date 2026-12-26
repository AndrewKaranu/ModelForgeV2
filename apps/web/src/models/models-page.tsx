import { useEffect, useState } from 'react';
import { listRuns } from '../api/generated/runs';
import type { JobRun } from '../api/generated/runs';
import type { Client as RunClient } from '../api/generated/runs/client';
import { evaluatePath } from '../evaluation/evaluation-data';
import { playgroundPath } from '../evaluation/prompt-playground';
import { loadAll, problemFrom, request } from '../runs/run-data';
import { runName, runPath, startPath } from '../runs/run-ui';
import { Badge, Time } from '../runs/status';

export const modelsPath = '#/models';

export function ModelsPage({ client }: { client: RunClient }) {
  const [adapters, setAdapters] = useState<JobRun[] | null>(null);
  const [error, setError] = useState('');

  useEffect(() => {
    const controller = new AbortController();
    void loadAll(async offset => {
      const page = await request(
        controller.signal,
        'Trained models could not be loaded.',
        signal => listRuns({ client, signal, query: { offset } }),
      );
      return { items: page.runs, next_offset: page.next_offset };
    }, run => run.run_id).then(
      runs => {
        if (!controller.signal.aborted) {
          setAdapters(runs.filter(run => run.kind === 'sft' && run.state === 'succeeded'));
        }
      },
      err => {
        if (!controller.signal.aborted) setError(problemFrom(err, 'Trained models could not be loaded.').message);
      },
    );
    return () => controller.abort();
  }, [client]);

  return (
    <>
      <div className="page-heading">
        <div>
          <h1>Models</h1>
          <p>Inspect verified adapters, test side-by-side replies in the playground, and package local exports.</p>
        </div>
        <div className="studio-actions">
          <a className="button button-secondary" href={playgroundPath}>Compare a prompt</a>
          <a className="button button-secondary" href={evaluatePath}>Start an evaluation</a>
          <a className="button button-primary" href={startPath}>+ Train adapter</a>
        </div>
      </div>

      {error && <p className="panel inline-error" role="alert">{error}</p>}
      {adapters === null && !error && <p className="list-status" role="status">Loading trained models…</p>}

      {adapters && (adapters.length ? (
        <div className="model-cards">
          {adapters.map(run => {
            const recipe = run.request?.kind === 'sft' ? run.request.sft.recipe.recipe_id : 'Adapter';
            return (
              <article key={run.run_id} className="panel model-card">
                <div className="section-heading">
                  <h2>{runName(run)}</h2>
                  <Badge label="Verified" tone="good" />
                </div>
                <p className="detail-note">
                  Recipe <code>{recipe}</code> · Run <code>{run.run_id.slice(0, 8)}</code> · Updated <Time at={run.updated_at} />
                </p>
                <div className="model-card-actions">
                  <a className="button button-primary" href={runPath(run.run_id, 'model')}>Export &amp; deployment</a>
                  <a className="button button-secondary" href={`${playgroundPath}?adapter=${encodeURIComponent(run.run_id)}`}>Compare prompt</a>
                  <a className="button button-secondary" href={`${evaluatePath}?adapter=${encodeURIComponent(run.run_id)}`}>Evaluate</a>
                </div>
              </article>
            );
          })}
        </div>
      ) : (
        <section className="panel empty-state">
          <h2>No trained models yet</h2>
          <p>Run an experiment or standalone training run to build a verified adapter ready for evaluation and export.</p>
          <a className="button button-primary" href={startPath}>+ Start a run</a>
        </section>
      ))}
    </>
  );
}
