import { useEffect, useRef, useState } from 'react';
import { listExperiments } from '../api/generated/runs';
import type { ExperimentSummary } from '../api/generated/runs';
import type { Client } from '../api/generated/runs/client';
import { startPolling, wakeOnReturn } from '../polling';
import type { Polling } from '../polling';
import { idleDelay, loadAll, problemFrom, request } from '../runs/run-data';
import type { Problem } from '../runs/run-data';
import { evaluatePath } from '../evaluation/evaluation-data';
import { runsPath, startPath } from '../runs/run-ui';
import { Badge, LoadProblem, OutdatedNotice, Time } from '../runs/status';
import { experimentPath, experimentsPath, modeName, newExperimentPath, phaseStatus } from './experiment-data';

type List = { experiments: ExperimentSummary[] | null; loadedAt: number | null; problem: Problem | null };

export function Experiments({ client }: { client: Client }) {
  const [list, setList] = useState<List>({ experiments: null, loadedAt: null, problem: null });
  const polling = useRef<Polling | null>(null);

  useEffect(() => {
    const current = startPolling(async signal => {
      try {
        const experiments = await loadAll(async offset => {
          const page = await request(signal, 'Experiments could not be loaded.', signal => listExperiments({ client, signal, query: { offset } }));
          return { items: page.experiments, next_offset: page.next_offset };
        }, item => item.revision_id);
        if (!signal.aborted) setList({ experiments, loadedAt: Date.now(), problem: null });
      } catch (error) {
        if (!signal.aborted) setList(previous => ({ ...previous, problem: problemFrom(error, 'Experiments could not be loaded.') }));
      }
    }, () => idleDelay);
    polling.current = current;
    const stopListening = wakeOnReturn(current);
    return () => {
      stopListening();
      current.stop();
    };
  }, [client]);

  const { experiments, loadedAt, problem } = list;
  return (
    <>
      <div className="page-heading">
        <div><h1>Experiments</h1><p>Compare a base model and its trained adapter on the same held-out suites.</p></div>
        <a className="button button-primary" href={newExperimentPath}>+ Start an experiment</a>
      </div>
      <nav className="section-subnav" aria-label="Experiment and run shortcuts">
        <a href={experimentsPath} aria-current="page">Experiments</a>
        <a href={runsPath}>All runs</a>
        <a href={startPath}>+ Start a run</a>
        <a href={evaluatePath}>+ Start an evaluation</a>
      </nav>
      {experiments === null || loadedAt === null ? (
        problem ? <LoadProblem problem={problem} onRetry={() => polling.current?.wake()} />
          : <p className="list-status" role="status">Loading experiments…</p>
      ) : (
        <>
          <div role="status">{problem && <OutdatedNotice problem={problem} loadedAt={loadedAt} />}</div>
          {experiments.length ? (
            <ul className="panel run-list" aria-label="Experiments">
              {experiments.map(item => (
                <li key={item.revision_id}>
                  <a href={experimentPath(item.revision_id)}>
                    <span className="run-identity">
                      <strong>Experiment <code>{item.experiment_id.slice(0, 8)}</code></strong>
                      <small>Revision {item.number} · {modeName(item.mode)}</small>
                    </span>
                    <span className="run-statuses"><Badge {...phaseStatus(item.phase)} /></span>
                    <span className="run-updated">Created <Time at={item.created_at} /></span>
                  </a>
                </li>
              ))}
            </ul>
          ) : (
            <section className="panel empty-state">
              <h2>No experiments yet</h2>
              <p>Start one to train an adapter and compare it with the base model.</p>
            </section>
          )}
        </>
      )}
    </>
  );
}

export function ExperimentNotFound() {
  return (
    <>
      <a className="back-link" href={experimentsPath}>← Experiments</a>
      <section className="panel empty-state">
        <h1>Not found</h1>
        <p>This experiment page doesn’t exist.</p>
        <a className="button button-secondary" href={experimentsPath}>View experiments</a>
      </section>
    </>
  );
}
