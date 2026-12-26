import { useEffect, useRef, useState } from 'react';
import type { RefObject } from 'react';
import type { JobRun } from '../api/generated/runs';
import type { Client } from '../api/generated/runs/client';
import { wakeOnReturn } from '../polling';
import type { Polling } from '../polling';
import { emptyRunList, watchRuns } from './run-data';
import { evaluatePath } from '../evaluation/evaluation-data';
import { experimentsPath, newExperimentPath } from '../experiments/experiment-data';
import { runKindName, runName, runPath, runsPath, startPath, stateStatus, workerStatus } from './run-ui';
import { Badge, LoadProblem, OutdatedNotice, Time } from './status';

export function Runs({ client }: { client: Client }) {
  const [list, setList] = useState(emptyRunList);
  const [wanted, setWanted] = useState(1);
  const pages = useRef(wanted);
  const polling = useRef<Polling | null>(null);

  useEffect(() => {
    const current = watchRuns(client, () => pages.current, setList);
    polling.current = current;
    const stopListening = wakeOnReturn(current);
    return () => {
      stopListening();
      current.stop();
    };
  }, [client]);

  const { runs, problem, loadedAt, more } = list;
  // A refresh that started before the click doesn't include the new page.
  const loadingMore = list.pages < wanted;
  return (
    <>
      <div className="page-heading">
        <div><h1>Runs</h1><p>Follow training and evaluation runs.</p></div>
        <div className="pending-actions">
          <a className="button button-secondary" href={evaluatePath}>Start an evaluation</a>
          <a className="button button-primary" href={startPath}>+ Start a run</a>
        </div>
      </div>
      <nav className="section-subnav" aria-label="Experiment and run shortcuts">
        <a href={experimentsPath}>Experiments</a>
        <a href={runsPath} aria-current="page">All runs</a>
        <a href={newExperimentPath}>+ Start an experiment</a>
      </nav>
      {runs === null || loadedAt === null ? (
        problem ? <LoadProblem problem={problem} onRetry={() => polling.current?.wake()} />
          : <p className="list-status" role="status">Loading runs…</p>
      ) : (
        <>
          <div role="status">{problem && <OutdatedNotice problem={problem} loadedAt={loadedAt} />}</div>
          {runs.length ? (
            <ul className="panel run-list" aria-label="Runs">
              {runs.map(run => <RunItem key={run.run_id} run={run} outdated={problem !== null} />)}
            </ul>
          ) : (
            <section className="panel empty-state">
              <div className="empty-icon" aria-hidden="true"><i /><i /><i /></div>
              <h2>No runs yet</h2>
              <p>Start a run to train a model on a saved dataset.</p>
            </section>
          )}
          {more && (
            <button className="button button-secondary load-more" disabled={loadingMore} onClick={() => {
              pages.current = wanted + 1;
              setWanted(wanted + 1);
              polling.current?.wake();
            }}>{loadingMore ? 'Loading…' : 'Load more runs'}</button>
          )}
        </>
      )}
    </>
  );
}

function RunItem({ run, outdated }: { run: JobRun; outdated: boolean }) {
  const worker = workerStatus(run);
  return (
    <li>
      <a href={runPath(run.run_id)}>
        <span className="run-identity">
          <strong>{runName(run)}</strong>
          <small>
            {runKindName(run.kind)} · Attempt {run.attempt_number} · <code>{run.run_id.slice(0, 8)}</code>
          </small>
        </span>
        <span className="run-statuses">
          <Badge {...stateStatus(run.state, run.kind)} />
          {worker?.tone === 'warning' && (
            <span className="run-worker">{outdated && 'Last known: '}{worker.label}</span>
          )}
        </span>
        <span className="run-updated">Updated <Time at={run.updated_at} /></span>
      </a>
    </li>
  );
}

export function RunNotFound({ message, heading }: { message: string; heading?: RefObject<HTMLHeadingElement | null> }) {
  return (
    <>
      <a className="back-link" href={runsPath}>← Runs</a>
      <section className="panel empty-state">
        <h1 ref={heading} tabIndex={-1}>Not found</h1>
        <p>{message}</p>
        <a className="button button-secondary" href={runsPath}>View all runs</a>
      </section>
    </>
  );
}
