import { useEffect, useMemo, useRef, useState } from 'react';
import type { RefObject } from 'react';
import type { JobRun } from '../api/generated/runs';
import type { Client } from '../api/generated/runs/client';
import type { Client as DatasetClient } from '../api/generated/dataset-import/client';
import { ResultsTab } from '../evaluation/results';
import { wakeOnReturn } from '../polling';
import { emptyRun, watchRun } from './run-data';
import type { RunSnapshot, RunWatcher } from './run-data';
import { CheckpointsTab, ModelTab, SettingsTab } from './detail-tabs';
import { memory } from './details';
import { formatValue, LossChart } from './loss-chart';
import { latest, metricPath } from './metrics';
import { OutputTab } from './output-tab';
import { RunControls } from './run-controls';
import { activity, attemptState, nextStep, progress, runKindName, runName, runPath, runsPath, stages, stateStatus, workerStatus } from './run-ui';
import type { Activity, RunTab, StageStatus } from './run-ui';
import { RunNotFound } from './runs';
import { Badge, LoadProblem, OutdatedNotice, Time } from './status';

const activityPage = 100;
const longText = 160;

/** Use the run's ID as this component's key, so another run never starts with this one's data. */
const tabNames: Record<RunTab, string> = {
  overview: 'Overview', settings: 'Settings', checkpoints: 'Checkpoints', model: 'Model', output: 'Output', results: 'Results',
};

export function RunPage({ client, datasetClient, runId, tab }: { client: Client; datasetClient: DatasetClient; runId: string; tab: RunTab }) {
  const [snapshot, setSnapshot] = useState(emptyRun);
  // Null follows the current attempt, so it moves to a new one after a retry.
  const [chosen, setChosen] = useState<string | null>(null);
  const polling = useRef<RunWatcher | null>(null);
  const heading = useRef<HTMLHeadingElement>(null);

  useEffect(() => {
    const current = watchRun(client, runId, setSnapshot);
    polling.current = current;
    const stopListening = wakeOnReturn(current);
    return () => {
      stopListening();
      current.stop();
    };
  }, [client, runId]);

  const { run, missing, problem, loadedAt } = snapshot;
  // Losing or finding the run replaces the whole page. If that removes what had focus, move it to the new heading.
  const wasMissing = useRef<boolean | null>(null);
  useEffect(() => {
    if (!run && !missing) return;
    const replaced = wasMissing.current !== null && wasMissing.current !== missing;
    wasMissing.current = missing;
    if (replaced && document.activeElement === document.body) heading.current?.focus({ preventScroll: true });
  }, [run, missing]);
  if (missing) return <RunNotFound message="This controller doesn’t have this run." heading={heading} />;
  if (!run || loadedAt === null) {
    return (
      <>
        <a className="back-link" href={runsPath}>← Runs</a>
        <div className="page-heading"><div><h1>Run</h1><p><code>{runId}</code></p></div></div>
        {problem ? <LoadProblem problem={problem} onRetry={() => polling.current?.wake()} />
          : <p className="list-status" role="status">Loading run…</p>}
      </>
    );
  }

  const earlier = snapshot.attempts.find(attempt => attempt.attempt_id === chosen && chosen !== run.attempt_id) ?? null;
  const attemptId = earlier?.attempt_id ?? run.attempt_id;
  const attempt = snapshot.attempts.find(item => item.attempt_id === attemptId);
  const tabs = runTabsFor[run.kind];
  if (tab === 'results' && run.kind !== 'eval') return <RunNotFound message="This run doesn’t have evaluation results." />;
  // Evaluations have no checkpoints or model, so links to those tabs don't open an empty page.
  if (run.kind === 'eval' && !(tabs as readonly RunTab[]).includes(tab)) return <RunNotFound message="This evaluation doesn’t have that page." />;
  return (
    <>
      <a className="back-link" href={runsPath}>← Runs</a>
      <RunHeader run={run} snapshot={snapshot} loadedAt={loadedAt} heading={heading} />
      <RunControls
        run={run} snapshot={snapshot} heading={heading}
        onCancel={shown => polling.current?.cancel(shown)}
        onRetry={(shown, start) => polling.current?.retry(shown, start)}
      />
      {earlier && (
        <p className="notice">
          Showing attempt {earlier.number}. The run is on attempt {run.attempt_number}.
          <button className="text-button" onClick={() => setChosen(null)}>Show the current attempt</button>
        </p>
      )}
      <div className="run-layout">
        <div className="run-side">
          <StageList snapshot={snapshot} run={run} attemptId={attemptId} number={earlier?.number ?? run.attempt_number} />
          <AttemptList snapshot={snapshot} run={run} attemptId={attemptId} onChoose={setChosen} />
        </div>
        <div className="run-main">
          <nav className="run-tabs" aria-label="Run details">
            {tabs.map(name => (
              <a key={name} href={runPath(runId, name)} aria-current={name === tab ? 'page' : undefined}>
                {name === 'model' && run.kind === 'cpu_test' ? 'Result' : tabNames[name]}
              </a>
            ))}
          </nav>
          {tab === 'overview' && (
            <>
              {run.kind === 'sft' && <Measurements snapshot={snapshot} attemptId={attemptId} />}
              <ActivityList key={earlier?.attempt_id ?? 'all'} snapshot={snapshot} run={run} earlier={earlier?.attempt_id ?? null} />
            </>
          )}
          {tab === 'settings' && (
            <SettingsTab run={run} snapshot={snapshot} attemptId={attemptId} number={earlier?.number ?? run.attempt_number} attempt={attempt} />
          )}
          {tab === 'checkpoints' && <CheckpointsTab run={run} snapshot={snapshot} />}
          {tab === 'model' && <ModelTab client={client} run={run} snapshot={snapshot} />}
          {tab === 'results' && (earlier
            ? <section className="panel detail-panel"><h2>Results</h2><p className="detail-note">This earlier attempt has no saved evaluation report.</p></section>
            : <ResultsTab client={datasetClient} runClient={client} run={run} />)}
          {tab === 'output' && (
            // Another attempt's output, or output from before the history was replaced, starts hidden.
            <OutputTab
              key={`${attemptId}:${snapshot.history}`} client={client} run={run}
              attemptId={attemptId} attempt={attempt} number={earlier?.number ?? run.attempt_number}
            />
          )}
        </div>
      </div>
    </>
  );
}

const runTabsFor = {
  sft: ['overview', 'settings', 'checkpoints', 'model', 'output'],
  cpu_test: ['overview', 'settings', 'model'],
  eval: ['overview', 'settings', 'results', 'output'],
} satisfies Record<JobRun['kind'], RunTab[]>;

/** The loss chart and latest values, along the path that led to the chosen attempt. */
function Measurements({ snapshot, attemptId }: { snapshot: RunSnapshot; attemptId: string }) {
  const { events, attempts, outdated } = snapshot;
  const path = useMemo(() => metricPath(events, attempts, attemptId), [events, attempts, attemptId]);
  const numbers = new Map(attempts.map(attempt => [attempt.attempt_id, attempt.number]));
  const values = latest(path.points);
  const shown = numbers.get(attemptId);
  const tiles: [string, string | null, number | null][] = [
    ['Training loss', values.loss && formatValue(values.loss.value), values.loss?.step ?? null],
    ['Evaluation loss', values.evalLoss && formatValue(values.evalLoss.value), values.evalLoss?.step ?? null],
    ['Learning rate', values.learningRate && formatValue(values.learningRate.value), values.learningRate?.step ?? null],
    ['Peak GPU memory', values.peakVramMib && memory(values.peakVramMib.value), values.peakVramMib?.step ?? null],
  ];
  return (
    <section className="panel measurements" aria-labelledby="measurements-heading">
      <div className="section-heading">
        <div>
          <h2 id="measurements-heading">Training</h2>
          <p>{shown === undefined ? 'Loading attempts…' : path.segments.length > 1
            ? `The steps that led to attempt ${shown}, including the earlier attempts it continued`
            : `Attempt ${shown}`}</p>
        </div>
      </div>
      {(outdated.events || outdated.attempts) && <p className="notice">These measurements may be out of date.</p>}
      {path.problem && <p className="notice">{path.problem}</p>}
      {path.points.length ? (
        <>
          <dl className="stat-tiles">
            {tiles.map(([name, value, step]) => (
              <div key={name}><dt>{name}</dt><dd>{value ?? '—'}</dd>{step !== null && <small>Step {step}</small>}</div>
            ))}
          </dl>
          <LossChart path={path} numbers={numbers} />
        </>
      ) : <p className="rows-empty">No measurements yet.</p>}
    </section>
  );
}

function RunHeader({ run, snapshot, loadedAt, heading }: {
  run: JobRun; snapshot: RunSnapshot; loadedAt: number; heading: RefObject<HTMLHeadingElement | null>;
}) {
  const { problem } = snapshot;
  const state = stateStatus(run.state, run.kind);
  const worker = workerStatus(run);
  const steps = progress(run, snapshot.events, snapshot.attempts);
  const next = nextStep(run);
  return (
    <>
      <div className="page-heading run-heading">
        <div><h1 ref={heading} tabIndex={-1}>{runName(run)}</h1><p><code>{run.run_id}</code></p></div>
      </div>
      {/* Screen readers hear changes to these, but not every step. */}
      <p className="visually-hidden" role="status">
        {state.label}. {worker && `${worker.label}. `}{problem && (problem.offline ? 'Can’t reach the controller.' : problem.message)}
      </p>
      {problem && <OutdatedNotice problem={problem} loadedAt={loadedAt} />}
      <dl className="panel run-summary">
        <div>
          <dt>{run.kind === 'cpu_test' ? 'Test' : runKindName(run.kind)}</dt>
          <dd><Badge {...state} /> <span>Attempt {run.attempt_number}{steps && ` · ${steps}`}{steps && snapshot.outdated.events && ' (may be out of date)'}</span></dd>
        </div>
        {worker && (
          <div>
            <dt>{problem ? 'Last known worker status' : 'Worker'}</dt>
            <dd>
              <span className={`run-worker tone-${worker.tone}`}><i aria-hidden="true" />{worker.label}</span>
              {worker.lastContact && <small>Last contact <Time at={worker.lastContact} /></small>}
            </dd>
          </div>
        )}
        <div>
          <dt>Last loaded</dt>
          <dd><Time at={loadedAt} /></dd>
        </div>
      </dl>
      {run.requested_worker_id && run.state === 'queued' && (
        <section className="panel run-outcome tone-neutral" aria-label="Remote reservation">
          <p>Reserved for <strong>{run.requested_worker_id}</strong>. This run waits until the operator installs its exact approval on the worker and controller and the worker confirms it. It will not start locally.</p>
          {[run.run_id, run.attempt_id, run.requested_worker_id].every(value => /^[A-Za-z0-9_-]{1,128}$/.test(value)) && (
            <>
              <p>From the controller, create a private <code>~/.modelforge-receipts</code> folder (mode <code>0700</code>), then run:</p>
              <p><code>modelforge worker grant-request --run-id {run.run_id} --attempt-id {run.attempt_id} --worker-id {run.requested_worker_id} --out "$HOME/.modelforge-receipts/{run.attempt_id}.json"</code></p>
            </>
          )}
        </section>
      )}
      {run.requested_worker_id && run.worker_active && run.worker?.health !== 'connected' && (
        <p className="notice">Waiting for the original SSH worker, {run.requested_worker_id}. Check its private network route, saved profile, host key and dedicated credential. The attempt stays reserved until the controller can verify what happened.</p>
      )}
      {run.requested_worker_id && run.state === 'finalizing' && (
        <p className="notice">Collecting and verifying files from {run.requested_worker_id}. Large transfers can take longer than training. The download is available only after verification.</p>
      )}
      {(run.error || next) && (
        <section className={`panel run-outcome tone-${state.tone}`} aria-label={`Why the run is ${state.label.toLowerCase()}`}>
          {run.error && <p>{run.error.message}</p>}
          {next && <p><strong>{next}</strong></p>}
        </section>
      )}
    </>
  );
}

const stageStatuses: Record<StageStatus, { icon: string; label: string }> = {
  complete: { icon: '✓', label: 'finished' },
  current: { icon: '◐', label: 'in progress' },
  stopped: { icon: '!', label: 'stopped here' },
  pending: { icon: '○', label: 'not finished' },
};

function StageList({ run, snapshot, attemptId, number }: {
  run: JobRun; snapshot: RunSnapshot; attemptId: string; number: number;
}) {
  return (
    <section className="panel side-panel" aria-labelledby="stages-heading">
      <h2 id="stages-heading">Stages <small>Attempt {number}</small></h2>
      <ol className="stages">
        {stages(run, snapshot.events, attemptId).map(stage => (
          <li key={stage.state} className={`stage-${stage.status}`} aria-current={stage.status === 'current' ? 'step' : undefined}>
            <span className="stage-icon" aria-hidden="true">{stageStatuses[stage.status].icon}</span>
            {stage.label}
            <span className="visually-hidden">, {stageStatuses[stage.status].label}</span>
            {stage.status === 'stopped' && <small aria-hidden="true">Stopped here</small>}
          </li>
        ))}
      </ol>
      {snapshot.outdated.events ? <p className="side-note">These stages may be out of date.</p>
        : !snapshot.eventsLoaded && <p className="side-note">Loading history…</p>}
    </section>
  );
}

function AttemptList({ run, snapshot, attemptId, onChoose }: {
  run: JobRun; snapshot: RunSnapshot; attemptId: string; onChoose: (attemptId: string | null) => void;
}) {
  const { attempts, attemptsLoaded, events, eventsLoaded, outdated } = snapshot;
  return (
    <section className="panel side-panel" aria-labelledby="attempts-heading">
      <h2 id="attempts-heading">Attempts</h2>
      <ul className="attempts">
        {[...attempts].reverse().map(attempt => {
          const current = attempt.attempt_id === run.attempt_id;
          const state = attemptState(run, events, attempt.attempt_id);
          return (
            <li key={attempt.attempt_id}>
              <button aria-pressed={attempt.attempt_id === attemptId} onClick={() => onChoose(current ? null : attempt.attempt_id)}>
                <span>Attempt {attempt.number}{current && ' (current)'}</span>
                <small>{state ? stateStatus(state, run.kind).label : eventsLoaded ? 'Unknown' : 'Loading…'}</small>
              </button>
            </li>
          );
        })}
      </ul>
      {outdated.attempts ? <p className="side-note">{outdated.attempts.message} This list may be out of date.</p>
        : !attempts.length && <p className="side-note">{attemptsLoaded ? 'No attempts found.' : 'Loading attempts…'}</p>}
    </section>
  );
}

function ActivityList({ run, snapshot, earlier }: { run: JobRun; snapshot: RunSnapshot; earlier: string | null }) {
  const [shown, setShown] = useState(activityPage);
  const { attempts, events, eventsLoaded, outdated } = snapshot;
  const items = activity(events, run.kind, earlier);
  const numbers = new Map(attempts.map(attempt => [attempt.attempt_id, attempt.number]));
  return (
    <section className="panel activity-panel" aria-labelledby="activity-heading">
      <div className="section-heading">
        <div>
          <h2 id="activity-heading">Activity</h2>
          <p>{earlier ? `Attempt ${numbers.get(earlier)}` : 'All attempts'}, newest first</p>
        </div>
      </div>
      {outdated.events && <p className="notice">{outdated.events.message} This list may be out of date.</p>}
      <ol className="activity" aria-label="Activity, newest first">
        {items.slice(0, shown).map(item => (
          <ActivityItem key={item.sequence} item={item} attempt={attempts.length > 1 ? numbers.get(item.attemptId) : undefined} />
        ))}
      </ol>
      {!items.length && eventsLoaded && <p className="rows-empty">No activity yet.</p>}
      {!eventsLoaded && !outdated.events && <p className="list-status" role="status">Loading activity…</p>}
      {items.length > shown && (
        <button className="button button-secondary load-more" onClick={() => setShown(shown + activityPage)}>
          Show older activity
        </button>
      )}
    </section>
  );
}

function ActivityItem({ item, attempt }: { item: Activity; attempt: number | undefined }) {
  return (
    <li className={`tone-${item.tone}`}>
      <i aria-hidden="true" />
      <div>
        {item.title.length > longText ? (
          <details>
            <summary>{item.title.slice(0, longText)}…</summary>
            <p>{item.title}</p>
          </details>
        ) : <p className="activity-title">{item.title}</p>}
        {item.details.map((detail, index) => <p key={index}>{detail}</p>)}
        <small><Time at={item.at} />{attempt !== undefined && ` · Attempt ${attempt}`}</small>
      </div>
    </li>
  );
}
