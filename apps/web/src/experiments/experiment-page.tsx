import { PairedResultsTable } from '../evaluation/paired-results-table';
import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import type { ReactNode } from 'react';
import type { DatasetListItem } from '../api/generated/dataset-import';
import type { Client as DatasetClient } from '../api/generated/dataset-import/client';
import {
  approveExperimentStage, cancelExperiment, compareExperiment, compareExperimentRevisions, getExperiment, getRun, listExperiments, listRunAttempts,
  listRunCheckpoints, listRunEvents, retryExperimentRun,
} from '../api/generated/runs';
import type { DatasetVersionRef, ExperimentAudit, ExperimentRevisionsComparison, ExperimentView, SuiteComparison } from '../api/generated/runs';
import type { Client as RunClient } from '../api/generated/runs/client';
import { AuditDrawer } from '../components/audit-drawer';
import { comparePath, datasetsForEvaluation } from '../evaluation/evaluation-data';
import { ApoPanel } from './apo-panel';
import { AuditScorecard } from './audit-scorecard';
import { CanaryPanel } from './canary-panel';
import { RevisionMatrix } from './revision-matrix';
import { TabularBaselinePanel } from './tabular-baseline-panel';
import { startPolling, wakeOnReturn } from '../polling';
import type { Polling } from '../polling';
import { AdapterDownload } from '../runs/adapter-download';
import { RequestFailed, idleDelay, liveDelay, loadAll, problemFrom, request } from '../runs/run-data';
import type { Problem } from '../runs/run-data';
import { runPath } from '../runs/run-ui';
import { Badge, LoadProblem, OutdatedNotice, Time } from '../runs/status';
import {
  agrees, approveLabel, canCancel, cancelEffectKey, downloadableRun, experimentPath, experimentsPath, isActive, modeName,
  nextAction, offersRetry, phaseStatus, plannedStart, progress, retryBody, retryStale, revisePath, stageNames, stepStatus,
  suiteKey, timeline,
} from './experiment-data';
import type { RetryPlan, Stage } from './experiment-data';

type Snapshot = { view: ExperimentView | null; loadedAt: number | null; problem: Problem | null; missing: boolean };
/** The comparisons load after the experiment, on their own. A failure here never hides a newer experiment view. */
type Compared = { suites: SuiteComparison[] | null; audit: ExperimentAudit | null; problem: Problem | null };
type Action = { busy: string | null; message: { tone: 'error' | 'notice'; text: string } | null };
/** The retry that's open: loading the run's details, or ready to confirm exactly what was loaded. */
type Retry = { runId: string; plan: RetryPlan | null };

const notFound = 'experiment_not_found';
/** Answers that prove a control changed nothing. Others, such as a storage error, can arrive after a change was saved. */
const unchanged = new Set([
  'experiment_not_found', 'experiment_changed', 'experiment_cancelled', 'experiment_active', 'revision_superseded',
  'attempt_changed', 'run_changed', 'run_not_interrupted', 'run_not_found', 'checkpoint_not_found', 'invalid_request',
  'ledger_outdated', 'training_unavailable',
]);
const pageSize = 100;

export function ExperimentPage({ client, runClient, revisionId }: { client: DatasetClient; runClient: RunClient; revisionId: string }) {
  const [snapshot, setSnapshot] = useState<Snapshot>({ view: null, loadedAt: null, problem: null, missing: false });
  const [compared, setCompared] = useState<Compared>({ suites: null, audit: null, problem: null });
  const [revisions, setRevisions] = useState<ExperimentRevisionsComparison | null>(null);
  const [names, setNames] = useState<DatasetListItem[]>([]);
  const [latest, setLatest] = useState<string | null>(null);
  const [action, setAction] = useState<Action>({ busy: null, message: null });
  /** What a cancel would do when its confirmation opened. It closes if that changes. */
  const [cancelOpened, setCancelOpened] = useState<string | null>(null);
  const [retry, setRetry] = useState<Retry | null>(null);
  /** Why a confirmation closed by itself. Shown without taking focus. */
  const [closedNote, setClosedNote] = useState('');
  const polling = useRef<Polling | null>(null);
  const viewRef = useRef<ExperimentView | null>(null);
  const retryRef = useRef<Retry | null>(null);
  retryRef.current = retry;
  /**
   * Increases when a control starts and when its answer is shown. A refresh that started before
   * either is from before the change, so its answer is dropped instead of replacing the newer view.
   */
  const generation = useRef(0);
  const heading = useRef<HTMLHeadingElement>(null);
  const alert = useRef<HTMLDivElement>(null);
  const cancelButton = useRef<HTMLButtonElement>(null);
  const retryButtons = useRef(new Map<string, HTMLButtonElement>());

  useEffect(() => {
    const refresh = async (signal: AbortSignal) => {
      const started = generation.current;
      const current = () => !signal.aborted && started === generation.current;
      let view: ExperimentView;
      try {
        view = await request(signal, 'This experiment could not be loaded.',
          signal => getExperiment({ client: runClient, signal, path: { revision_id: revisionId } }));
        if (!current()) return;
        viewRef.current = view;
        setSnapshot({ view, loadedAt: Date.now(), problem: null, missing: false });
      } catch (error) {
        if (!current()) return;
        const missing = error instanceof RequestFailed && error.code === notFound;
        setSnapshot(previous => ({ ...previous, problem: problemFrom(error, 'This experiment could not be loaded.'), missing }));
        return;
      }
      const hasTunedSuccess = view.steps.some(step => step.stage === 'tuned' && step.state === 'succeeded');
      try {
        const answer = await request(signal, 'The comparisons could not be loaded.',
          signal => compareExperiment({ client: runClient, signal, path: { revision_id: revisionId } }));
        if (answer.revision_id !== revisionId || !Array.isArray(answer.suites)) {
          throw new RequestFailed({ offline: false, message: 'The comparisons could not be loaded.' });
        }
        if (current()) setCompared({ suites: hasTunedSuccess ? answer.suites : null, audit: answer.audit ?? null, problem: null });
      } catch (error) {
        if (current() && hasTunedSuccess) {
          setCompared(previous => ({ ...previous, problem: problemFrom(error, 'The comparisons could not be loaded.') }));
        }
      }
      if (view.number > 1 || view.superseded) {
        try {
          const matrix = await request(signal, 'Experiment revisions could not be loaded.',
            signal => compareExperimentRevisions({ client: runClient, signal, path: { revision_id: revisionId } }));
          if (current()) setRevisions(matrix);
        } catch {
          // Non-fatal: the main experiment view stays available.
        }
      }
      // An open retry confirmation is about one attempt and event. Check the run itself, not just the experiment.
      const open = retryRef.current;
      if (open?.plan && current()) {
        try {
          const run = await request(signal, 'The run could not be loaded.', signal => getRun({ client: runClient, signal, path: { run_id: open.runId } }));
          if (current() && retryStale(open.plan, run)) closeRetry(open.runId, 'The run changed, so the retry confirmation was closed and nothing was sent. Open it again to see the run as it is now.');
        } catch {
          // The next refresh checks again. The controller refuses a stale retry anyway.
        }
      }
    };
    const current = startPolling(refresh, () => (viewRef.current && !isActive(viewRef.current) ? idleDelay : liveDelay));
    polling.current = current;
    const stopListening = wakeOnReturn(current);
    return () => {
      stopListening();
      current.stop();
    };
  }, [runClient, revisionId]);

  useEffect(() => {
    const controller = new AbortController();
    datasetsForEvaluation(client, controller.signal).then(found => { if (!controller.signal.aborted) setNames(found); }, () => {});
    return () => controller.abort();
  }, [client]);

  const { view, loadedAt, problem } = snapshot;
  const superseded = view?.superseded ?? false;
  const experimentId = view?.experiment_id;
  useEffect(() => {
    if (!superseded || !experimentId) return;
    const controller = new AbortController();
    const { signal } = controller;
    loadAll(async offset => {
      const page = await request(signal, 'Experiments could not be loaded.', signal => listExperiments({ client: runClient, signal, query: { offset } }));
      return { items: page.experiments, next_offset: page.next_offset };
    }, item => item.revision_id).then(found => {
      if (!signal.aborted) setLatest(found.find(item => item.experiment_id === experimentId)?.revision_id ?? null);
    }, () => {});
    return () => controller.abort();
  }, [runClient, superseded, experimentId]);

  useEffect(() => {
    if (action.message) alert.current?.focus();
  }, [action.message]);

  // A confirmation is about the experiment as it was when it opened. Once that changes, it closes.
  const cancelKey = view ? cancelEffectKey(view) : null;
  useEffect(() => {
    if (cancelOpened !== null && cancelKey !== null && cancelKey !== cancelOpened) {
      setCancelOpened(null);
      setClosedNote('The experiment changed, so the cancel confirmation was closed and nothing was sent. Check what it would do now before cancelling.');
    }
  }, [cancelKey, cancelOpened]);
  const retryOffered = retry && view ? offersRetry(view, retry.runId) : true;
  useEffect(() => {
    if (retry && !retryOffered) closeRetry(retry.runId, 'The experiment changed, so the retry confirmation was closed and nothing was sent.');
  }, [retry, retryOffered]);

  function closeRetry(runId: string, note: string) {
    setRetry(current => (current?.runId === runId ? null : current));
    setClosedNote(note);
  }

  /** Each control is safe to repeat, so after any failure the page reloads and shows what's true now. */
  async function run(name: string, send: (signal: AbortSignal) => Promise<ExperimentView>) {
    if (action.busy) return;
    setAction({ busy: name, message: null });
    setClosedNote('');
    generation.current += 1;
    try {
      const updated = await send(AbortSignal.timeout(15000));
      generation.current += 1;
      viewRef.current = updated;
      setSnapshot(current => ({ ...current, view: updated, loadedAt: Date.now(), problem: null }));
      setAction({ busy: null, message: null });
    } catch (error) {
      generation.current += 1;
      const failure = problemFrom(error, 'The controller’s answer couldn’t be read.');
      const refused = error instanceof RequestFailed && (error.refused || (error.code !== null && unchanged.has(error.code)));
      setAction({
        busy: null,
        message: { tone: 'error', text: refused
          ? `${failure.message} Nothing was changed. The page has been refreshed.`
          : `${failure.message} It may still have been applied. The page has been refreshed, so check before trying again.` },
      });
    } finally {
      setCancelOpened(null);
      setRetry(null);
      polling.current?.wake();
    }
  }

  const approve = (stage: Stage) => run(`approve-${stage}`, signal => request(signal, 'The stage could not be approved.',
    signal => approveExperimentStage({ client: runClient, signal, path: { revision_id: revisionId }, body: { stage } })));
  const cancel = () => run('cancel', signal => request(signal, 'The experiment could not be cancelled.',
    signal => cancelExperiment({ client: runClient, signal, path: { revision_id: revisionId } })));

  /**
   * Load the run, its last event, and where a new attempt would start, then show exactly that for
   * confirmation. Nothing is sent until the user confirms, and only what was shown is sent then.
   */
  async function openRetry(runId: string) {
    if (action.busy) return;
    if (retry) {
      if (retry.runId === runId && retry.plan) setRetry(null);
      return;
    }
    setRetry({ runId, plan: null });
    setClosedNote('');
    setAction(current => ({ ...current, message: null }));
    try {
      const signal = AbortSignal.timeout(15000);
      const path = { run_id: runId };
      const current = await request(signal, 'The run could not be loaded.', signal => getRun({ client: runClient, signal, path }));
      const { events: [event] } = await request(signal, 'The run’s activity could not be loaded.',
        signal => listRunEvents({ client: runClient, signal, path, query: { after: current.last_sequence - 1, limit: 1 } }));
      if (!agrees(current, event)) {
        throw new RequestFailed({ offline: false, message: 'The run changed while it was loading. Try again.' }, 'run_changed', true);
      }
      if (current.state !== 'interrupted') {
        throw new RequestFailed({ offline: false, message: 'This run is no longer interrupted, so it can’t be retried.' }, 'run_not_interrupted', true);
      }
      const [attempts, checkpoints] = current.kind === 'sft' ? await Promise.all([
        loadAll(async offset => {
          const page = await request(signal, 'The run’s attempts could not be loaded.',
            signal => listRunAttempts({ client: runClient, signal, path, query: { offset, limit: pageSize } }));
          return { items: page.attempts, next_offset: page.next_offset };
        }, attempt => attempt.attempt_id),
        loadAll(async offset => {
          const page = await request(signal, 'The run’s checkpoints could not be loaded.',
            signal => listRunCheckpoints({ client: runClient, signal, path, query: { offset, limit: pageSize } }));
          return { items: page.checkpoints, next_offset: page.next_offset };
        }, checkpoint => checkpoint.checkpoint_id),
      ]) : [[], []];
      const start = plannedStart(current, attempts, checkpoints);
      if (!retryRef.current || retryRef.current.runId !== runId) return;
      if (!start) {
        setRetry(null);
        setAction({ busy: null, message: { tone: 'notice', text: 'The checkpoint this run started from was removed, so there is no obvious place to start. Open the run to choose a checkpoint. Nothing was sent.' } });
        return;
      }
      setRetry({ runId, plan: { runId, run: current, event, ...start } });
    } catch (error) {
      if (!retryRef.current || retryRef.current.runId !== runId) return;
      setRetry(null);
      setAction({ busy: null, message: { tone: 'error', text: `${problemFrom(error, 'The run could not be loaded.').message} Nothing was sent.` } });
    }
  }
  const confirmRetry = (plan: RetryPlan) => run(`retry-${plan.runId}`, signal => request(signal, 'The run could not be retried.',
    signal => retryExperimentRun({ client: runClient, signal, path: { revision_id: revisionId }, body: retryBody(plan) })));

  /** Where focus goes when a confirmation closes: the button that opened it, or the experiment's name. */
  const restoreTo = (button: HTMLButtonElement | null | undefined) => {
    (button?.isConnected ? button : heading.current)?.focus({ preventScroll: true });
  };

  const back = <a className="back-link" href={experimentsPath}>← Experiments</a>;
  if (!view || loadedAt === null) {
    return (
      <>
        {back}
        {snapshot.missing ? (
          <section className="panel empty-state">
            <h1>Not found</h1>
            <p>This experiment revision isn’t saved on this controller.</p>
            <a className="button button-secondary" href={experimentsPath}>View experiments</a>
          </section>
        ) : problem ? <LoadProblem problem={problem} onRetry={() => polling.current?.wake()} />
          : <p className="list-status" role="status">Loading experiment…</p>}
      </>
    );
  }

  const datasetName = (ref: DatasetVersionRef) => names.find(item => item.dataset_id === ref.dataset_id)?.name ?? `Dataset ${ref.dataset_id.slice(0, 8)}`;
  const phase = phaseStatus(view.phase);
  const done = progress(view);
  const approvals = view.actions.filter(item => item.kind === 'approve' && item.stage);
  const retries = view.actions.filter(item => item.kind === 'retry' && item.run_id);
  const canRevise = view.actions.some(item => item.kind === 'revise');
  const cancellable = canCancel(view);
  const comparisons = compared.suites;
  const download = downloadableRun(view, comparisons);
  const trainingRun = view.steps.find(step => step.stage === 'training')?.run_id ?? null;
  const name = view.inputs.training.output_label || 'Experiment';
  const confirmingCancel = cancellable && cancelOpened !== null;
  const busy = action.busy !== null;
  const retryLabel = (item: { stage?: Stage | null; dataset?: DatasetVersionRef | null }) => (
    `${stageNames[item.stage ?? 'training'].toLowerCase()}${item.dataset ? ` on ${datasetName(item.dataset)}` : ''}`);
  const openRetryAction = retry ? retries.find(item => item.run_id === retry.runId) : undefined;

  return (
    <>
      {back}
      <div className="page-heading">
        <div>
          <h1 ref={heading} tabIndex={-1}>{name}</h1>
          <p>Revision {view.number} · {modeName(view.mode)} · Created <Time at={view.created_at} /></p>
        </div>
        <Badge {...phase} />
      </div>
      <div role="status">{problem && <OutdatedNotice problem={problem} loadedAt={loadedAt} />}</div>
      {compared.audit && <AuditScorecard audit={compared.audit} />}

      <section className="panel detail-panel experiment-next" aria-labelledby="next-heading">
        <h2 id="next-heading">Next step</h2>
        <p aria-live="polite">{nextAction(view, comparisons)}</p>
        {superseded && latest && <p><a href={experimentPath(latest)}>Open the latest revision →</a></p>}
        <div className="pending-actions">
          {!superseded && approvals.map(item => (
            <button key={item.stage} className="button button-primary" aria-disabled={busy || retry !== null}
              onClick={() => { if (!retry) void approve(item.stage!); }}>{action.busy === `approve-${item.stage}` ? 'Approving…' : approveLabel(item.stage!)}</button>
          ))}
          {!superseded && retries.map(item => (
            <button key={item.run_id} className="button button-primary" aria-disabled={busy || retry !== null}
              aria-expanded={retry?.runId === item.run_id}
              ref={button => { if (button) retryButtons.current.set(item.run_id!, button); else retryButtons.current.delete(item.run_id!); }}
              onClick={() => void openRetry(item.run_id!)}>
              {action.busy === `retry-${item.run_id}` ? 'Retrying…' : retry !== null && retry.runId === item.run_id && !retry.plan ? 'Loading the run…' : `Retry ${retryLabel(item)}`}
            </button>
          ))}
          {!superseded && canRevise && <a className="button button-primary" href={revisePath(view.revision_id)}>Revise the experiment</a>}
          {cancellable && (
            <button ref={cancelButton} className="button button-secondary" aria-disabled={busy || retry !== null} aria-expanded={confirmingCancel}
              onClick={() => { if (!busy && !retry) setCancelOpened(confirmingCancel ? null : cancelEffectKey(view)); }}>Cancel experiment</button>
          )}
        </div>
        {retries.length > 0 && (
          <p className="detail-note">A retry starts a new attempt from the run’s latest saved checkpoint, or from the beginning if it has none. To choose another checkpoint, open the run.</p>
        )}
        {retry?.plan && openRetryAction && (
          <Confirmation id="retry" title={`Retry ${retryLabel(openRetryAction)}?`} busy={busy}
            confirm={action.busy === `retry-${retry.runId}` ? 'Retrying…' : `Yes, start attempt ${retry.plan.run.attempt_number + 1}`}
            keep="Don’t retry" onConfirm={() => void confirmRetry(retry.plan!)} onClose={() => setRetry(null)}
            onClosed={() => restoreTo(retryButtons.current.get(retry.runId))}>
            <p>
              This starts attempt {retry.plan.run.attempt_number + 1} of the run, after attempt {retry.plan.run.attempt_number} was
              interrupted{retry.plan.run.error ? ` (${retry.plan.run.error.message})` : ''}. It starts{' '}
              {retry.plan.start.start_from === 'checkpoint' ? <>from the step {retry.plan.step} checkpoint <code>{retry.plan.start.checkpoint_id}</code></> : 'from the beginning'}.
              The controller refuses it if the run has changed since event {retry.plan.run.last_sequence}, which it last saw at{' '}
              <Time at={retry.plan.run.updated_at} />. <a href={runPath(retry.runId)}>Open the run</a> to choose another checkpoint.
            </p>
          </Confirmation>
        )}
        {confirmingCancel && (
          <Confirmation id="cancel" title="Cancel this experiment?" busy={busy}
            confirm={action.busy === 'cancel' ? 'Cancelling…' : 'Yes, cancel the experiment'} keep="Keep it running"
            onConfirm={() => void cancel()} onClose={() => setCancelOpened(null)} onClosed={() => restoreTo(cancelButton.current)}>
            <p>Its running and queued runs stop, and nothing else is queued. Finished runs and their results are kept. This can’t be undone.</p>
          </Confirmation>
        )}
        <p className="detail-note" role="status">{closedNote}</p>
        <div ref={alert} tabIndex={-1}>
          {action.message && <p className={action.message.tone === 'error' ? 'error-banner' : 'notice'} role="alert">{action.message.text}</p>}
        </div>
      </section>

      <section className="panel detail-panel" aria-labelledby="timeline-heading">
        <h2 id="timeline-heading">Timeline</h2>
        <label className="experiment-progress">
          <span>{done.done} of {done.total} runs finished</span>
          <progress value={done.done} max={done.total} />
        </label>
        <ol className="experiment-timeline">
          {timeline(view).map(item => (
            <li key={item.stage} className={`experiment-stage stage-${item.status}`}>
              <h3>{stageNames[item.stage]} <span className="muted">({item.done} of {item.steps.length})</span></h3>
              {view.approvals.includes(item.stage) && <small className="muted">Approved</small>}
              <ul>
                {item.steps.map(step => (
                  <li key={`${step.stage}-${suiteKey(step.dataset)}`} className="experiment-step">
                    <span>{step.stage === 'training' ? <>On {datasetName(step.dataset)}</> : <>{datasetName(step.dataset)}</>}
                      {' '}<code title={step.dataset.version_id}>{step.dataset.version_id.slice(0, 8)}</code></span>
                    <Badge {...stepStatus(step)} />
                    {step.run_id && <a href={runPath(step.run_id)}>Open run</a>}
                    {step.error && <small className="field-problem">{step.error.message}</small>}
                  </li>
                ))}
              </ul>
            </li>
          ))}
        </ol>
      </section>

      <section className="panel detail-panel evaluation-panel" aria-labelledby="comparison-heading">
        <h2 id="comparison-heading">Comparison by suite</h2>
        <div role="status">
          {comparisons?.some(suite => suite.status === 'comparable' && !!suite.comparison?.tuned_overlap) &&
            <span className="visually-hidden">Training or validation overlap detected. Scores may be inflated.</span>}
          {compared.problem && (comparisons
            ? <OutdatedNotice problem={compared.problem} loadedAt={loadedAt} />
            : <p className="notice" data-testid="comparisons-problem">{compared.problem.message} Trying again automatically.</p>)}
        </div>
        {!comparisons ? (
          !compared.problem && <p className="detail-note">Comparisons appear once the adapter has been evaluated on a suite.</p>
        ) : comparisons.map(suite => <SuiteResult key={suiteKey(suite.suite)} suite={suite} name={datasetName(suite.suite)} />)}
      </section>

      {revisions && <RevisionMatrix comparison={revisions} />}
      <TabularBaselinePanel runClient={runClient} view={view} />
      <ApoPanel runClient={runClient} view={view} />
      <CanaryPanel runClient={runClient} revisionId={view.revision_id} adapterRunId={trainingRun} />

      <section className="panel detail-panel" aria-labelledby="adapter-heading">
        <h2 id="adapter-heading">Adapter</h2>
        {download ? (
          <>
            {compared.audit?.verdict === 'retain_baseline' && (
              <p className="notice" role="note">
                <strong>Baseline Retention Rule:</strong> This adapter did not beat the untuned base model on held-out
                suites. Export only for diagnostics or revise the experiment first.
              </p>
            )}
            <p className="detail-note">
              Downloads the verified adapter ZIP (settings, dataset references, metrics, and checksums; no raw rows).
            </p>
            <div className="pending-actions">
              <AdapterDownload client={runClient} runId={download} />
              <a className="button button-secondary" href={runPath(download, 'model')}>Open the Model tab</a>
            </div>
          </>
        ) : (
          <p className="detail-note">
            {superseded ? 'This revision was replaced. Download the adapter from the latest revision.'
              : 'The adapter can be downloaded once training has succeeded and every suite’s comparison is ready.'}
            {trainingRun && <> <a href={runPath(trainingRun)}>Open the training run</a>.</>}
          </p>
        )}
      </section>

      <AuditDrawer title="Audit & provenance" summary={`Revision ${view.number} · ${view.revision_id.slice(0, 10)}`}>
        <dl className="facts">
          <div><dt>Recipe</dt><dd><code>{view.inputs.training.recipe.recipe_id}</code>, version {view.inputs.training.recipe.recipe_version}</dd></div>
          <div><dt>Training data</dt><dd>{datasetName(view.inputs.training.train_dataset)} <code>{view.inputs.training.train_dataset.version_id}</code></dd></div>
          <div><dt>Validation data</dt><dd>{view.inputs.training.validation_dataset
            ? <>{datasetName(view.inputs.training.validation_dataset)} <code>{view.inputs.training.validation_dataset.version_id}</code></> : 'None'}</dd></div>
          <div><dt>Base model quantization</dt><dd>{view.baseline_quantization}. Compute precision is verified in each comparison.</dd></div>
          <div><dt>Reply limit</dt><dd>{view.inputs.max_new_tokens ?? 256} tokens</dd></div>
          <div><dt>Revision ID</dt><dd><code>{view.revision_id}</code></dd></div>
        </dl>
      </AuditDrawer>
    </>
  );
}

/**
 * A second step before a control is sent. The safe choice has focus when it opens, and when it
 * closes for any reason, focus goes back to the button that opened it. Escape closes it.
 */
function Confirmation({ id, title, confirm, keep, busy, onConfirm, onClose, onClosed, children }: {
  id: string; title: string; confirm: string; keep: string; busy: boolean;
  onConfirm: () => void; onClose: () => void; onClosed: () => void; children: ReactNode;
}) {
  const panel = useRef<HTMLDivElement>(null);
  const keepButton = useRef<HTMLButtonElement>(null);
  const closed = useRef(onClosed);
  closed.current = onClosed;
  useLayoutEffect(() => {
    keepButton.current?.focus();
    // React runs this before the panel is removed, so a focused button inside it is still focused.
    return () => {
      const active = document.activeElement;
      if (!active || active === document.body || panel.current?.contains(active)) closed.current();
    };
  }, []);
  return (
    <div ref={panel} className="notice experiment-confirm" role="group" aria-labelledby={`${id}-heading`}
      onKeyDown={event => { if (event.key === 'Escape') onClose(); }}>
      <h3 id={`${id}-heading`}>{title}</h3>
      {children}
      <div className="pending-actions">
        <button ref={keepButton} className="button button-secondary" onClick={onClose}>{keep}</button>
        <button className="button button-primary" aria-disabled={busy} onClick={() => { if (!busy) onConfirm(); }}>{confirm}</button>
      </div>
    </div>
  );
}

const suiteStatus: Record<SuiteComparison['status'], { label: string; tone: 'good' | 'warning' | 'bad' | 'neutral' }> = {
  pending: { label: 'Waiting', tone: 'neutral' },
  comparable: { label: 'Comparable', tone: 'good' },
  incomparable: { label: 'Can’t be compared', tone: 'warning' },
  unavailable: { label: 'Report unavailable', tone: 'bad' },
};

function SuiteResult({ suite, name }: { suite: SuiteComparison; name: string }) {
  const id = `suite-${suite.suite.version_id}`;
  return (
    <section className="experiment-suite-result" aria-labelledby={id}>
      <h3 id={id}>{name} <code title={suite.suite.version_id}>{suite.suite.version_id.slice(0, 8)}</code> <Badge {...suiteStatus[suite.status]} /></h3>
      {suite.status === 'comparable' && suite.comparison ? (
        <>
          <PairedResultsTable comparison={suite.comparison} caption={`Paired results on ${name}`} />
          {suite.base_run_id && suite.tuned_run_id && (
            <p><a href={comparePath(suite.base_run_id, suite.tuned_run_id)}>See the changed cases →</a></p>
          )}
        </>
      ) : suite.status === 'pending' ? (
        <p className="detail-note">Waiting for both the base model and the adapter evaluations of this suite to succeed.</p>
      ) : (
        <>
          {suite.differences && suite.differences.length > 0 && (
            <div className="table-scroll">
              <table>
                <caption className="visually-hidden">Settings that differ on {name}</caption>
                <thead><tr><th scope="col">Setting</th><th scope="col">Base model</th><th scope="col">Adapter</th></tr></thead>
                <tbody>{suite.differences.map(item => (
                  <tr key={item.setting}><th scope="row">{item.setting}</th><td><code>{item.base}</code></td><td><code>{item.tuned}</code></td></tr>
                ))}</tbody>
              </table>
            </div>
          )}
          {suite.reasons && suite.reasons.length > 0
            ? <ul className="experiment-reasons">{suite.reasons.map(reason => <li key={reason}>{reason}</li>)}</ul>
            : <p className="detail-note">{suite.status === 'unavailable' ? 'A saved report is missing or damaged.' : 'The two evaluations used different settings.'}</p>}
          {suite.base_run_id && suite.tuned_run_id && (
            <p className="detail-note">
              Open the <a href={runPath(suite.base_run_id, 'results')}>base results</a> or the{' '}
              <a href={runPath(suite.tuned_run_id, 'results')}>adapter results</a> on their own. Their scores shouldn’t be compared.
            </p>
          )}
        </>
      )}
    </section>
  );
}
