import type { JobRun, RunAttempt, RunEvent } from '../api/generated/runs';

export type RunState = JobRun['state'];
export type Tone = 'good' | 'active' | 'warning' | 'bad' | 'neutral';
export const runTabs = ['overview', 'settings', 'checkpoints', 'model', 'output', 'results'] as const;
export type RunTab = typeof runTabs[number];
export type RunRoute = { page: 'list' } | { page: 'start' } | { page: 'run'; runId: string; tab: RunTab } | { page: 'not-found' };

export const startPath = `#/runs/new`;

// ==================== Routes ====================

export const runsPath = '#/runs';

/** Overview has no tab name, so a run's own link opens it. */
export function runPath(runId: string, tab: RunTab = 'overview') {
  return `${runsPath}/${encodeURIComponent(runId)}${tab === 'overview' ? '' : `/${tab}`}`;
}

const isTab = (name: string): name is Exclude<RunTab, 'overview'> => name !== 'overview' && runTabs.some(tab => tab === name);

/** Null for pages that aren't about runs. Anything unknown under #/runs is "not found", never another run or tab. */
export function parseRunRoute(hash: string): RunRoute | null {
  if (hash === runsPath || hash === `${runsPath}/`) return { page: 'list' };
  if (hash === startPath) return { page: 'start' };
  if (!hash.startsWith(`${runsPath}/`)) return null;
  const [id, tab, ...rest] = hash.slice(runsPath.length + 1).split('/');
  // "new" is the start form, so it's never a run ID.
  if (!id || id === 'new' || rest.length || (tab !== undefined && !isTab(tab))) return { page: 'not-found' };
  try {
    const runId = decodeURIComponent(id);
    // Browsers remove these from request paths, so they would request something else.
    return runId === '.' || runId === '..' ? { page: 'not-found' } : { page: 'run', runId, tab: tab ?? 'overview' };
  } catch {
    return { page: 'not-found' };
  }
}

// ==================== Runs ====================

export function runName(run: JobRun) {
  const label = run.request?.kind === 'sft' ? run.request.sft.output_label
    : run.request?.kind === 'eval' ? run.request.output_label : null;
  return label || (run.kind === 'eval' ? 'Evaluation' : `${runKindName(run.kind)} run`);
}

export const runKindName = (kind: JobRun['kind']) => ({ sft: 'Training', cpu_test: 'CPU test', eval: 'Evaluation' })[kind];

const states: Record<RunState, { label: string; tone: Tone }> = {
  queued: { label: 'Queued', tone: 'neutral' },
  validating: { label: 'Running checks', tone: 'active' },
  running: { label: 'Training', tone: 'active' },
  finalizing: { label: 'Verifying', tone: 'active' },
  succeeded: { label: 'Succeeded', tone: 'good' },
  failed: { label: 'Failed', tone: 'bad' },
  cancelled: { label: 'Cancelled', tone: 'neutral' },
  interrupted: { label: 'Interrupted', tone: 'warning' },
};

export function isRunState(state: unknown): state is RunState {
  return typeof state === 'string' && Object.hasOwn(states, state);
}

/** This uses only the saved state. The worker's connection must never change it. */
export function stateStatus(state: RunState, kind: JobRun['kind']) {
  if (kind === 'eval' && state === 'running') return { ...states.running, label: 'Evaluating' };
  if (kind === 'eval' && state === 'finalizing') return { ...states.finalizing, label: 'Saving' };
  return kind === 'cpu_test' && state === 'running' ? { ...states.running, label: 'Running' } : states[state];
}

const endedStates: readonly RunState[] = ['succeeded', 'failed', 'cancelled', 'interrupted'];

export function hasEnded(run: JobRun) {
  return endedStates.includes(run.state);
}

/** Whether anything could still change soon. A worker can still be stopping after its run has ended. */
export function isLive(run: JobRun) {
  return !hasEnded(run) || run.worker_active;
}

export type WorkerStatus = { label: string; tone: Tone; lastContact: string | null };

/** The worker's connection, separate from the training state. CPU test runs don't have a worker. */
export function workerStatus(run: JobRun): WorkerStatus | null {
  if (run.kind === 'cpu_test') return null;
  const lastContact = run.worker?.last_contact_at ?? null;
  const status = (label: string, tone: Tone): WorkerStatus => ({ label, tone, lastContact });
  if (hasEnded(run)) {
    if (run.worker_active) return status('The worker is still stopping', 'warning');
    return run.worker ? status('The worker has stopped', 'neutral') : status('No worker contact', 'neutral');
  }
  if (run.state === 'queued') {
    // A queued attempt has no worker, so this one is from an earlier attempt.
    return run.worker_active
      ? status('Waiting for the previous worker to stop', 'warning')
      : status('Waiting for a worker', 'neutral');
  }
  switch (run.worker?.health) {
    case 'connected': return status('Worker connected', 'good');
    case 'stale': return status('No recent contact from the worker', 'warning');
    case 'disconnected': return status('The worker hasn’t been heard from', 'warning');
    default: return status('Waiting for the worker’s first contact', 'neutral');
  }
}

/** What can happen next. A run's state decides whether it can be retried. */
export function nextStep(run: JobRun) {
  switch (run.state) {
    case 'interrupted': return 'This run can be retried.';
    case 'failed': return 'This run can’t be retried. Fix the problem, then start a new run.';
    case 'cancelled': return 'A cancelled run can’t be resumed.';
    default: return null;
  }
}

// ==================== Attempts and stages ====================

type StateChange = Extract<RunEvent['payload'], { type: 'state_changed' }>;

export function stateChanges(events: RunEvent[], attemptId: string): StateChange[] {
  return events.flatMap(event => (
    event.attempt_id === attemptId && event.payload.type === 'state_changed' ? [event.payload] : []
  ));
}

/** An attempt's own state. Only the current attempt has the run's state. Null if it isn't loaded yet. */
export function attemptState(run: JobRun, events: RunEvent[], attemptId: string): RunState | null {
  return attemptId === run.attempt_id ? run.state : stateChanges(events, attemptId).at(-1)?.to_state ?? null;
}

const stageStates = ['queued', 'validating', 'running', 'finalizing', 'succeeded'] as const;
type StageState = typeof stageStates[number];
export type StageStatus = 'complete' | 'current' | 'stopped' | 'pending';
export type Stage = { state: StageState; label: string; status: StageStatus };

const isStage = (state: RunState | null): state is StageState => stageStates.some(stage => stage === state);

/**
 * A stage is complete only if this attempt's saved events show that it finished. The last stage
 * has nothing after it, so it's complete once the attempt has succeeded.
 */
export function stages(run: JobRun, events: RunEvent[], attemptId: string): Stage[] {
  const changes = stateChanges(events, attemptId);
  const state = attemptState(run, events, attemptId);
  const stoppedIn = state !== null && !isStage(state)
    // Cancelling an interrupted run doesn't change where it stopped.
    ? changes.map(change => change.to_state).filter(isStage).at(-1) ?? null
    : null;
  const labels: Record<StageState, string> = {
    queued: 'Queued', validating: 'Checks', running: stateStatus('running', run.kind).label,
    finalizing: run.kind === 'cpu_test' ? 'Finishing' : stateStatus('finalizing', run.kind).label, succeeded: 'Done',
  };
  return stageStates.map(stage => {
    const finished = stage === 'succeeded'
      ? state === 'succeeded'
      : changes.some(change => change.from_state === stage && isStage(change.to_state));
    const status: StageStatus = finished ? 'complete'
      : stage === stoppedIn ? 'stopped'
      : stage === state ? 'current'
      : 'pending';
    return { state: stage, label: labels[stage], status };
  });
}

/** The current attempt's progress. Without a step limit, the total isn't known, so this never guesses it. */
export function progress(run: JobRun, events: RunEvent[], attempts: RunAttempt[]): string | null {
  if (run.kind === 'eval') {
    for (let index = events.length - 1; index >= 0; index -= 1) {
      const { attempt_id, payload } = events[index];
      if (attempt_id === run.attempt_id && payload.type === 'eval_progress') return `Case ${payload.done} of ${payload.total}`;
    }
    return null;
  }
  let latest: { step: number; epoch: number } | null = null;
  let startStep = 0;
  for (const { attempt_id, payload } of events) {
    if (attempt_id !== run.attempt_id) continue;
    if (payload.type === 'attempt_pinned') startStep = payload.start_step ?? 0;
    if (payload.type === 'metric' && (!latest || payload.step > latest.step)) latest = payload;
  }
  const settings = attempts.find(attempt => attempt.attempt_id === run.attempt_id)?.resolved_config?.settings;
  if (!latest) return startStep ? `Starting from step ${startStep}` : null;
  if (settings?.max_steps) return `Step ${latest.step} of ${settings.max_steps}`;
  return settings?.epochs
    ? `Step ${latest.step} · Epoch ${latest.epoch.toFixed(1)} of ${settings.epochs}`
    : `Step ${latest.step}`;
}

// ==================== Activity ====================

export type Activity = {
  sequence: number; attemptId: string; at: string; title: string; details: string[]; tone: Tone;
};

const count = (total: number, name: string) => `${total} ${name}${total === 1 ? '' : 's'}`;

function changeTitle({ from_state, to_state }: StateChange, kind: JobRun['kind']) {
  const training = kind === 'sft';
  switch (to_state) {
    case 'queued': return from_state === null ? 'Run queued' : 'Retry queued';
    case 'validating': return 'Checks started';
    case 'running': return kind === 'eval' ? 'Evaluation started' : training ? 'Training started' : 'CPU test started';
    case 'finalizing': return kind === 'eval' ? 'Saving the evaluation report' : training ? 'Verifying the model' : 'Finishing the CPU test';
    case 'succeeded': return 'Run succeeded';
    case 'failed': return 'Run failed';
    case 'cancelled': return 'Run cancelled';
    case 'interrupted': return 'Run interrupted';
  }
}

function describe(payload: RunEvent['payload'], kind: JobRun['kind']): Pick<Activity, 'title' | 'details' | 'tone'> | null {
  switch (payload.type) {
    case 'state_changed': return {
      title: changeTitle(payload, kind),
      details: payload.error ? [payload.error.message] : [],
      tone: stateStatus(payload.to_state, kind).tone,
    };
    case 'preflight_completed': {
      const worker = payload.worker_issues ?? [];
      const rows = payload.total_dataset_issues ?? 0;
      return payload.passed ? { title: 'Checks passed', details: [], tone: 'good' } : {
        title: `Checks found ${count(worker.length + rows, 'problem')}`,
        details: [...worker.map(issue => issue.message), ...(rows ? [count(rows, 'dataset problem')] : [])],
        tone: 'bad',
      };
    }
    case 'attempt_pinned': return {
      title: payload.start_step ? `Resuming from step ${payload.start_step}` : 'Starting from the beginning',
      details: [], tone: 'neutral',
    };
    case 'checkpoint_saved':
      return { title: `Checkpoint saved at step ${payload.global_step}`, details: [], tone: 'neutral' };
    case 'artifact_ready':
      return { title: kind === 'eval' ? 'Evaluation report saved' : kind === 'sft' ? 'Model saved' : 'Test result saved', details: [], tone: 'good' };
    case 'log': return { title: payload.text, details: [], tone: 'neutral' };
    // Measurements belong in the progress view rather than the activity feed.
    case 'eval_progress':
    case 'metric': return null;
  }
}

/** Newest first, for one attempt or the whole run. */
export function activity(events: RunEvent[], kind: JobRun['kind'], attemptId: string | null): Activity[] {
  const items: Activity[] = [];
  for (const event of events) {
    if (attemptId !== null && event.attempt_id !== attemptId) continue;
    const description = describe(event.payload, kind);
    if (description) {
      items.push({ sequence: event.sequence, attemptId: event.attempt_id, at: event.at, ...description });
    }
  }
  return items.reverse();
}
