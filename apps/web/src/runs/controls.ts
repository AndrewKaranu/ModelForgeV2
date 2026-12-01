import type { JobRun, RetryRunRequest, RunAttempt, RunCheckpoint, RunEvent } from '../api/generated/runs';
import { hasEnded, isLive, stateChanges } from './run-ui';

/** An interrupted run hasn't finished, so it can still be cancelled. */
export function canCancel(run: JobRun) {
  return !hasEnded(run) || run.state === 'interrupted';
}

export function canRetry(run: JobRun) {
  return run.state === 'interrupted';
}

export function cancelEffect(run: JobRun) {
  switch (run.state) {
    case 'queued': return 'This attempt won’t start.';
    case 'interrupted': return 'You won’t be able to retry it.';
    default: return run.kind === 'eval' ? 'Evaluation stops, and no report is saved.' : run.kind === 'sft' ? 'Training stops, and no model is saved.' : 'The test stops, and no result is saved.';
  }
}

/**
 * Whether an attempt's worker could still write output. An earlier attempt's worker can still be
 * stopping. `attempt` is undefined until the attempts load.
 */
export function canProduceOutput(run: JobRun, attemptId: string, attempt: RunAttempt | undefined) {
  if (attemptId === run.attempt_id) return isLive(run);
  return attempt ? attempt.launched_at !== null && attempt.released_at === null : run.worker_active;
}

/**
 * A run and its last event, which a cancel or retry confirms. The controller checks the event in
 * the same transaction as the change.
 */
export type Confirmable = { run: JobRun; event: RunEvent };

/**
 * Pair a run with its last event, or return null if they don't agree. They're loaded separately, so
 * a backup could be restored in between. Every change to a run's state, error or attempt is saved
 * with an event. If all of these match, the event stands for everything about the run that a
 * confirmation relies on, whichever history the run came from.
 */
export function confirmable(run: JobRun, events: RunEvent[]): Confirmable | null {
  const event = events.at(-1);
  if (!event || event.sequence !== run.last_sequence || event.attempt_id !== run.attempt_id) return null;
  const change = stateChanges(events, run.attempt_id).at(-1);
  const error = change?.error ?? null;
  return change?.to_state === run.state && error?.code === run.error?.code && error?.message === run.error?.message
    && error?.retryable === run.error?.retryable ? { run, event } : null;
}

// ==================== Where a retry starts ====================

/** Stands for step 0 among checkpoint IDs, which are never blank. */
export const beginning = '';

export type StartOption = {
  /** A checkpoint ID, or `beginning`. */
  id: string;
  step: number;
  /** The attempt that saved it, if it's known. */
  attempt: number | null;
  savedAt: string | null;
  /** The latest attempt that couldn't start from it, unless a later one could. */
  refusedBy: number | null;
};

export type StartOptions = {
  options: StartOption[];
  /** Null means that the user has to choose. `reason` says why. */
  suggested: string | null;
  reason: string | null;
};

/** Only an attempt that has loaded its starting checkpoint can do these. Saving its settings comes before that. */
function showsProgress({ payload }: RunEvent) {
  return payload.type === 'metric' || payload.type === 'checkpoint_saved'
    // Resuming from the last step records no new measurements, and goes straight to verification.
    || (payload.type === 'state_changed' && payload.to_state === 'finalizing');
}

/**
 * Which attempt last failed to start from each checkpoint. `checkpoint_invalid` can also mean that
 * saving a new checkpoint failed, so an attempt that got any further didn't refuse its starting one.
 */
function refusals(attempts: RunAttempt[], events: RunEvent[]) {
  const started = new Set(events.flatMap(event => (showsProgress(event) ? [event.attempt_id] : [])));
  const refused = new Map<string, number>();
  for (const { attempt_id, number, start_checkpoint_id: start } of attempts) {
    if (!start) continue;
    const error = stateChanges(events, attempt_id).filter(change => change.to_state === 'interrupted').at(-1)?.error;
    if (started.has(attempt_id)) refused.delete(start);
    else if (error?.code === 'checkpoint_invalid' || error?.code === 'checkpoint_incompatible') refused.set(start, number);
  }
  return refused;
}

/**
 * Where a new attempt can start. The suggestion matches the controller's `latest`, except that it
 * never suggests a checkpoint that was refused. `attempts` must be oldest first, and `checkpoints`
 * newest first, as they are in a snapshot.
 */
export function startOptions(
  run: JobRun, attempts: RunAttempt[], checkpoints: RunCheckpoint[], events: RunEvent[],
): StartOptions {
  const start: StartOption = { id: beginning, step: 0, attempt: null, savedAt: null, refusedBy: null };
  if (run.kind !== 'sft') return { options: [start], suggested: beginning, reason: null };

  const numbers = new Map(attempts.map(attempt => [attempt.attempt_id, attempt.number]));
  const refused = refusals(attempts, events);
  const available = checkpoints.filter(checkpoint => checkpoint.available);
  const options = [...available.map(checkpoint => ({
    id: checkpoint.checkpoint_id, step: checkpoint.global_step, attempt: numbers.get(checkpoint.attempt_id) ?? null,
    savedAt: checkpoint.created_at, refusedBy: refused.get(checkpoint.checkpoint_id) ?? null,
  })), start];

  const current = attempts.find(attempt => attempt.attempt_id === run.attempt_id);
  if (!current) return { options, suggested: null, reason: null };
  const id = available.find(checkpoint => checkpoint.attempt_id === run.attempt_id)?.checkpoint_id
    ?? current.start_checkpoint_id ?? beginning;
  const option = options.find(item => item.id === id);
  if (!option) {
    return { options, suggested: null, reason: `The checkpoint that attempt ${current.number} started from was removed.` };
  }
  if (option.refusedBy !== null) {
    return { options, suggested: null, reason: `Attempt ${option.refusedBy} couldn’t start from the step ${option.step} checkpoint.` };
  }
  return { options, suggested: id, reason: null };
}

/** Where a retry starts. What the user saw is added when it's sent. */
export type RetryStart = Omit<RetryRunRequest, 'expected_attempt_id' | 'expected_event'>;

/** Always name the exact starting point. `latest` could start somewhere the user didn't see. */
export function retryRequest(id: string): RetryStart {
  return id === beginning ? { start_from: 'beginning' } : { start_from: 'checkpoint', checkpoint_id: id };
}
