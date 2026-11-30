import {
  cancelRun, getRun, getRunArtifact, getRunAttemptPreflight, listRunAttempts, listRunCheckpoints, listRunEvents,
  listRuns, retryRun,
} from '../api/generated/runs';
import type {
  GetRunArtifactResponse, JobRun, PreflightReport, RetryRunRequest, RunAttempt, RunCheckpoint, RunEvent,
} from '../api/generated/runs';
import type { Client } from '../api/generated/runs/client';
import { pause, startPolling } from '../polling';
import type { Polling, Wait } from '../polling';
import { connectionLost, errorCode, requestError } from '../requests';
import type { FailedRequest } from '../requests';
import { cancelEffect, canCancel } from './controls';
import { canMove, isLive, isRunState, stateStatus } from './run-ui';

export const liveDelay = 2000;
export const idleDelay = 10000;
const requestTimeout = 10000;
const pageSize = 100;
/** How long the whole check before a cancel or retry can take. */
const checkTimeLimit = 10000;
export const runsPerPage = 50;

export type Problem = { offline: boolean; message: string };

export class RequestFailed extends Error {
  constructor(
    readonly problem: Problem, readonly code: string | null = null,
    /** The controller definitely did nothing. After any other failure, a change may still have been made. */
    readonly refused = false,
  ) {
    super(problem.message);
  }
}

/**
 * Every answer that proves nothing changed. Anything else, such as a storage error or a reply that
 * didn't come from the controller, can arrive after the change was saved.
 */
const refusals = new Set([
  'invalid_host', 'cross_origin_request', 'invalid_request', 'config_invalid', 'training_unavailable',
  'run_not_found', 'checkpoint_not_found', 'run_not_interrupted',
]);

function wasRefused({ response }: FailedRequest, code: string | null) {
  return response !== undefined && !response.ok && code !== null && refusals.has(code);
}

const isObject = (value: unknown): value is Record<string, unknown> => (
  typeof value === 'object' && value !== null && !Array.isArray(value));
/** These fields can be null, but they're never missing. */
const isNullOr = (value: unknown, check: (value: Record<string, unknown>) => boolean) => (
  value === null || (isObject(value) && check(value)));

/** The parts of a request that the pages read. */
function isRequest(request: Record<string, unknown>, kind: JobRun['kind']) {
  if (request.kind !== kind) return false;
  if (kind === 'cpu_test') return Number.isInteger(request.steps);
  const { sft } = request;
  return isObject(sft) && (sft.output_label === undefined || sft.output_label === null || typeof sft.output_label === 'string')
    && (sft.settings === undefined || isObject(sft.settings));
}

/** Whether a response has everything needed to show a run and decide what happened to it. */
function isRun(run: JobRun, runId: string) {
  return run?.run_id === runId && ['cpu_test', 'sft'].includes(run.kind) && isRunState(run.state) && typeof run.attempt_id === 'string' && run.attempt_id !== ''
    && Number.isInteger(run.attempt_number) && Number.isInteger(run.last_sequence)
    && typeof run.updated_at === 'string' && typeof run.worker_active === 'boolean'
    && typeof run.created_at === 'string' && isNullOr(run.request, request => isRequest(request, run.kind))
    && isNullOr(run.error, error => typeof error.message === 'string')
    && isNullOr(run.worker, worker => typeof worker.health === 'string' && typeof worker.last_contact_at === 'string')
    && isNullOr(run.artifact, artifact => typeof artifact.sha256 === 'string');
}

async function loadRun(client: Client, runId: string, signal: AbortSignal) {
  const fallback = 'This run could not be loaded.';
  const run = await request(signal, fallback, signal => getRun({ client, signal, path: { run_id: runId } }));
  if (!isRun(run, runId)) throw new RequestFailed({ offline: false, message: fallback });
  return run;
}

/**
 * Send one request with a time limit. Any failure becomes a RequestFailed with a message that's
 * safe to show. Once stopped, it sends nothing else, even if an earlier response arrives late.
 */
export async function request<Data>(
  signal: AbortSignal, fallback: string,
  send: (signal: AbortSignal) => Promise<FailedRequest & { data?: Data }>,
): Promise<Data> {
  signal.throwIfAborted();
  let result: FailedRequest & { data?: Data };
  try {
    result = await send(AbortSignal.any([signal, AbortSignal.timeout(requestTimeout)]));
  } catch {
    throw new RequestFailed({ offline: false, message: fallback });
  }
  if (result.data !== undefined) return result.data;
  const code = errorCode(result);
  throw new RequestFailed(
    { offline: connectionLost(result), message: requestError(result, fallback) }, code, wasRefused(result, code),
  );
}

export function problemFrom(error: unknown, fallback: string): Problem {
  return error instanceof RequestFailed ? error.problem : { offline: false, message: fallback };
}

/** Load every page. A new item can move the others to a later page, so each ID is kept only once. */
async function loadAll<Item>(
  load: (offset: number) => Promise<{ items: Item[]; next_offset: number | null }>, id: (item: Item) => string,
): Promise<Item[]> {
  const items = new Map<string, Item>();
  let offset: number | null = 0;
  while (offset !== null) {
    const page: { items: Item[]; next_offset: number | null } = await load(offset);
    for (const item of page.items) if (!items.has(id(item))) items.set(id(item), item);
    if (page.next_offset !== null && page.next_offset <= offset) throw new Error('The next page has to be later');
    offset = page.next_offset;
  }
  return [...items.values()];
}

// ==================== Run list ====================

export type RunList = {
  runs: JobRun[] | null; more: boolean; loadedAt: number | null; problem: Problem | null;
  /** How many pages the loaded list was asked to include. */
  pages: number;
};

export const emptyRunList: RunList = { runs: null, more: false, loadedAt: null, problem: null, pages: 0 };

/** Keep the run list up to date. `pages` says how many pages are open. A failed refresh keeps the old list. */
export function watchRuns(
  client: Client, pages: () => number, onChange: (list: RunList) => void, wait: Wait = pause,
): Polling {
  const fallback = 'Runs could not be loaded.';
  let list = emptyRunList;

  async function refresh(signal: AbortSignal) {
    try {
      const wanted = pages();
      let loaded = 0;
      let more = false;
      const runs = await loadAll(async offset => {
        const page = await request(signal, fallback, signal => (
          listRuns({ client, signal, query: { offset, limit: runsPerPage } })
        ));
        if (!Array.isArray(page.runs)) throw new RequestFailed({ offline: false, message: fallback });
        loaded += 1;
        more = page.next_offset !== null;
        return { items: page.runs, next_offset: loaded < wanted ? page.next_offset : null };
      }, run => run.run_id);
      list = { runs, more, loadedAt: Date.now(), problem: null, pages: wanted };
    } catch (error) {
      list = { ...list, problem: problemFrom(error, fallback) };
    }
    if (!signal.aborted) onChange(list);
  }

  return startPolling(refresh, () => (list.problem || list.runs?.some(isLive) ? liveDelay : idleDelay), wait);
}

// ==================== One run ====================

export type RunSnapshot = {
  run: JobRun | null;
  /** The controller answered, but doesn't have this run. */
  missing: boolean;
  /** When the run itself was last loaded. */
  loadedAt: number | null;
  /** Why the latest request for the run failed. Everything else is from before that. */
  problem: Problem | null;
  /** In order, with none missing. */
  events: RunEvent[];
  eventsLoaded: boolean;
  /** Oldest first. The API lists the newest first. */
  attempts: RunAttempt[];
  attemptsLoaded: boolean;
  /** Newest first. */
  checkpoints: RunCheckpoint[];
  checkpointsLoaded: boolean;
  /** The events, attempts and checkpoints all match the loaded run, so it's safe to choose where a retry starts. */
  detailsReady: boolean;
  /**
   * The run was loaded between two reads of the same activity, so they're from one history. False
   * until that's checked, and after the history is replaced.
   */
  historyChecked: boolean;
  /** Increases when the history was replaced. Anything loaded separately must then be loaded again. */
  history: number;
  /** The latest cancel or retry, until it has worked or no longer applies. */
  action: RunAction | null;
  /** Each attempt's full preflight report, once its checks have finished. Event payloads can be shortened. */
  reports: Partial<Record<string, PreflightReport>>;
  /** The current attempt's model or CPU test result. */
  artifact: RunArtifact | null;
  /** Why each part is out of date. A part that isn't here is up to date. */
  outdated: Partial<Record<Part, Problem>>;
};

export type RunAction = {
  kind: 'cancel' | 'retry';
  /** It's only finished once a request that started after the reply, or after losing it, has loaded the run. */
  status: 'sending' | 'checking' | 'finished';
  message: string | null;
  /** What's still unknown about earlier requests while this one is unfinished. After that, it's in `message`. */
  warning: string | null;
  /** The reply was lost, so the message only says what the run showed afterwards. */
  uncertain: boolean;
};

export type RunWatcher = Polling & {
  /**
   * Pass everything that was shown when the user confirmed, so that the run and its activity always
   * belong together. Nothing is sent if the run has changed since.
   */
  cancel: (shown: RunSnapshot) => void;
  retry: (shown: RunSnapshot, start: RetryRunRequest) => void;
};

export type RunArtifact = GetRunArtifactResponse;
type Part = 'events' | 'attempts' | 'checkpoints' | 'reports' | 'artifact';

export const emptyRun: RunSnapshot = {
  run: null, missing: false, loadedAt: null, problem: null,
  events: [], eventsLoaded: false, attempts: [], attemptsLoaded: false, checkpoints: [], checkpointsLoaded: false,
  detailsReady: false, historyChecked: false, history: 0, action: null, reports: {}, artifact: null, outdated: {},
};

/** The history doesn't belong to this run, isn't in order, or doesn't continue from the events already loaded. */
class WrongHistory extends Error {}

/**
 * An ordinary retry increases the attempt number. A different attempt at the same or a lower
 * number means the history was replaced, even if it has more events. Other changes to a longer
 * history are detected by readEvents when it checks the last loaded event.
 */
function wasReplaced(before: JobRun, after: JobRun) {
  const attemptReplaced = after.attempt_id !== before.attempt_id && after.attempt_number <= before.attempt_number;
  return attemptReplaced || after.last_sequence < before.last_sequence || (after.last_sequence === before.last_sequence && (
    after.attempt_id !== before.attempt_id || after.state !== before.state || after.updated_at !== before.updated_at));
}

// ==================== Cancel and retry ====================

/** What to say until the run has been loaded again, and then what that shows. A null result needs no message. */
type Reply = { message: string | null; uncertain: boolean; result: (run: JobRun) => string | null };

/**
 * A request that hasn't finished. `after` is the last run request that started before its reply.
 * Only a later one can show what the reply changed.
 */
type Pending = { kind: RunAction['kind']; answered: { reply: Reply; after: number } | null };

/**
 * Unfinished requests for each run, separate from the page that sent them. Leaving a run, or losing
 * it for a while, must not allow another request before the first one is finished.
 */
const pendingRequests = new WeakMap<Client, Map<string, Pending>>();

/** What to say about a finished request, and the attempt and state that it's about. */
type Result = { kind: RunAction['kind']; message: string; attemptId: string; state: JobRun['state'] };

/** Requests with lost replies that could still arrive. Like unfinished requests, these don't depend on the page. */
const lostRequests = new WeakMap<Client, Map<string, Result[]>>();

/** Counts every request for a run, so requests from different pages can be put in order. */
let runRequests = 0;

function forClient<Item>(all: WeakMap<Client, Map<string, Item>>, client: Client) {
  const found = all.get(client) ?? new Map<string, Item>();
  all.set(client, found);
  return found;
}

const replyLost = 'The controller’s reply was lost, so this may have worked. Checking the run…';
const stateName = (run: JobRun) => `“${stateStatus(run.state, run.kind).label}”`;
const alreadyEnded = (run: JobRun) => `This run had already ended, so it wasn’t cancelled. Its state is ${stateName(run)}.`;

/** A request that certainly changed nothing. */
const notDone = (message: string): Reply => ({ message, uncertain: false, result: () => message });
const done: Reply = { message: null, uncertain: false, result: () => null };

/**
 * Load the confirmed run's last event and everything after it. Returns null if that event is
 * missing or different, because the history was replaced.
 *
 * The controller reads each page at one moment. Each later page starts with the previous page's
 * last event, so together they're one history. Every change to a run's state or attempt is saved
 * with an event, so the last page shows whether either has changed.
 */
async function loadSince(
  client: Client, runId: string, last: RunEvent, signal: AbortSignal,
): Promise<RunEvent[] | null> {
  const fallback = 'This run’s activity could not be checked.';
  const found = [last];
  for (;;) {
    const previous = found[found.length - 1];
    const page = await request(signal, fallback, signal => listRunEvents({
      client, signal, path: { run_id: runId }, query: { after: previous.sequence - 1, limit: pageSize },
    }));
    if (!Array.isArray(page.events) || typeof page.has_more !== 'boolean') break;
    const [first, ...next] = page.events;
    if (JSON.stringify(first) !== JSON.stringify(previous)) return null;
    if (next.some((event, index) => !isNextEvent(event, runId, previous.sequence + index + 1))) break;
    found.push(...next);
    if (!page.has_more) return found.slice(1);
    if (!next.length) break;
  }
  throw new RequestFailed({ offline: false, message: fallback });
}

const eventTypes: ReadonlySet<unknown> = new Set<RunEvent['payload']['type']>([
  'state_changed', 'preflight_completed', 'attempt_pinned', 'metric', 'log', 'checkpoint_saved', 'artifact_ready',
]);

/**
 * The run's current state is worked out from these, so each one needs a known type, and a state
 * change needs a known state.
 */
function isNextEvent(event: RunEvent, runId: string, sequence: number) {
  return event?.run_id === runId && event.sequence === sequence && isObject(event.payload)
    && eventTypes.has(event.payload.type)
    && (event.payload.type !== 'state_changed' || isRunState(event.payload.to_state));
}

/**
 * The API doesn't say which attempt a request is for, so check that nothing has changed. Returns
 * null if it's safe to send.
 *
 * A restored history can look like ordinary progress, so separate copies of the run can't rule one
 * out. Finish with the events, which show both the history and any change since the run was loaded.
 * The activity must be up to date and end with the confirmed run's own last event, because an
 * older one could also be in a different history. Only the API can prevent a change after this.
 */
async function checkFirst(
  client: Client, confirmed: JobRun, shown: RunSnapshot, name: string, check: (run: JobRun) => Reply | null,
): Promise<Reply | null> {
  const last = shown.events.at(-1);
  const changed = notDone(`This run has changed, so the ${name} wasn’t sent. Check its current state first.`);
  const tooLate = notDone(`This run took too long to check. Wait for the page to catch up, then confirm again. The ${name} wasn’t sent.`);
  // This covers every request. A late answer must not be used either.
  const limit = AbortSignal.timeout(checkTimeLimit);
  const started = performance.now();
  // A busy page can delay the timer, so check the time too.
  const isLate = () => limit.aborted || performance.now() - started >= checkTimeLimit;
  try {
    if (!shown.historyChecked || shown.outdated.events || last?.sequence !== confirmed.last_sequence) {
      return notDone(`This run’s activity hasn’t loaded. The ${name} wasn’t sent.`);
    }
    const run = await loadRun(client, confirmed.run_id, limit);
    const since = await loadSince(client, confirmed.run_id, last, limit);
    if (isLate()) return tooLate;
    if (!since || wasReplaced(confirmed, run) || [run, ...since].some(item => item.attempt_id !== confirmed.attempt_id)) {
      return changed;
    }
    // The events were loaded after the run, so they can't end before it unless the history was replaced.
    if (run.last_sequence > confirmed.last_sequence + since.length) return changed;
    let { state } = confirmed;
    for (const { payload, sequence } of since) {
      // The loaded run must agree with the events that came before it.
      if (sequence === run.last_sequence + 1 && state !== run.state) return changed;
      if (payload.type === 'state_changed') {
        if (payload.from_state !== state || !canMove(state, payload.to_state)) return changed;
        state = payload.to_state;
      }
    }
    if (run.last_sequence === confirmed.last_sequence + since.length && state !== run.state) return changed;
    return check({ ...confirmed, state, last_sequence: confirmed.last_sequence + since.length });
  } catch (error) {
    if (isLate()) return tooLate;
    return notDone(`${problemFrom(error, 'This run could not be loaded.').message} The ${name} wasn’t sent.`);
  }
}

async function sendCancel(client: Client, confirmed: JobRun, shown: RunSnapshot): Promise<Reply> {
  const { run_id } = confirmed;
  const problem = await checkFirst(client, confirmed, shown, 'cancel request', run => (
    // Training can continue while the user decides, but cancelling must still do what they were told.
    run.state === 'cancelled' ? done : !canCancel(run) ? notDone(alreadyEnded(run))
      : cancelEffect(run) === cancelEffect(confirmed) ? null
      : notDone('This run has changed, so the cancel request wasn’t sent. Check its current state first.')));
  if (problem) return problem;
  const fallback = 'The run couldn’t be cancelled.';
  try {
    // Leaving the page doesn't stop this, because the user already confirmed it. A redirect could send it twice.
    const reply = await request(new AbortController().signal, fallback, signal => (
      cancelRun({ client, signal, redirect: 'error', path: { run_id } })
    ));
    // The controller always answers with a run that has ended.
    if (!isRun(reply, run_id) || canCancel(reply)) throw new RequestFailed({ offline: false, message: fallback });
    return reply.state === 'cancelled' ? done : notDone(alreadyEnded(reply));
  } catch (error) {
    if (error instanceof RequestFailed && error.refused) return notDone(error.message);
    return {
      message: replyLost, uncertain: true,
      result: run => (run.state === 'cancelled' ? null : !canCancel(run) ? `The reply to your cancel request was lost. When last checked, the run had ended. Its state is ${stateName(run)}.`
        : `The reply to your cancel request was lost. When last checked, the run’s state was ${stateName(run)}, but the request could still arrive and cancel it.`),
    };
  }
}

async function sendRetry(
  client: Client, confirmed: JobRun, shown: RunSnapshot, start: RetryRunRequest,
): Promise<Reply> {
  const { run_id, attempt_id: attemptId } = confirmed;
  const problem = await checkFirst(client, confirmed, shown, 'retry', run => (
    // Any new event means that the run was retried or cancelled.
    run.last_sequence === confirmed.last_sequence ? null
      : notDone('This run has changed, so the retry wasn’t sent. Check its current state first.')));
  if (problem) return problem;
  const fallback = 'The run couldn’t be retried.';
  try {
    const reply = await request(new AbortController().signal, fallback, signal => (
      retryRun({ client, signal, redirect: 'error', path: { run_id }, body: start })
    ));
    // The controller always answers with the new attempt, before it can start.
    if (!isRun(reply, run_id) || reply.kind !== confirmed.kind || reply.state !== 'queued' || reply.attempt_id === attemptId
      || reply.attempt_number !== confirmed.attempt_number + 1 || reply.last_sequence !== confirmed.last_sequence + 1) {
      throw new RequestFailed({ offline: false, message: fallback });
    }
    return done;
  } catch (error) {
    if (error instanceof RequestFailed && error.refused) return notDone(error.message);
    // Never send it again automatically. If the first one worked, that could start two attempts.
    return {
      message: replyLost, uncertain: true,
      result: run => (!canCancel(run)
        ? `The reply to your retry was lost. When last checked, the run had ended on attempt ${run.attempt_number}. Its state is ${stateName(run)}, so the request can’t start another attempt.`
        : run.attempt_id !== attemptId ? `The reply to your retry was lost. When last checked, the run was on attempt ${run.attempt_number}, which your retry or another page could have started. Check where it started before you continue. If your retry didn’t start it, the original request could still arrive and start another attempt.`
        : `The reply to your retry was lost. When last checked, the run’s state was ${stateName(run)} and no new attempt had started, but the request could still arrive. If you retry again, both requests could start an attempt.`),
    };
  }
}

// ==================== Following one run ====================

const changesDetails = new Set<RunEvent['payload']['type']>(['state_changed', 'attempt_pinned', 'checkpoint_saved']);

/** Keep one run up to date until stopped. It reports nothing after that, even if a request finishes late. */
export function watchRun(
  client: Client, runId: string, onChange: (snapshot: RunSnapshot) => void, wait: Wait = pause,
): RunWatcher {
  const path = { run_id: runId };
  let snapshot = emptyRun;
  // These stay true until they load, even if nothing else changes.
  let attemptsDue = true;
  let checkpointsDue = true;
  let reloadEvents = false;
  // Reports and artifacts never change once saved, so each one is loaded once.
  let loadedArtifact: string | null = null;
  const pending = forClient(pendingRequests, client);
  const lost = forClient(lostRequests, client);
  /** The last request's result, if it's certain. Refusing one request doesn't settle an earlier lost one. */
  let certain: Result | null = null;
  let stopped = false;

  function currentAction(): RunAction | null {
    const current = pending.get(runId);
    const unknown = lost.get(runId) ?? [];
    if (!current) {
      const results = certain ? [certain, ...unknown] : unknown;
      return results.length ? {
        kind: results[0].kind, status: 'finished', message: results.map(result => result.message).join(' '),
        warning: null, uncertain: unknown.length > 0,
      } : null;
    }
    const { kind, answered } = current;
    return {
      kind, status: answered ? 'checking' : 'sending', message: answered?.reply.message ?? null,
      warning: unknown.map(result => result.message).join(' ') || null, uncertain: answered?.reply.uncertain ?? false,
    };
  }

  function showAction() {
    if (stopped) return;
    snapshot = { ...snapshot, action: currentAction() };
    onChange(snapshot);
  }

  async function act(kind: RunAction['kind'], send: () => Promise<Reply>) {
    if (stopped || pending.has(runId)) return;
    const current: Pending = { kind, answered: null };
    pending.set(runId, current);
    certain = null;
    showAction();
    const reply = await send();
    current.answered = { reply, after: runRequests };
    showAction();
    if (!stopped) polling.wake();
  }

  /** Finish a request, or remove an old result, using a newly loaded run. `number` is when it was requested. */
  function updateAction(run: JobRun, number: number) {
    const current = pending.get(runId);
    if (current?.answered && number > current.answered.after) {
      const { kind, answered: { reply } } = current;
      const message = reply.result(run);
      pending.delete(runId);
      const result = message === null ? null : { kind, message, attemptId: run.attempt_id, state: run.state };
      if (result && reply.uncertain && canCancel(run)) {
        lost.set(runId, [...(lost.get(runId) ?? []).filter(item => item.kind !== kind), result]);
      } else {
        certain = result;
      }
      // A refused retry can mean that a checkpoint was removed without any new events.
      attemptsDue = checkpointsDue = true;
    }
    // A certain result is only about one state. A lost request could still arrive until the run ends,
    // and the API would apply it to whichever attempt is current by then.
    if (certain && (run.attempt_id !== certain.attemptId || run.state !== certain.state)) certain = null;
    if (!canCancel(run)) lost.delete(runId);
  }

  /** `again` is true when this is checking the history that it has just loaded. */
  async function refresh(signal: AbortSignal, again = false) {
    const publish = (change: Partial<RunSnapshot>) => {
      if (signal.aborted) return;
      snapshot = { ...snapshot, ...change };
      onChange(snapshot);
    };
    const setOutdated = (part: keyof RunSnapshot['outdated'], problem?: Problem) => {
      const { [part]: _, ...outdated } = snapshot.outdated;
      return { outdated: problem ? { ...outdated, [part]: problem } : outdated };
    };

    /** Keep the old information until it's replaced, but mark all of it as out of date. */
    const startReload = (): Partial<RunSnapshot> => {
      const problem = { offline: false, message: 'This run’s history changed. Loading it again.' };
      reloadEvents = attemptsDue = checkpointsDue = true;
      loadedArtifact = null;
      return {
        history: snapshot.history + 1, detailsReady: false, historyChecked: false,
        outdated: { events: problem, attempts: problem, checkpoints: problem, reports: problem, artifact: problem },
      };
    };

    /** Load the events after a known one, up to `last`. Report each page only after checking it. */
    async function readEvents(known: RunEvent | undefined, last: number, onPage: (events: RunEvent[]) => void) {
      let previous = known;
      let position = known?.sequence ?? 0;
      while (position < last) {
        // Saved events never change. Each page starts with the previous event, so if that's
        // different, this page is from another history.
        const after = previous ? position - 1 : 0;
        const page = await request(signal, 'Some activity could not be loaded.', signal => (
          listRunEvents({ client, signal, path, query: { after, limit: pageSize } })
        ));
        if (!Array.isArray(page.events)) throw new WrongHistory();
        if (previous && JSON.stringify(page.events[0]) !== JSON.stringify(previous)) throw new WrongHistory();
        const events = previous ? page.events.slice(1) : page.events;
        if (!events.length) throw new WrongHistory();
        for (const event of events) {
          position += 1;
          if (event.run_id !== runId || event.sequence !== position) throw new WrongHistory();
          previous = event;
        }
        // Newer events can arrive after the run was loaded. Leave them for the next refresh, so
        // that the run and its events always agree.
        onPage(events.filter(event => event.sequence <= last));
      }
    }

    async function loadEvents(last: number) {
      const addDetails = (events: RunEvent[]) => {
        if (events.some(event => changesDetails.has(event.payload.type))) attemptsDue = checkpointsDue = true;
      };
      try {
        if (!reloadEvents) {
          try {
            await readEvents(snapshot.events.at(-1), last, events => {
              addDetails(events);
              publish({ events: [...snapshot.events, ...events] });
            });
          } catch (error) {
            if (!(error instanceof WrongHistory)) throw error;
            publish(startReload());
          }
        }
        if (reloadEvents) {
          // Keep showing the old activity until a complete replacement is ready.
          const events: RunEvent[] = [];
          await readEvents(undefined, last, page => events.push(...page));
          reloadEvents = false;
          attemptsDue = checkpointsDue = true;
          // Reports from the old history may have different outcomes, even for the same attempt ID.
          publish({ events, reports: {} });
        }
        publish({ eventsLoaded: true, ...setOutdated('events') });
      } catch (error) {
        publish(setOutdated('events', problemFrom(error, 'This run’s activity isn’t complete. Trying again.')));
      }
    }

    async function loadAttempts() {
      const fallback = 'Attempts could not be loaded.';
      try {
        const attempts = await loadAll(async offset => {
          const page = await request(signal, fallback, signal => (
            listRunAttempts({ client, signal, path, query: { offset, limit: pageSize } })
          ));
          return { items: page.attempts, next_offset: page.next_offset };
        }, attempt => attempt.attempt_id);
        if (attempts.some(attempt => attempt.run_id !== runId)) throw new WrongHistory();
        attemptsDue = false;
        publish({
          attempts: attempts.sort((a, b) => a.number - b.number), attemptsLoaded: true, ...setOutdated('attempts'),
        });
      } catch (error) {
        publish(setOutdated('attempts', problemFrom(error, fallback)));
      }
    }

    async function loadCheckpoints() {
      const fallback = 'Checkpoints could not be loaded.';
      try {
        const checkpoints = await loadAll(async offset => {
          const page = await request(signal, fallback, signal => (
            listRunCheckpoints({ client, signal, path, query: { offset, limit: pageSize } })
          ));
          return { items: page.checkpoints, next_offset: page.next_offset };
        }, checkpoint => checkpoint.checkpoint_id);
        if (checkpoints.some(checkpoint => checkpoint.run_id !== runId)) throw new WrongHistory();
        checkpointsDue = false;
        publish({ checkpoints, checkpointsLoaded: true, ...setOutdated('checkpoints') });
      } catch (error) {
        publish(setOutdated('checkpoints', problemFrom(error, fallback)));
      }
    }

    async function loadReports() {
      const fallback = 'Some check results could not be loaded.';
      const due = new Set(snapshot.events.flatMap(event => (
        event.payload.type === 'preflight_completed' && !Object.hasOwn(snapshot.reports, event.attempt_id)
          ? [event.attempt_id] : [])));
      let problem: Problem | undefined;
      for (const attemptId of due) {
        try {
          const report = await request(signal, fallback, signal => (
            getRunAttemptPreflight({ client, signal, path: { run_id: runId, attempt_id: attemptId } })
          ));
          if (report.run_id !== runId || report.attempt_id !== attemptId) throw new WrongHistory();
          publish({ reports: { ...snapshot.reports, [attemptId]: report } });
        } catch (error) {
          problem ??= problemFrom(error, fallback);
        }
        if (signal.aborted) return;
      }
      if (problem || snapshot.outdated.reports) publish(setOutdated('reports', problem));
    }

    async function loadArtifact(run: JobRun) {
      const fallback = 'The model details could not be loaded.';
      if (!run.artifact) {
        loadedArtifact = null;
        if (snapshot.artifact || snapshot.outdated.artifact) publish({ artifact: null, ...setOutdated('artifact') });
        return;
      }
      const { sha256 } = run.artifact;
      if (loadedArtifact === sha256) return;
      try {
        const artifact = await request(signal, fallback, signal => getRunArtifact({ client, signal, path }));
        // It must belong to this run's current attempt. A model from another run is never shown.
        if (artifact.run_id !== runId || artifact.attempt_id !== run.attempt_id) throw new WrongHistory();
        loadedArtifact = sha256;
        publish({ artifact, ...setOutdated('artifact') });
      } catch (error) {
        publish(setOutdated('artifact', problemFrom(error, fallback)));
      }
    }

    const hasAllEvents = (run: JobRun) => (
      !reloadEvents && !snapshot.outdated.events && snapshot.eventsLoaded && snapshot.events.length === run.last_sequence);

    const fallback = 'This run could not be loaded.';
    const number = runRequests += 1;
    let run: JobRun;
    try {
      run = await loadRun(client, runId, signal);
    } catch (error) {
      if (error instanceof RequestFailed && error.code === 'run_not_found') {
        // Don't keep showing an old copy as if this controller still had it. If the run comes
        // back, load all of it again.
        attemptsDue = checkpointsDue = true;
        reloadEvents = false;
        loadedArtifact = null;
        certain = null;
        // Unfinished and lost requests still matter if the run comes back.
        publish({ ...emptyRun, missing: true, history: snapshot.history + 1, action: currentAction() });
      } else {
        publish({ problem: problemFrom(error, fallback) });
      }
      return;
    }

    const previous = snapshot.run;
    const hadAllEvents = previous !== null && hasAllEvents(previous);
    // This run can also show that the history was replaced, so remember this before it's published.
    const { history } = snapshot;
    if (previous && (run.attempt_id !== previous.attempt_id || run.worker_active !== previous.worker_active)) {
      attemptsDue = checkpointsDue = true;
    }
    if (signal.aborted) return;
    updateAction(run, number);
    publish({
      run, missing: false, loadedAt: Date.now(), problem: null, action: currentAction(),
      detailsReady: snapshot.detailsReady && !attemptsDue && !checkpointsDue && run.last_sequence === previous?.last_sequence,
      ...(previous && wasReplaced(previous, run) ? startReload() : {}),
    });
    await loadEvents(run.last_sequence);
    if (!snapshot.historyChecked && hasAllEvents(run)) {
      // A backup could be restored after the run was loaded, so this activity could be from another
      // history. Load the run again, then check that its activity continues from this. That puts
      // the run between two reads of one history. Training can continue while this happens.
      if (hadAllEvents && history === snapshot.history) publish({ historyChecked: true });
      else if (!again && !signal.aborted) return refresh(signal, true);
    }
    if (attemptsDue && !signal.aborted) await loadAttempts();
    if (checkpointsDue && !signal.aborted) await loadCheckpoints();
    const ready = !reloadEvents && !attemptsDue && !checkpointsDue && snapshot.events.length === run.last_sequence;
    if (ready !== snapshot.detailsReady) publish({ detailsReady: ready });
    if (!reloadEvents && !signal.aborted) await loadReports();
    if (!signal.aborted) await loadArtifact(run);
  }

  const polling = startPolling(signal => refresh(signal), () => {
    if (snapshot.missing) return idleDelay;
    const unfinished = !snapshot.run || snapshot.problem || !snapshot.historyChecked || Object.keys(snapshot.outdated).length;
    return unfinished || (snapshot.run && isLive(snapshot.run)) ? liveDelay : idleDelay;
  }, wait);
  return {
    ...polling,
    stop: () => {
      stopped = true;
      polling.stop();
    },
    cancel: shown => {
      const { run } = shown;
      if (run) void act('cancel', () => sendCancel(client, run, shown));
    },
    retry: (shown, start) => {
      const { run } = shown;
      if (run) void act('retry', () => sendRetry(client, run, shown, start));
    },
  };
}
