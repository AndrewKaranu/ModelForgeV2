import {
  cancelRun, getRun, getRunArtifact, getRunAttemptPreflight, listRunAttempts, listRunCheckpoints, listRunEvents,
  listRuns, retryRun,
} from '../api/generated/runs';
import type {
  GetRunArtifactResponse, JobRun, PreflightReport, RunAttempt, RunCheckpoint, RunEvent,
} from '../api/generated/runs';
import type { Client } from '../api/generated/runs/client';
import { pause, startPolling } from '../polling';
import type { Polling, Wait } from '../polling';
import { connectionLost, errorCode, requestError } from '../requests';
import type { FailedRequest } from '../requests';
import { cancelEffect, canCancel, canRetry, confirmable } from './controls';
import type { Confirmable, RetryStart } from './controls';
import { isLive, isRunState, stateStatus } from './run-ui';

export const liveDelay = 2000;
export const idleDelay = 10000;
const requestTimeout = 10000;
const pageSize = 100;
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
  'run_not_found', 'checkpoint_not_found', 'run_not_interrupted', 'attempt_changed', 'run_changed',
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
  if (kind === 'eval') return isObject(request.suite) && isObject(request.target)
    && (request.output_label == null || typeof request.output_label === 'string');
  const { sft } = request;
  return isObject(sft) && (sft.output_label === undefined || sft.output_label === null || typeof sft.output_label === 'string')
    && (sft.settings === undefined || isObject(sft.settings));
}

/** Whether a response has everything needed to show a run and decide what happened to it. */
function isRun(run: JobRun, runId: string) {
  return run?.run_id === runId && ['cpu_test', 'sft', 'eval'].includes(run.kind) && isRunState(run.state) && typeof run.attempt_id === 'string' && run.attempt_id !== ''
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
export async function loadAll<Item>(
  load: (offset: number) => Promise<{ items: Item[]; next_offset: number | null }>, id: (item: Item) => string,
): Promise<Item[]> {
  const items = new Map<string, Item>();
  let offset: number | null = 0;
  while (offset !== null) {
    const page: { items: Item[]; next_offset: number | null } = await load(offset);
    for (const item of page.items) if (!items.has(id(item))) items.set(id(item), item);
    if (page.next_offset !== null && (!Number.isInteger(page.next_offset) || page.next_offset <= offset)) {
      throw new Error('The next page has to be later');
    }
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
   * The latest run and last event that agree. It can be a little older than `run` while new
   * activity loads. Null until they agree, and after the history is replaced.
   */
  confirmable: Confirmable | null;
  /** Increases when the history was replaced. Anything loaded separately must then be loaded again. */
  history: number;
  /** The latest cancel or retry, until it has worked or no longer applies. */
  action: RunAction | null;
  /** Each attempt's full preflight report, once its checks have finished. Event payloads can be shortened. */
  reports: Partial<Record<string, PreflightReport>>;
  /** The current attempt's model or CPU test result. Evaluation reports load only on Results. */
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
  /** Pass what was shown when the user confirmed. The controller refuses it if it no longer applies. */
  cancel: (shown: Confirmable) => void;
  retry: (shown: Confirmable, start: RetryStart) => void;
};

type RunArtifact = Exclude<GetRunArtifactResponse, { kind: 'eval_report' }>;
type Part = 'events' | 'attempts' | 'checkpoints' | 'reports' | 'artifact';

export const emptyRun: RunSnapshot = {
  run: null, missing: false, loadedAt: null, problem: null,
  events: [], eventsLoaded: false, attempts: [], attemptsLoaded: false, checkpoints: [], checkpointsLoaded: false,
  detailsReady: false, confirmable: null, history: 0, action: null, reports: {}, artifact: null, outdated: {},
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

type Reply = {
  /** What to say until the run has been loaded again. */
  message: string | null;
  /** What to say about a newly loaded run. Null needs no message. */
  result: (run: JobRun) => string | null;
  /**
   * Only for a lost reply: whether the request could still change this run. It named one attempt and
   * event, so it can't change anything else, even if it arrives late. Null means the result is certain.
   */
  couldApply: ((run: JobRun) => boolean) | null;
};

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
type Result = {
  kind: RunAction['kind']; message: string; attemptId: string; state: JobRun['state'];
  /** The reply was lost, but the run has ended, so the request can't change it. */
  uncertain: boolean;
};

/**
 * A request whose reply was lost. Its message is about the run request called `number`. Once the
 * request can't change the run, it's settled, and its message stays until the next attempt.
 */
type Lost = {
  kind: RunAction['kind']; message: string; attemptId: string; settled: boolean; number: number;
  result: Reply['result']; couldApply: (run: JobRun) => boolean;
};

/** Like unfinished requests, lost ones don't depend on the page. */
const lostRequests = new WeakMap<Client, Map<string, Lost[]>>();

/** Tells each open page for a run that a request has been answered. */
const openPages = new WeakMap<Client, Map<string, Set<() => void>>>();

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
const notDone = (message: string): Reply => ({ message, result: () => message, couldApply: null });
const done: Reply = { message: null, result: () => null, couldApply: null };

/** The exact attempt and event. The client's type for an event is any object. */
const expected = ({ event }: Confirmable) => ({ expected_attempt_id: event.attempt_id, expected_event: event });

async function sendCancel(client: Client, shown: Confirmable): Promise<Reply> {
  const { run_id, attempt_id: attemptId } = shown.run;
  const fallback = 'The run couldn’t be cancelled.';
  try {
    // Leaving the page doesn't stop this, because the user already confirmed it. A redirect could send it twice.
    const reply = await request(new AbortController().signal, fallback, signal => (
      cancelRun({ client, signal, redirect: 'error', path: { run_id }, body: expected(shown) })
    ));
    // The controller always answers with this attempt, after it has ended.
    if (!isRun(reply, run_id) || reply.attempt_id !== attemptId || canCancel(reply)) {
      throw new RequestFailed({ offline: false, message: fallback });
    }
    return reply.state === 'cancelled' ? done : notDone(alreadyEnded(reply));
  } catch (error) {
    if (error instanceof RequestFailed && error.refused) return notDone(error.message);
    const couldApply = (run: JobRun) => (
      run.attempt_id === attemptId && canCancel(run) && cancelEffect(run) === cancelEffect(shown.run));
    const lost = 'The reply to your cancel request was lost. When last checked, ';
    return {
      message: replyLost, couldApply,
      result: run => (run.state === 'cancelled' ? null
        : !canCancel(run) ? `${lost}the run had ended. Its state is ${stateName(run)}.`
        : couldApply(run) ? `${lost}the run’s state was ${stateName(run)}, but the request could still arrive and cancel it.`
        : `${lost}the run had changed, so that request can’t cancel it any more. Its state was ${stateName(run)}.`),
    };
  }
}

async function sendRetry(client: Client, shown: Confirmable, start: RetryStart): Promise<Reply> {
  const { run_id, attempt_id: attemptId, attempt_number, last_sequence, kind } = shown.run;
  const fallback = 'The run couldn’t be retried.';
  try {
    const reply = await request(new AbortController().signal, fallback, signal => (
      retryRun({ client, signal, redirect: 'error', path: { run_id }, body: { ...start, ...expected(shown) } })
    ));
    // The controller always answers with the new attempt, before it can start.
    if (!isRun(reply, run_id) || reply.kind !== kind || reply.state !== 'queued' || reply.attempt_id === attemptId
      || reply.attempt_number !== attempt_number + 1 || reply.last_sequence !== last_sequence + 1) {
      throw new RequestFailed({ offline: false, message: fallback });
    }
    return done;
  } catch (error) {
    if (error instanceof RequestFailed && error.refused) return notDone(error.message);
    const couldApply = (run: JobRun) => (
      run.attempt_id === attemptId && canRetry(run) && run.last_sequence === last_sequence);
    const lost = 'The reply to your retry was lost. When last checked, ';
    // It's never sent again automatically. The user decides, after seeing what happened.
    return {
      message: replyLost, couldApply,
      result: run => (!canCancel(run) ? `${lost}the run had ended on attempt ${run.attempt_number}. Its state is ${stateName(run)}.`
        : couldApply(run) ? `${lost}no new attempt had started, but the request could still arrive. If you retry again now, only one of the two requests can start an attempt.`
        : run.attempt_id !== attemptId ? `${lost}the run was on attempt ${run.attempt_number}, which your retry or another page could have started. Check where it started before you continue. That request can’t start another attempt.`
        : `${lost}the run had changed, so that request can’t start an attempt any more. Its state was ${stateName(run)}.`),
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
  const pages = forClient(openPages, client);
  /** The last request's result, if that request can't change anything else. Refusing it doesn't settle an earlier lost one. */
  let certain: Result | null = null;
  let stopped = false;

  function currentAction(): RunAction | null {
    const current = pending.get(runId);
    const unknown = lost.get(runId) ?? [];
    if (!current) {
      const results = certain ? [certain, ...unknown] : unknown;
      return results.length ? {
        kind: results[0].kind, status: 'finished', message: results.map(result => result.message).join(' '),
        warning: null, uncertain: unknown.length > 0 || Boolean(certain?.uncertain),
      } : null;
    }
    const { kind, answered } = current;
    return {
      kind, status: answered ? 'checking' : 'sending', message: answered?.reply.message ?? null,
      warning: unknown.map(result => result.message).join(' ') || null, uncertain: Boolean(answered?.reply.couldApply),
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
    // The user may have left this page and come back to a new one.
    for (const update of pages.get(runId) ?? []) update();
  }

  function answered() {
    showAction();
    polling.wake();
  }

  /** Finish a request, and update or remove old results, using a newly loaded run. `number` is when it was requested. */
  function updateAction(run: JobRun, number: number) {
    // A new attempt can be the late result of a lost retry, so say so. Once nothing more can
    // happen, the message stays until the next attempt. An older copy of the run changes nothing.
    const remaining = (lost.get(runId) ?? []).flatMap(item => {
      if (number < item.number) return [item];
      if (!canCancel(run) || (item.settled && run.attempt_id !== item.attemptId)) return [];
      if (item.settled) return [{ ...item, number }];
      const message = item.result(run);
      return message === null ? []
        : [{ ...item, message, number, attemptId: run.attempt_id, settled: !item.couldApply(run) }];
    });
    if (remaining.length) lost.set(runId, remaining);
    else lost.delete(runId);

    const current = pending.get(runId);
    if (current?.answered && number > current.answered.after) {
      const { kind, answered: { reply: { result, couldApply } } } = current;
      const message = result(run);
      pending.delete(runId);
      if (message !== null && couldApply && canCancel(run)) {
        lost.set(runId, [...remaining.filter(item => item.kind !== kind), {
          kind, message, number, result, couldApply, attemptId: run.attempt_id, settled: !couldApply(run),
        }]);
      } else if (message !== null) {
        certain = { kind, message, attemptId: run.attempt_id, state: run.state, uncertain: couldApply !== null };
      } else {
        // It worked, so an earlier request of the same kind no longer matters.
        const others = remaining.filter(item => item.kind !== kind);
        if (others.length) lost.set(runId, others);
        else lost.delete(runId);
      }
      // A refused retry can mean that a checkpoint was removed without any new events.
      attemptsDue = checkpointsDue = true;
    }
    // A certain result is only about one state.
    if (certain && (run.attempt_id !== certain.attemptId || run.state !== certain.state)) certain = null;
  }

  async function refresh(signal: AbortSignal) {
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
        history: snapshot.history + 1, detailsReady: false, confirmable: null,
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
        if (artifact.kind === 'eval_report' || artifact.run_id !== runId || artifact.attempt_id !== run.attempt_id) throw new WrongHistory();
        loadedArtifact = sha256;
        publish({ artifact, ...setOutdated('artifact') });
      } catch (error) {
        publish(setOutdated('artifact', problemFrom(error, fallback)));
      }
    }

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
    // If they don't agree, one is from another history, so load all of it again. If some activity
    // didn't load, keep the last pair that agreed. The controller checks that it's still right.
    if (!reloadEvents && !snapshot.outdated.events) {
      const pair = confirmable(run, snapshot.events);
      publish(pair ? { confirmable: pair } : startReload());
    }
    if (attemptsDue && !signal.aborted) await loadAttempts();
    if (checkpointsDue && !signal.aborted) await loadCheckpoints();
    const ready = !reloadEvents && !attemptsDue && !checkpointsDue && snapshot.events.length === run.last_sequence;
    if (ready !== snapshot.detailsReady) publish({ detailsReady: ready });
    if (!reloadEvents && !signal.aborted) await loadReports();
    // Results fetch the scored evaluation output only when opened.
    if (run.kind !== 'eval' && !signal.aborted) await loadArtifact(run);
  }

  const polling = startPolling(refresh, () => {
    if (snapshot.missing) return idleDelay;
    const unfinished = !snapshot.run || snapshot.problem || !snapshot.confirmable || Object.keys(snapshot.outdated).length;
    return unfinished || (snapshot.run && isLive(snapshot.run)) ? liveDelay : idleDelay;
  }, wait);
  pages.set(runId, (pages.get(runId) ?? new Set()).add(answered));
  return {
    ...polling,
    stop: () => {
      stopped = true;
      pages.get(runId)?.delete(answered);
      if (!pages.get(runId)?.size) pages.delete(runId);
      polling.stop();
    },
    cancel: shown => void act('cancel', () => sendCancel(client, shown)),
    retry: (shown, start) => void act('retry', () => sendRetry(client, shown, start)),
  };
}
