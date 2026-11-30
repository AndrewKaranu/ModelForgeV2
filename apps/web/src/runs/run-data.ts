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
import { isLive, stateStatus } from './run-ui';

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

function wasRefused({ response }: FailedRequest, code: string | null) {
  // Other server errors can happen after the change was saved.
  return response !== undefined && !response.ok && (response.status < 500 || code === 'training_unavailable');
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
};

export type RunWatcher = Polling & {
  cancel: () => void;
  /** Start a new attempt, but only if the run is still interrupted on this one. */
  retry: (attemptId: string, start: RetryRunRequest) => void;
};

/** What to say until the run has been loaded again, and then what the loaded run shows. Null means that it worked. */
type Reply = { message: string | null; result: (run: JobRun) => string | null };

export type RunArtifact = GetRunArtifactResponse;
type Part = 'events' | 'attempts' | 'checkpoints' | 'reports' | 'artifact';

export const emptyRun: RunSnapshot = {
  run: null, missing: false, loadedAt: null, problem: null,
  events: [], eventsLoaded: false, attempts: [], attemptsLoaded: false, checkpoints: [], checkpointsLoaded: false,
  detailsReady: false, history: 0, action: null, reports: {}, artifact: null, outdated: {},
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

const replyLost = 'The controller’s reply was lost, so this may have worked. Checking the run…';

/** A request that certainly changed nothing. */
const notDone = (message: string): Reply => ({ message, result: () => message });

async function sendCancel(client: Client, runId: string): Promise<Reply> {
  const fallback = 'The run couldn’t be cancelled.';
  const ended = (run: JobRun) => `This run had already ended, so it wasn’t cancelled. Its state is “${stateStatus(run.state, run.kind).label}”.`;
  try {
    // This isn't stopped when the user leaves the page, because they already confirmed it.
    const reply = await request(new AbortController().signal, fallback, signal => (
      cancelRun({ client, signal, path: { run_id: runId } })
    ));
    if (reply.run_id !== runId) throw new RequestFailed({ offline: false, message: fallback });
    return { message: null, result: () => (reply.state === 'cancelled' ? null : ended(reply)) };
  } catch (error) {
    if (error instanceof RequestFailed && error.refused) return notDone(error.message);
    return {
      message: replyLost,
      result: run => (run.state === 'cancelled' ? null : run.state === 'succeeded' || run.state === 'failed' ? ended(run)
        : 'The run hasn’t been cancelled. The request may not have arrived, so you can try again.'),
    };
  }
}

async function sendRetry(client: Client, runId: string, attemptId: string, start: RetryRunRequest): Promise<Reply> {
  const path = { run_id: runId };
  const { signal: keepGoing } = new AbortController();
  // A retry doesn't say which attempt it follows. Check just before sending it, so that an old page
  // can't start another attempt after one that it hasn't shown.
  try {
    const run = await request(keepGoing, 'This run could not be loaded.', signal => getRun({ client, signal, path }));
    if (run.run_id !== runId) throw new RequestFailed({ offline: false, message: 'This run could not be loaded.' });
    if (run.state !== 'interrupted' || run.attempt_id !== attemptId) {
      return notDone('This run has changed, so the retry wasn’t sent. Check its current state first.');
    }
  } catch (error) {
    return notDone(`${problemFrom(error, 'This run could not be loaded.').message} The retry wasn’t sent.`);
  }
  const fallback = 'The run couldn’t be retried.';
  try {
    const reply = await request(keepGoing, fallback, signal => retryRun({ client, signal, path, body: start }));
    if (reply.run_id !== runId || reply.attempt_id === attemptId) throw new RequestFailed({ offline: false, message: fallback });
    return { message: null, result: () => null };
  } catch (error) {
    if (error instanceof RequestFailed && error.refused) return notDone(error.message);
    // Never send it again automatically. If the first one worked, that could start two attempts.
    return {
      message: replyLost,
      result: run => (run.attempt_id !== attemptId ? null
        : 'A new attempt hasn’t started. The request may not have arrived, so you can try again.'),
    };
  }
}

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
  // Counts requests for the run. A request that started before a reply can't show what the reply changed.
  let runRequests = 0;
  let unchecked: { after: number; reply: Reply } | null = null;
  let stopped = false;

  function setAction(action: RunAction | null) {
    if (stopped) return;
    snapshot = { ...snapshot, action };
    onChange(snapshot);
  }

  async function act(kind: RunAction['kind'], send: () => Promise<Reply>) {
    if (stopped || (snapshot.action && snapshot.action.status !== 'finished')) return;
    const sending: RunAction = { kind, status: 'sending', message: null };
    setAction(sending);
    const reply = await send();
    // If the run went missing, this was removed. A late reply must not finish another action.
    if (snapshot.action !== sending) return;
    unchecked = { after: runRequests, reply };
    setAction({ kind, status: 'checking', message: reply.message });
    polling.wake();
  }

  /** The action to show with a newly loaded run. `number` is that request's place in `runRequests`. */
  function actionWith(run: JobRun, number: number): RunAction | null {
    const { action, run: previous } = snapshot;
    if (!action || action.status === 'sending') return action;
    if (action.status === 'finished') {
      // A message about an earlier state doesn't apply to this one.
      return previous && (run.attempt_id !== previous.attempt_id || run.state !== previous.state) ? null : action;
    }
    if (!unchecked || number <= unchecked.after) return action;
    const message = unchecked.reply.result(run);
    unchecked = null;
    // A refused retry can mean that a checkpoint was removed without any new events.
    attemptsDue = checkpointsDue = true;
    return message === null ? null : { ...action, status: 'finished', message };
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
        history: snapshot.history + 1, detailsReady: false,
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

    const fallback = 'This run could not be loaded.';
    const number = runRequests += 1;
    let run: JobRun;
    try {
      run = await request(signal, fallback, signal => getRun({ client, signal, path }));
      // An empty response becomes {}, so check that this is the run that was requested.
      if (run.run_id !== runId) throw new RequestFailed({ offline: false, message: fallback });
    } catch (error) {
      if (error instanceof RequestFailed && error.code === 'run_not_found') {
        // Don't keep showing an old copy as if this controller still had it. If the run comes
        // back, load all of it again.
        attemptsDue = checkpointsDue = true;
        reloadEvents = false;
        loadedArtifact = null;
        publish({ ...emptyRun, missing: true });
      } else {
        publish({ problem: problemFrom(error, fallback) });
      }
      return;
    }

    const previous = snapshot.run;
    if (previous && (run.attempt_id !== previous.attempt_id || run.worker_active !== previous.worker_active)) {
      attemptsDue = checkpointsDue = true;
    }
    const action = actionWith(run, number);
    publish({
      run, missing: false, loadedAt: Date.now(), problem: null, action,
      detailsReady: snapshot.detailsReady && !attemptsDue && !checkpointsDue && run.last_sequence === previous?.last_sequence,
      ...(previous && wasReplaced(previous, run) ? startReload() : {}),
    });
    await loadEvents(run.last_sequence);
    if (attemptsDue && !signal.aborted) await loadAttempts();
    if (checkpointsDue && !signal.aborted) await loadCheckpoints();
    const ready = !reloadEvents && !attemptsDue && !checkpointsDue && snapshot.events.length === run.last_sequence;
    if (ready !== snapshot.detailsReady) publish({ detailsReady: ready });
    if (!reloadEvents && !signal.aborted) await loadReports();
    if (!signal.aborted) await loadArtifact(run);
  }

  const polling = startPolling(refresh, () => {
    if (snapshot.missing) return idleDelay;
    const unfinished = !snapshot.run || snapshot.problem || Object.keys(snapshot.outdated).length;
    return unfinished || (snapshot.run && isLive(snapshot.run)) ? liveDelay : idleDelay;
  }, wait);
  return {
    ...polling,
    stop: () => {
      stopped = true;
      polling.stop();
    },
    cancel: () => void act('cancel', () => sendCancel(client, runId)),
    retry: (attemptId, start) => void act('retry', () => sendRetry(client, runId, attemptId, start)),
  };
}
