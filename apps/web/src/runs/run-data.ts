import {
  getRun, getRunArtifact, getRunAttemptPreflight, listRunAttempts, listRunCheckpoints, listRunEvents, listRuns,
} from '../api/generated/runs';
import type {
  GetRunArtifactResponse, JobRun, PreflightReport, RunAttempt, RunCheckpoint, RunEvent,
} from '../api/generated/runs';
import type { Client } from '../api/generated/runs/client';
import { pause, startPolling } from '../polling';
import type { Polling, Wait } from '../polling';
import { connectionLost, errorCode, requestError } from '../requests';
import type { FailedRequest } from '../requests';
import { isLive } from './run-ui';

const liveDelay = 2000;
const idleDelay = 10000;
const requestTimeout = 10000;
const pageSize = 100;
export const runsPerPage = 50;

export type Problem = { offline: boolean; message: string };

class RequestFailed extends Error {
  constructor(readonly problem: Problem, readonly code: string | null = null) {
    super(problem.message);
  }
}

/**
 * Send one request with a time limit. Any failure becomes a RequestFailed with a message that's
 * safe to show. Once stopped, it sends nothing else, even if an earlier response arrives late.
 */
async function request<Data>(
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
  throw new RequestFailed(
    { offline: connectionLost(result), message: requestError(result, fallback) }, errorCode(result),
  );
}

function problemFrom(error: unknown, fallback: string): Problem {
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
  /** Each attempt's full preflight report, once its checks have finished. Event payloads can be shortened. */
  reports: Partial<Record<string, PreflightReport>>;
  /** The current attempt's model or CPU test result. */
  artifact: RunArtifact | null;
  /** Why each part is out of date. A part that isn't here is up to date. */
  outdated: Partial<Record<Part, Problem>>;
};

export type RunArtifact = GetRunArtifactResponse;
type Part = 'events' | 'attempts' | 'checkpoints' | 'reports' | 'artifact';

export const emptyRun: RunSnapshot = {
  run: null, missing: false, loadedAt: null, problem: null,
  events: [], eventsLoaded: false, attempts: [], attemptsLoaded: false, checkpoints: [], reports: {}, artifact: null,
  outdated: {},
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

const changesDetails = new Set<RunEvent['payload']['type']>(['state_changed', 'attempt_pinned', 'checkpoint_saved']);

/** Keep one run up to date until stopped. It reports nothing after that, even if a request finishes late. */
export function watchRun(
  client: Client, runId: string, onChange: (snapshot: RunSnapshot) => void, wait: Wait = pause,
): Polling {
  const path = { run_id: runId };
  let snapshot = emptyRun;
  // These stay true until they load, even if nothing else changes.
  let attemptsDue = true;
  let checkpointsDue = true;
  let reloadEvents = false;
  // Reports and artifacts never change once saved, so each one is loaded once.
  let loadedReports = new Set<string>();
  let loadedArtifact: string | null = null;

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
      loadedReports = new Set();
      loadedArtifact = null;
      return { outdated: { events: problem, attempts: problem, checkpoints: problem, reports: problem, artifact: problem } };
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
          publish({ events });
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
        publish({ checkpoints, ...setOutdated('checkpoints') });
      } catch (error) {
        publish(setOutdated('checkpoints', problemFrom(error, fallback)));
      }
    }

    async function loadReports() {
      const fallback = 'Some check results could not be loaded.';
      const due = new Set(snapshot.events.flatMap(event => (
        event.payload.type === 'preflight_completed' && !loadedReports.has(event.attempt_id) ? [event.attempt_id] : [])));
      try {
        for (const attemptId of due) {
          const report = await request(signal, fallback, signal => (
            getRunAttemptPreflight({ client, signal, path: { run_id: runId, attempt_id: attemptId } })
          ));
          if (report.run_id !== runId || report.attempt_id !== attemptId) throw new WrongHistory();
          // Show each report as it loads, so a later failure can't lose it.
          publish({ reports: { ...snapshot.reports, [attemptId]: report } });
          if (signal.aborted) return;
          loadedReports.add(attemptId);
        }
        // Every report is loaded, including when a restored history has none to load.
        if (snapshot.outdated.reports) publish(setOutdated('reports'));
      } catch (error) {
        publish(setOutdated('reports', problemFrom(error, fallback)));
      }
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
        loadedReports = new Set();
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
    publish({
      run, missing: false, loadedAt: Date.now(), problem: null,
      ...(previous && wasReplaced(previous, run) ? startReload() : {}),
    });
    await loadEvents(run.last_sequence);
    if (attemptsDue && !signal.aborted) await loadAttempts();
    if (checkpointsDue && !signal.aborted) await loadCheckpoints();
    if (!signal.aborted) await loadReports();
    if (!signal.aborted) await loadArtifact(run);
  }

  return startPolling(refresh, () => {
    if (snapshot.missing) return idleDelay;
    const unfinished = !snapshot.run || snapshot.problem || Object.keys(snapshot.outdated).length;
    return unfinished || (snapshot.run && isLive(snapshot.run)) ? liveDelay : idleDelay;
  }, wait);
}
