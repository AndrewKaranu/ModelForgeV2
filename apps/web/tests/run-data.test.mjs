import assert from 'node:assert/strict';
import { test } from 'node:test';
import { setTimeout as delay } from 'node:timers/promises';
import { gpuRun, moduleLoader, readJson } from './support.mjs';

const exampleRuns = readJson('contracts/fixtures/runs/run-api.json').runs.runs;
const offline = () => { throw new TypeError('private network details'); };
const failure = (status, code, message = `${code} message`) => (
  () => Response.json({ code, message, issues: [], total_issues: 0 }, { status }));

/** A controller whose data can change, and whose next response to any request can be replaced. */
class Controller {
  requests = [];
  overrides = [];
  pageSize = 100;
  active = 0;
  mostActive = 0;

  constructor(data = {}) {
    Object.assign(this, { runs: [], run: null, events: [], attempts: [], checkpoints: [], reports: {}, artifact: null }, data);
  }

  /** Replace responses to matching requests. `times` is how many to replace. */
  replace(pattern, respond, times = 1) {
    this.overrides.push({ pattern, respond, times });
  }

  count(pattern) {
    return this.requests.filter(request => pattern.test(request)).length;
  }

  fetch = async request => {
    const url = new URL(request.url);
    const name = decodeURIComponent(url.pathname) + url.search;
    this.requests.push(name);
    this.active += 1;
    this.mostActive = Math.max(this.mostActive, this.active);
    try {
      await null;
      const override = this.overrides.find(item => item.times > 0 && item.pattern.test(name));
      if (!override) return this.respond(url);
      override.times -= 1;
      return await override.respond(() => this.respond(url), request);
    } finally {
      this.active -= 1;
    }
  };

  respond(url) {
    const part = url.pathname.split('/')[4] ?? null;
    const limit = Math.min(Number(url.searchParams.get('limit') ?? 50), this.pageSize);
    if (url.pathname === '/api/runs') return this.page('runs', this.runs, url, limit);
    if (!this.run) return failure(404, 'run_not_found')();
    const [, , , , , attemptId, report] = url.pathname.split('/');
    if (report === 'preflight') {
      return this.reports[attemptId] ? Response.json(this.reports[attemptId]) : failure(404, 'preflight_not_found')();
    }
    if (part === 'artifact') return this.artifact && this.run.artifact ? Response.json(this.artifact) : failure(404, 'artifact_not_found')();
    if (part === 'attempts') return this.page('attempts', this.attempts, url, limit);
    if (part === 'checkpoints') return this.page('checkpoints', this.checkpoints, url, limit);
    if (part === null) return Response.json(this.run);
    const after = Number(url.searchParams.get('after'));
    const found = this.events.filter(event => event.sequence > after);
    const events = found.slice(0, limit);
    return Response.json({ events, next_after: events.at(-1)?.sequence ?? after, has_more: found.length > limit });
  }

  page(name, items, url, limit) {
    const offset = Number(url.searchParams.get('offset') ?? 0);
    return Response.json({
      [name]: items.slice(offset, offset + limit),
      next_offset: offset + limit < items.length ? offset + limit : null,
    });
  }
}

/** The controller for a real GPU run, as it was after its first `last` events. */
function gpuController(label, last) {
  const saved = gpuRun(label);
  const controller = new Controller({
    run: saved.run, events: saved.events, attempts: saved.attempts.toReversed(), checkpoints: saved.checkpoints,
    reports: saved.reports, artifact: saved.model,
  });
  const upTo = sequence => {
    controller.events = saved.events.slice(0, sequence);
    const changes = controller.events.filter(event => event.payload.type === 'state_changed');
    const state = changes.at(-1).payload.to_state;
    const attempt = saved.attempts.find(attempt => attempt.attempt_id === changes.at(-1).attempt_id);
    const live = !['succeeded', 'failed', 'cancelled', 'interrupted'].includes(state);
    controller.run = {
      ...saved.run, state, last_sequence: sequence, attempt_id: attempt.attempt_id, attempt_number: attempt.number,
      worker_active: live,
      error: changes.at(-1).payload.error ?? null,
      // The model is saved with the run once its event has been added.
      artifact: controller.events.findLast(event => event.payload.type === 'artifact_ready')?.payload.manifest ?? null,
    };
  };
  upTo(last ?? saved.events.length);
  return { controller, saved, upTo };
}

/** Run the watcher, but let the test decide when each wait ends. */
function watch(start) {
  const updates = [];
  const delays = [];
  let wake = null;
  let waiting = Promise.withResolvers();
  const wait = (milliseconds, signal) => new Promise(resolve => {
    delays.push(milliseconds);
    const done = () => {
      signal.removeEventListener('abort', done);
      resolve();
    };
    wake = done;
    signal.addEventListener('abort', done);
    waiting.resolve();
  });
  const polling = start(update => updates.push(update), wait);
  const idle = async () => {
    await Promise.race([waiting.promise, delay(5000).then(() => { throw new Error('It never finished refreshing'); })]);
    return updates.at(-1);
  };
  return {
    polling, updates, delays, idle,
    /** End the wait, then wait for the next refresh to finish. */
    async next() {
      await idle();
      waiting = Promise.withResolvers();
      wake();
      return idle();
    },
    /** Expect another refresh, such as after `wake`. */
    expect() { waiting = Promise.withResolvers(); },
  };
}

async function setup(t) {
  const load = await moduleLoader(t);
  const { watchRun, watchRuns } = await load('/src/runs/run-data.ts');
  const { createClient } = await load('/src/api/generated/runs/client/index.ts');
  const client = controller => createClient({ baseUrl: 'http://localhost', fetch: controller.fetch });
  const track = watcher => {
    t.after(() => watcher.polling.stop());
    return watcher;
  };
  return {
    load,
    watchRun: (controller, runId = controller.run.run_id) => track(watch(
      (onChange, wait) => watchRun(client(controller), runId, onChange, wait))),
    watchRuns: (controller, pages = () => 1) => track(watch(
      (onChange, wait) => watchRuns(client(controller), pages, onChange, wait))),
  };
}

const sequences = events => events.map(event => event.sequence);
const range = (first, last) => Array.from({ length: last - first + 1 }, (_, index) => first + index);

function assertComplete(snapshot, saved) {
  assert.deepEqual(snapshot.events, saved.events);
  assert.deepEqual([snapshot.eventsLoaded, snapshot.problem, snapshot.missing, snapshot.outdated], [true, null, false, {}]);
}

test('a long run loads in order, one page at a time, with nothing missing', async t => {
  const { watchRun } = await setup(t);
  const { controller, saved } = gpuController('browsers');
  const watcher = watchRun(controller);
  const snapshot = await watcher.idle();
  assertComplete(snapshot, saved);
  assert.equal(saved.events.length, 916);
  assert.deepEqual(controller.requests.filter(name => name.includes('/events')).map(name => Number(/after=(\d+)/.exec(name)[1])),
    // Each page after the first starts with the last known event, so it adds 99.
    range(0, 9).map(page => page * 99));
  assert.equal(controller.mostActive, 1);
  // The run appears first, then each page of events is added in order.
  assert.deepEqual([watcher.updates[0].run.run_id, watcher.updates[0].events], [saved.run.run_id, []]);
  for (const update of watcher.updates) assert.deepEqual(sequences(update.events), range(1, update.events.length));

  // If nothing has changed, only the run is requested again.
  controller.requests = [];
  await watcher.next();
  assert.deepEqual(controller.requests, [`/api/runs/${saved.run.run_id}`]);
  assert.deepEqual(watcher.delays, [10000, 10000]);
});

test('attempts and checkpoints load every page, in their own order', async t => {
  const { watchRun } = await setup(t);
  const { controller, saved } = gpuController('g8');
  controller.pageSize = 2;
  const snapshot = await watchRun(controller).idle();
  assertComplete(snapshot, saved);
  assert.deepEqual(controller.attempts.map(attempt => attempt.number), [3, 2, 1]);
  assert.deepEqual(snapshot.attempts.map(attempt => attempt.number), [1, 2, 3]);
  assert.deepEqual(snapshot.checkpoints, saved.checkpoints);
});

test('items that move to another page are kept once', async t => {
  const { watchRun } = await setup(t);
  const { controller, saved } = gpuController('g8');
  controller.pageSize = 2;
  // A checkpoint is added between pages, which moves the others along.
  controller.replace(/checkpoints\?offset=2/, respond => {
    controller.checkpoints = [{ ...saved.checkpoints[0], checkpoint_id: 'new' }, ...saved.checkpoints];
    return respond();
  });
  const ids = (await watchRun(controller).idle()).checkpoints.map(checkpoint => checkpoint.checkpoint_id);
  assert.equal(new Set(ids).size, ids.length);
  assert.deepEqual(ids, saved.checkpoints.map(checkpoint => checkpoint.checkpoint_id));
});

test('a controller restart keeps the last state, then continues from the same event', async t => {
  const { watchRun } = await setup(t);
  const { controller, saved, upTo } = gpuController('g4', 40);
  const watcher = watchRun(controller);
  const before = await watcher.idle();
  assert.deepEqual([before.run.state, before.events.length], ['running', 40]);

  controller.replace(/./, offline, 3);
  for (let attempt = 0; attempt < 3; attempt += 1) {
    const during = await watcher.next();
    assert.equal(during.problem.offline, true);
    assert.doesNotMatch(during.problem.message, /private/);
    // Nothing that was already loaded changes, including the time it was loaded.
    for (const part of ['run', 'events', 'attempts', 'checkpoints', 'loadedAt', 'missing']) {
      assert.deepEqual(during[part], before[part], part);
    }
  }
  // Training continued while the controller was stopped.
  upTo(saved.events.length);
  controller.requests = [];
  assertComplete(await watcher.next(), saved);
  // It starts with event 40, to check that it's still the same.
  assert.match(controller.requests[1], /after=39&/);
  assert.deepEqual(watcher.delays.slice(0, 4), [2000, 2000, 2000, 2000]);
  for (const update of watcher.updates) assert.deepEqual(sequences(update.events), range(1, update.events.length));
});

test('events are never newer than the run they are shown with', async t => {
  const { watchRun } = await setup(t);
  const { controller, saved, upTo } = gpuController('g3', 20);
  // The run finishes after its state was loaded, but before its events were.
  controller.replace(/events/, respond => {
    upTo(saved.events.length);
    return respond();
  });
  const watcher = watchRun(controller);
  const first = await watcher.idle();
  assert.deepEqual([first.run.last_sequence, first.events.length], [20, 20]);
  assert.equal(first.events.some(event => event.payload.to_state === 'succeeded'), false);
  assertComplete(await watcher.next(), saved);
});

const badPages = {
  'missing event': events => events.filter((_, index) => index !== 3),
  'repeated event': events => [events[0], ...events],
  'wrong order': events => events.toReversed(),
  'later page': (events, saved) => saved.events.slice(30, 35),
  'another run': events => events.map(event => ({ ...event, run_id: 'other' })),
  'no events': () => [],
};
for (const [name, change] of Object.entries(badPages)) {
  test(`a bad page of events is never shown, and everything is loaded again (${name})`, async t => {
    const { watchRun } = await setup(t);
    const { controller, saved, upTo } = gpuController('g3', 20);
    const watcher = watchRun(controller);
    await watcher.idle();
    upTo(saved.events.length);
    const bad = async (respond, request) => {
      const { events, ...page } = await respond().json();
      // Keep the event that's already known, so that only the new ones are wrong.
      const known = request.url.includes('after=0&') ? 0 : 1;
      return Response.json({ ...page, events: [...events.slice(0, known), ...change(events.slice(known), saved)] });
    };
    // First, every copy is bad. The old activity stays, and is marked as out of date.
    controller.replace(/events/, bad, 2);
    controller.requests = [];
    const during = await watcher.next();
    assert.deepEqual(controller.requests.filter(request => request.includes('events')).map(request => /after=\d+/.exec(request)[0]),
      ['after=19', 'after=0']);
    assert.deepEqual(during.events, saved.events.slice(0, 20));
    assert.match(during.outdated.events.message, /isn’t complete/);
    assert.equal(watcher.delays.at(-1), 2000);
    // It loads all of them again, even though the next page would have been fine.
    controller.requests = [];
    assertComplete(await watcher.next(), saved);
    assert.match(controller.requests[1], /after=0&/);
    for (const update of watcher.updates) assert.deepEqual(sequences(update.events), range(1, update.events.length));
  });
}

test('an old page of events is replaced in the same refresh', async t => {
  const { watchRun } = await setup(t);
  const { controller, saved, upTo } = gpuController('g3', 20);
  const watcher = watchRun(controller);
  await watcher.idle();
  upTo(saved.events.length);
  controller.replace(/events/, () => Response.json({ events: saved.events.slice(0, 5), next_after: 5, has_more: true }));
  assertComplete(await watcher.next(), saved);
  for (const update of watcher.updates) assert.deepEqual(sequences(update.events), range(1, update.events.length));
});

for (const [name, last] of [['back to an earlier attempt', 30], ['within the same attempt', -20]]) {
  test(`if the history gets shorter, all of it is replaced at once (${name})`, async t => {
    const { watchRun } = await setup(t);
    const { controller, saved, upTo } = gpuController('g5');
    controller.pageSize = 10;
    const watcher = watchRun(controller);
    assertComplete(await watcher.idle(), saved);
    // For example, the controller's data was restored from an older backup.
    const kept = last > 0 ? last : saved.events.length + last;
    upTo(kept);
    assert.equal(controller.run.attempt_number === saved.run.attempt_number, last < 0);
    controller.events = controller.events.map(event => ({ ...event, at: '2020-01-01T00:00:00Z' }));
    const start = watcher.updates.length;
    const after = await watcher.next();
    assert.deepEqual(after.events, controller.events);
    for (const update of watcher.updates.slice(start)) assert([saved.events.length, kept].includes(update.events.length));
  });
}

/** Replace every event after `shared`, as if the data was restored from a backup and the run then continued. */
function restore(controller, shared, attemptId) {
  controller.events = controller.events.map(event => (event.sequence <= shared ? event
    : { ...event, at: '2030-01-01T00:00:00Z', attempt_id: attemptId ?? event.attempt_id }));
}

/** Give attempt `number` a new ID everywhere, with its own report and model, as a restored history would. */
function replaceAttempt(controller, number, attemptId) {
  const old = controller.attempts.find(attempt => attempt.number === number).attempt_id;
  controller.attempts = controller.attempts.map(attempt => (attempt.number === number ? { ...attempt, attempt_id: attemptId } : attempt));
  if (controller.reports[old]) controller.reports = { ...controller.reports, [attemptId]: { ...controller.reports[old], attempt_id: attemptId } };
  if (controller.artifact?.attempt_id === old) {
    controller.artifact = { ...controller.artifact, attempt_id: attemptId };
    controller.run = { ...controller.run, artifact: { ...controller.run.artifact, sha256: `restored-${attemptId}` } };
  }
}

const isPartOf = (events, history) => JSON.stringify(events) === JSON.stringify(history.slice(0, events.length));

const replacedRuns = {
  // A higher attempt number would be an ordinary retry, if the history had grown.
  'another attempt': ({ run }) => ({ ...run, attempt_id: 'restored', attempt_number: run.attempt_number + 1 }),
  'another state': ({ run }) => ({ ...run, state: 'finalizing' }),
  'another update time': ({ run }) => ({ ...run, updated_at: '2030-01-01T00:00:00Z' }),
};
for (const [name, change] of Object.entries(replacedRuns)) {
  test(`a replaced history with the same number of events is loaded again (${name})`, async t => {
    const { watchRun } = await setup(t);
    const { controller, saved } = gpuController('g5');
    const watcher = watchRun(controller);
    assertComplete(await watcher.idle(), saved);
    const retry = saved.events.findIndex(event => event.payload.from_state === 'interrupted');
    controller.run = change(controller);
    restore(controller, retry, controller.run.attempt_id);
    replaceAttempt(controller, 2, controller.run.attempt_id);
    const start = watcher.updates.length;

    // Nothing else loads at first. Everything from the old history stays, and is marked as out of date.
    controller.requests = [];
    controller.replace(/events|attempts\?|checkpoints|artifact/, offline, 4);
    const during = await watcher.next();
    assert.deepEqual([during.events, during.reports, during.artifact], [saved.events, saved.reports, saved.model]);
    assert.deepEqual(Object.keys(during.outdated).sort(), ['artifact', 'attempts', 'checkpoints', 'events', 'reports']);
    assert.equal(controller.count(/preflight/), 0);
    assert.equal(watcher.delays.at(-1), 2000);

    const after = await watcher.next();
    assertComplete(after, controller);
    assert.equal(after.attempts.at(-1).attempt_id, controller.run.attempt_id);
    assert.deepEqual([after.reports[controller.run.attempt_id], after.artifact], [controller.reports[controller.run.attempt_id], controller.artifact]);
    // The old activity is never shown as current beside the new run, not even at first.
    for (const update of watcher.updates.slice(start)) {
      if (!isPartOf(update.events, controller.events)) assert(update.outdated.events);
    }
  });
}

test('a replaced history with more events is never added to the old one', async t => {
  const { watchRun } = await setup(t);
  const { controller, saved, upTo } = gpuController('g5', 60);
  controller.pageSize = 10;
  const watcher = watchRun(controller);
  const { events: old } = await watcher.idle();
  upTo(saved.events.length);
  restore(controller, 40);
  const after = await watcher.next();
  assertComplete(after, controller);
  for (const { events } of watcher.updates) assert(isPartOf(events, old) || isPartOf(events, controller.events));
  // The old activity is marked as out of date while the new copy loads.
  assert(watcher.updates.some(({ events, outdated }) => events.length === 60 && outdated.events && outdated.attempts));
});

test('a replacement attempt with more events marks old activity stale immediately', async t => {
  const { watchRun } = await setup(t);
  const { controller, saved, upTo } = gpuController('g5', 60);
  const watcher = watchRun(controller);
  const before = await watcher.idle();
  upTo(saved.events.length);
  const retry = saved.events.findIndex(event => event.payload.from_state === 'interrupted');
  controller.run = { ...controller.run, attempt_id: 'restored' };
  restore(controller, retry, controller.run.attempt_id);
  replaceAttempt(controller, controller.run.attempt_number, controller.run.attempt_id);
  assert.equal(controller.run.attempt_number, before.run.attempt_number);
  const start = watcher.updates.length;

  assertComplete(await watcher.next(), controller);
  const first = watcher.updates[start];
  assert.equal(first.run.attempt_id, 'restored');
  assert.deepEqual(first.events, before.events);
  assert.deepEqual(Object.keys(first.outdated).sort(), ['artifact', 'attempts', 'checkpoints', 'events', 'reports']);
});

test('a history that changes between pages is never mixed', async t => {
  const { watchRun } = await setup(t);
  const { controller, saved } = gpuController('g5');
  controller.pageSize = 10;
  controller.replace(/events/, respond => respond());
  controller.replace(/events/, respond => {
    restore(controller, 5);
    return respond();
  });
  const watcher = watchRun(controller);
  assertComplete(await watcher.idle(), controller);
  for (const { events } of watcher.updates) assert(isPartOf(events, saved.events) || isPartOf(events, controller.events));
});

test('new events, including a retry, never reload the whole history', async t => {
  const { watchRun } = await setup(t);
  const { controller, saved, upTo } = gpuController('g5', 1);
  const watcher = watchRun(controller);
  await watcher.idle();
  controller.requests = [];
  for (let last = 2; last <= saved.events.length; last += 1) {
    upTo(last);
    const { events, outdated } = await watcher.next();
    assert.deepEqual([events.length, outdated], [last, {}]);
  }
  // Each request starts from the last known event, to check that it's still the same.
  assert.deepEqual(controller.requests.filter(name => name.includes('/events')).map(name => Number(/after=(\d+)/.exec(name)[1])),
    range(0, saved.events.length - 2));
  assert(watcher.updates.every(update => !Object.keys(update.outdated).length));
});

for (const part of ['attempts', 'checkpoints']) {
  test(`${part} that fail to load are tried again, even if there are no new events`, async t => {
    const { watchRun } = await setup(t);
    const { controller, saved } = gpuController('g8');
    const pattern = new RegExp(`/${part}\\?`);
    controller.replace(pattern, failure(503, 'run_storage_unavailable', 'Run storage is unavailable.'));
    controller.replace(pattern, offline);
    controller.replace(pattern, () => new Response('', { status: 200 }));
    controller.replace(pattern, () => Response.json({ [part]: [{ ...saved[part][0], run_id: 'other' }], next_offset: null }));
    const watcher = watchRun(controller);
    const first = await watcher.idle();
    assert.deepEqual(first.outdated, { [part]: { offline: false, message: 'Run storage is unavailable.' } });
    assert.deepEqual([first.events.length, first.problem, first[part]], [saved.events.length, null, []]);
    assert.equal(first.attemptsLoaded, part !== 'attempts');
    assert.deepEqual((await watcher.next()).outdated[part].offline, true);
    for (let attempt = 0; attempt < 2; attempt += 1) {
      const failed = await watcher.next();
      assert.deepEqual([Object.keys(failed.outdated), failed[part]], [[part], []]);
    }
    assert.deepEqual(watcher.delays, [2000, 2000, 2000, 2000]);
    const recovered = await watcher.next();
    assert.deepEqual([recovered.outdated, recovered[part].length, recovered.attemptsLoaded], [{}, saved[part].length, true]);
    assert.equal(watcher.delays.at(-1), 10000);
  });
}

test('attempts and checkpoints load again after a retry, a checkpoint, or a worker exit', async t => {
  const { watchRun } = await setup(t);
  const { controller, saved, upTo } = gpuController('g5');
  const find = (type, from = 0) => saved.events.findIndex((event, index) => index >= from && event.payload.type === type);
  const retry = saved.events.findIndex(event => event.payload.from_state === 'interrupted');
  const checkpoint = find('checkpoint_saved');
  upTo(checkpoint - 1);
  const watcher = watchRun(controller);
  await watcher.idle();
  const reloads = async change => {
    change();
    controller.requests = [];
    await watcher.next();
    return [controller.count(/attempts\?/), controller.count(/checkpoints/)];
  };
  // This event is only a metric.
  assert.equal(saved.events[checkpoint - 1].payload.type, 'metric');
  assert.deepEqual(await reloads(() => upTo(checkpoint)), [0, 0]);
  assert.deepEqual(await reloads(() => upTo(checkpoint + 1)), [1, 1]);
  assert.deepEqual(await reloads(() => upTo(retry + 1)), [1, 1]);
  assert.deepEqual(await reloads(() => {}), [0, 0]);
  // Nothing is added to the history when a worker's exit is confirmed.
  assert.deepEqual(await reloads(() => { controller.run = { ...controller.run, worker_active: false }; }), [1, 1]);
});

test('reports and the model load once, as each one is saved', async t => {
  const { watchRun } = await setup(t);
  const { controller, saved, upTo } = gpuController('g5');
  const [first, second] = saved.attempts;
  const ready = type => saved.events.findLastIndex(event => event.payload.type === type) + 1;
  // The first attempt has finished its checks, but the second hasn't started them.
  upTo(saved.events.findIndex(event => event.attempt_id === second.attempt_id));
  const watcher = watchRun(controller);
  const early = await watcher.idle();
  assert.deepEqual([Object.keys(early.reports), early.artifact, early.outdated], [[first.attempt_id], null, {}]);

  upTo(ready('preflight_completed'));
  controller.requests = [];
  const checked = await watcher.next();
  assert.deepEqual(checked.reports, saved.reports);
  assert.deepEqual(controller.requests.filter(name => name.includes('preflight')), [`/api/runs/${saved.run.run_id}/attempts/${second.attempt_id}/preflight`]);
  upTo(ready('artifact_ready'));
  assert.deepEqual((await watcher.next()).artifact, saved.model);
  upTo(saved.events.length);
  controller.requests = [];
  assertComplete(await watcher.next(), saved);
  await watcher.next();
  assert.equal(controller.count(/preflight|artifact/), 0);
});

test('a report that loaded is kept when a later one fails', async t => {
  const { watchRun } = await setup(t);
  const { controller, saved } = gpuController('g5');
  const [first, second] = saved.attempts;
  controller.replace(new RegExp(`${second.attempt_id}/preflight`), failure(503, 'run_storage_unavailable', 'Run storage is unavailable.'));
  const watcher = watchRun(controller);
  const failed = await watcher.idle();
  assert.deepEqual([Object.keys(failed.reports), failed.outdated.reports.message], [[first.attempt_id], 'Run storage is unavailable.']);
  controller.requests = [];
  const recovered = await watcher.next();
  assert.deepEqual([recovered.reports, recovered.outdated], [saved.reports, {}]);
  // Only the report that failed is loaded again.
  assert.deepEqual(controller.requests.filter(name => name.includes('preflight')), [`/api/runs/${saved.run.run_id}/attempts/${second.attempt_id}/preflight`]);
});

test('a failing older report does not block the current report', async t => {
  const { watchRun } = await setup(t);
  const { controller, saved } = gpuController('g5');
  const [older, current] = saved.attempts;
  const olderReport = new RegExp(`${older.attempt_id}/preflight`);
  controller.replace(olderReport, failure(503, 'run_storage_unavailable'), 2);
  const watcher = watchRun(controller);
  const expected = { [current.attempt_id]: saved.reports[current.attempt_id] };
  assert.deepEqual((await watcher.idle()).reports, expected);
  controller.requests = [];
  assert.deepEqual((await watcher.next()).reports, expected);
  assert.equal(controller.count(/preflight/), 1);
  assert.equal(controller.count(olderReport), 1);
  const recovered = await watcher.next();
  assert.deepEqual([recovered.reports, recovered.outdated], [saved.reports, {}]);
});

test('a restored history without any reports isn’t left marked as out of date', async t => {
  const { watchRun } = await setup(t);
  const { controller, saved, upTo } = gpuController('g5');
  const watcher = watchRun(controller);
  assertComplete(await watcher.idle(), saved);
  // Older data was restored, from before the first attempt's checks finished.
  const beforePreflight = saved.events.findIndex(event => event.payload.type === 'preflight_completed');
  upTo(beforePreflight);
  const after = await watcher.next();
  assert.deepEqual([after.outdated, after.reports, after.artifact], [{}, {}, null]);

  // A new preflight event doesn't bring the old report back while the request is pending.
  upTo(beforePreflight + 1);
  const start = watcher.updates.length;
  controller.replace(/preflight/, offline);
  await watcher.next();
  assert(watcher.updates.slice(start).every(update => !Object.keys(update.reports).length));
});

test('reports and the model that fail to load are tried again, even without new events', async t => {
  const { watchRun } = await setup(t);
  const { controller, saved } = gpuController('g8');
  controller.replace(/preflight/, failure(503, 'run_storage_unavailable', 'Run storage is unavailable.'), Object.keys(saved.reports).length);
  controller.replace(/artifact/, offline);
  const watcher = watchRun(controller);
  const first = await watcher.idle();
  assert.deepEqual(first.outdated, {
    reports: { offline: false, message: 'Run storage is unavailable.' },
    artifact: { offline: true, message: 'Could not reach the local controller. Start it or wait for it to reconnect, then retry.' },
  });
  assert.deepEqual([first.reports, first.artifact, first.events.length], [{}, null, saved.events.length]);
  assert.equal(watcher.delays.at(-1), 2000);
  const recovered = await watcher.next();
  assert.deepEqual([recovered.reports, recovered.artifact, recovered.outdated], [saved.reports, saved.model, {}]);
});

test('a report or model from another run or attempt is never shown', async t => {
  const { watchRun } = await setup(t);
  for (const [name, change] of Object.entries({
    'report from another attempt': controller => {
      const [id] = Object.keys(controller.reports);
      controller.reports = { ...controller.reports, [id]: { ...controller.reports[id], attempt_id: 'other' } };
    },
    'report from another run': controller => {
      controller.reports = Object.fromEntries(Object.entries(controller.reports).map(([id, report]) => [id, { ...report, run_id: 'other' }]));
    },
    'model from another run': controller => { controller.artifact = { ...controller.artifact, run_id: 'other' }; },
    'model from an earlier attempt': controller => { controller.artifact = { ...controller.artifact, attempt_id: controller.attempts.at(-1).attempt_id }; },
    'missing model': controller => { controller.artifact = null; },
  })) {
    const { controller } = gpuController('g8');
    change(controller);
    const snapshot = await watchRun(controller).idle();
    const part = name.startsWith('report') ? 'reports' : 'artifact';
    assert(snapshot.outdated[part], name);
    if (part === 'artifact') assert.equal(snapshot.artifact, null, name);
    else assert(Object.values(snapshot.reports).every(report => report.run_id === controller.run.run_id && report.attempt_id !== 'other'), name);
  }
});

test('the model is removed if the run no longer has one', async t => {
  const { watchRun } = await setup(t);
  const { controller, saved, upTo } = gpuController('g3');
  const watcher = watchRun(controller);
  assert.deepEqual((await watcher.idle()).artifact, saved.model);
  // For example, older data was restored.
  upTo(saved.events.findIndex(event => event.payload.type === 'artifact_ready'));
  const after = await watcher.next();
  assert.deepEqual([after.artifact, after.outdated], [null, {}]);
});

test('a missing run is never shown as current, and loads fully if it comes back', async t => {
  const { watchRun } = await setup(t);
  const { controller, saved } = gpuController('g3');
  const watcher = watchRun(controller);
  assertComplete(await watcher.idle(), saved);
  const { run } = controller;
  controller.run = null;
  const missing = await watcher.next();
  assert.deepEqual([missing.missing, missing.run, missing.events, missing.attempts, missing.checkpoints],
    [true, null, [], [], []]);
  assert.equal(watcher.delays.at(-1), 10000);
  // Another 404 doesn't mean that the run is missing.
  controller.replace(/./, () => new Response('', { status: 404 }));
  assert.equal((await watcher.next()).problem.message, 'This run could not be loaded.');
  controller.run = run;
  const back = await watcher.next();
  assertComplete(back, saved);
  assert.equal(back.attempts.length, saved.attempts.length);
});

test('if a missing run comes back without its activity, its attempts and checkpoints still load', async t => {
  const { watchRun } = await setup(t);
  const { controller, saved } = gpuController('g8');
  const watcher = watchRun(controller);
  await watcher.idle();
  const { run } = controller;
  controller.run = null;
  assert.equal((await watcher.next()).missing, true);
  controller.run = run;
  controller.replace(/events/, offline);
  const back = await watcher.next();
  assert.deepEqual([back.events, Object.keys(back.outdated)], [[], ['events']]);
  assert.deepEqual([back.attempts.length, back.checkpoints.length], [saved.attempts.length, saved.checkpoints.length]);
  assertComplete(await watcher.next(), saved);
});

test('invalid JSON is a loading problem, not a lost connection', async t => {
  const { watchRun, watchRuns } = await setup(t);
  const { controller } = gpuController('g3');
  controller.runs = [controller.run];
  const invalid = () => new Response('{"private": ', { headers: { 'Content-Type': 'application/json' } });
  controller.replace(/runs\/[^/]+$/, invalid);
  controller.replace(/runs\?/, invalid);
  assert.deepEqual((await watchRun(controller).idle()).problem, { offline: false, message: 'This run could not be loaded.' });
  assert.deepEqual((await watchRuns(controller).idle()).problem, { offline: false, message: 'Runs could not be loaded.' });
  // The body stops before it's complete.
  const dropped = () => new Response(new ReadableStream({
    start(stream) {
      stream.enqueue(new TextEncoder().encode('{"runs": '));
      stream.error(new TypeError('private network details'));
    },
  }), { headers: { 'Content-Type': 'application/json' } });
  controller.replace(/runs\?/, dropped);
  const { problem } = await watchRuns(controller).idle();
  assert.equal(problem.offline, true);
  assert.doesNotMatch(problem.message, /private/);
});

test('an empty or incorrect run response is never shown', async t => {
  const { watchRun } = await setup(t);
  const { controller, saved } = gpuController('g3');
  const watcher = watchRun(controller);
  const before = await watcher.idle();
  for (const respond of [
    () => new Response('', { status: 200 }), () => Response.json({ ...saved.run, run_id: 'other', state: 'failed' }),
    () => new Response('{"run_id":', { status: 200 }), failure(500, 'unexpected'),
  ]) {
    controller.replace(/./, respond);
    const during = await watcher.next();
    assert.notEqual(during.problem, null);
    assert.deepEqual([during.run, during.loadedAt], [before.run, before.loadedAt]);
  }
});

test('refreshes never overlap, and waking during one causes exactly one more', async t => {
  const { watchRun } = await setup(t);
  const { controller, saved } = gpuController('g3');
  const held = Promise.withResolvers();
  const started = Promise.withResolvers();
  const watcher = watchRun(controller);
  await watcher.idle();
  controller.requests = [];
  controller.replace(/./, async respond => {
    started.resolve();
    await held.promise;
    return respond();
  });
  watcher.expect();
  watcher.polling.wake();
  await started.promise;
  // Becoming visible or coming back online can happen several times in a row.
  for (let wake = 0; wake < 5; wake += 1) watcher.polling.wake();
  await delay(20);
  assert.equal(controller.requests.length, 1);
  held.resolve();
  assertComplete(await watcher.idle(), saved);
  await delay(20);
  assert.equal(controller.requests.length, 2);
  assert.equal(controller.mostActive, 1);
});

test('a late response from another run is never shown', async t => {
  const { watchRun } = await setup(t);
  for (const pattern of [/runs\/[^/]+$/, /events/, /attempts\?/, /checkpoints/, /preflight/, /artifact/]) {
    const { controller } = gpuController('g3');
    const held = Promise.withResolvers();
    const started = Promise.withResolvers();
    let cancelled;
    controller.replace(pattern, async (respond, request) => {
      cancelled = request.signal;
      started.resolve();
      await held.promise;
      return respond();
    });
    const watcher = watchRun(controller);
    await started.promise;
    const { length } = watcher.updates;
    watcher.polling.stop();
    assert.equal(cancelled.aborted, true);
    held.resolve();
    const requests = controller.requests.length;
    await delay(20);
    assert.deepEqual([watcher.updates.length, controller.requests.length], [length, requests], String(pattern));
  }
});

test('a request that never finishes times out', async t => {
  const { watchRun } = await setup(t);
  const { controller } = gpuController('g3');
  const original = AbortSignal.timeout;
  const limits = [];
  AbortSignal.timeout = milliseconds => {
    limits.push(milliseconds);
    return original.call(AbortSignal, 20);
  };
  t.after(() => { AbortSignal.timeout = original; });
  controller.replace(/./, (_, request) => new Promise((_, reject) => {
    request.signal.addEventListener('abort', () => reject(request.signal.reason));
  }));
  const snapshot = await watchRun(controller).idle();
  assert.deepEqual([snapshot.run, snapshot.problem.offline], [null, true]);
  assert.deepEqual(limits, [10000]);
});

test('the run list keeps its open pages, and shows each run once', async t => {
  const { watchRuns } = await setup(t);
  const all = range(1, 120).map(number => ({ ...exampleRuns[0], run_id: `run_${number}`, state: 'succeeded' }));
  const controller = new Controller({ runs: all });
  let pages = 1;
  const watcher = watchRuns(controller, () => pages);
  let list = await watcher.idle();
  assert.deepEqual([list.runs, list.more, list.pages], [all.slice(0, 50), true, 1]);
  assert.deepEqual(watcher.delays, [10000]);

  pages = 2;
  // A new run is added between pages, which moves the last run on page 1 to page 2.
  controller.replace(/offset=50/, respond => {
    controller.runs = [{ ...all[0], run_id: 'new', state: 'running' }, ...all];
    return respond();
  });
  list = await watcher.next();
  assert.deepEqual(list.runs.map(run => run.run_id), all.slice(0, 99).map(run => run.run_id));
  list = await watcher.next();
  assert.deepEqual([list.runs[0].run_id, list.runs.length, list.more], ['new', 100, true]);
  assert.equal(watcher.delays.at(-1), 2000);

  for (const respond of [offline, () => new Response('', { status: 200 })]) {
    // If any page fails, the whole old list stays.
    controller.replace(/offset=50/, respond);
    const failed = await watcher.next();
    assert.deepEqual([failed.runs, failed.loadedAt], [list.runs, list.loadedAt]);
    assert.notEqual(failed.problem, null);
  }
  // A refresh that's already running doesn't include a page that's opened later.
  controller.replace(/offset=0/, respond => {
    pages = 3;
    return respond();
  });
  list = await watcher.next();
  assert.deepEqual([list.pages, list.runs.length, list.more], [2, 100, true]);
  list = await watcher.next();
  assert.equal(list.pages, 3);
  assert.deepEqual([list.runs.length, list.more, list.problem], [121, false, null]);
});

test('waiting ends when the time is up or the signal is aborted', async t => {
  const { load } = await setup(t);
  const { pause } = await load('/src/polling.ts');
  const controller = new AbortController();
  await pause(1, controller.signal);
  const waiting = pause(60000, controller.signal);
  controller.abort();
  await waiting;
  await pause(60000, controller.signal);
});
