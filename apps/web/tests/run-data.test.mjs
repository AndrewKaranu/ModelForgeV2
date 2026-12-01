import assert from 'node:assert/strict';
import { once } from 'node:events';
import { createServer } from 'node:http';
import { test } from 'node:test';
import { setTimeout as delay } from 'node:timers/promises';
import { gpuRun, moduleLoader, readJson, watch } from './support.mjs';

const exampleRuns = readJson('contracts/fixtures/runs/run-api.json').runs.runs;
const offline = () => { throw new TypeError('private network details'); };
const failure = (status, code, message = `${code} message`) => (
  () => Response.json({ code, message, issues: [], total_issues: 0 }, { status }));

/** A controller whose data can change, and whose next response to any request can be replaced. */
class Controller {
  requests = [];
  /** Each POST that reached the controller, with its body. */
  posts = [];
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
    this.requests.push(request.method === 'GET' ? name : `${request.method} ${name}`);
    const body = request.method === 'GET' ? null : await request.clone().text();
    this.active += 1;
    this.mostActive = Math.max(this.mostActive, this.active);
    try {
      await null;
      const override = this.overrides.find(item => item.times > 0 && item.pattern.test(name));
      const respond = () => {
        if (request.method === 'GET') return this.respond(url);
        this.posts.push([url.pathname, body ? JSON.parse(body) : null]);
        return this.change(url.pathname.split('/')[4], JSON.parse(body));
      };
      if (!override) return respond();
      override.times -= 1;
      return await override.respond(respond, request);
    } finally {
      this.active -= 1;
    }
  };

  /** What the real controller checks first. Returns the refusal, if there is one. */
  refuse(action, { expected_attempt_id, expected_event }) {
    const { run, events } = this;
    if (run.attempt_id !== expected_attempt_id) return 'attempt_changed';
    const saved = events.find(event => event.sequence === expected_event.sequence);
    if (saved?.attempt_id !== run.attempt_id || JSON.stringify(saved) !== JSON.stringify(expected_event)) return 'run_changed';
    if (action === 'retry') return run.state === 'interrupted' && saved.sequence !== run.last_sequence ? 'run_changed' : null;
    const working = ['validating', 'running', 'finalizing'];
    const before = events.find(event => event.sequence > saved.sequence && event.payload.type === 'state_changed')?.payload.from_state
      ?? run.state;
    const ended = ['succeeded', 'failed', 'cancelled'].includes(run.state);
    return ended || before === run.state || (working.includes(before) && working.includes(run.state)) ? null : 'run_changed';
  }

  /** Cancel or retry, with the controller's own rules. Without a body, it's a change from another page. */
  change(action, body) {
    const { run } = this;
    const refusal = body && this.refuse(action, body);
    if (refusal) return failure(409, refusal)();
    if (action === 'retry') {
      if (run.state !== 'interrupted') return failure(409, 'run_not_interrupted')();
      const number = run.attempt_number + 1;
      this.move('queued', { attempt_id: `retry_${number}`, attempt_number: number, worker: null, error: null });
      this.attempts = [{ ...this.attempts[0], attempt_id: `retry_${number}`, number, resolved_config: null }, ...this.attempts];
    } else if (!['succeeded', 'failed', 'cancelled'].includes(run.state)) {
      this.move('cancelled');
    }
    return Response.json(this.run);
  }

  /** Change the run's state and add its event together, as the real controller does. */
  move(state, change = {}) {
    const last_sequence = this.run.last_sequence + 1;
    const from_state = this.run.state;
    this.run = { ...this.run, ...change, state, last_sequence, updated_at: `changed-${last_sequence}` };
    this.events = [...this.events, {
      ...this.events.at(-1), attempt_id: this.run.attempt_id, sequence: last_sequence,
      payload: { type: 'state_changed', from_state, to_state: state, error: this.run.error },
    }];
  }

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
    client,
    /** Pages that share a client are pages in the same app. */
    watchRun: (controller, runId = controller.run.run_id, shared = client(controller)) => track(watch(
      (onChange, wait) => watchRun(shared, runId, onChange, wait))),
    watchRuns: (controller, pages = () => 1) => track(watch(
      (onChange, wait) => watchRuns(client(controller), pages, onChange, wait))),
  };
}

async function until(condition) {
  const deadline = Date.now() + 5000;
  while (!condition()) {
    if (Date.now() > deadline) throw new Error('Timed out');
    await delay(5);
  }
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
  assert(watcher.updates.every(update => update.events.length <= update.run.last_sequence));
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
    // Its last state change always has the run's state.
    const last = controller.events.findLastIndex(event => event.payload.type === 'state_changed');
    const { payload } = controller.events[last];
    controller.events = controller.events.with(last, { ...controller.events[last], payload: { ...payload, to_state: controller.run.state } });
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

// ==================== Cancel and retry ====================

const fromStart = { start_from: 'beginning' };
/** What the page shows when the user confirms. */
const shown = watcher => watcher.updates.findLast(update => update.run).confirmable;
const expected = ({ event }) => ({ expected_attempt_id: event.attempt_id, expected_event: event });
// Without this, the client doesn't read the response as JSON.
const json = { 'Content-Type': 'application/json' };
const dropped = async respond => {
  await respond();
  throw new TypeError('private network details');
};
// G8's first attempt is interrupted after event 33.
const interrupted = () => gpuController('g8', 33);

test('cancelling waits for a newer copy of the run before it finishes', async t => {
  const { watchRun } = await setup(t);
  const { controller } = gpuController('g8', 20);
  const watcher = watchRun(controller);
  await watcher.idle();

  // This refresh reads the run before the cancel reaches the controller, but its answer arrives afterwards.
  const oldRun = Response.json(controller.run);
  const held = Promise.withResolvers();
  controller.replace(/\/runs\/[^/]+$/, async () => {
    await held.promise;
    return oldRun;
  });
  watcher.expect();
  watcher.polling.wake();
  await until(() => controller.overrides[0].times === 0);
  const confirmed = shown(watcher);
  watcher.polling.cancel(confirmed);
  // Another click while it's being sent does nothing.
  watcher.polling.cancel(shown(watcher));
  await until(() => watcher.updates.at(-1).action?.status === 'checking');
  held.resolve();
  const snapshot = await watcher.idle();
  // The old copy loaded after the reply, but it didn't finish the action.
  const replied = watcher.updates.findIndex(update => update.action?.status === 'checking');
  const after = watcher.updates.slice(replied);
  assert(after.filter(update => update.run.state === 'running').length > 1, 'the old copy never loaded');
  assert(after.every(update => update.action !== null || update.run.state === 'cancelled'));
  assert.deepEqual([snapshot.run.state, snapshot.action], ['cancelled', null]);
  assert.deepEqual(controller.posts, [[`/api/runs/${snapshot.run.run_id}/cancel`, expected(confirmed)]]);
  assert(watcher.updates.every(update => update.action?.status !== 'finished'));
});

test('a run that ended before it could be cancelled is never described as cancelled', async t => {
  const { watchRun } = await setup(t);
  for (const when of ['before it’s confirmed', 'while it’s being sent']) {
    const { controller, upTo } = gpuController('g8', 70);
    const watcher = watchRun(controller);
    await watcher.idle();
    if (when === 'before it’s confirmed') upTo(71);
    else {
      controller.replace(/cancel$/, respond => {
        upTo(71);
        return respond();
      });
    }
    watcher.expect();
    watcher.polling.cancel(shown(watcher));
    const { run, action } = await watcher.idle();
    assert.equal(run.state, 'succeeded', when);
    assert.deepEqual(action, {
      kind: 'cancel', status: 'finished', warning: null, uncertain: false,
      message: 'This run had already ended, so it wasn’t cancelled. Its state is “Succeeded”.',
    }, when);
    assert.equal(controller.posts.length, 1);
  }
});

test('cancelling never affects an attempt, a history or an outcome that wasn’t shown', async t => {
  const { watchRun } = await setup(t);
  const cancel = async (controller, change) => {
    const watcher = watchRun(controller);
    await watcher.idle();
    const confirmed = shown(watcher);
    change();
    watcher.expect();
    watcher.polling.cancel(confirmed);
    const result = await watcher.idle();
    // It sends exactly what was shown, and leaves the decision to the controller.
    assert.deepEqual(controller.posts, [[`/api/runs/${result.run.run_id}/cancel`, expected(confirmed)]]);
    return result;
  };
  // Another page started attempt 2, which looks the same except for its attempt.
  let { controller } = interrupted();
  let result = await cancel(controller, () => {
    controller.change('retry');
    controller.move('interrupted');
  });
  assert.deepEqual([result.run.attempt_number, result.run.state, result.action.message, result.action.uncertain],
    [2, 'interrupted', 'attempt_changed message', false]);

  // The user was told that a queued attempt wouldn't start, but it has.
  ({ controller } = gpuController('g8', 1));
  result = await cancel(controller, () => controller.move('validating'));
  assert.deepEqual([result.run.state, result.action.message], ['validating', 'run_changed message']);

  // A restored backup has the same attempt, state and event number, or has gone further.
  for (const extra of [0, 1]) {
    ({ controller } = gpuController('g8', 20));
    result = await cancel(controller, () => {
      controller.events = controller.events.map(event => (event.sequence > 10 ? { ...event, at: '2026-11-01T00:00:00Z' } : event));
      if (extra) controller.events.push({ ...controller.events.at(-1), sequence: 21 });
      controller.run = { ...controller.run, last_sequence: 20 + extra, updated_at: '2026-11-01T00:00:01Z' };
    });
    assert.deepEqual([result.run.state, result.action.message], ['running', 'run_changed message']);
  }

  // Training that has continued still stops, as the user was told.
  ({ controller } = gpuController('g8', 20));
  result = await cancel(controller, () => controller.move('finalizing'));
  assert.deepEqual([result.run.state, result.action], ['cancelled', null]);

  // If someone else has already cancelled it, that's what the user wanted.
  ({ controller } = interrupted());
  result = await cancel(controller, () => controller.move('cancelled'));
  assert.deepEqual([result.run.state, result.action], ['cancelled', null]);
});

test('a lost reply is never sent again, and the next copy of the run shows what happened', async t => {
  const { watchRun } = await setup(t);
  const lost = 'The controller’s reply was lost, so this may have worked. Checking the run…';
  const cases = [
    // [what happens to the request, whether the change was saved]
    ['the reply is dropped', dropped, true],
    ['the reply is empty', async respond => { await respond(); return new Response(''); }, true],
    ['the reply only has the run ID', async respond => { await respond(); return Response.json({ run_id: gpuRun('g8').run.run_id }); }, true],
    ['the reply is from another state', async respond => Response.json({ ...await (await respond()).json(), state: 'running' }), true],
    ['the reply is an unknown client error', async respond => { await respond(); return new Response('private', { status: 408 }); }, true],
    ['the reply has an unknown code', async respond => { await respond(); return failure(409, 'something_new', 'private')(); }, true],
    ['the reply is an unknown server error', async respond => { await respond(); return new Response('private', { status: 500 }); }, true],
    ['the reply isn’t valid JSON', async respond => { await respond(); return new Response('{"private": ', { headers: json }); }, true],
    ['saving may have failed', failure(503, 'run_storage_unavailable'), false],
    ['the request never arrives', offline, false],
  ];
  for (const [name, respond, saved] of cases) {
    for (const kind of ['cancel', 'retry']) {
      const { controller } = interrupted();
      const { attempt_id: attemptId } = controller.run;
      const watcher = watchRun(controller);
      await watcher.idle();
      controller.replace(/(cancel|retry)$/, respond);
      watcher.expect();
      if (kind === 'cancel') watcher.polling.cancel(shown(watcher));
      else watcher.polling.retry(shown(watcher), fromStart);
      const { run, action } = await watcher.idle();
      const label = `${kind}: ${name}`;
      assert(watcher.updates.some(update => update.action?.status === 'checking' && update.action.message === lost), label);
      assert.equal(controller.count(/^POST/), 1, label);
      assert.equal(run.state, !saved ? 'interrupted' : kind === 'cancel' ? 'cancelled' : 'queued', label);
      // It only says what the run showed, never that a lost request worked, failed or is safe to repeat.
      if (saved && kind === 'cancel') assert.equal(action, null, label);
      else {
        assert.deepEqual([action.status, action.uncertain], ['finished', true], label);
        assert.match(action.message, saved
          ? /^The reply to your retry was lost\. When last checked, the run was on attempt 2, which your retry or another page could have started\./
          : kind === 'cancel' ? /the run’s state was “Interrupted”, but the request could still arrive and cancel it\.$/
          : /no new attempt had started, but the request could still arrive\. If you retry again now, only one of the two requests can start an attempt\.$/, label);
      }
      assert(!JSON.stringify(watcher.updates).includes('private'), label);
    }
  }
});

test('while the controller is unreachable, a lost reply stays unknown and nothing else can be sent', async t => {
  const { watchRun } = await setup(t);
  const { controller } = interrupted();
  const watcher = watchRun(controller);
  await watcher.idle();
  const confirmed = shown(watcher);
  // The retry is saved, but its reply and the next three copies of the run are lost.
  controller.replace(/retry$/, async respond => {
    await respond();
    controller.replace(/./, offline, 3);
    return offline();
  });
  watcher.expect();
  watcher.polling.retry(confirmed, fromStart);
  let snapshot = await watcher.idle();
  for (let refresh = 1; refresh <= 3; refresh += 1) {
    assert.deepEqual([snapshot.action.status, snapshot.run.state, snapshot.problem.offline], ['checking', 'interrupted', true]);
    assert.equal(watcher.delays.at(-1), 2000);
    watcher.polling.retry(confirmed, fromStart);
    watcher.polling.cancel(confirmed);
    assert.equal(controller.count(/^POST/), 1);
    snapshot = await watcher.next();
  }
  assert.deepEqual([snapshot.action.status, snapshot.run.state, snapshot.run.attempt_number], ['finished', 'queued', 2]);
  assert.equal(controller.count(/^POST/), 1);
});

test('a retry sends exactly the chosen start, and only for the attempt and history that were shown', async t => {
  const { watchRun } = await setup(t);
  for (const start of [fromStart, { start_from: 'checkpoint', checkpoint_id: 'ckpt' }]) {
    const { controller } = interrupted();
    const { run_id: runId } = controller.run;
    const watcher = watchRun(controller);
    await watcher.idle();
    const confirmed = shown(watcher);
    watcher.expect();
    watcher.polling.retry(confirmed, start);
    const { run, action, attempts, detailsReady } = await watcher.idle();
    assert.deepEqual(controller.posts, [[`/api/runs/${runId}/retry`, { ...start, ...expected(confirmed) }]]);
    assert.deepEqual([run.state, run.attempt_number, action, detailsReady], ['queued', 2, null, true]);
    assert(attempts.some(attempt => attempt.attempt_id === run.attempt_id));
  }

  const retryAgain = controller => {
    controller.change('retry');
    controller.move('interrupted', { error: { code: 'gpu_busy', message: 'Busy', retryable: true } });
  };
  for (const [change, message, state, number] of [
    [controller => controller.change('cancel'), 'run_not_interrupted message', 'cancelled', 1],
    // Attempt 2 was interrupted too, so only the attempt shows that this isn't the same retry.
    [retryAgain, 'attempt_changed message', 'interrupted', 2],
    [controller => {
      controller.events = controller.events.with(-1, { ...controller.events.at(-1), at: '2026-11-01T00:00:00Z' });
      controller.run = { ...controller.run, updated_at: '2026-11-01T00:00:01Z' };
    }, 'run_changed message', 'interrupted', 1],
  ]) {
    const { controller } = interrupted();
    const watcher = watchRun(controller);
    await watcher.idle();
    const confirmed = shown(watcher);
    change(controller);
    watcher.expect();
    watcher.polling.retry(confirmed, fromStart);
    const { run, action } = await watcher.idle();
    assert.deepEqual([run.state, run.attempt_number, action.message, action.uncertain], [state, number, message, false]);
    // The message goes away once the run changes again.
    if (state !== 'interrupted') continue;
    controller.change('retry');
    assert.equal((await watcher.next()).action, null);
  }
});

test('a refused request shows the controller’s reason, and loads the choices again', async t => {
  const { watchRun } = await setup(t);
  for (const [status, code] of [[404, 'checkpoint_not_found'], [409, 'run_not_interrupted'], [503, 'training_unavailable'],
    [409, 'attempt_changed'], [409, 'run_changed']]) {
    const { controller } = interrupted();
    const watcher = watchRun(controller);
    await watcher.idle();
    const before = controller.count(/\/checkpoints/);
    // The files were removed, but that doesn't add an event.
    controller.checkpoints = controller.checkpoints.map(checkpoint => ({ ...checkpoint, available: false }));
    controller.replace(/retry$/, failure(status, code, 'The controller’s reason.'));
    watcher.expect();
    watcher.polling.retry(shown(watcher), { start_from: 'checkpoint', checkpoint_id: 'ckpt' });
    const { action, checkpoints, detailsReady } = await watcher.idle();
    assert.deepEqual(action, { kind: 'retry', status: 'finished', message: 'The controller’s reason.', warning: null, uncertain: false });
    // It's never described as possibly having worked.
    assert(watcher.updates.every(update => !update.action?.message || update.action.message === 'The controller’s reason.'));
    assert.deepEqual([controller.count(/\/checkpoints/), detailsReady], [before + 1, true]);
    assert(checkpoints.every(checkpoint => !checkpoint.available));
    // It can be tried again.
    watcher.expect();
    watcher.polling.retry(shown(watcher), fromStart);
    assert.equal((await watcher.idle()).run.state, 'queued');
  }
});

test('a message about one attempt never stays on the next, even in the same state', async t => {
  const { watchRun } = await setup(t);
  const { controller } = interrupted();
  const watcher = watchRun(controller);
  await watcher.idle();
  controller.replace(/retry$/, failure(503, 'training_unavailable', 'The controller’s reason.'));
  watcher.expect();
  watcher.polling.retry(shown(watcher), fromStart);
  assert.equal((await watcher.idle()).action.message, 'The controller’s reason.');
  // It stays while nothing changes.
  assert.equal((await watcher.next()).action.message, 'The controller’s reason.');
  controller.change('retry');
  controller.move('interrupted');
  const { run, action } = await watcher.next();
  assert.deepEqual([run.state, run.attempt_number, action], ['interrupted', 2, null]);
});

test('a lost-reply warning stays after leaving, a missing run, or a later refusal', async t => {
  const { client, watchRun } = await setup(t);
  const { controller } = interrupted();
  const shared = client(controller);
  const { run } = controller;
  const first = watchRun(controller, run.run_id, shared);
  await first.idle();
  controller.replace(/retry$/, offline);
  first.expect();
  first.polling.retry(shown(first), fromStart);
  const warning = (await first.idle()).action;
  assert.deepEqual([warning.kind, warning.status, warning.uncertain], ['retry', 'finished', true]);

  // It's still true after the user leaves and comes back, or the run goes missing for a while.
  first.polling.stop();
  const second = watchRun(controller, run.run_id, shared);
  assert.deepEqual((await second.idle()).action, warning);
  controller.run = null;
  await second.next();
  controller.run = run;
  assert.deepEqual((await second.next()).action, warning);

  // A later request that's refused doesn't settle the first one.
  controller.replace(/cancel$/, failure(503, 'training_unavailable', 'The controller’s reason.'));
  second.expect();
  second.polling.cancel(shown(second));
  const both = (await second.idle()).action;
  assert.deepEqual([both.message, both.uncertain], [`The controller’s reason. ${warning.message}`, true]);
  // Only the warning stays after leaving again.
  second.polling.stop();
  const third = watchRun(controller, run.run_id, shared);
  assert.deepEqual((await third.idle()).action, warning);

  // It goes away once the run ends, and doesn't come back.
  controller.change('cancel');
  assert.equal((await third.next()).action, null);
  third.polling.stop();
  assert.equal((await watchRun(controller, run.run_id, shared).idle()).action, null);
});

test('a lost request can’t affect a new attempt, so its warning changes to say that', async t => {
  const { watchRun } = await setup(t);
  for (const kind of ['cancel', 'retry']) {
    const { controller } = interrupted();
    const watcher = watchRun(controller);
    await watcher.idle();
    let send;
    controller.replace(new RegExp(`${kind}$`), respond => {
      send = respond;
      return offline();
    });
    watcher.expect();
    if (kind === 'cancel') watcher.polling.cancel(shown(watcher));
    else watcher.polling.retry(shown(watcher), fromStart);
    assert.match((await watcher.idle()).action.message, /could still arrive/);
    controller.change('retry');
    const { run, action } = await watcher.next();
    assert.deepEqual([run.attempt_number, action.uncertain], [2, true]);
    const message = kind === 'cancel'
      ? 'The reply to your cancel request was lost. When last checked, the run had changed, so that request can’t cancel it any more. Its state was “Queued”.'
      : 'The reply to your retry was lost. When last checked, the run was on attempt 2, which your retry or another page could have started. Check where it started before you continue. That request can’t start another attempt.';
    assert.equal(action.message, message);

    // The late request changes nothing, even if the new attempt has been interrupted too.
    controller.move('interrupted');
    assert.equal((await (await send()).json()).code, 'attempt_changed');
    const later = await watcher.next();
    assert.deepEqual([later.run.attempt_number, later.run.state, later.action.message], [2, 'interrupted', message]);
    // This is no longer about the current attempt, so it goes away.
    controller.change('retry');
    assert.equal((await watcher.next()).action, null);
  }
});

test('a lost request never seems to apply to another attempt that looks the same', async t => {
  const { watchRun } = await setup(t);
  for (const kind of ['cancel', 'retry']) {
    const { controller } = interrupted();
    const watcher = watchRun(controller);
    await watcher.idle();
    controller.replace(new RegExp(`${kind}$`), offline);
    watcher.expect();
    if (kind === 'cancel') watcher.polling.cancel(shown(watcher));
    else watcher.polling.retry(shown(watcher), fromStart);
    await watcher.idle();
    if (kind === 'cancel') {
      // The page doesn't see attempt 2 until it has been interrupted too.
      controller.change('retry');
      controller.move('interrupted');
    } else {
      // A restored history has another attempt, but the same number of events.
      controller.events = controller.events.map(event => ({ ...event, attempt_id: 'other' }));
      controller.run = { ...controller.run, attempt_id: 'other', updated_at: '2026-11-01T00:00:01Z' };
    }
    const { action } = await watcher.next();
    assert.match(action.message, kind === 'cancel' ? /can’t cancel it any more/ : /That request can’t start another attempt\.$/);
    assert.doesNotMatch(action.message, /could still arrive/);
  }
});

test('a lost cancel can’t do something else, so its warning says that it no longer applies', async t => {
  const { watchRun } = await setup(t);
  const { controller } = gpuController('g8', 20);
  const watcher = watchRun(controller);
  await watcher.idle();
  let send;
  controller.replace(/cancel$/, respond => {
    send = respond;
    return offline();
  });
  watcher.expect();
  watcher.polling.cancel(shown(watcher));
  await watcher.idle();
  controller.move('interrupted');
  assert.match((await watcher.next()).action.message, /that request can’t cancel it any more\. Its state was “Interrupted”\.$/);
  assert.equal((await (await send()).json()).code, 'run_changed');
});

test('if a second retry works, the first one’s warning goes away', async t => {
  const { watchRun } = await setup(t);
  const { controller } = interrupted();
  const watcher = watchRun(controller);
  await watcher.idle();
  controller.replace(/retry$/, offline);
  watcher.expect();
  watcher.polling.retry(shown(watcher), fromStart);
  assert.equal((await watcher.idle()).action.uncertain, true);
  watcher.expect();
  watcher.polling.retry(shown(watcher), fromStart);
  const { run, action } = await watcher.idle();
  assert.deepEqual([run.attempt_number, action], [2, null]);
});

test('an older copy of the run never changes what’s known about a lost request', async t => {
  const { client, watchRun } = await setup(t);
  const { controller } = interrupted();
  const shared = client(controller);
  const old = watchRun(controller, controller.run.run_id, shared);
  await old.idle();
  // This page's copy is from before the retry, but it arrives last.
  const copy = Response.json(controller.run);
  const held = Promise.withResolvers();
  controller.replace(/\/runs\/[^/]+$/, async () => {
    await held.promise;
    return copy;
  });
  old.expect();
  old.polling.wake();
  await until(() => controller.overrides[0].times === 0);
  const watcher = watchRun(controller, controller.run.run_id, shared);
  await watcher.idle();
  controller.replace(/retry$/, dropped);
  watcher.expect();
  watcher.polling.retry(shown(watcher), fromStart);
  const { action } = await watcher.idle();
  assert.match(action.message, /the run was on attempt 2/);
  held.resolve();
  assert.deepEqual((await old.idle()).action, action);
  assert.deepEqual((await watcher.next()).action, action);
});

test('a run can only be confirmed with activity that agrees with it', async t => {
  const { load } = await setup(t);
  const { confirmable } = await load('/src/runs/controls.ts');
  for (const last of [1, 20, 33, undefined]) {
    const { run, events } = gpuController('g8', last).controller;
    assert.deepEqual(confirmable(run, events), { run, event: events.at(-1) }, String(last));
  }
  const { run, events } = interrupted().controller;
  assert.equal(confirmable(run, []), null);
  assert.equal(confirmable(run, events.slice(0, -1)), null);
  assert.equal(confirmable(run, events.filter(event => event.payload.type !== 'state_changed')), null);
  // Only the last event is from another attempt.
  const training = gpuController('g8', 20).controller;
  assert.equal(confirmable(training.run, training.events.with(-1, { ...training.events.at(-1), attempt_id: 'other' })), null);
  for (const change of [
    { attempt_id: 'other' }, { state: 'running' }, { last_sequence: 34 }, { error: null },
    ...['code', 'message', 'retryable'].map(name => ({ error: { ...run.error, [name]: 'other' } })),
  ]) assert.equal(confirmable({ ...run, ...change }, events), null, JSON.stringify(change));
});

test('a run from before a restored backup is only paired with activity that says the same thing', async t => {
  const { watchRun } = await setup(t);
  // The run loads first, then a backup is restored before its activity loads. The restored run has
  // the same number of events, but it's interrupted.
  let { controller } = gpuController('g8', 20);
  controller.replace(/events/, respond => {
    controller.run = { ...controller.run, last_sequence: 19 };
    controller.events = controller.events.slice(0, 19).map(event => ({ ...event, at: '2026-11-01T00:00:00Z' }));
    controller.move('interrupted', { error: { code: 'worker_disconnected', message: 'Stopped.', retryable: true } });
    return respond();
  });
  let watcher = watchRun(controller);
  const mixed = await watcher.idle();
  assert.deepEqual([mixed.run.state, mixed.events.length, mixed.confirmable], ['running', 20, null]);
  // It's loaded again soon. Then they agree.
  assert.equal(watcher.delays.at(-1), 2000);
  // Until then, the activity says that it may be out of date, and a retry can't be chosen.
  assert.deepEqual([Boolean(mixed.outdated.events), mixed.detailsReady], [true, false]);
  const { run, events, confirmable } = await watcher.next();
  assert.deepEqual([run.state, confirmable], ['interrupted', { run, event: events.at(-1) }]);

  // It's also loaded again soon if the run isn't active.
  ({ controller } = interrupted());
  controller.replace(/events/, respond => {
    const error = { code: 'out_of_memory', message: 'Another error.', retryable: true };
    const last = controller.events.at(-1);
    controller.events = controller.events.with(-1, { ...last, payload: { ...last.payload, error } });
    controller.run = { ...controller.run, error, updated_at: '2026-11-01T00:00:01Z' };
    return respond();
  });
  watcher = watchRun(controller);
  assert.equal((await watcher.idle()).confirmable, null);
  assert.equal(watcher.delays.at(-1), 2000);
  assert.equal((await watcher.next()).confirmable.run.error.message, 'Another error.');
  assert.equal(watcher.delays.at(-1), 10000);

  // If both histories say the same thing, a request names the restored event, which is the one shown.
  ({ controller } = gpuController('g8', 20));
  controller.replace(/events/, respond => {
    controller.events = controller.events.map(event => ({ ...event, at: '2026-11-01T00:00:00Z' }));
    controller.run = { ...controller.run, updated_at: '2026-11-01T00:00:01Z' };
    return respond();
  });
  watcher = watchRun(controller);
  const same = await watcher.idle();
  assert.deepEqual([same.run.updated_at === controller.run.updated_at, same.confirmable.event], [false, controller.events.at(-1)]);

  // In the case that the old check missed, the backup is restored after the first activity loads
  // and before the newer activity does. Nothing from the old history can be confirmed afterwards.
  let upTo;
  ({ controller, upTo } = gpuController('g8', 15));
  watcher = watchRun(controller);
  await watcher.idle();
  const old = shown(watcher);
  upTo(17);
  controller.replace(/events/, respond => {
    controller.events = controller.events.map(event => (event.sequence > 15 ? { ...event, at: '2026-11-01T00:00:00Z' } : event));
    controller.run = { ...controller.run, updated_at: '2026-11-01T00:00:01Z' };
    return respond();
  });
  const next = await watcher.next();
  assert.deepEqual([next.confirmable.event, next.confirmable.run.state], [controller.events.at(-1), controller.run.state]);
  // Event 15 is in both histories, so cancelling still does what that page said. Event 17 from the old one is refused.
  assert.equal(controller.refuse('cancel', expected(old)), null);
  assert.equal(controller.refuse('cancel', expected({ event: gpuRun('g8').events[16] })), 'run_changed');
});

test('activity that doesn’t agree with its run is loaded again, even if the run stays the same', async t => {
  const { watchRun } = await setup(t);
  const { controller } = interrupted();
  // One answer is from another history, and then the first one is put back.
  controller.replace(/events/, async respond => {
    const page = await respond().json();
    const last = page.events.at(-1);
    const error = { ...last.payload.error, message: 'Another error.' };
    return Response.json({ ...page, events: page.events.with(-1, { ...last, payload: { ...last.payload, error } }) });
  });
  const watcher = watchRun(controller);
  assert.equal((await watcher.idle()).confirmable, null);
  const { confirmable, outdated, detailsReady } = await watcher.next();
  assert.deepEqual([confirmable?.event, outdated, detailsReady], [controller.events.at(-1), {}, true]);
});

test('after leaving and coming back, the new page checks a request as soon as its reply arrives', async t => {
  const { client, watchRun } = await setup(t);
  const { controller } = interrupted();
  const shared = client(controller);
  const runId = controller.run.run_id;
  const first = watchRun(controller, runId, shared);
  await first.idle();
  const held = Promise.withResolvers();
  controller.replace(/retry$/, async respond => {
    await held.promise;
    return respond();
  });
  first.polling.retry(shown(first), fromStart);
  await until(() => controller.count(/^POST/) === 1);
  first.polling.stop();
  const second = watchRun(controller, runId, shared);
  assert.equal((await second.idle()).action.status, 'sending');
  // Without waiting the usual 10 seconds.
  assert.equal(second.delays.at(-1), 10000);
  second.expect();
  held.resolve();
  await until(() => second.updates.at(-1).run.attempt_number === 2);
  assert.equal((await second.idle()).action, null);
});

test('while new activity loads, the last pair that agreed can still be used', async t => {
  const { watchRun } = await setup(t);
  const { controller, upTo } = gpuController('g8', 10);
  const watcher = watchRun(controller);
  await watcher.idle();
  const before = shown(watcher);
  assert.equal(before.event.sequence, 10);
  upTo(15);
  controller.replace(/events/, offline);
  const { run, outdated, confirmable } = await watcher.next();
  assert.deepEqual([run.last_sequence, Boolean(outdated.events), confirmable], [15, true, before]);
  // The controller accepts it, because this is ordinary progress.
  watcher.expect();
  watcher.polling.cancel(confirmable);
  assert.equal((await watcher.idle()).run.state, 'cancelled');
});

test('a replaced or missing history can’t be confirmed until it has loaded again', async t => {
  const { watchRun } = await setup(t);
  const { controller } = gpuController('g8', 20);
  const watcher = watchRun(controller);
  await watcher.idle();
  controller.run = { ...controller.run, updated_at: '2026-11-01T00:00:01Z' };
  controller.replace(/events/, offline);
  watcher.updates.length = 0;
  const { outdated, confirmable } = await watcher.next();
  assert.deepEqual([Boolean(outdated.events), confirmable], [true, null]);
  assert(watcher.updates.every(update => update.confirmable === null));
  assert.equal((await watcher.next()).confirmable.event.sequence, 20);

  const { run } = controller;
  controller.run = null;
  assert.equal((await watcher.next()).confirmable, null);
  controller.run = run;
  assert.equal((await watcher.next()).confirmable.event.sequence, 20);
});

test('leaving the page doesn’t stop a confirmed request, and its late reply changes nothing', async t => {
  const { watchRun } = await setup(t);
  for (const kind of ['cancel', 'retry']) {
    const { controller } = interrupted();
    const watcher = watchRun(controller);
    await watcher.idle();
    const held = Promise.withResolvers();
    let signal;
    controller.replace(new RegExp(`${kind}$`), async (respond, request) => {
      ({ signal } = request);
      await held.promise;
      return respond();
    });
    if (kind === 'cancel') watcher.polling.cancel(shown(watcher));
    else watcher.polling.retry(shown(watcher), fromStart);
    await until(() => signal);
    watcher.polling.stop();
    const updates = watcher.updates.length;
    const requests = controller.requests.length;
    held.resolve();
    await delay(50);
    assert.deepEqual([signal.aborted, controller.posts.length], [false, 1], kind);
    assert.deepEqual([watcher.updates.length, controller.requests.length], [updates, requests], kind);
  }

  // A page that has already closed can't send anything.
  const { controller } = interrupted();
  const watcher = watchRun(controller);
  await watcher.idle();
  watcher.polling.stop();
  watcher.polling.cancel(shown(watcher));
  watcher.polling.retry(shown(watcher), fromStart);
  await delay(20);
  assert.equal(controller.count(/^POST/), 0);
});

for (const way of ['the run goes missing', 'the user leaves and comes back']) {
  test(`an unfinished request still blocks others if ${way}`, async t => {
    const { client, watchRun } = await setup(t);
    const { controller } = interrupted();
    const shared = client(controller);
    const { run } = controller;
    let watcher = watchRun(controller, run.run_id, shared);
    await watcher.idle();
    const held = Promise.withResolvers();
    controller.replace(/retry$/, async respond => {
      await held.promise;
      return respond();
    });
    watcher.polling.retry(shown(watcher), fromStart);
    await until(() => controller.count(/^POST/) === 1);
    if (way === 'the run goes missing') {
      controller.run = null;
      const missing = await watcher.next();
      assert.deepEqual([missing.missing, missing.run, missing.action.status], [true, null, 'sending']);
      controller.run = run;
      await watcher.next();
    } else {
      watcher.polling.stop();
      watcher = watchRun(controller, run.run_id, shared);
      await watcher.idle();
    }
    // It still shows the first request, and sends nothing else.
    assert.equal(watcher.updates.at(-1).action.status, 'sending');
    watcher.polling.retry(shown(watcher), fromStart);
    watcher.polling.cancel(shown(watcher));
    await delay(50);
    assert.equal(controller.count(/^POST/), 1);

    // After the reply, only a new copy of the run finishes it.
    held.resolve();
    await until(() => controller.posts.length === 1);
    await delay(20);
    const { run: current, action } = await watcher.next();
    assert.deepEqual([current.attempt_number, current.state, action, controller.count(/^POST/)], [2, 'queued', null, 1]);
    // The next request isn't blocked.
    watcher.expect();
    watcher.polling.cancel(shown(watcher));
    assert.equal((await watcher.idle()).run.state, 'cancelled');
  });
}

test('a page that was closed can’t finish a request that a new page is checking', async t => {
  const { client, watchRun } = await setup(t);
  const { controller } = interrupted();
  const shared = client(controller);
  const first = watchRun(controller, controller.run.run_id, shared);
  await first.idle();
  const held = Promise.withResolvers();
  let loading = false;
  controller.replace(/retry$/, () => {
    controller.replace(/\/runs\/[^/]+$/, async respond => {
      loading = true;
      await held.promise;
      return respond();
    });
    return failure(409, 'run_not_interrupted', 'The controller’s reason.')();
  });
  first.polling.retry(shown(first), fromStart);
  // The old page closes while it's loading the copy that would finish the request.
  await until(() => loading);
  first.polling.stop();
  held.resolve();
  await delay(50);
  const second = watchRun(controller, controller.run.run_id, shared);
  assert.equal((await second.idle()).action.message, 'The controller’s reason.');
});

test('a redirect never sends a confirmed request again', async t => {
  const { load } = await setup(t);
  const { createClient } = await load('/src/api/generated/runs/client/index.ts');
  const { watchRun } = await load('/src/runs/run-data.ts');
  for (const kind of ['cancel', 'retry']) {
    const { controller } = interrupted();
    let posts = 0;
    const server = createServer(async (request, response) => {
      if (request.method === 'POST') {
        posts += 1;
        response.writeHead(307, { Location: request.url });
        return response.end();
      }
      const reply = controller.respond(new URL(request.url, 'http://localhost'));
      response.writeHead(reply.status, json);
      response.end(await reply.text());
    });
    server.listen(0, '127.0.0.1');
    await once(server, 'listening');
    t.after(() => { server.closeAllConnections(); server.close(); });
    const client = createClient({ baseUrl: `http://127.0.0.1:${server.address().port}` });
    const updates = [];
    const watcher = watchRun(client, controller.run.run_id, update => updates.push(update));
    t.after(() => watcher.stop());
    await until(() => updates.at(-1)?.detailsReady);
    const { confirmable } = updates.at(-1);
    if (kind === 'cancel') watcher.cancel(confirmable);
    else watcher.retry(confirmable, fromStart);
    await until(() => updates.at(-1).action?.status === 'finished');
    assert.deepEqual([posts, updates.at(-1).action.uncertain], [1, true], kind);
  }
});

test('a partial copy of a run is never shown, and can’t finish a request', async t => {
  const { watchRun } = await setup(t);
  const { controller } = interrupted();
  const { run } = controller;
  const watcher = watchRun(controller);
  await watcher.idle();
  const missing = field => Response.json({ ...run, [field]: undefined });
  const partial = [
    () => Response.json({ run_id: run.run_id }), () => Response.json({ ...run, state: 'constructor' }),
    // The pages read these.
    ...[
      { request: { kind: 'sft' } }, { request: { kind: 'sft', sft: null } }, { request: { kind: 'cpu_test', steps: 1 } },
      { request: { kind: 'sft', sft: { output_label: {} } } }, { request: { kind: 'sft', sft: { settings: 'text' } } },
      { request: [] }, { error: {} }, { error: { code: 'runtime_error', message: {} } }, { worker: {} },
      { worker: { health: 'connected' } }, { artifact: {} }, { created_at: undefined },
    ].map(change => () => Response.json({ ...run, ...change })),
    ...['kind', 'state', 'attempt_id', 'attempt_number', 'last_sequence', 'updated_at', 'worker_active', 'request', 'error',
      'worker', 'artifact'].map(field => () => missing(field)),
  ];
  for (const [index, respond] of partial.entries()) {
    controller.replace(/\/runs\/[^/]+$/, respond);
    const snapshot = await watcher.next();
    assert.deepEqual([snapshot.run, snapshot.problem?.message], [run, 'This run could not be loaded.'], String(index));
  }
  // The reply is lost, and the first copy of the run afterwards is only partial.
  await watcher.next();
  controller.replace(/cancel$/, () => {
    controller.replace(/\/runs\/[^/]+$/, () => Response.json({ run_id: run.run_id }));
    return offline();
  });
  watcher.expect();
  watcher.polling.cancel(shown(watcher));
  const { action, problem } = await watcher.idle();
  assert.deepEqual([action.status, problem.message], ['checking', 'This run could not be loaded.']);
  assert.equal((await watcher.next()).action.status, 'finished');
});

test('what’s known about a lost retry stays while another request is pending', async t => {
  const { watchRun } = await setup(t);
  const { controller } = interrupted();
  const watcher = watchRun(controller);
  await watcher.idle();
  // It never arrives, but another page starts attempt 2.
  controller.replace(/retry$/, () => {
    controller.change('retry');
    return offline();
  });
  watcher.expect();
  watcher.polling.retry(shown(watcher), fromStart);
  const { action: warning, run } = await watcher.idle();
  assert.equal(run.attempt_number, 2);
  assert.match(warning.message, /could have started\. .* That request can’t start another attempt\.$/);

  const held = Promise.withResolvers();
  controller.replace(/cancel$/, async respond => {
    await held.promise;
    return respond();
  });
  watcher.polling.cancel(shown(watcher));
  await until(() => controller.count(/cancel$/) === 1);
  const { action } = watcher.updates.at(-1);
  assert.deepEqual([action.status, action.warning], ['sending', warning.message]);
  watcher.expect();
  held.resolve();
  assert.equal((await watcher.idle()).action, null);
});

test('a CPU run never has a training request', async t => {
  const { watchRun } = await setup(t);
  const run = exampleRuns.find(item => item.kind === 'cpu_test');
  const controller = new Controller({ run: { ...run, request: { kind: 'sft', steps: 5 } } });
  const { run: loaded, problem } = await watchRun(controller, run.run_id).idle();
  assert.deepEqual([loaded, problem?.message], [null, 'This run could not be loaded.']);
});

test('every example and saved run has the fields that the pages read', async t => {
  const { watchRun } = await setup(t);
  const saved = ['g1-no-compiler', 'g3', 'g5', 'g7-cancelled', 'g8'].map(label => gpuRun(label).run);
  for (const run of [...exampleRuns, ...saved]) {
    const controller = new Controller({ run });
    const { run: loaded } = await watchRun(controller).idle();
    assert.deepEqual(loaded, run);
  }
});

test('after a lost retry reply, an ended run is never said to have another attempt coming', async t => {
  const { watchRun } = await setup(t);
  for (const saved of [true, false]) {
    const { controller } = interrupted();
    const watcher = watchRun(controller);
    await watcher.idle();
    controller.replace(/retry$/, async respond => {
      if (saved) await respond();
      controller.change('cancel');
      return offline();
    });
    watcher.expect();
    watcher.polling.retry(shown(watcher), fromStart);
    const { run, action } = await watcher.idle();
    assert.equal(run.state, 'cancelled');
    assert.equal(action.message, `The reply to your retry was lost. When last checked, the run had ended on attempt ${saved ? 2 : 1}. Its state is “Cancelled”.`);
    assert.equal(action.uncertain, true);
  }
});

test('after a lost cancel reply, an ended run is reported without saying why or when it ended', async t => {
  const { watchRun } = await setup(t);
  const { controller, upTo } = gpuController('g8', 70);
  const watcher = watchRun(controller);
  await watcher.idle();
  controller.replace(/cancel$/, () => {
    upTo(71);
    return offline();
  });
  watcher.expect();
  watcher.polling.cancel(shown(watcher));
  const { run, action } = await watcher.idle();
  assert.equal(run.state, 'succeeded');
  assert.equal(action.message, 'The reply to your cancel request was lost. When last checked, the run had ended. Its state is “Succeeded”.');
  assert.equal(action.uncertain, true);
});

test('a retry reply only counts if it’s the next attempt of this run', async t => {
  const { watchRun } = await setup(t);
  for (const change of [{ kind: undefined }, { kind: 'cpu_test' }, { attempt_number: 1 }, { attempt_number: 3 }, { last_sequence: 33 }]) {
    const { controller } = interrupted();
    const watcher = watchRun(controller);
    await watcher.idle();
    controller.replace(/retry$/, () => Response.json({
      ...controller.run, state: 'queued', attempt_id: 'new', attempt_number: 2, last_sequence: 34, ...change,
    }));
    watcher.expect();
    watcher.polling.retry(shown(watcher), fromStart);
    const { action } = await watcher.idle();
    assert.equal(action?.uncertain, true, JSON.stringify(change));
  }
});

test('a cancel reply only counts if it’s for the attempt that was shown', async t => {
  const { watchRun } = await setup(t);
  const { controller } = interrupted();
  const watcher = watchRun(controller);
  await watcher.idle();
  controller.replace(/cancel$/, () => Response.json({ ...controller.run, state: 'cancelled', attempt_id: 'other' }));
  watcher.expect();
  watcher.polling.cancel(shown(watcher));
  assert.equal((await watcher.idle()).action?.uncertain, true);
});

test('what’s known about a lost request stays until it can’t matter', async t => {
  const { watchRun } = await setup(t);
  const { controller } = gpuController('g8', 20);
  const watcher = watchRun(controller);
  await watcher.idle();
  controller.replace(/cancel$/, offline);
  watcher.expect();
  watcher.polling.cancel(shown(watcher));
  const { message } = (await watcher.idle()).action;
  assert.match(message, /the run’s state was “Training”, but the request could still arrive and cancel it\.$/);
  // It would still do the same thing, so only the state changes.
  controller.move('finalizing');
  assert.equal((await watcher.next()).action.message, message.replace('Training', 'Verifying'));
  controller.move('succeeded');
  assert.equal((await watcher.next()).action, null);
});

test('a retry can only be chosen once the attempts, checkpoints and events all match the run', async t => {
  const { watchRun } = await setup(t);
  const { controller, upTo } = gpuController('g8', 22);
  const watcher = watchRun(controller);
  assert.equal((await watcher.idle()).detailsReady, true);
  watcher.updates.length = 0;
  upTo(33);
  // Its worker is still stopping, so only the new events show that the details are old.
  controller.run = { ...controller.run, worker_active: true };
  controller.replace(/\/checkpoints/, failure(503, 'run_storage_unavailable'));
  assert.equal((await watcher.next()).detailsReady, false);
  assert(watcher.updates.every(update => !update.detailsReady));
  assert.equal((await watcher.next()).detailsReady, true);
  // The worker exiting can come with new details, but adds no events.
  watcher.updates.length = 0;
  controller.run = { ...controller.run, worker_active: !controller.run.worker_active };
  assert.equal((await watcher.next()).detailsReady, true);
  assert.equal(watcher.updates[0].detailsReady, false);
  // A replaced history isn't ready until all of it has been loaded again, and has a new number.
  const { history } = watcher.updates.at(-1);
  watcher.updates.length = 0;
  upTo(20);
  const replaced = await watcher.next();
  assert.deepEqual([watcher.updates[0].detailsReady, replaced.detailsReady, replaced.history], [false, true, history + 1]);
});
