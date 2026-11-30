import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { cp, mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { setTimeout as delay } from 'node:timers/promises';
import { chromium } from 'playwright-core';
import { controller, controllerPython, freePort, root, stop } from './support.mjs';

const fixture = JSON.parse(await readFile(join(root, 'contracts/fixtures/runs/run-api.json'), 'utf8'));
const recipe = { recipe_id: 'llama-3.2-1b-instruct-qlora', recipe_version: 2 };
const privateText = 'PRIVATE-TRAINING-OUTPUT';

async function until(condition, what, seconds = 20) {
  const deadline = Date.now() + seconds * 1000;
  for (;;) {
    const found = await condition();
    if (found) return found;
    if (Date.now() > deadline) throw new Error(`Timed out waiting for ${what}`);
    await delay(50);
  }
}

/** A real controller and browser. `training` adds the real supervisor, with stand-in stages. */
async function start(t, { training = false } = {}) {
  const python = controllerPython();
  const port = await freePort();
  const origin = `http://127.0.0.1:${port}`;
  const folder = await mkdtemp(join(tmpdir(), 'modelforge-runs-browser-'));
  const data = join(folder, 'data');
  const control = join(folder, 'control');
  await mkdir(control);
  await writeFile(join(control, 'plan.json'), '{}');
  // Keep this test's GPU lock separate from any real training.
  const env = { XDG_STATE_HOME: join(folder, 'state'), MODELFORGE_TEST_CONTROL: control, MODELFORGE_SFT_RUNTIME: '' };
  const app = training ? ['--app-dir', join(root, 'tests'), 'sft_controller:create'] : undefined;
  let worker;
  const server = {
    start: async () => { worker = await controller(python, data, port, origin, { app, env }); },
    stop: signal => stop(worker, signal),
  };
  const api = async (path, options) => {
    const response = await fetch(`${origin}/api${path}`, options);
    assert(response.ok, `${path}: ${response.status} ${response.ok ? '' : await response.text()}`);
    return response.json();
  };
  const browser = await chromium.launch();
  t.after(async () => {
    await browser.close();
    if (training) {
      // Workers outlive their controller, so end every run and confirm that its worker has exited.
      await writeFile(join(control, 'continue'), '');
      if (worker.exitCode !== null || worker.signalCode !== null) await server.start();
      const { runs } = await api('/runs');
      for (const run of runs) await api(`/runs/${run.run_id}/cancel`, { method: 'POST' });
      await until(async () => (await api('/runs')).runs.every(run => !run.worker_active), 'every worker to exit', 60);
    }
    await server.stop();
    await rm(folder, { recursive: true, force: true });
  });
  await server.start();
  const errors = [];
  const open = async (path = '', viewport = { width: 1200, height: 900 }) => {
    const page = await browser.newPage({ viewport });
    page.setDefaultTimeout(8000);
    page.on('pageerror', error => errors.push(error.message));
    await page.goto(`${origin}/${path}`);
    return page;
  };
  return { origin, data, control, server, api, open, errors };
}

async function submit(api, key, request) {
  return api('/runs', {
    method: 'POST', body: JSON.stringify(request),
    headers: { 'Content-Type': 'application/json', 'Idempotency-Key': key },
  });
}

async function allEvents(api, runId) {
  const events = [];
  let page;
  do {
    page = await api(`/runs/${runId}/events?after=${events.at(-1)?.sequence ?? 0}&limit=100`);
    events.push(...page.events);
  } while (page.has_more);
  assert.deepEqual(events.map(event => event.sequence), events.map((_, index) => index + 1));
  return events;
}

const summary = (page, name) => page.locator('.run-summary > div').filter({ has: page.getByText(name, { exact: true }) });
const state = page => page.locator('.run-summary .run-badge');
const titles = page => page.locator('.activity .activity-title').allTextContents();
const stage = (page, name) => page.locator('.stages li').filter({ hasText: name });

/** Serve the shared example responses instead of the controller's runs. */
async function serveExamples(page) {
  const { runs } = fixture.runs;
  const examples = { attempts: fixture.attempts.attempts, checkpoints: fixture.checkpoints.checkpoints };
  await page.route(url => url.pathname.startsWith('/api/runs'), route => {
    const url = new URL(route.request().url());
    const [, , , runId, part] = url.pathname.split('/');
    if (!runId) return route.fulfill({ json: fixture.runs });
    const run = runs.find(item => item.run_id === runId);
    if (!run) return route.fulfill({ status: 404, json: { code: 'run_not_found', message: 'Not found.', issues: [], total_issues: 0 } });
    if (!part) return route.fulfill({ json: run });
    if (part !== 'events') {
      return route.fulfill({ json: { [part]: examples[part].filter(item => item.run_id === runId), next_offset: null } });
    }
    const after = Number(url.searchParams.get('after'));
    const known = fixture.events.events.filter(event => event.run_id === runId);
    // Only one example has events. The others get a log line for each one.
    const events = Array.from({ length: run.last_sequence }, (_, index) => known[index] ?? {
      schema_version: 1, run_id: runId, attempt_id: run.attempt_id, sequence: index + 1, at: run.updated_at,
      payload: { type: 'log', stream: 'system', text: `Event ${index + 1} of ${runId}` },
    }).slice(after, after + 100);
    return route.fulfill({ json: { events, next_after: events.at(-1)?.sequence ?? after, has_more: false } });
  });
}

test('every example run shows its training state and worker separately, at every size', { timeout: 120000 }, async t => {
  const { origin, open, errors } = await start(t);
  const page = await open();
  await serveExamples(page);
  await page.getByRole('navigation', { name: 'Workbench' }).getByRole('link', { name: 'Runs' }).click();
  const items = page.getByRole('list', { name: 'Runs' }).getByRole('listitem');
  await items.first().waitFor();
  assert.equal(await items.count(), 13);
  assert.equal(await page.getByRole('link', { name: 'Runs', exact: true }).getAttribute('aria-current'), 'page');
  assert.equal(await page.getByRole('link', { name: 'Datasets', exact: true }).getAttribute('aria-current'), null);
  // The list shows worker problems, but not normal worker status.
  assert.deepEqual(await page.locator('.run-list .run-worker').allTextContents(), [
    'The worker hasn’t been heard from', 'The worker is still stopping', 'Waiting for the previous worker to stop',
  ]);

  const failedNext = 'This run can’t be retried. Fix the problem, then start a new run.';
  const expected = {
    run_queued: ['Queued', 'Waiting for a worker'],
    run_training: ['Training', 'Worker connected'],
    run_unreachable: ['Training', 'The worker hasn’t been heard from'],
    run_stopping: ['Cancelled', 'The worker is still stopping', 'A cancelled run can’t be resumed.'],
    run_interrupted: ['Interrupted', 'The worker has stopped', 'This run can be retried.'],
    run_e: ['Training', 'Worker connected'],
    run_waiting: ['Queued', 'Waiting for the previous worker to stop'],
    run_bad_worker: ['Interrupted', 'The worker has stopped', 'This run can be retried.'],
    run_d: ['Failed', 'The worker has stopped', failedNext],
    run_trained: ['Succeeded', 'The worker has stopped'],
    run_cpu_active: ['Running', null],
    run_cpu: ['Succeeded', null],
    run_unreadable: ['Failed', 'No worker contact', failedNext],
  };
  assert.deepEqual(Object.keys(expected).toSorted(), fixture.runs.runs.map(run => run.run_id).toSorted());
  for (const run of fixture.runs.runs) {
    const [label, worker, next] = expected[run.run_id];
    await page.goto(`${origin}/#/runs/${run.run_id}`);
    await page.locator('.run-heading code').getByText(run.run_id, { exact: true }).waitFor();
    assert.equal(await state(page).textContent(), label, run.run_id);
    assert.equal(await summary(page, 'Worker').count(), worker === null ? 0 : 1, run.run_id);
    if (worker) assert.equal(await summary(page, 'Worker').locator('.run-worker').textContent(), worker, run.run_id);
    const outcome = page.locator('.run-outcome');
    assert.equal(await outcome.count(), run.error || next ? 1 : 0, run.run_id);
    if (run.error) await outcome.getByText(run.error.message, { exact: true }).waitFor();
    if (next) await outcome.getByText(next, { exact: true }).waitFor();
    // The hidden announcement says the same things.
    const announced = await page.locator('.workspace-content [role=status].visually-hidden').textContent();
    assert(announced.startsWith(`${label}.`) && (!worker || announced.includes(worker)), announced);
    for (const width of [1200, 768, 375, 320]) {
      await page.setViewportSize({ width, height: 800 });
      const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
      assert.equal(overflow, 0, `${run.run_id} at ${width}px`);
    }
    await page.setViewportSize({ width: 1200, height: 900 });
  }

  // Pages that don't exist never show another run.
  for (const path of ['new', 'run_e/settings', '%E0%A4%A', '..', 'missing']) {
    await page.goto(`${origin}/#/runs/${path}`);
    await page.getByRole('heading', { name: 'Not found' }).waitFor();
    assert.equal(await page.locator('.run-summary').count(), 0, path);
  }
  assert.deepEqual(errors, []);
});

test('keyboard users can open a run, choose an attempt, and return to the current one', { timeout: 60000 }, async t => {
  const { open, errors } = await start(t);
  const page = await open();
  await serveExamples(page);
  await page.goto(page.url().replace(/#.*|$/, '#/runs'));
  await page.locator('.run-list a[href="#/runs/run_e"]').focus();
  await page.keyboard.press('Enter');
  const attempts = page.locator('.attempts button');
  await attempts.nth(1).waitFor();
  assert.deepEqual(await attempts.evaluateAll(items => items.map(item => item.getAttribute('aria-pressed'))), ['true', 'false']);
  await page.getByText('All attempts, newest first').waitFor();
  const all = await page.locator('.activity > li').count();

  await attempts.nth(1).focus();
  await page.keyboard.press('Space');
  await page.getByText('Showing attempt 1. The run is on attempt 2.').waitFor();
  // The header still shows the run's own state.
  assert.equal(await state(page).textContent(), 'Training');
  await page.getByText('Attempt 1, newest first').waitFor();
  assert(await page.locator('.activity > li').count() < all);
  assert.equal(await page.getByRole('heading', { name: /^Stages/ }).textContent(), 'Stages Attempt 1');
  await page.getByRole('button', { name: 'Show the current attempt' }).focus();
  await page.keyboard.press('Enter');
  await page.getByText('All attempts, newest first').waitFor();
  assert.deepEqual(errors, []);
});

test('a late response never appears on another run', { timeout: 60000 }, async t => {
  const { origin, open, errors } = await start(t);
  const page = await open();
  await serveExamples(page);
  const held = Promise.withResolvers();
  const started = Promise.withResolvers();
  await page.route('**/api/runs/run_trained/events*', async route => {
    started.resolve();
    await held.promise;
    await route.fallback().catch(() => {});
  }, { times: 1 });
  await page.goto(`${origin}/#/runs/run_trained`);
  await started.promise;
  await page.goto(`${origin}/#/runs/run_training`);
  await page.getByText('Event 12 of run_training', { exact: true }).waitFor();
  held.resolve();
  await delay(500);
  assert.equal(await state(page).textContent(), 'Training');
  assert.equal(await page.getByText(/of run_trained$/).count(), 0);
  assert.deepEqual(errors, []);
});

test('a CPU run keeps its history across a real controller restart, in every tab', { timeout: 90000 }, async t => {
  const { origin, server, api, open, errors } = await start(t);
  const page = await open('#/runs');
  await page.getByRole('heading', { name: 'No runs yet' }).waitFor();
  const { run_id: shortId } = await submit(api, 'short', { kind: 'cpu_test', steps: 1 });
  // The list finds the new run without reloading the page.
  await page.getByRole('link', { name: /CPU test run/ }).click({ timeout: 15000 });
  await page.waitForURL(`${origin}/#/runs/${shortId}`, { waitUntil: 'commit' });
  await page.locator('.run-badge').getByText('Succeeded', { exact: true }).waitFor();

  const { run_id: runId } = await submit(api, 'cpu', { kind: 'cpu_test', steps: 200 });
  await page.goto(`${origin}/#/runs/${runId}`);
  await page.getByText('CPU test step 3 of 200', { exact: true }).waitFor();
  assert.deepEqual([await state(page).textContent(), await summary(page, 'Worker').count()], ['Running', 0]);
  const before = (await titles(page)).toReversed();

  await server.stop('SIGKILL');
  await page.getByTestId('outdated').getByText(/Can’t reach the controller\. Showing information from/).waitFor();
  // The saved information stays, and isn't changed to a failure.
  assert.equal(await state(page).textContent(), 'Running');
  assert.deepEqual((await titles(page)).toReversed().slice(0, before.length), before);

  await server.start();
  await page.locator('.run-badge').getByText('Interrupted', { exact: true }).waitFor();
  await page.getByText('This run can be retried.').waitFor();
  assert.equal(await page.getByTestId('outdated').count(), 0);
  const other = await open(`#/runs/${runId}`);
  await other.locator('.run-badge').getByText('Interrupted', { exact: true }).waitFor();
  const events = await allEvents(api, runId);
  for (const tab of [page, other]) {
    await until(async () => (await titles(tab)).length === Math.min(events.length, 100), 'all the activity');
    const older = tab.getByRole('button', { name: 'Show older activity' });
    while (await older.count()) await older.click();
    const shown = (await titles(tab)).toReversed();
    assert.deepEqual(shown.slice(0, before.length), before);
    assert.equal(shown.length, events.length);
    assert.deepEqual([shown[0], shown.at(-1)], ['Run queued', 'Run interrupted']);
    assert.equal(new Set(shown).size, shown.length);
    assert.equal(await stage(tab, 'Running').getByText('Stopped here', { exact: true }).count(), 1);
  }

  // After a retry from somewhere else, the page moves to the new attempt. Ended runs are checked every 10 seconds.
  await api(`/runs/${runId}/retry`, { method: 'POST' });
  await page.locator('.attempts button').getByText('Attempt 2 (current)').waitFor({ timeout: 15000 });
  assert.equal(await page.getByRole('heading', { name: /^Stages/ }).textContent(), 'Stages Attempt 2');
  await page.locator('.run-badge').getByText('Running', { exact: true }).waitFor();
  assert.equal(await page.locator('.run-outcome').count(), 0);
  assert.deepEqual(errors, []);
});

test('activity from before a restored backup is never shown as current', { timeout: 90000 }, async t => {
  const { origin, data, server, api, open, errors } = await start(t);
  const { run_id: runId } = await submit(api, 'cpu', { kind: 'cpu_test', steps: 20 });
  await until(async () => (await api(`/runs/${runId}`)).last_sequence > 4, 'the first steps');
  await server.stop('SIGKILL');
  await server.start();
  await until(async () => (await api(`/runs/${runId}`)).state === 'interrupted', 'the interruption');
  await server.stop();
  await cp(data, `${data}-backup`, { recursive: true });

  const retry = async () => {
    await server.start();
    await api(`/runs/${runId}/retry`, { method: 'POST' });
    await until(async () => (await api(`/runs/${runId}`)).state === 'succeeded', 'the retry');
    return { run: await api(`/runs/${runId}`), events: await allEvents(api, runId) };
  };
  const old = await retry();
  const page = await open(`#/runs/${runId}`);
  const times = () => page.locator('.activity time').evaluateAll(items => items.map(item => item.dateTime));
  const expected = ({ events }) => events.filter(event => event.payload.type !== 'metric')
    .map(event => new Date(event.at).toISOString()).toReversed();
  await until(async () => JSON.stringify(await times()) === JSON.stringify(expected(old)), 'the old activity');

  // The browser is offline while the backup is restored and the run is retried again.
  await page.route('**/api/**', route => route.abort());
  await page.evaluate(() => window.dispatchEvent(new Event('online')));
  await page.getByTestId('outdated').waitFor();
  await server.stop();
  await rm(data, { recursive: true });
  await cp(`${data}-backup`, data, { recursive: true });
  const restored = await retry();
  assert.deepEqual([restored.run.last_sequence, restored.run.state], [old.run.last_sequence, old.run.state]);
  assert.notEqual(restored.run.attempt_id, old.run.attempt_id);
  assert.notDeepEqual(expected(restored), expected(old));

  // Back online, the old activity is marked as out of date until all of the new activity is ready.
  const held = Promise.withResolvers();
  await page.unroute('**/api/**');
  await page.route('**/events*', async route => {
    await held.promise;
    await route.continue();
  });
  await page.getByText('This run’s history changed. Loading it again. This list may be out of date.').first().waitFor();
  await page.getByText('These stages may be out of date.').waitFor();
  assert.equal(await page.getByTestId('outdated').count(), 0);
  assert.deepEqual(await times(), expected(old));
  held.resolve();
  await until(async () => JSON.stringify(await times()) === JSON.stringify(expected(restored)), 'the restored activity');
  await page.getByText(/may be out of date/).first().waitFor({ state: 'detached' });
  assert.equal(page.url(), `${origin}/#/runs/${runId}`);
  assert.deepEqual(errors, []);
});

test('invalid JSON and a dropped connection have different messages', { timeout: 60000 }, async t => {
  const { origin, open, errors } = await start(t);
  // A proxy in front of the real controller can damage a response in ways that page.route can't.
  let damage = null;
  const proxy = createServer(async (request, response) => {
    const list = /^\/api\/(runs|datasets)\?/.test(request.url);
    if (list && damage) {
      const body = '{"private": ';
      response.writeHead(200, { 'Content-Type': 'application/json', 'Content-Length': damage === 'invalid' ? body.length : 1000 });
      if (damage === 'invalid') response.end(body);
      else response.write(body, () => setTimeout(() => response.destroy(), 100));
      return;
    }
    const result = await fetch(`${origin}${request.url}`);
    response.writeHead(result.status, { 'Content-Type': result.headers.get('Content-Type') ?? 'text/plain' });
    response.end(Buffer.from(await result.arrayBuffer()));
  });
  proxy.listen(0, '127.0.0.1');
  t.after(() => { proxy.closeAllConnections(); proxy.close(); });
  await until(() => proxy.listening, 'the proxy');
  const page = await open();
  const unreachable = 'Could not reach the local controller. Start it or wait for it to reconnect, then retry.';
  for (const [path, message] of [['runs', 'Runs could not be loaded.'], ['data', 'Datasets could not be loaded.']]) {
    for (const [kind, expected] of [['invalid', message], ['dropped', unreachable]]) {
      damage = kind;
      await page.goto('about:blank');
      await page.goto(`http://127.0.0.1:${proxy.address().port}/#/${path}`);
      const alert = page.locator('.inline-error');
      await alert.waitFor();
      assert.equal(await alert.locator('span').textContent(), expected, `${path}, ${kind}`);
    }
  }
  // The pages still load once the responses are normal again.
  damage = null;
  await page.getByRole('button', { name: 'Retry' }).click();
  await page.locator('.inline-error').waitFor({ state: 'detached' });
  assert.deepEqual(errors, []);
});

test('training that continues without its controller is shown correctly', { timeout: 120000 }, async t => {
  const { origin, control, server, api, open, errors } = await start(t, { training: true });
  await writeFile(join(control, 'plan.json'), JSON.stringify({
    train: { steps: 6, save_every: 2, wait_at: 3, print: `${privateText}\n` },
  }));
  const content = await readFile(join(root, 'runtimes/unsloth/fixtures/spike-validation.messages.jsonl'));
  const body = new FormData();
  body.set('file', new Blob([content]), 'train.jsonl');
  body.set('format_hint', 'messages_jsonl');
  const { import_id: importId } = await api('/datasets/imports', { method: 'POST', body });
  await until(async () => (await api(`/datasets/imports/${importId}`)).state === 'ready', 'the import');
  const { dataset_id, version_id } = await api(`/datasets/imports/${importId}/publish`, {
    method: 'POST', body: JSON.stringify({ name: 'Training' }),
    headers: { 'Content-Type': 'application/json', 'Idempotency-Key': 'publish' },
  });
  const train_dataset = await api(`/datasets/${dataset_id}/versions/${version_id}/ref`);
  const { run_id: runId, attempt_id: attemptId } = await submit(api, 'training', {
    kind: 'sft',
    sft: { schema_version: 1, method: 'sft_lora', recipe, train_dataset, output_label: '<b>Ticket helper</b>' },
  });

  const page = await open('#/runs');
  await page.getByRole('link', { name: /Ticket helper/ }).click();
  // Names are always plain text.
  await page.getByRole('heading', { name: '<b>Ticket helper</b>', exact: true }).waitFor();
  await until(() => existsSync(join(control, 'step.waiting')), 'training to reach step 3');
  await page.getByText('Attempt 1 · Step 3 of 30').waitFor();
  await page.getByText('Checkpoint saved at step 2', { exact: true }).waitFor();
  await summary(page, 'Worker').getByText('Worker connected').waitFor();
  assert.equal(await state(page).textContent(), 'Training');

  await server.stop('SIGKILL');
  await page.getByTestId('outdated').getByText(/Can’t reach the controller/).waitFor();
  assert.equal(await state(page).textContent(), 'Training');
  // Old worker information isn't shown as live.
  await summary(page, 'Last known worker status').getByText('Worker connected').waitFor();
  assert.equal(await summary(page, 'Worker').count(), 0);

  // The worker finishes while the controller is stopped.
  await writeFile(join(control, 'continue'), '');
  const journal = join(control, '../data/attempts', attemptId, 'journal.jsonl');
  await until(async () => (await readFile(journal, 'utf8')).includes('"model_saved"'), 'the worker to finish');
  assert.equal(await state(page).textContent(), 'Training');

  await server.start();
  await page.locator('.run-badge').getByText('Succeeded', { exact: true }).waitFor();
  await summary(page, 'Worker').getByText('The worker has stopped').waitFor({ timeout: 20000 });
  await page.getByText('Attempt 1 · Step 6 of 30').waitFor();
  assert.equal(await page.locator('.attempts button').count(), 1);
  assert.deepEqual([...new Set(await page.locator('.stage-icon').allTextContents())], ['✓']);
  const events = await allEvents(api, runId);
  assert.deepEqual([...new Set(events.map(event => event.attempt_id))], [attemptId]);
  const shown = await titles(page);
  assert.equal(shown.length, events.filter(event => event.payload.type !== 'metric').length);
  for (const step of [2, 4, 6]) {
    assert.equal(shown.filter(title => title === `Checkpoint saved at step ${step}`).length, 1, `step ${step}`);
  }
  assert.deepEqual([shown[0], shown.at(-1)], ['Run succeeded', 'Run queued']);

  // The worker did write this output, but nothing on these pages requests or saves it.
  assert((await api(`/runs/${runId}/attempts/${attemptId}/output`)).text.includes(privateText));
  const requests = [];
  page.on('request', request => requests.push(request.url()));
  for (const path of ['#/runs', `#/runs/${runId}`]) {
    await page.goto(`${origin}/${path}`);
    await page.getByText('Succeeded', { exact: true }).first().waitFor();
    assert(!(await page.content()).includes(privateText));
  }
  assert.deepEqual(requests.filter(url => url.includes('/output')), []);
  assert.deepEqual(await page.evaluate(() => [localStorage.length, sessionStorage.length]), [0, 0]);
  assert.deepEqual(errors, []);
});
