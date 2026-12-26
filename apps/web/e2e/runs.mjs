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
async function start(t, { training = false, workbench = false } = {}) {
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
    start: async () => { worker = await controller(python, data, port, origin, { app, env, workbench }); },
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
      for (const run of runs) await change(api, run.run_id, 'cancel');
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

/** Import and save a small dataset, and return its reference. */
async function publishDataset(api) {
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
  return api(`/datasets/${dataset_id}/versions/${version_id}/ref`);
}

/** Cancel or retry a run without the page. The controller needs the last event, and a run can add another first. */
async function change(api, runId, action) {
  for (;;) {
    const run = await api(`/runs/${runId}`);
    const { events: [event] } = await api(`/runs/${runId}/events?after=${run.last_sequence - 1}&limit=1`);
    try {
      return await api(`/runs/${runId}/${action}`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ expected_attempt_id: run.attempt_id, expected_event: event }),
      });
    } catch (error) {
      if (!error.message.includes('run_changed')) throw error;
    }
  }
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
/** Wait until the run can be changed, once its history has been checked. `press` doesn't wait for this. */
const controlsReady = page => page.locator('.run-controls-buttons > .button[aria-disabled="false"]').first().waitFor();
const stage = (page, name) => page.locator('.stages li').filter({ hasText: name });

/** Serve the shared example responses instead of the controller's runs. */
async function serveExamples(page) {
  const { runs } = fixture.runs;
  const examples = { attempts: fixture.attempts.attempts, checkpoints: fixture.checkpoints.checkpoints };
  const report = JSON.parse(await readFile(join(root, 'contracts/fixtures/runs/preflight-report.json'), 'utf8'));
  const missing = code => ({ status: 404, json: { code, message: 'Not found.', issues: [], total_issues: 0 } });
  await page.route(url => url.pathname.startsWith('/api/runs'), route => {
    const url = new URL(route.request().url());
    const [, , , runId, part, attemptId, item] = url.pathname.split('/');
    if (!runId) return route.fulfill({ json: fixture.runs });
    const run = runs.find(item => item.run_id === runId);
    if (!run) return route.fulfill({ status: 404, json: { code: 'run_not_found', message: 'Not found.', issues: [], total_issues: 0 } });
    if (!part) return route.fulfill({ json: run });
    if (item === 'preflight') return route.fulfill(report.attempt_id === attemptId ? { json: report } : missing('preflight_not_found'));
    // The examples don't include any models.
    if (part === 'artifact') return route.fulfill(missing('artifact_not_found'));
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

/** Serve a run saved by MF-006b's GPU session, with its reports and model. `change` can adjust the saved data. */
async function serveSaved(page, label, change = saved => saved) {
  const folder = join(root, 'docs/tasks/evidence/mf-006b/runs');
  const saved = change({
    ...JSON.parse(await readFile(join(folder, `${label}.json`), 'utf8')),
    events: (await readFile(join(folder, `${label}.events.jsonl`), 'utf8')).trimEnd().split('\n').map(line => JSON.parse(line)),
  });
  const { run } = saved;
  const numbers = new Map(saved.attempts.map(attempt => [attempt.attempt_id, attempt.number]));
  const requests = [];
  await page.route(url => url.pathname.startsWith('/api/runs'), route => {
    const url = new URL(route.request().url());
    requests.push([route.request().method(), url.pathname + url.search]);
    const [, , , runId, part, attemptId, report] = url.pathname.split('/');
    if (!runId) return route.fulfill({ json: { runs: [run], next_offset: null } });
    if (runId !== run.run_id) return route.fulfill({ status: 404, json: { code: 'run_not_found', message: 'Not found.', issues: [], total_issues: 0 } });
    if (!part) return route.fulfill({ json: run });
    if (report === 'preflight') return route.fulfill({ json: saved[`preflight-${numbers.get(attemptId)}`] });
    if (part === 'artifact') return route.fulfill({ json: saved.model });
    if (part === 'deployment-exports' && !attemptId && route.request().method() === 'GET') {
      const idle = { state: 'idle' };
      return route.fulfill({ json: { merged: idle, gguf: idle, ollama: idle } });
    }
    if (part === 'attempts' || part === 'checkpoints') {
      const items = part === 'attempts' ? saved.attempts.toSorted((a, b) => b.number - a.number) : saved.checkpoints;
      return route.fulfill({ json: { [part]: items, next_offset: null } });
    }
    const after = Number(url.searchParams.get('after'));
    const events = saved.events.slice(after, after + 100);
    return route.fulfill({ json: { events, next_after: events.at(-1)?.sequence ?? after, has_more: after + 100 < saved.events.length } });
  });
  return { saved, requests };
}

test('every example run shows its training state and worker separately, at every size', { timeout: 120000 }, async t => {
  const { origin, open, errors } = await start(t);
  const page = await open();
  await serveExamples(page);
  await page.getByRole('navigation', { name: 'Workbench' }).getByRole('link', { name: 'Experiments' }).click();
  await page.getByRole('link', { name: 'All runs', exact: true }).click();
  const items = page.getByRole('list', { name: 'Runs' }).getByRole('listitem');
  await items.first().waitFor();
  assert.equal(await items.count(), 13);
  assert.equal(await page.getByRole('link', { name: 'All runs', exact: true }).getAttribute('aria-current'), 'page');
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
  for (const path of ['new/x', 'run_e/output/x', 'run_e/overview', '%E0%A4%A', '..', 'missing']) {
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

test('a saved GPU run shows the steps that led to each attempt, and every tab', { timeout: 60000 }, async t => {
  const { origin, open, errors } = await start(t);
  const page = await open();
  const { saved, requests } = await serveSaved(page, 'g8');
  const runId = saved.run.run_id;
  await page.goto(`${origin}/#/runs/${runId}`);
  const chart = page.getByRole('img', { name: 'Loss by step' });
  await chart.waitFor();
  // Attempt 3 continued attempt 1 from step 10. Attempt 2 never trained.
  await page.locator('.chart-resume').getByText('Attempt 3', { exact: true }).waitFor();
  assert.equal(await page.locator('.chart-resume').count(), 1);
  await page.getByText('The steps that led to attempt 3, including the earlier attempts it continued').waitFor();
  const readout = page.locator('.chart-readout');
  await chart.focus();
  await page.keyboard.press('Home');
  await readout.getByText('Step 1', { exact: true }).waitFor();
  await page.keyboard.press('ArrowRight');
  for (let step = 2; step < 12; step += 1) await page.keyboard.press('ArrowRight');
  // Step 12 comes from attempt 3, even though attempt 1 also reached it. Attempt 3 retrained from the
  // same checkpoint with the same seed, so the values can match. The attempt is what matters.
  assert.match(await readout.textContent(), /^Step 12 · Attempt 3 · Training /);
  await page.keyboard.press('End');
  await readout.getByText('Step 30', { exact: true }).waitFor();
  // The exact values are in a table, 100 steps at a time.
  await page.getByText('Show values').click();
  assert.equal(await page.locator('.chart-table tbody tr').count(), 30);
  assert.deepEqual(await page.locator('.chart-table tbody tr').nth(9).locator('td').evaluateAll(cells => cells.slice(0, 2).map(cell => cell.textContent)), ['10', '1']);

  // An older attempt shows its own path.
  await page.locator('.attempts button').filter({ hasText: 'Attempt 1' }).click();
  await page.getByText('Attempt 1', { exact: true }).first().waitFor();
  assert.equal(await page.locator('.chart-resume').count(), 0);
  await page.getByRole('button', { name: 'Show the current attempt' }).click();

  // Changing tabs keeps the scroll position and reuses the loaded run details.
  await page.evaluate(() => window.scrollTo(0, 200));
  const before = requests.length;
  const tabs = page.getByRole('navigation', { name: 'Run details' });
  await tabs.getByRole('link', { name: 'Settings' }).click();
  await page.getByText('The checks passed.').waitFor();
  assert.equal(await tabs.getByRole('link', { name: 'Settings' }).getAttribute('aria-current'), 'page');
  assert.equal(await page.evaluate(() => window.scrollY), 200);
  assert.equal(await page.locator('.settings-table tbody tr').count(), saved.attempts[2].resolved_config.resolutions.length);
  await page.locator('.settings-table tbody tr').filter({ hasText: 'Precision' }).getByText('Chosen for the hardware').waitFor();
  await page.getByText('NVIDIA GeForce RTX 3070 Ti, 8,191 MiB').waitFor();

  await tabs.getByRole('link', { name: 'Checkpoints' }).click();
  const checkpoints = page.locator('.checkpoints li');
  await checkpoints.first().waitFor();
  assert.equal(await checkpoints.count(), saved.checkpoints.length);
  const removed = checkpoints.filter({ hasText: 'Files removed' });
  assert.equal(await removed.count(), 1);
  assert.match(await removed.textContent(), /^Step 10Attempt 1 · Saved .*Attempt 3 started here/);

  assert.deepEqual(requests.slice(before), []);

  await tabs.getByRole('link', { name: 'Model' }).click();
  await page.getByText('This shows the files work, not how good the model is.', { exact: false }).waitFor();
  const files = page.locator('.detail-panel tbody tr');
  assert.deepEqual(await files.locator('td:first-child').allTextContents(), saved.model.files.map(file => file.path));
  assert.deepEqual(await files.locator('td:last-child').allTextContents(), saved.model.files.map(file => file.artifact.sha256));
  // Only the new Model tab's deployment statuses load; no run details are fetched again.
  await page.getByRole('region', { name: 'Deployment exports' })
    .getByRole('button', { name: 'Build GGUF', exact: true }).waitFor();
  assert.deepEqual(requests.slice(before), [['GET', `/api/runs/${runId}/deployment-exports`]]);

  // A refresh opens the same tab.
  await page.reload();
  await page.getByRole('heading', { name: 'Model' }).waitFor();
  assert.equal(page.url(), `${origin}/#/runs/${runId}/model`);
  for (const path of ['outputs', 'overview', 'Model']) {
    await page.goto(`${origin}/#/runs/${runId}/${path}`);
    await page.getByRole('heading', { name: 'Not found' }).waitFor();
  }
  assert.deepEqual(errors, []);
});

test('checks show worker problems first, then dataset rows 50 at a time', { timeout: 60000 }, async t => {
  const { origin, open, errors } = await start(t);
  const page = await open();
  const rows = Array.from({ length: 120 }, (_, index) => ({
    code: 'dataset_incompatible', message: `Row problem ${index + 1}`, field_path: [],
    row: { split: index % 2 ? 'validation' : 'train', row_id: `<i>row-${index + 1}</i>`, reason: 'too_long' },
  }));
  const { saved } = await serveSaved(page, 'g1-no-compiler', data => ({
    ...data, 'preflight-1': { ...data['preflight-1'], dataset_issues: [{ code: 'invalid_value', message: 'Steps must be positive.', field_path: ['settings', 'max_steps'] }, ...rows] },
  }));
  await page.goto(`${origin}/#/runs/${saved.run.run_id}/settings`);
  await page.getByText('The checks found problems, so training didn’t start.', { exact: false }).waitFor();
  assert.deepEqual(await page.locator('.issue-group h3').allTextContents(), ['Worker', 'Settings', 'Dataset rows 120']);
  await page.getByText('settings.max_steps', { exact: true }).waitFor();
  const table = page.locator('.issue-group tbody tr');
  assert.equal(await table.count(), 50);
  // Row IDs are plain text.
  assert.deepEqual(await table.first().locator('td').allTextContents(), ['Training', '<i>row-1</i>', 'Too long', 'Row problem 1']);
  await page.getByRole('button', { name: 'Show more rows' }).click();
  assert.equal(await table.count(), 100);
  await page.getByRole('button', { name: 'Show more rows' }).click();
  assert.equal(await table.count(), 120);
  assert.equal(await page.getByRole('button', { name: 'Show more rows' }).count(), 0);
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
  // The run list has its own "Succeeded" badge, which can still be showing just after the click.
  await state(page).getByText('Succeeded', { exact: true }).waitFor();
  // A CPU test result is never shown as a model.
  const tabs = page.getByRole('navigation', { name: 'Run details' });
  await tabs.getByRole('link', { name: 'Result' }).waitFor();
  assert.deepEqual(await tabs.getByRole('link').allTextContents(), ['Overview', 'Settings', 'Result']);
  await tabs.getByRole('link', { name: 'Result' }).click();
  await page.getByText('This is a CPU test result, not a trained model.', { exact: false }).waitFor();
  const result = await api(`/runs/${shortId}/artifact`);
  await page.getByText(result.result_sha256, { exact: true }).waitFor();
  await page.goto(`${origin}/#/runs/${shortId}/checkpoints`);
  await page.getByText('CPU test runs don’t save checkpoints.').waitFor();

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
  await state(page).getByText('Interrupted', { exact: true }).waitFor();
  await page.getByText('This run can be retried.').waitFor();
  assert.equal(await page.getByTestId('outdated').count(), 0);
  const other = await open(`#/runs/${runId}`);
  await state(other).getByText('Interrupted', { exact: true }).waitFor();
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
  await change(api, runId, 'retry');
  await page.locator('.attempts button').getByText('Attempt 2 (current)').waitFor({ timeout: 15000 });
  assert.equal(await page.getByRole('heading', { name: /^Stages/ }).textContent(), 'Stages Attempt 2');
  await state(page).getByText('Running', { exact: true }).waitFor();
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
    await change(api, runId, 'retry');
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
  const train_dataset = await publishDataset(api);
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
  await state(page).getByText('Succeeded', { exact: true }).waitFor();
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

  // Every tab matches the API, including after the restart.
  const losses = events.filter(event => event.payload.type === 'metric' && event.payload.loss !== null).map(event => event.payload);
  const chart = page.getByRole('img', { name: 'Loss by step' });
  await chart.focus();
  for (const metric of losses) {
    await page.keyboard.press(metric === losses[0] ? 'Home' : 'ArrowRight');
    assert.match(await page.locator('.chart-readout').textContent(), new RegExp(`^Step ${metric.step} · Attempt 1 · Training `));
  }
  assert.equal(losses.length, 6);
  const [attempt] = (await api(`/runs/${runId}/attempts`)).attempts;
  const tabs = page.getByRole('navigation', { name: 'Run details' });
  await tabs.getByRole('link', { name: 'Settings' }).click();
  await page.getByText('The checks passed.').waitFor();
  assert.equal(await page.locator('.settings-table tbody tr').count(), attempt.resolved_config.resolutions.length);
  await page.getByText(attempt.resolved_config.config_sha256, { exact: true }).first().waitFor();
  await tabs.getByRole('link', { name: 'Checkpoints' }).click();
  await page.locator('.checkpoints li').first().waitFor();
  assert.deepEqual(await page.locator('.checkpoints strong').allTextContents(),
    (await api(`/runs/${runId}/checkpoints`)).checkpoints.map(checkpoint => `Step ${checkpoint.global_step}`));
  await tabs.getByRole('link', { name: 'Model' }).click();
  const model = await api(`/runs/${runId}/artifact`);
  await page.getByText(model.verification.verified_at ? 'This shows the files work' : '', { exact: false }).first().waitFor();
  assert.deepEqual(await page.locator('.detail-panel tbody td:first-child').allTextContents(), model.files.map(file => file.path));
  await page.getByRole('link', { name: train_dataset.version_id }).first().waitFor();

  const exportPath = `/api/runs/${runId}/export`;
  const routeReadiness = url => url.pathname === `${exportPath}/readiness`;
  const button = page.getByRole('button', { name: 'Download adapter ZIP' });
  const exported = await fetch(`${origin}${exportPath}`);
  assert.equal(exported.status, 200);
  const bytes = Buffer.from(await exported.arrayBuffer());
  assert.equal(bytes.subarray(0, 4).toString('hex'), '504b0304');
  assert(!bytes.includes(Buffer.from(privateText)));

  const downloads = [];
  page.on('download', download => downloads.push(download));
  await page.route(routeReadiness, route => route.fulfill({ status: 409, json: {
    code: 'export_artifact_invalid', message: 'A published model file is missing. Restore the saved files.',
  } }));
  await button.click();
  await page.getByRole('alert').filter({ hasText: /Restore the saved files/ }).waitFor();
  assert.equal(downloads.length, 0);
  await page.unroute(routeReadiness);

  const arrived = page.waitForEvent('download');
  await button.click();
  const download = await arrived;
  assert.equal(download.url(), `${origin}${exportPath}`);
  assert.equal(download.suggestedFilename(), `modelforge-${runId}.zip`);
  assert.deepEqual(await readFile(await download.path()), bytes);

  // Exercise the actual Model tab’s deploy controls with a deterministic local Ollama stand-in.
  const deploymentPath = `/api/runs/${runId}/deployment-exports`;
  const deployment = page.getByRole('region', { name: 'Deployment exports' });
  const deploymentPosts = [];
  let ollamaRemoved = false;
  const idle = { state: 'idle' };
  const name = 'modelforge-v2-0123456789abcdef01234567';
  await page.route(url => url.pathname === deploymentPath, async route => {
    if (route.request().method() === 'POST') {
      deploymentPosts.push(route.request().postDataJSON());
      ollamaRemoved = false;
      return route.fulfill({ status: 202, json: { state: 'running' } });
    }
    return route.fulfill({ json: {
      merged: idle, gguf: deploymentPosts.length ? { state: 'ready', download: true } : idle,
      ollama: ollamaRemoved ? { state: 'failed', message: 'This model is no longer registered in local Ollama. Import it again.' }
        : deploymentPosts.length ? { state: 'ready', ollama_model: name } : idle,
    } });
  });
  await page.reload();
  await deployment.getByRole('button', { name: 'Import into local Ollama' }).click();
  await deployment.getByText(`ollama run ${name}`, { exact: true }).waitFor();
  assert.deepEqual(deploymentPosts, [{ target: 'ollama' }]);
  ollamaRemoved = true;
  await deployment.getByRole('button', { name: 'Recheck Ollama' }).click();
  await deployment.getByRole('alert').getByText('This model is no longer registered', { exact: false }).waitFor();
  assert.equal(await deployment.getByText(`ollama run ${name}`, { exact: true }).count(), 0);
  await deployment.getByRole('button', { name: 'Import into local Ollama' }).click();
  await deployment.getByText(`ollama run ${name}`, { exact: true }).waitFor();
  assert.deepEqual(deploymentPosts, [{ target: 'ollama' }, { target: 'ollama' }]);
  assert.match(await deployment.getByRole('link', { name: 'Download GGUF' }).getAttribute('href'), /deployment-exports\/gguf$/);

  // The worker did write this output, but nothing on these pages requests or saves it.
  assert((await api(`/runs/${runId}/attempts/${attemptId}/output`)).text.includes(privateText));
  const requests = [];
  page.on('request', request => requests.push(request.url()));
  for (const path of ['#/runs', `#/runs/${runId}`, `#/runs/${runId}/settings`, `#/runs/${runId}/checkpoints`, `#/runs/${runId}/model`]) {
    await page.goto(`${origin}/${path}`);
    await page.getByText('Succeeded', { exact: true }).first().waitFor();
    assert(!(await page.content()).includes(privateText));
  }
  assert.deepEqual(requests.filter(url => url.includes('/output')), []);
  assert.deepEqual(await page.evaluate(() => [localStorage.length, sessionStorage.length]), [0, 0]);
  assert.deepEqual(errors, []);
});

test('cancelling needs confirmation, and keyboard users never lose their place', { timeout: 90000 }, async t => {
  const { api, open, errors } = await start(t);
  const { run_id: runId } = await submit(api, 'cpu', { kind: 'cpu_test', steps: 200 });
  const page = await open(`#/runs/${runId}`);
  const requests = [];
  page.on('request', request => { if (request.method() === 'POST') requests.push(new URL(request.url()).pathname); });
  const focused = () => page.evaluate(() => document.activeElement.textContent);
  const opener = page.getByRole('button', { name: 'Cancel run', exact: true });
  await state(page).getByText('Running', { exact: true }).waitFor();
  assert.equal(await page.getByRole('button', { name: 'Retry run' }).count(), 0);

  await controlsReady(page);
  await opener.focus();
  await page.keyboard.press('Enter');
  await page.getByText('The test stops, and no result is saved.', { exact: false }).waitFor();
  assert.equal(await focused(), 'Cancel this run?');
  for (const close of [() => page.keyboard.press('Escape'), () => page.getByRole('button', { name: 'Keep run' }).press('Enter')]) {
    if (!await page.getByRole('heading', { name: 'Cancel this run?' }).count()) await opener.press('Enter');
    await close();
    await page.getByRole('heading', { name: 'Cancel this run?' }).waitFor({ state: 'detached' });
    assert.equal(await focused(), 'Cancel run');
  }
  assert.deepEqual([requests, (await api(`/runs/${runId}`)).state], [[], 'running']);

  // Two quick presses send one request.
  await opener.press('Enter');
  const held = Promise.withResolvers();
  await page.route('**/cancel', async route => {
    await held.promise;
    await route.continue();
  });
  const confirm = page.getByRole('button', { name: 'Yes, cancel run' });
  await confirm.focus();
  await page.keyboard.press('Enter');
  await page.keyboard.press('Enter');
  await page.getByText('Cancelling the run…').waitFor();
  // The request has been sent, so closing the panel can't keep the run.
  assert.equal(await page.getByRole('button', { name: 'Keep run' }).count(), 0);
  await page.locator('.control-panel').getByRole('button', { name: 'Close', exact: true }).waitFor();
  assert.equal(await confirm.getAttribute('aria-disabled'), 'true');
  assert.equal(await focused(), 'Yes, cancel run');
  // Nothing is shown as cancelled until the controller says so.
  assert.equal(await state(page).textContent(), 'Running');
  held.resolve();
  await state(page).getByText('Cancelled', { exact: true }).waitFor();
  assert.deepEqual(requests, [`/api/runs/${runId}/cancel`]);
  await page.getByRole('region', { name: 'Run controls' }).waitFor({ state: 'detached' });
  // Its buttons are gone, so the focus moves to the run's name.
  assert.equal(await focused(), 'CPU test run');
  assert.equal((await api(`/runs/${runId}`)).state, 'cancelled');
  assert.deepEqual(errors, []);
});

test('a retry whose reply is lost starts one attempt, and an old page can’t start another', { timeout: 90000 }, async t => {
  const { server, api, open, errors } = await start(t);
  const { run_id: runId } = await submit(api, 'cpu', { kind: 'cpu_test', steps: 200 });
  const interrupt = async () => {
    await until(async () => (await api(`/runs/${runId}`)).state === 'running', 'the run to start');
    await server.stop('SIGKILL');
    await server.start();
    await until(async () => (await api(`/runs/${runId}`)).state === 'interrupted', 'the interruption');
  };
  await interrupt();
  // Another tab has the same panel open, and won't load the run again until it's released.
  const old = await open(`#/runs/${runId}`);
  await old.getByRole('button', { name: 'Retry run' }).click();
  await old.getByRole('button', { name: 'Start attempt 2 from the beginning' }).waitFor();
  const waiting = Promise.withResolvers();
  await old.route(`**/api/runs/${runId}`, async route => {
    await waiting.promise;
    await route.continue();
  });
  const page = await open(`#/runs/${runId}`);
  await page.getByRole('button', { name: 'Retry run' }).click();
  await page.getByText('CPU test runs always start from the beginning.').waitFor();

  // The controller saves the retry, but its reply never arrives.
  let sent = 0;
  await page.route('**/retry', async route => {
    sent += 1;
    await route.fetch();
    await route.abort('connectionreset');
  });
  await page.getByRole('button', { name: 'Start attempt 2 from the beginning' }).click();
  await page.locator('.attempts button').getByText('Attempt 2 (current)').waitFor();
  await page.getByRole('heading', { name: 'Retry this run' }).waitFor({ state: 'detached' });
  // It doesn't claim to know who started attempt 2.
  await page.locator('.run-controls [role=alert]').getByText(/^The reply to your retry was lost\. When last checked, the run was on attempt 2/).waitFor();
  assert.equal(sent, 1);

  // The other tab still shows attempt 1, but attempt 2 has been interrupted too. Only the controller can tell.
  await interrupt();
  const first = await api(`/runs/${runId}`);
  const replies = [];
  old.on('response', response => { if (response.request().method() === 'POST') replies.push(response.status()); });
  await old.getByRole('button', { name: 'Start attempt 2 from the beginning' }).click();
  await old.getByText('This run is on another attempt, so the request was not applied.').waitFor();
  waiting.resolve();
  await old.locator('.run-controls [role=alert]').getByText('This run is on another attempt, so the request was not applied.').waitFor();
  assert.deepEqual(replies, [409]);
  assert.equal((await api(`/runs/${runId}`)).attempt_id, first.attempt_id);
  // The panel for the old attempt has closed. Its replacement is for the next one.
  await old.getByRole('button', { name: 'Retry run' }).click();
  await old.getByRole('button', { name: 'Start attempt 3 from the beginning' }).waitFor();
  assert.deepEqual(errors, []);
});

/** G8's saved data, just after its first attempt was interrupted. */
function interruptedG8(data) {
  const events = data.events.slice(0, 33);
  const attempts = data.attempts.filter(attempt => attempt.number === 1);
  const { attempt_id } = attempts[0];
  return {
    ...data, events, attempts,
    checkpoints: data.checkpoints.filter(item => item.attempt_id === attempt_id)
      .map(item => ({ ...item, available: true })).toSorted((a, b) => b.global_step - a.global_step),
    run: {
      ...data.run, attempt_id, attempt_number: 1, state: 'interrupted', error: events.at(-1).payload.error,
      last_sequence: 33, artifact: null, worker_active: false,
    },
  };
}

test('one confirmation sends one request, even if a key is held or the mouse is clicked again', { timeout: 60000 }, async t => {
  const { origin, open, errors } = await start(t);
  const page = await open();
  const { saved } = await serveSaved(page, 'g8', interruptedG8);
  let posts = 0;
  // The controller refuses each one straight away, so it's soon possible to try again.
  await page.route('**/retry', route => {
    posts += 1;
    return route.fulfill({ status: 404, json: { code: 'checkpoint_not_found', message: 'Refused.', issues: [], total_issues: 0 } });
  });
  await page.goto(`${origin}/#/runs/${saved.run.run_id}`);
  const opener = page.getByRole('button', { name: 'Retry run' });
  const confirm = page.getByRole('button', { name: 'Start attempt 2 from step 20' });
  const refused = page.locator('.run-controls [role=alert]').getByText('Refused.');

  // Screen readers need the empty region to exist before its first update.
  await controlsReady(page);
  const progress = page.locator('.run-controls').getByRole('status');
  assert.deepEqual([await progress.count(), await progress.textContent()], [1, '']);

  for (const press of [
    async () => {
      await confirm.focus();
      for (let repeat = 0; repeat < 20; repeat += 1) {
        await page.keyboard.down('Enter');
        await delay(50);
      }
      await page.keyboard.up('Enter');
    },
    async () => {
      const box = await confirm.boundingBox();
      for (let click = 0; click < 5; click += 1) {
        await page.mouse.click(box.x + box.width / 2, box.y + box.height / 2);
        await delay(150);
      }
    },
  ]) {
    posts = 0;
    await opener.press('Enter');
    await confirm.waitFor();
    await press();
    await refused.waitFor();
    assert.equal(posts, 1);
    // Trying again needs a new decision.
    await confirm.waitFor({ state: 'detached' });
  }
  assert.deepEqual(errors, []);
});

test('a replaced history closes a retry that was chosen from the old one', { timeout: 60000 }, async t => {
  const { origin, open, errors } = await start(t);
  const page = await open();
  // Attempt 2 was interrupted before it trained, but not because of its checkpoint.
  const { saved } = await serveSaved(page, 'g8', data => {
    const first = interruptedG8(data);
    const attempts = data.attempts.filter(attempt => attempt.number <= 2);
    const { attempt_id } = attempts.find(attempt => attempt.number === 2);
    const events = structuredClone(data.events.slice(0, 36));
    events.at(-1).payload.error = { code: 'worker_disconnected', message: 'Stopped.', retryable: true };
    return { ...first, attempts, events, run: { ...first.run, attempt_id, attempt_number: 2, error: events.at(-1).payload.error, last_sequence: 36 } };
  });
  await page.goto(`${origin}/#/runs/${saved.run.run_id}`);
  await page.getByRole('button', { name: 'Retry run' }).click();
  const confirm = page.getByRole('button', { name: 'Start attempt 3 from step 20' });
  await confirm.waitFor();
  assert.equal(await confirm.getAttribute('aria-disabled'), 'false');

  // A restored history has the same attempt and number of events, but that checkpoint was refused.
  const error = { code: 'checkpoint_invalid', message: 'This checkpoint is damaged.', retryable: true };
  saved.events.at(-1).payload.error = error;
  Object.assign(saved.run, { error, updated_at: '2026-11-30T12:00:00Z' });
  await page.evaluate(() => window.dispatchEvent(new Event('online')));
  await page.getByText(error.message, { exact: true }).first().waitFor();
  await page.getByText(/may be out of date/).first().waitFor({ state: 'detached' });
  assert.equal(await page.getByRole('radio', { checked: true }).count(), 0);
  assert.equal(await confirm.count(), 0);
  await page.getByRole('button', { name: 'Retry run' }).click();
  await page.getByText('Attempt 2 couldn’t start from the step 20 checkpoint. Choose where to start.').waitFor();
  assert.deepEqual(errors, []);
});

test('a click never confirms something different from what the panel said when it started', { timeout: 60000 }, async t => {
  const { origin, open, errors } = await start(t);
  const page = await open();
  const queued = data => ({
    ...interruptedG8(data), events: data.events.slice(0, 1),
    run: { ...interruptedG8(data).run, state: 'queued', error: null, last_sequence: 1, worker: null },
  });
  const { saved } = await serveSaved(page, 'g8', queued);
  let posts = 0;
  page.on('request', request => { if (request.method() === 'POST') posts += 1; });
  await page.goto(`${origin}/#/runs/${saved.run.run_id}`);
  const opener = page.getByRole('button', { name: 'Cancel run', exact: true });
  await opener.click();
  await page.getByText('This attempt won’t start.', { exact: false }).waitFor();
  const box = await page.getByRole('button', { name: 'Yes, cancel run' }).boundingBox();
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.down();
  // The run starts while the button is held down.
  const started = JSON.parse(await readFile(join(root, 'docs/tasks/evidence/mf-006b/runs/g8.events.jsonl'), 'utf8').then(text => text.split('\n')[1]));
  saved.events.push(started);
  Object.assign(saved.run, { state: 'validating', last_sequence: 2, updated_at: '2026-11-30T12:00:00Z' });
  await state(page).getByText('Running checks', { exact: true }).waitFor();
  await page.mouse.up();
  await delay(500);
  assert.equal(posts, 0);
  assert.equal(await page.getByRole('heading', { name: 'Cancel this run?' }).count(), 0);
  // Opening it again says what would happen now.
  await opener.click();
  await page.getByText('Training stops, and no model is saved.', { exact: false }).waitFor();
  assert.deepEqual(errors, []);
});

test('closing the panel during a cancel doesn’t lose the keyboard’s place', { timeout: 60000 }, async t => {
  const { origin, open, errors } = await start(t);
  const page = await open('', { width: 375, height: 800 });
  // The real-controller test above covers cancellation. Control the response order here so a
  // fast CPU run can't finish on its own while this test checks focus and a live Activity update.
  const run = { ...fixture.runs.runs.find(run => run.run_id === 'run_cpu_active') };
  const { run_id, attempt_id, created_at } = run;
  const attempt = { run_id, attempt_id, created_at, number: 1, launched_at: null, released_at: null,
    start_checkpoint_id: null, worker: null, runtime: null, resolved_config: null };
  const events = [];
  const append = payload => {
    events.push({ schema_version: 1, run_id, attempt_id, sequence: events.length + 1, at: run.updated_at, payload });
    run.last_sequence = events.length;
  };
  append({ type: 'state_changed', from_state: null, to_state: 'queued', error: null });
  append({ type: 'state_changed', from_state: 'queued', to_state: 'validating', error: null });
  append({ type: 'state_changed', from_state: 'validating', to_state: 'running', error: null });
  const expectedEvent = events.at(-1);
  const held = Promise.withResolvers();
  const posts = [];
  await page.route(url => url.pathname === `/api/runs/${run_id}` || url.pathname.startsWith(`/api/runs/${run_id}/`), async route => {
    const url = new URL(route.request().url());
    switch (url.pathname.split('/')[4]) {
      case undefined: return route.fulfill({ json: run });
      case 'attempts': return route.fulfill({ json: { attempts: [attempt], next_offset: null } });
      case 'checkpoints': return route.fulfill({ json: { checkpoints: [], next_offset: null } });
      case 'events': {
        const after = Number(url.searchParams.get('after'));
        return route.fulfill({ json: { events: events.slice(after), next_after: run.last_sequence, has_more: false } });
      }
      case 'cancel': {
        posts.push(route.request().postDataJSON());
        await held.promise;
        const error = { code: 'cancelled_by_user', message: 'The run was cancelled.', retryable: false };
        append({ type: 'state_changed', from_state: 'running', to_state: 'cancelled', error });
        Object.assign(run, { state: 'cancelled', error });
        return route.fulfill({ json: run });
      }
      default: return route.fallback();
    }
  });
  await page.goto(`${origin}/#/runs/${run_id}`);
  const controls = page.getByRole('region', { name: 'Run controls' });
  const opener = controls.getByRole('button', { name: 'Cancel run', exact: true });
  const panel = controls.getByRole('region', { name: 'Cancel this run?' });
  const focused = locator => until(() => locator.evaluate(element => element === document.activeElement), 'keyboard focus');
  try {
    await state(page).getByText('Running', { exact: true }).waitFor();
    await controlsReady(page);
    await opener.focus();
    await page.keyboard.press('Enter');
    await focused(panel.getByRole('heading', { name: 'Cancel this run?' }));
    await page.keyboard.press('Tab');
    const confirm = panel.getByRole('button', { name: 'Yes, cancel run' });
    await focused(confirm);
    await page.keyboard.press('Enter');
    await until(() => posts.length, 'the cancel request to be held');
    assert.deepEqual(posts, [{ expected_attempt_id: attempt_id, expected_event: expectedEvent }]);
    await controls.getByRole('status').getByText('Cancelling the run…', { exact: true }).waitFor();
    assert.equal(await confirm.getAttribute('aria-disabled'), 'true');
    await page.keyboard.press('Tab');
    await focused(panel.getByRole('button', { name: 'Close', exact: true }));
    await page.keyboard.press('Enter');
    await panel.waitFor({ state: 'detached' });
    await focused(opener);
    // A second Enter cannot open a new panel while the request is pending. A new Activity
    // event must actually render while it is held, without moving focus.
    assert.equal(await opener.getAttribute('aria-disabled'), 'true');
    await page.keyboard.press('Enter');
    append({ type: 'log', stream: 'system', text: 'CPU test step 1 of 20' });
    // Reconnecting wakes the same run watcher without depending on its polling interval.
    await page.evaluate(() => window.dispatchEvent(new Event('online')));
    await page.getByRole('list', { name: 'Activity, newest first' }).getByText('CPU test step 1 of 20', { exact: true }).waitFor();
    assert.equal(await panel.count(), 0);
    assert(await opener.evaluate(element => element === document.activeElement));
    assert.equal(await state(page).textContent(), 'Running');
    held.resolve();
    await state(page).getByText('Cancelled', { exact: true }).waitFor();
    await opener.waitFor({ state: 'detached' });
    await focused(page.getByRole('heading', { level: 1, name: 'CPU test run' }));
    assert.equal(await page.getByRole('status').filter({ hasText: /^\s*Cancelled\.\s*$/u }).count(), 1);
    assert.equal(posts.length, 1);
    assert.deepEqual(errors, []);
  } finally {
    held.resolve();
  }
});

test('a press only confirms what the button said and allowed when the press started', { timeout: 60000 }, async t => {
  const { origin, open, errors } = await start(t);
  for (const way of ['Space', 'mouse', 'Space with Shift', 'Space with Enter', 'mouse with another pointer']) {
    const page = await open();
    const { saved } = await serveSaved(page, 'g8', interruptedG8);
    let posts = 0;
    await page.route('**/retry', route => {
      posts += 1;
      return route.fulfill({ status: 404, json: { code: 'checkpoint_not_found', message: 'Refused.', issues: [], total_issues: 0 } });
    });
    const held = Promise.withResolvers();
    await page.route('**/checkpoints*', async route => {
      await held.promise;
      await route.fallback();
    });
    await page.goto(`${origin}/#/runs/${saved.run.run_id}`);
    await page.getByRole('button', { name: 'Retry run' }).click();
    const loading = page.getByRole('button', { name: 'Start attempt 2', exact: true });
    assert.equal(await loading.getAttribute('aria-disabled'), 'true');
    if (way.startsWith('Space')) {
      await loading.focus();
      await page.keyboard.down('Space');
      // Pressing another key doesn't end this press.
      if (way !== 'Space') await page.keyboard.press(way.slice('Space with '.length));
      await delay(50);
    } else {
      const box = await loading.boundingBox();
      await page.mouse.move(box.x + 10, box.y + box.height / 2);
      await page.mouse.down();
      // Neither does another pointer.
      if (way !== 'mouse') {
        await page.locator('body').dispatchEvent('pointerup', { pointerId: 99, pointerType: 'touch' });
        await page.locator('body').dispatchEvent('pointercancel', { pointerId: 99, pointerType: 'touch' });
      }
    }
    // The button becomes available, and says something else, during the press.
    held.resolve();
    const ready = page.getByRole('button', { name: 'Start attempt 2 from step 20' });
    await ready.waitFor();
    if (way.startsWith('Space')) await page.keyboard.up('Space');
    else {
      // The panel has grown, so follow the button.
      const box = await ready.boundingBox();
      await page.mouse.move(box.x + 10, box.y + box.height / 2);
      await page.mouse.up();
    }
    await delay(500);
    assert.equal(posts, 0, way);
    // A new press works, and so does a click without one, as from a screen reader.
    if (way.startsWith('Space')) await ready.press('Space');
    else await ready.evaluate(button => button.click());
    await page.getByText('Refused.', { exact: true }).waitFor();
    assert.equal(posts, 1, way);
    await page.close();
  }
  assert.deepEqual(errors, []);
});

test('a press only confirms the checkpoint that was chosen when it started, even if two are from the same step', { timeout: 60000 }, async t => {
  const { origin, open, errors } = await start(t);
  const page = await open();
  const { saved } = await serveSaved(page, 'g8', data => {
    const first = interruptedG8(data);
    const copy = { ...first.checkpoints[0], checkpoint_id: 'same-step' };
    return { ...first, checkpoints: [first.checkpoints[0], copy] };
  });
  const posts = [];
  await page.route('**/retry', route => {
    posts.push(route.request().postDataJSON().checkpoint_id);
    return route.fulfill({ status: 404, json: { code: 'checkpoint_not_found', message: 'Refused.', issues: [], total_issues: 0 } });
  });
  await page.goto(`${origin}/#/runs/${saved.run.run_id}`);
  await page.getByRole('button', { name: 'Retry run' }).click();
  const confirm = page.getByRole('button', { name: 'Start attempt 2 from step 20' });
  await confirm.waitFor();
  const box = await confirm.boundingBox();
  await page.mouse.move(box.x + 10, box.y + box.height / 2);
  await page.mouse.down();
  await page.getByRole('radio').nth(1).evaluate(radio => radio.click());
  assert.equal(await page.getByRole('radio').nth(1).isChecked(), true);
  // The button still says the same thing.
  await confirm.waitFor();
  await page.mouse.up();
  await delay(300);
  assert.deepEqual(posts, []);
  // A new press confirms the new choice.
  await page.mouse.down();
  await page.mouse.up();
  await page.getByText('Refused.', { exact: true }).waitFor();
  assert.deepEqual(posts, ['same-step']);

  for (const way of ['a click without a pointer ID', 'a key pressed again as soon as it’s released']) {
    await page.getByRole('button', { name: 'Retry run' }).click();
    await confirm.waitFor();
    const click = await confirm.evaluateHandle((button, isPointer) => {
      if (isPointer) {
        button.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true, pointerId: 5, pointerType: 'touch' }));
        // Some browsers send this instead of a PointerEvent.
        return () => button.dispatchEvent(new MouseEvent('click', { bubbles: true, detail: 1 }));
      }
      for (const type of ['keydown', 'keyup', 'keydown']) {
        button.dispatchEvent(new KeyboardEvent(type, { bubbles: true, key: ' ', code: 'Space' }));
      }
      return () => button.click();
    }, way.includes('pointer'));
    await delay(50);
    await page.getByRole('radio').nth(1).check();
    await click.evaluate(send => send());
    await delay(300);
    assert.deepEqual(posts, ['same-step'], way);
    await page.locator('.control-panel').getByRole('button', { name: 'Close', exact: true }).click();
  }
  assert.deepEqual(errors, []);
});

test('a press that’s abandoned never stops the next click, such as from a screen reader', { timeout: 60000 }, async t => {
  const { origin, open, errors } = await start(t);
  for (const way of ['mouse', 'mouse, then a click with a pointer type', 'cancelled touch', 'Space']) {
    const page = await open();
    const { saved } = await serveSaved(page, 'g8', interruptedG8);
    const posts = [];
    await page.route('**/retry', route => {
      posts.push(route.request().postDataJSON().start_from);
      return route.fulfill({ status: 404, json: { code: 'checkpoint_not_found', message: 'Refused.', issues: [], total_issues: 0 } });
    });
    await page.goto(`${origin}/#/runs/${saved.run.run_id}`);
    await page.getByRole('button', { name: 'Retry run' }).click();
    const confirm = page.getByRole('button', { name: /^Start attempt 2 from/ });
    await confirm.waitFor();
    if (way.startsWith('mouse')) {
      const box = await confirm.boundingBox();
      await page.mouse.move(box.x + 10, box.y + box.height / 2);
      await page.mouse.down();
      await page.mouse.move(1, 1);
      await page.mouse.up();
    } else if (way === 'cancelled touch') {
      await confirm.dispatchEvent('pointerdown', { pointerId: 9, pointerType: 'touch' });
      await confirm.dispatchEvent('pointercancel', { pointerId: 9, pointerType: 'touch' });
    } else {
      await confirm.focus();
      await page.keyboard.down('Space');
      await page.getByRole('radio').first().focus();
      await page.keyboard.up('Space');
    }
    await delay(100);
    assert.deepEqual(posts, [], way);
    await page.getByRole('radio', { name: /^The beginning/ }).check();
    await confirm.evaluate((button, pointer) => button.dispatchEvent(new PointerEvent('click', {
      bubbles: true, cancelable: true, ...pointer,
    })), way === 'mouse' || way === 'Space' ? {} : { detail: 1, pointerType: 'mouse' });
    await page.getByText('Refused.', { exact: true }).waitFor({ timeout: 5000 });
    assert.deepEqual(posts, ['beginning'], way);
    await page.close();
  }
  assert.deepEqual(errors, []);
});

test('if the run goes missing or comes back, keyboard users keep their place', { timeout: 60000 }, async t => {
  const { origin, open, errors } = await start(t);
  const page = await open();
  const { saved } = await serveSaved(page, 'g8', interruptedG8);
  let missing = false;
  await page.route(`**/api/runs/${saved.run.run_id}`, route => (missing
    ? route.fulfill({ status: 404, json: { code: 'run_not_found', message: 'Missing.', issues: [], total_issues: 0 } })
    : route.fallback()));
  await page.goto(`${origin}/#/runs/${saved.run.run_id}`);
  const focused = () => page.evaluate(() => document.activeElement.textContent);
  const opener = page.getByRole('button', { name: 'Cancel run', exact: true });
  const refresh = () => page.evaluate(() => window.dispatchEvent(new Event('online')));
  await controlsReady(page);
  // Loading the page doesn't move the focus.
  assert.equal(await page.evaluate(() => document.activeElement === document.body), true);
  for (const place of ['opener', 'confirm']) {
    if (place === 'confirm') {
      await opener.click();
      await page.getByRole('button', { name: 'Yes, cancel run' }).focus();
    } else await opener.focus();
    missing = true;
    await refresh();
    await page.getByRole('heading', { name: 'Not found' }).waitFor();
    await until(async () => await focused() === 'Not found', `the focus to move from the ${place}`);
    missing = false;
    await refresh();
    await page.locator('.run-heading h1').waitFor();
    const name = await page.locator('.run-heading h1').textContent();
    await until(async () => await focused() === name, 'the focus to move back');
    await controlsReady(page);
  }
  assert.deepEqual(errors, []);
});

test('training can be cancelled from the page after its latest measurement', { timeout: 120000 }, async t => {
  const { control, api, open, errors } = await start(t, { training: true });
  await writeFile(join(control, 'plan.json'), JSON.stringify({ train: { steps: 6, save_every: 4, wait_at: 3 } }));
  const { run_id: runId } = await submit(api, 'training', {
    kind: 'sft', sft: { schema_version: 1, method: 'sft_lora', recipe, train_dataset: await publishDataset(api) },
  });
  await until(() => existsSync(join(control, 'step.waiting')), 'training to reach step 3', 40);
  await until(async () => (await allEvents(api, runId)).at(-1).payload.type === 'metric', 'a measurement');
  const page = await open(`#/runs/${runId}`);
  const posts = [];
  page.on('request', request => { if (request.method() === 'POST') posts.push(request.postDataJSON()); });
  await controlsReady(page);
  await page.getByRole('button', { name: 'Cancel run', exact: true }).click();
  await page.getByRole('button', { name: 'Yes, cancel run' }).click();
  await state(page).getByText('Cancelled', { exact: true }).waitFor();
  // The browser writes some of its numbers differently, and the controller still accepts them.
  assert.deepEqual(posts.map(({ expected_event: event }) => event.payload.type), ['metric']);
  assert.equal((await api(`/runs/${runId}`)).state, 'cancelled');
  assert.deepEqual(errors, []);
});

test('no panel opens until the run’s activity has loaded', { timeout: 60000 }, async t => {
  const { origin, open, errors } = await start(t);
  const page = await open();
  const { saved } = await serveSaved(page, 'g8', interruptedG8);
  const held = Promise.withResolvers();
  await page.route('**/events*', async route => {
    await held.promise;
    await route.fallback();
  });
  await page.goto(`${origin}/#/runs/${saved.run.run_id}`);
  const opener = page.getByRole('button', { name: 'Cancel run', exact: true });
  // An ordinary click would wait until the button is enabled.
  await opener.click({ force: true });
  await page.getByText('You can cancel or retry this run once its activity has loaded.').waitFor();
  assert.deepEqual([await opener.getAttribute('aria-disabled'), await page.locator('.control-panel').count()], ['true', 0]);
  held.resolve();
  await controlsReady(page);
  await opener.click();
  await page.getByRole('heading', { name: 'Cancel this run?' }).waitFor();
  assert.deepEqual(errors, []);
});

test('an old cancel panel never stops an attempt that it didn’t show', { timeout: 90000 }, async t => {
  const { server, api, open, errors } = await start(t);
  const { run_id: runId } = await submit(api, 'cpu', { kind: 'cpu_test', steps: 200 });
  await until(async () => (await api(`/runs/${runId}`)).state === 'running', 'the run to start');
  await server.stop('SIGKILL');
  await server.start();
  await until(async () => (await api(`/runs/${runId}`)).state === 'interrupted', 'the interruption');
  const page = await open(`#/runs/${runId}`);
  await page.getByRole('button', { name: 'Cancel run', exact: true }).click();
  await page.getByText('You won’t be able to retry it.', { exact: false }).waitFor();
  const replies = [];
  page.on('response', response => { if (response.request().method() === 'POST') replies.push(response.status()); });
  // This page refreshes every 10 seconds, so it's still showing attempt 1.
  await change(api, runId, 'retry');
  await page.getByRole('button', { name: 'Yes, cancel run' }).click();
  await page.locator('.attempts button').getByText('Attempt 2 (current)').waitFor();
  await page.getByText('This run is on another attempt, so the request was not applied.').waitFor();
  assert.deepEqual(replies, [409]);
  assert.notEqual((await api(`/runs/${runId}`)).state, 'cancelled');
  assert.deepEqual(errors, []);
});

test('leaving the page removes the output before the browser can keep a copy of the page', { timeout: 60000 }, async t => {
  const { origin, open, errors } = await start(t);
  const page = await open();
  const { saved } = await serveSaved(page, 'g8', interruptedG8);
  // Count the page's own requests, so that none can be missed.
  let requests = 0;
  page.on('request', request => { if (request.url().includes('/output')) requests += 1; });
  await page.route('**/output*', route => {
    const { attempt_id, run_id } = saved.run;
    const offset = Number(new URL(route.request().url()).searchParams.get('offset') ?? 0);
    const next_offset = Buffer.byteLength(privateText);
    return route.fulfill({ json: { run_id, attempt_id, offset, next_offset, text: offset ? '' : privateText, complete: false } });
  });
  await page.goto(`${origin}/#/runs/${saved.run.run_id}/output`);
  const show = page.getByRole('button', { name: 'Show training output' });
  await show.click();
  await page.locator('.output-text').getByText(privateText).waitFor();
  // The browser can freeze the page as soon as this event finishes. A later update would be too late.
  const left = await page.evaluate(text => {
    window.dispatchEvent(new PageTransitionEvent('pagehide', { persisted: true }));
    return document.body.textContent.includes(text);
  }, privateText);
  assert.equal(left, false);
  await page.evaluate(() => window.dispatchEvent(new PageTransitionEvent('pageshow', { persisted: true })));
  await page.evaluate(() => window.dispatchEvent(new Event('online')));
  await delay(300);
  await show.waitFor();
  assert.equal(requests, 1);
  assert(!(await page.content()).includes(privateText));
  assert.deepEqual(errors, []);
});

test('a chosen start is never replaced, and can’t be confirmed while the details are loading', { timeout: 60000 }, async t => {
  const { origin, open, errors } = await start(t);
  const page = await open();
  const { saved } = await serveSaved(page, 'g8', data => ({ ...interruptedG8(data), run: { ...interruptedG8(data).run, worker_active: true } }));
  const posts = [];
  page.on('request', request => { if (request.method() === 'POST') posts.push(request.postDataJSON()); });
  await page.goto(`${origin}/#/runs/${saved.run.run_id}`);
  await page.getByRole('button', { name: 'Retry run' }).click();
  const confirm = page.getByRole('button', { name: /^Start attempt 2/ });
  await page.getByRole('button', { name: 'Start attempt 2 from step 20' }).waitFor();

  // The worker stops, which reloads the checkpoints. The newest one's files have been removed.
  const held = Promise.withResolvers();
  await page.route('**/checkpoints*', async route => {
    await held.promise;
    await route.fallback();
  });
  saved.checkpoints[0].available = false;
  saved.run.worker_active = false;
  await page.getByText('Loading the latest attempts and checkpoints…').waitFor();
  assert.equal(await confirm.getAttribute('aria-disabled'), 'true');
  await confirm.press('Enter');
  held.resolve();
  await page.getByText('The checkpoint you chose is no longer available. Choose where to start.').waitFor();
  assert.deepEqual(await page.getByRole('radio').evaluateAll(items => items.map(item => item.checked)), [false, false]);
  assert.deepEqual([await confirm.textContent(), await confirm.getAttribute('aria-disabled')], ['Start attempt 2', 'true']);
  await confirm.press('Enter');
  await delay(200);
  assert.deepEqual(posts, []);
  assert.deepEqual(errors, []);
});

test('a training run retries from the exact checkpoint chosen, and its output stays private until opened', { timeout: 150000 }, async t => {
  const { origin, data, control, server, api, open, errors } = await start(t, { training: true });
  const plan = train => writeFile(join(control, 'plan.json'), JSON.stringify({ train }));
  await plan({ steps: 6, save_every: 2, kill_at: 5, print: `${privateText}-1 \u001b[31m<b>red</b>\u001b[0m\r\n` });
  const { run_id: runId, attempt_id: firstId } = await submit(api, 'training', {
    kind: 'sft', sft: { schema_version: 1, method: 'sft_lora', recipe, train_dataset: await publishDataset(api) },
  });
  const stopped = async () => until(async () => {
    const run = await api(`/runs/${runId}`);
    return run.state === 'interrupted' && !run.worker_active;
  }, 'the interruption', 40);
  await stopped();
  const { checkpoints } = await api(`/runs/${runId}/checkpoints`);
  assert.deepEqual(checkpoints.map(checkpoint => checkpoint.global_step), [4, 2]);

  // Damage the newest checkpoint, as in G8.
  const page = await open(`#/runs/${runId}/output`);
  const requests = [];
  page.on('request', request => requests.push([request.method(), request.url(), request.postData()]));
  const outputRequests = () => requests.filter(([, url]) => url.includes('/output'));
  const posts = () => requests.filter(([method]) => method === 'POST').map(([, url, body]) => [new URL(url).pathname, JSON.parse(body)]);
  const weights = join(data, 'checkpoints', checkpoints[0].checkpoint_id, 'adapter_model.safetensors');
  assert(existsSync(weights), weights);
  await rm(weights);
  await writeFile(weights, 'damaged');

  await page.getByRole('button', { name: 'Retry run' }).click();
  await page.getByRole('radio', { name: /^Step 4 \(suggested\)/ }).waitFor();
  assert.deepEqual(await page.getByRole('radio').evaluateAll(items => items.map(item => item.checked)), [true, false, false]);
  await page.getByRole('button', { name: 'Start attempt 2 from step 4' }).click();
  await page.getByText('This checkpoint is missing or damaged.', { exact: false }).first().waitFor({ timeout: 20000 });
  await stopped();

  // Nothing is chosen for the user now, and the damaged checkpoint is marked.
  await page.getByRole('button', { name: 'Retry run' }).click();
  await page.getByText('Attempt 2 couldn’t start from the step 4 checkpoint. Choose where to start.').waitFor();
  assert.deepEqual(await page.getByRole('radio').evaluateAll(items => items.map(item => item.checked)), [false, false, false]);
  await page.getByText('Attempt 2 couldn’t start from this checkpoint', { exact: true }).waitFor();
  assert.equal(await page.getByRole('button', { name: 'Start attempt 3', exact: true }).getAttribute('aria-disabled'), 'true');
  for (const width of [768, 375, 320]) {
    await page.setViewportSize({ width, height: 800 });
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth), 0, `${width}px`);
  }
  await page.setViewportSize({ width: 1200, height: 900 });
  await plan({ steps: 6, save_every: 2, wait_at: 5, print: `${privateText}-3 first line\n` });
  await page.getByRole('radio', { name: /^Step 2/ }).check();
  await page.getByRole('button', { name: 'Start attempt 3 from step 2' }).click();
  await until(() => existsSync(join(control, 'step.waiting')), 'attempt 3 to reach step 5');
  const { attempts } = await api(`/runs/${runId}/attempts`);
  // Each one names the attempt that was shown, and the event that interrupted it.
  const interruptions = (await allEvents(api, runId)).filter(event => event.payload.to_state === 'interrupted');
  assert.deepEqual(posts(), [0, 1].map(index => [`/api/runs/${runId}/retry`, {
    start_from: 'checkpoint', checkpoint_id: checkpoints[index].checkpoint_id,
    expected_attempt_id: attempts[2 - index].attempt_id, expected_event: interruptions[index],
  }]));
  assert.deepEqual(attempts.map(attempt => attempt.start_checkpoint_id), [checkpoints[1].checkpoint_id, checkpoints[0].checkpoint_id, null]);

  // Output starts hidden, and each attempt is opened separately.
  await page.getByRole('heading', { name: 'Training output Attempt 3' }).waitFor();
  const box = page.locator('.output-text');
  const show = page.getByRole('button', { name: 'Show training output' });
  await show.waitFor();
  assert.deepEqual([outputRequests(), await box.count()], [[], 0]);
  await show.click();
  await box.getByText(`${privateText}-3 first line`).waitFor();
  await page.getByText('New output appears here automatically.').waitFor();

  // It continues after a controller restart, without repeating anything.
  await server.stop('SIGKILL');
  await page.locator('.detail-panel').getByText(/Could not reach the local controller.*Showing output loaded/).waitFor({ timeout: 15000 });
  assert((await box.textContent()).includes(`${privateText}-3`));
  await server.start();
  await writeFile(join(control, 'continue'), '');
  await page.getByText('This attempt’s output is complete.').waitFor({ timeout: 30000 });
  const saved = await api(`/runs/${runId}/attempts/${attempts[0].attempt_id}/output`);
  assert.deepEqual([await box.textContent(), saved.complete], [saved.text, true]);
  await state(page).getByText('Succeeded', { exact: true }).waitFor();

  // Choosing another attempt, hiding it, or changing tabs removes it.
  await page.locator('.attempts button').filter({ hasText: 'Attempt 1' }).click();
  await show.waitFor();
  assert(!(await page.content()).includes(privateText));
  await show.click();
  await box.getByText(`${privateText}-1 <b>red</b>`).waitFor();
  assert.equal(await box.textContent(), `${privateText}-1 <b>red</b>\n`);
  assert.equal(await box.locator('b').count(), 0);
  await page.getByRole('button', { name: 'Hide training output' }).click();
  assert(!(await page.content()).includes(privateText));
  await show.click();
  await box.waitFor();
  const tabs = page.getByRole('navigation', { name: 'Run details' });
  await tabs.getByRole('link', { name: 'Settings' }).click();
  // The link changes the address first, so wait for the tab itself.
  await page.getByRole('heading', { name: /^Settings/ }).waitFor();
  assert(!(await page.content()).includes(privateText));
  await tabs.getByRole('link', { name: 'Output' }).click();
  await show.waitFor();
  assert(!(await page.content()).includes(privateText));

  // Attempt 2 never started a worker, so it has no output. Output is only requested for the attempts that were opened.
  await page.locator('.attempts button').filter({ hasText: 'Attempt 2' }).click();
  await show.click();
  await page.getByText('This attempt doesn’t have any training output.').waitFor();
  assert.deepEqual([...new Set(outputRequests().map(([, url]) => new URL(url).pathname.split('/')[5]))],
    [attempts[0].attempt_id, firstId, attempts[1].attempt_id]);
  assert.deepEqual(await page.evaluate(() => [localStorage.length, sessionStorage.length]), [0, 0]);
  assert(!page.url().includes(privateText) && page.url().startsWith(origin));
  assert.deepEqual(errors, []);
});

test('first-run guide supports keyboard use and recovery in the CPU-only workbench without starting work', { timeout: 60000 }, async t => {
  // start() explicitly clears MODELFORGE_SFT_RUNTIME. Don't inherit training configuration.
  const { open, api, errors } = await start(t, { workbench: true });
  assert.equal((await api('/training/options')).available, false);
  const page = await open('', { width: 375, height: 800 });
  const status = page.getByRole('banner').getByRole('status');
  await status.getByText('Local controller connected', { exact: true }).waitFor();
  await page.getByRole('heading', { name: 'ModelForge Studio' }).waitFor();
  const requests = [];
  page.on('request', request => requests.push([request.method(), new URL(request.url()).pathname]));
  let online = true;
  await page.route('**/api/health', route => online ? route.continue() : route.fulfill({ status: 503 }));
  const isFocused = locator => locator.evaluate(element => element === document.activeElement);
  const tabTo = async locator => {
    for (let i = 0; i < 20; i++) {
      await page.keyboard.press('Tab');
      if (await isFocused(locator)) return;
    }
    assert.fail('Keyboard focus did not reach the expected control.');
  };
  const navigation = page.getByRole('navigation', { name: 'Workbench' });
  const firstRun = page.getByRole('link', { name: 'First-run checklist', exact: true });
  await tabTo(firstRun);
  await page.keyboard.press('Enter');
  const main = page.getByRole('main');
  const heading = main.getByRole('heading', { name: 'First run', exact: true });
  await until(() => isFocused(heading), 'focus on the first-run heading');
  assert.equal(await navigation.getByRole('link', { name: 'Studio', exact: true }).getAttribute('aria-current'), 'page');
  assert.equal(await navigation.getByRole('link', { name: 'Datasets', exact: true }).getAttribute('aria-current'), null);
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 375);
  const setup = main.locator('summary').filter({ hasText: 'Start the local controller' });
  const command = main.getByText(/modelforge check/);
  await command.waitFor({ state: 'hidden' });

  // The offline default opens the disclosure, but an explicit keyboard choice survives reconnection.
  online = false;
  await status.getByText('Local controller offline', { exact: true }).waitFor();
  await main.getByText(/The local controller isn’t responding/).waitFor();
  await command.waitFor();
  await tabTo(setup);
  await page.keyboard.press('Space');
  await command.waitFor({ state: 'hidden' });
  await page.keyboard.press('Enter');
  await command.waitFor();
  online = true;
  await status.getByText('Local controller connected', { exact: true }).waitFor();
  await main.getByText(/The local controller isn’t responding/).waitFor({ state: 'detached' });
  assert(await command.isVisible(), 'the setup remained open after reconnecting');
  assert(await isFocused(setup), 'reconnecting did not move focus');
  for (const [name, file] of [['full setup guide', 'development.md'], ['SSH worker guide', 'ssh-workers.md']]) {
    const doc = main.getByRole('link', { name: new RegExp(`${name}.*GitHub.*new tab`, 'i') });
    const url = new URL(await doc.getAttribute('href'));
    assert.equal(url.origin, 'https://github.com');
    assert.match(url.pathname, /^\/AndrewKaranu\/ModelForgeV2\/blob\/(?:[a-f0-9]{40}|main)\/docs\//u);
    assert.equal(url.pathname.split('/').at(-1), file);
    assert.equal(await doc.getAttribute('target'), '_blank');
    assert.equal(await doc.getAttribute('rel'), 'noopener noreferrer');
    if (url.pathname.includes('/blob/main/')) assert.match(await doc.textContent(), /latest online/i);
  }
  await page.keyboard.press('Space');
  await command.waitFor({ state: 'hidden' });
  online = false;
  await status.getByText('Local controller offline', { exact: true }).waitFor();
  assert(!(await command.isVisible()), 'the setup remained closed after disconnecting again');
  online = true;

  const example = main.locator('summary').filter({ hasText: 'See a Messages JSONL example' });
  const exampleCode = main.getByText(/When does the library open\?/);
  await exampleCode.waitFor({ state: 'hidden' });
  await tabTo(example);
  await page.keyboard.press('Enter');
  await exampleCode.waitFor();
  await page.keyboard.press('Space');
  await exampleCode.waitFor({ state: 'hidden' });
  await main.getByText(/A connected controller, a detected GPU/).waitFor();
  assert(requests.length && requests.every(([method, path]) => method === 'GET' && path === '/api/health'));
  await tabTo(main.getByRole('link', { name: 'Open dataset import' }));
  await page.keyboard.press('Enter');
  await main.getByRole('heading', { name: 'Import dataset', exact: true }).waitFor();
  await page.goBack();
  await until(() => isFocused(heading), 'focus after returning to the first-run guide');
  await tabTo(main.getByRole('link', { name: 'Open Start a run' }));
  await page.keyboard.press('Enter');
  await main.getByRole('heading', { name: 'Training isn’t available', exact: true }).waitFor();
  assert(requests.every(([method]) => method === 'GET'));
  assert.deepEqual(errors, []);
});
