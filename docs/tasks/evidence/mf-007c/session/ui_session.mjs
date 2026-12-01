// MF-007c's GPU session: checks V1–V7 through the real page.
//
//     node ui_session.mjs CONFIG.json [CHECK...]
//
// Every action in V1–V6 goes through the page: importing, starting, retrying, cancelling and opening output.
// The API is read only to compare it with the page. The only actions outside the page simulate crashes: V2
// kills the controller, and V3 kills a worker group. Those run on the training machine through target.py.
// Each check passes only if all its conditions do. The script stops at the first check that fails, and saves
// every result it reached. Raw training output is never saved: V4 compares it by length and SHA-256.

import { createHash } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { join } from 'node:path';
import { isDeepStrictEqual } from 'node:util';

const config = JSON.parse(await readFile(process.argv[2], 'utf8'));
const only = new Set(process.argv.slice(3));
const require = createRequire(join(config.web, 'package.json'));
const { chromium } = require('playwright-core');
const { createServer } = require('vite');
const rehearsal = config.mode === 'rehearsal';
const delay = milliseconds => new Promise(resolve => setTimeout(resolve, milliseconds));

// ==================== Helpers ====================

async function api(path, options) {
  const response = await fetch(`${config.origin}/api${path}`, options);
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  return response.json();
}

async function events(runId) {
  const found = [];
  for (;;) {
    const page = await api(`/runs/${runId}/events?after=${found.length}&limit=100`);
    found.push(...page.events);
    if (!page.has_more) return found;
  }
}

/** Run a target.py command on the training machine. */
function target(command, ...args) {
  const [program, ...rest] = config.target;
  const result = spawnSync(program, [...rest, command, config.session, ...args], { encoding: 'utf8' });
  if (result.status !== 0) throw new Error(`target.py ${command}: ${result.stderr.trim() || result.status}`);
  return JSON.parse(result.stdout.trim().split('\n').at(-1));
}

async function until(condition, what, seconds = 60) {
  const deadline = Date.now() + seconds * 1000;
  for (;;) {
    const found = await condition();
    if (found) return found;
    if (Date.now() > deadline) throw new Error(`Timed out waiting for ${what}`);
    await delay(250);
  }
}

const ended = run => ['succeeded', 'failed', 'cancelled', 'interrupted'].includes(run.state) && !run.worker_active;
const losses = (list, attemptId) => Object.fromEntries(list
  .filter(event => event.payload.type === 'metric' && event.payload.loss !== null && (!attemptId || event.attempt_id === attemptId))
  .map(event => [event.payload.step, event.payload.loss]));
const evalLosses = (list, attemptId) => Object.fromEntries(list
  .filter(event => event.payload.type === 'metric' && event.payload.eval_loss !== null && (!attemptId || event.attempt_id === attemptId))
  .map(event => [event.payload.step, event.payload.eval_loss]));

async function reference(name) {
  if (rehearsal) return null;
  const text = await readFile(config.references[name], 'utf8');
  return text.trimEnd().split('\n').map(line => JSON.parse(line));
}

/** The expected losses for these steps: MF-006b's saved run, or the stand-in's 1/step in a rehearsal. */
function expectedLosses(saved, steps) {
  if (!saved) return Object.fromEntries(steps.map(step => [step, 1 / step]));
  const all = losses(saved);
  return Object.fromEntries(steps.map(step => [step, all[step]]));
}

const results = [];
class Check {
  constructor(name) {
    Object.assign(this, { name, conditions: [], details: {}, started: new Date().toISOString() });
  }

  expect(label, actual, expected) {
    const passed = isDeepStrictEqual(actual, expected);
    this.conditions.push({ label, passed, ...(passed ? {} : { actual: summarize(actual), expected: summarize(expected) }) });
    return passed;
  }

  ok(label, passed, detail) {
    this.conditions.push({ label, passed: Boolean(passed), ...(passed || detail === undefined ? {} : { detail: summarize(detail) }) });
    return passed;
  }

  get passed() {
    return this.conditions.length > 0 && this.conditions.every(condition => condition.passed);
  }
}

/** Keep failure details short, and never include raw output. */
function summarize(value) {
  const text = JSON.stringify(value) ?? String(value);
  return text.length > 400 ? `${text.slice(0, 400)}…` : value;
}

async function save() {
  await mkdir(config.results, { recursive: true });
  const scripts = {};
  for (const name of ['ui_session.mjs', 'target.py']) {
    scripts[name] = createHash('sha256').update(await readFile(new URL(name, import.meta.url))).digest('hex');
  }
  await writeFile(join(config.results, 'results.json'), `${JSON.stringify({
    mode: config.mode, commit: config.commit, scripts, checks: results.map(item => ({ ...item, passed: item.passed })),
  }, null, 2)}\n`);
}

async function check(name, run) {
  if (only.size && !only.has(name)) return;
  const current = new Check(name);
  results.push(current);
  try {
    await run(current);
  } catch (error) {
    current.ok('finished without an error', false, error.message);
  }
  current.finished = new Date().toISOString();
  await save();
  console.log(`${current.passed ? 'PASS' : 'FAIL'} ${name}: ${current.conditions.filter(item => item.passed).length}/${current.conditions.length}`);
  if (!current.passed) {
    for (const condition of current.conditions.filter(item => !item.passed)) console.log(`  ✗ ${condition.label}`);
    throw new Error(`${name} failed`);
  }
}

// ==================== The page ====================

const browser = await chromium.launch();
const pageErrors = [];
async function newPage(path = '') {
  const context = await browser.newContext({ viewport: { width: 1280, height: 900 } });
  const page = await context.newPage();
  page.setDefaultTimeout(20000);
  page.on('pageerror', error => pageErrors.push(error.message));
  await page.goto(`${config.origin}/${path}`);
  return page;
}

async function importDataset(page, path, name) {
  await page.goto(`${config.origin}/#/data/import`);
  await page.locator('input[type=file]').setInputFiles(path);
  await page.getByRole('button', { name: 'Validate file' }).click();
  // With no invalid rows, the button says "Save dataset".
  const save = page.getByRole('button', { name: /^Save (dataset|\d+ valid rows?)$/ });
  await save.waitFor({ timeout: 60000 });
  await page.getByLabel('Dataset name').fill(name);
  await save.click();
  await page.waitForURL(/#\/data\/[^/]+\/versions\/[^/]+$/, { timeout: 60000 });
}

/** Fill in Start a run, review it, start it, and return the new run's ID. */
async function startRun(page, { label, length, settings = {}, validation = true }) {
  if (config.plans?.[label]) target('plan', JSON.stringify(config.plans[label]));
  await page.goto(`${config.origin}/#/runs/new`);
  await page.locator('#start-train').waitFor();
  await page.locator('#start-train').selectOption({ label: 'train' });
  if (validation) await page.locator('#start-validation').selectOption({ label: 'validation' });
  await page.locator('#start-label').fill(label);
  if (length) await page.locator('#start-length').fill(String(length));
  if (Object.keys(settings).length) await page.locator('details.advanced summary').click();
  for (const [name, value] of Object.entries(settings)) await page.locator(`#start-${name}`).fill(String(value));
  await page.getByRole('button', { name: 'Review' }).click();
  await page.getByRole('heading', { name: 'Check the run' }).waitFor();
  await page.getByRole('button', { name: 'Start run' }).click();
  await page.waitForURL(/#\/runs\/[0-9a-f]{32}$/, { timeout: 60000 });
  return page.url().split('/').at(-1);
}

const badge = page => page.locator('.run-summary .run-badge');
const activityCount = page => page.locator('.activity > li').count();

// ==================== Checks ====================

const runs = {};
const refs = {};

await check('V1', async check => {
  const page = await newPage('#/data/import');
  await importDataset(page, config.fixtures.train, 'train');
  await importDataset(page, config.fixtures.validation, 'validation');
  for (const item of (await api('/datasets')).datasets) {
    refs[item.name] = await api(`/datasets/${item.dataset_id}/versions/${item.latest_version_id}/ref`);
  }
  check.expect('both datasets were saved through the page', Object.keys(refs).sort(), ['train', 'validation']);
  const runId = runs.short = await startRun(page, { label: 'short', settings: { keep_checkpoints: 4 } });
  const run = await until(async () => { const found = await api(`/runs/${runId}`); return ended(found) && found; }, 'the short run', 900);
  check.expect('the run succeeded', [run.state, run.error], ['succeeded', null]);
  const saved = Object.fromEntries(Object.entries(run.request.sft.settings).filter(([, value]) => value !== null));
  check.expect('only the changed setting was sent', saved, { keep_checkpoints: 4 });
  check.expect('the datasets are the references the server gave out', [run.request.sft.train_dataset, run.request.sft.validation_dataset], [refs.train, refs.validation]);
  check.expect('the name was sent as typed', run.request.sft.output_label, 'short');
  const [attempt] = (await api(`/runs/${runId}/attempts`)).attempts;
  const sources = Object.fromEntries(attempt.resolved_config.resolutions.map(item => [item.field, item.source]));
  check.expect('the changed setting is recorded as chosen', sources.keep_checkpoints, 'requested');
  check.ok('every other setting came from the recipe or the hardware', Object.entries(sources)
    .every(([field, source]) => field === 'keep_checkpoints' || ['recipe_default', 'not_applicable', 'hardware'].includes(source)), sources);
  const list = await events(runId);
  const steps = Object.keys(losses(list)).map(Number);
  check.expect('every training loss matches the reference', losses(list), expectedLosses(await reference('short'), steps));
  if (!rehearsal) {
    check.expect('it trained the same steps as the reference', steps.length, Object.keys(losses(await reference('short'))).length);
    check.expect('every evaluation loss matches the reference', evalLosses(list), evalLosses(await reference('short')));
    const model = await api(`/runs/${runId}/artifact`);
    const expected = JSON.parse(await readFile(config.references.model, 'utf8')).model;
    const adapter = files => files.find(file => file.path === 'adapter_model.safetensors')?.artifact;
    check.expect('the adapter matches the reference', adapter(model.files), adapter(expected.files));
  }
  await page.goto(`${config.origin}/#/runs/${runId}`);
  await badge(page).getByText('Succeeded', { exact: true }).waitFor();
  check.expect('the page shows the run as succeeded', await badge(page).textContent(), 'Succeeded');
  check.expect('the page had no errors', pageErrors, []);
  await page.context().close();
});

await check('V5', async check => {
  const runId = runs.short;
  const page = await newPage(`#/runs/${runId}/model`);
  const model = await api(`/runs/${runId}/artifact`);
  const rows = page.locator('.detail-panel tbody tr');
  await rows.first().waitFor();
  check.expect('every file is listed', await rows.locator('td:first-child').allTextContents(), model.files.map(file => file.path));
  check.expect('every checksum is shown', await rows.locator('td:last-child').allTextContents(), model.files.map(file => file.artifact.sha256));
  check.expect('every exact size is available', await rows.locator('td:nth-child(2)').evaluateAll(cells => cells.map(cell => cell.title)),
    model.files.map(file => `${file.artifact.size_bytes.toLocaleString('en-US')} bytes`));
  const text = await page.locator('.detail-panel').innerText();
  check.ok('the settings fingerprint is shown', text.includes(model.resolved_config.config_sha256));
  check.ok('the runtime is shown', text.includes(model.runtime.runtime_id));
  check.ok('both dataset versions are shown', text.includes(refs.train.version_id) && text.includes(refs.validation.version_id));
  check.ok('the base model and revision are shown', text.includes(model.resolved_config.recipe.base_model.repo_id)
    && text.includes(model.resolved_config.recipe.base_model.revision));
  check.ok('the reload check doesn’t claim quality', text.includes('This shows the files work, not how good the model is.'), text.slice(0, 200));
  check.expect('the page had no errors', pageErrors, []);
  await page.context().close();
});

await check('V2', async check => {
  const label = 'long';
  let page = await newPage();
  const runId = runs.long = await startRun(page, { label, length: config.lengths.long, settings: config.lengths.longSettings });
  const run = await api(`/runs/${runId}`);
  await until(async () => Object.keys(losses(await events(runId))).length >= config.lengths.longPause, 'training to get going', 600);
  // Close the browser, then open the run again.
  await page.context().close();
  page = await newPage(`#/runs/${runId}`);
  await badge(page).getByText('Training', { exact: true }).waitFor();
  check.expect('the reopened page shows the same attempt', (await api(`/runs/${runId}`)).attempt_id, run.attempt_id);

  // Open the output before the restart, for V4.
  await page.goto(`${config.origin}/#/runs/${runId}/output`);
  await page.getByRole('button', { name: 'Show training output' }).click();
  await page.locator('.output-text').waitFor();

  const killed = target('controller-kill');
  check.expect('the controller stopped', killed.answers, false);
  const offline = page.locator('[data-testid="outdated"]');
  await offline.waitFor({ timeout: 30000 });
  check.expect('the training state stays Training while the controller is down', await badge(page).textContent(), 'Training');
  check.ok('old worker status is labelled as last known', await page.getByText('Last known worker status').count() === 1);
  const started = target('controller-start');
  check.ok('the controller started again', started.started);
  await offline.waitFor({ state: 'detached', timeout: 60000 });
  const done = await until(async () => { const found = await api(`/runs/${runId}`); return ended(found) && found; }, 'the long run', 1800);
  check.expect('the run succeeded on the same attempt', [done.state, done.attempt_id, done.attempt_number], ['succeeded', run.attempt_id, 1]);
  const list = await events(runId);
  check.expect('the events are complete and in order', list.map(event => event.sequence), list.map((_, index) => index + 1));
  check.expect('every event belongs to the first attempt', [...new Set(list.map(event => event.attempt_id))], [run.attempt_id]);
  const steps = Object.keys(losses(list)).map(Number);
  check.expect('every training loss matches the reference', losses(list), expectedLosses(await reference('long'), steps));
  // The page shows each event once.
  await page.goto(`${config.origin}/#/runs/${runId}`);
  await badge(page).getByText('Succeeded', { exact: true }).waitFor({ timeout: 60000 });
  const shown = list.filter(event => event.payload.type !== 'metric').length;
  const older = page.getByRole('button', { name: 'Show older activity' });
  while (await older.count()) await older.click();
  check.expect('the page shows every activity item once', await activityCount(page), shown);
  check.expect('the page had no errors', pageErrors, []);
  runs.longPage = page;
});

await check('V4', async check => {
  const runId = runs.long;
  const page = runs.longPage ?? await newPage();
  const [attempt] = (await api(`/runs/${runId}/attempts`)).attempts;
  let raw = '';
  let offset = 0;
  for (;;) {
    const part = await api(`/runs/${runId}/attempts/${attempt.attempt_id}/output?offset=${offset}`);
    if (part.offset !== offset) throw new Error('An output page started somewhere else.');
    raw += part.text;
    if (part.complete) {
      offset = part.next_offset;
      break;
    }
    if (part.next_offset === offset) await delay(500);
    offset = part.next_offset;
  }
  const bytes = Buffer.from(raw, 'utf8');
  const file = target('log', attempt.attempt_id);
  check.expect('the API’s output matches worker.log byte for byte', [bytes.length, createHash('sha256').update(bytes).digest('hex')], [file.size, file.sha256]);
  check.expect('the last offset is the end of worker.log', offset, file.size);

  await page.goto(`${config.origin}/#/runs/${runId}/output`);
  await page.getByRole('button', { name: 'Show training output' }).click();
  await page.getByText('This attempt’s output is complete.').waitFor({ timeout: 60000 });
  const server = await createServer({ root: config.web, configFile: false, appType: 'custom', server: { middlewareMode: true, ws: false } });
  try {
    const { plainText, maxText } = await server.ssrLoadModule('/src/runs/output.ts');
    const cleaned = plainText()(raw);
    const shown = await page.locator('.output-text').textContent();
    check.details['cleaned characters'] = cleaned.length;
    if (cleaned.length <= maxText) {
      check.expect('the page shows exactly the app’s cleaning of the raw output', [shown.length, createHash('sha256').update(shown).digest('hex')],
        [cleaned.length, createHash('sha256').update(cleaned).digest('hex')]);
    } else {
      // The page trims as it goes, so its first line can differ. It must still be the end of the cleaned text.
      check.ok('the page shows the end of the cleaned output, within the limit', shown.length <= maxText && cleaned.endsWith(shown));
      check.ok('the page says earlier output isn’t shown', await page.getByText('Earlier output', { exact: false }).count() > 0);
    }
  } finally {
    await server.close();
  }
  const sample = raw.trim().split('\n').find(line => line.trim().length > 20)?.trim().slice(0, 20);
  await page.getByRole('button', { name: 'Hide training output' }).click();
  for (const tab of ['', '/settings', '/checkpoints', '/model']) {
    await page.goto(`${config.origin}/#/runs/${runId}${tab}`);
    await page.locator('.run-summary').waitFor();
    check.ok(`the output isn’t on the ${tab || 'overview'} tab`, !sample || !(await page.content()).includes(sample));
  }
  check.expect('nothing is in browser storage', await page.evaluate(() => [localStorage.length, sessionStorage.length]), [0, 0]);
  check.ok('the output isn’t in the address', !sample || !page.url().includes(encodeURIComponent(sample)));
  check.expect('the page had no errors', pageErrors, []);
  await page.context().close();
});

await check('V3', async check => {
  const page = await newPage();
  const runId = runs.medium = await startRun(page, { label: 'medium', length: config.lengths.medium, settings: config.lengths.mediumSettings });
  const first = (await api(`/runs/${runId}`)).attempt_id;
  await until(async () => (await api(`/runs/${runId}/checkpoints`)).checkpoints.length >= config.lengths.killAfter, 'checkpoints before the kill', 600);
  const kill = target('kill-group', first);
  check.expect('every worker process was in the supervisor’s group', kill.groups, [kill.leader]);
  check.expect('the workers stopped and the GPU lock is free', [kill.remaining, kill.gpu_lock_held], [0, false]);
  const run = await until(async () => { const found = await api(`/runs/${runId}`); return ended(found) && found; }, 'the interruption', 120);
  check.expect('the run is interrupted, and can be retried', [run.state, run.error?.code, run.error?.retryable], ['interrupted', 'worker_disconnected', true]);
  await page.goto(`${config.origin}/#/runs/${runId}`);
  await badge(page).getByText('Interrupted', { exact: true }).waitFor({ timeout: 30000 });
  check.ok('the page shows the error', await page.getByText(run.error.message, { exact: true }).count() > 0);
  const checkpoints = (await api(`/runs/${runId}/checkpoints`)).checkpoints.filter(item => item.available && item.attempt_id === first);
  const older = checkpoints.at(-1);
  check.ok('there were at least two checkpoints', checkpoints.length >= 2, checkpoints.length);
  const before = losses(await events(runId), first);

  await page.getByRole('button', { name: 'Retry run' }).click();
  await page.getByRole('radio', { name: new RegExp(`^Step ${older.global_step}\\b`) }).check();
  await page.getByRole('button', { name: `Start attempt 2 from step ${older.global_step}` }).click();
  const done = await until(async () => { const found = await api(`/runs/${runId}`); return found.attempt_number === 2 && ended(found) && found; }, 'the retry', 1200);
  check.expect('the retry succeeded', done.state, 'succeeded');
  const [second] = (await api(`/runs/${runId}/attempts`)).attempts;
  check.expect('the retry started from the chosen older checkpoint', second.start_checkpoint_id, older.checkpoint_id);
  const list = await events(runId);
  const pinned = list.find(event => event.attempt_id === second.attempt_id && event.payload.type === 'attempt_pinned');
  check.expect('it started at that checkpoint’s step', pinned.payload.start_step, older.global_step);
  const later = losses(list, second.attempt_id);
  const laterSteps = Object.keys(later).map(Number);
  check.expect('the retry trained only the later steps', laterSteps[0], older.global_step + 1);
  const ref = await reference('medium');
  check.expect('the first attempt’s losses match the reference', before, expectedLosses(ref, Object.keys(before).map(Number)));
  check.expect('every later loss matches the reference', later, expectedLosses(ref, laterSteps));
  // The chart follows the first attempt up to the checkpoint, then the retry.
  await page.goto(`${config.origin}/#/runs/${runId}`);
  await page.locator('.chart-resume').getByText('Attempt 2', { exact: true }).waitFor({ timeout: 60000 });
  await page.getByRole('img', { name: /^Loss by step/ }).focus();
  await page.keyboard.press('Home');
  for (let index = 0; index < older.global_step; index += 1) await page.keyboard.press('ArrowRight');
  check.ok('after the checkpoint, the chart reads from attempt 2', (await page.locator('.chart-readout').textContent()).includes(`Step ${older.global_step + 1} · Attempt 2`));
  await page.keyboard.press('ArrowLeft');
  check.ok('at the checkpoint, the chart reads from attempt 1', (await page.locator('.chart-readout').textContent()).includes(`Step ${older.global_step} · Attempt 1`));
  check.expect('the page had no errors', pageErrors, []);
  await page.context().close();
});

await check('V6', async check => {
  const page = await newPage();
  const runId = runs.cancel = await startRun(page, { label: 'cancel', length: config.lengths.medium, settings: config.lengths.mediumSettings });
  await until(async () => Object.keys(losses(await events(runId))).length >= 3, 'training to start', 600);
  await page.getByRole('button', { name: 'Cancel run', exact: true }).click();
  await page.getByRole('button', { name: 'Yes, cancel run' }).click();
  await badge(page).getByText('Cancelled', { exact: true }).waitFor();
  // A worker can exit within a second, so record whether the page caught it stopping.
  const seen = new Set();
  const deadline = Date.now() + 120000;
  while (Date.now() < deadline) {
    seen.add(await page.locator('.run-summary').innerText());
    if ((await page.locator('.run-summary').innerText()).includes('The worker has stopped')) break;
    await delay(100);
  }
  check.details['saw the worker still stopping'] = [...seen].some(text => text.includes('The worker is still stopping'));
  check.ok('the page shows the exit once it’s confirmed', (await page.locator('.run-summary').innerText()).includes('The worker has stopped'));
  const run = await api(`/runs/${runId}`);
  check.expect('cancelled, with the worker gone and no model', [run.state, run.worker_active, run.artifact], ['cancelled', false, null]);
  check.expect('there’s no retry button', await page.getByRole('button', { name: 'Retry run' }).count(), 0);
  check.expect('the page had no errors', pageErrors, []);
  await page.context().close();
});

await check('V7', async check => {
  check.details.mac = 'V1–V6 ran in Chromium on the Mac, through the tunnel.';
  const ports = target('listening');
  check.ok('the controller listens only on loopback', ports.addresses.length > 0
    && ports.addresses.every(address => address.startsWith('127.0.0.1:') || address.startsWith('[::1]:')), ports.addresses);
  if (!config.edge) {
    check.details.windows = rehearsal ? 'Not run in a rehearsal.' : 'Not tested.';
    return;
  }
  for (const [path, expected] of [['#/runs', 'short'], [`#/runs/${runs.short}`, 'Succeeded']]) {
    const [program, ...rest] = config.edge;
    const result = spawnSync(program, [...rest, `${config.edgeOrigin}/${path}`], { encoding: 'utf8', timeout: 60000 });
    check.ok(`Edge loaded ${path || 'the app'}`, result.status === 0 && result.stdout.includes(expected), result.stderr?.slice(0, 200));
    check.ok(`Edge showed the controller as connected on ${path}`, result.stdout.includes('Local controller connected'));
  }
});

await check('after', async check => {
  for (const run of (await api('/runs')).runs) {
    if (['succeeded', 'failed', 'cancelled'].includes(run.state)) continue;
    const { events: [event] } = await api(`/runs/${run.run_id}/events?after=${run.last_sequence - 1}&limit=1`);
    await fetch(`${config.origin}/api/runs/${run.run_id}/cancel`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ expected_attempt_id: run.attempt_id, expected_event: event }),
    });
  }
  await until(async () => (await api('/runs')).runs.every(run => !run.worker_active), 'every worker to exit', 120);
  check.expect('no worker is active', (await api('/runs')).runs.filter(run => run.worker_active).length, 0);
  target('controller-kill');
  check.expect('no session process is left', target('leftovers').processes, []);
});

await browser.close();
console.log(`Saved ${results.length} results in ${config.results}`);
