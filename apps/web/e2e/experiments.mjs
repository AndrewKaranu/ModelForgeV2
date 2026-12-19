import assert from 'node:assert/strict';
import { mkdir, mkdtemp, readFile, rename, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { setTimeout as delay } from 'node:timers/promises';
import { chromium } from 'playwright-core';
import { controller, controllerPython, freePort, root, stop } from './support.mjs';

const privateOutput = 'SYNTHETIC CONFIDENTIAL OUTPUT';
const storageKey = 'modelforge.pending-experiment.v1';

async function until(check, name, seconds = 60) {
  const deadline = Date.now() + seconds * 1000;
  while (Date.now() < deadline) {
    const result = await check();
    if (result) return result;
    await delay(70);
  }
  assert.fail(`Timed out waiting for ${name}`);
}

test('start an experiment from saved versions, recover a lost reply, approve, compare each suite, and download the adapter', { timeout: 480000 }, async t => {
  const python = controllerPython();
  const browser = await chromium.launch();
  t.after(() => browser.close());
  const port = await freePort();
  const origin = `http://127.0.0.1:${port}`;
  const folder = await mkdtemp(join(tmpdir(), 'modelforge-experiment-browser-'));
  const control = join(folder, 'control');
  await mkdir(control);
  const plan = async stages => {
    // Stages read the plan while it changes, so it's replaced in one step.
    await writeFile(join(control, 'plan.draft'), JSON.stringify(stages));
    await rename(join(control, 'plan.draft'), join(control, 'plan.json'));
  };
  await plan({ train: { steps: 4, save_every: 2 } });
  const app = ['--app-dir', join(root, 'tests'), 'sft_controller:create'];
  // A separate GPU lock and data folder, so nothing touches real training or ~/.modelforge.
  const env = { XDG_STATE_HOME: join(folder, 'state'), MODELFORGE_TEST_CONTROL: control, MODELFORGE_SFT_RUNTIME: '' };
  const worker = await controller(python, join(folder, 'data'), port, origin, { app, env });

  const fetchApi = (path, options) => fetch(`${origin}/api${path}`, options);
  const api = async (path, options) => {
    const response = await fetchApi(path, options);
    assert(response.ok, `${path}: ${response.status} ${response.ok ? '' : await response.text()}`);
    return response.json();
  };
  const post = (path, body, key) => api(path, {
    method: 'POST', body: JSON.stringify(body),
    headers: { 'Content-Type': 'application/json', ...(key ? { 'Idempotency-Key': key } : {}) },
  });

  t.after(async () => {
    try {
      for (const { revision_id } of (await api('/experiments')).experiments) {
        await fetchApi(`/experiments/${revision_id}/cancel`, { method: 'POST' });
      }
      await until(async () => (await api('/runs')).runs.every(run => !run.worker_active), 'workers to exit', 60);
    } finally {
      await stop(worker);
      await rm(folder, { recursive: true, force: true });
    }
  });

  async function publish(file, name) {
    const content = await readFile(join(root, 'runtimes/unsloth/fixtures', file));
    const body = new FormData();
    body.set('file', new Blob([content]), `${name}.jsonl`);
    body.set('format_hint', 'messages_jsonl');
    const { import_id: id } = await api('/datasets/imports', { method: 'POST', body });
    await until(async () => (await api(`/datasets/imports/${id}`)).state === 'ready', `${name} import`);
    const { dataset_id, version_id } = await post(`/datasets/imports/${id}/publish`, { name }, `publish-${id}`);
    return api(`/datasets/${dataset_id}/versions/${version_id}/ref`);
  }

  const train = await publish('spike-train.messages.jsonl', 'Support train');
  const validation = await publish('spike-validation.messages.jsonl', 'Support validation');
  const suite = await publish('spike-test.messages.jsonl', 'Support test');
  const wording = await publish('mf008a-new-wording.messages.jsonl', 'New wording');

  const context = await browser.newContext({ acceptDownloads: true, viewport: { width: 1200, height: 900 } });
  const page = await context.newPage();
  page.setDefaultTimeout(15000);
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  const focused = () => page.evaluate(() => document.activeElement?.textContent ?? null);
  /** Focus moves in an effect just after a render, so allow a moment. */
  const focusedIs = async (text, why) => {
    const found = await until(async () => ((await focused()) === text ? text : null), `focus on “${text}”${why ? ` (${why})` : ''}`, 5);
    assert.equal(found, text);
  };
  // The page polls when the browser says it's back online, so a test can ask for a refresh now.
  const wake = () => page.evaluate(() => window.dispatchEvent(new Event('online')));
  await page.goto(`${origin}/#/experiments`);
  await page.getByText('No experiments yet').waitFor();
  await page.getByRole('link', { name: '+ Start an experiment' }).click();
  await page.waitForURL(/#\/experiments\/new$/);

  // Modes are explicit radio choices, each with what it does.
  await page.getByRole('radio', { name: /Pause after the baseline/ }).check();
  await page.getByLabel('Name (optional)').fill('Support experiment');
  await page.getByLabel('Training data', { exact: true }).selectOption(train.dataset_id);
  // One dataset can supply both, but not the same version twice. (Only one version exists here.)
  await page.getByLabel('Validation data (optional)', { exact: true }).selectOption(train.dataset_id);
  await page.getByRole('button', { name: 'Review' }).click();
  await page.getByText('Choose a different version, or none.').waitFor();
  await page.getByLabel('Validation data (optional)', { exact: true }).selectOption(validation.dataset_id);
  await page.getByLabel('Suite 1', { exact: true }).selectOption(suite.dataset_id);
  await page.getByRole('button', { name: 'Add a suite' }).click();
  // The same version twice, or the training version, is refused before anything is sent.
  await page.getByLabel('Suite 2', { exact: true }).selectOption(train.dataset_id);
  await page.getByLabel('Suite 2 version').locator('option').first().waitFor({ state: 'attached' });
  await until(async () => !(await page.getByLabel('Suite 2 version').isDisabled()), 'suite versions to load');
  await page.getByRole('button', { name: 'Review' }).click();
  await page.getByText('Choose a version different from the training and validation data.').waitFor();
  assert.equal(await page.getByLabel('Suite 2', { exact: true }).getAttribute('aria-invalid'), 'true');
  await page.getByLabel('Suite 2', { exact: true }).selectOption(wording.dataset_id);
  await until(async () => !(await page.getByLabel('Suite 2 version').isDisabled()), 'suite versions to load');
  assert.match(await page.getByLabel('Suite 2 version').inputValue(), new RegExp(wording.version_id));
  // Training controls are the run form's own.
  await page.getByText('Advanced settings').click();
  await page.getByLabel('LoRA rank').waitFor();
  await page.getByRole('button', { name: 'Review' }).click();
  await page.getByRole('heading', { name: 'Check the experiment' }).waitFor();
  // The review replaces the form, so focus moves to it, and back to the Review button on return.
  await focusedIs('Check the experiment');
  await page.getByRole('button', { name: 'Change inputs' }).click();
  await focusedIs('Review');
  await page.getByRole('button', { name: 'Review' }).click();
  await page.getByRole('heading', { name: 'Check the experiment' }).waitFor();
  const review = await page.locator('.start-review').innerText();
  for (const text of ['Pause after the baseline', train.version_id, validation.version_id, suite.version_id, wording.version_id]) {
    assert(review.includes(text), text);
  }

  const sent = [];
  page.on('request', request => {
    if (request.method() === 'POST' && new URL(request.url()).pathname === '/api/experiments') {
      sent.push({ key: request.headers()['idempotency-key'], body: request.postDataJSON() });
    }
  });
  // A request that can't be saved for sending again is never sent at all.
  await page.evaluate(() => {
    window.__setItem = Object.getOwnPropertyDescriptor(Storage.prototype, 'setItem');
    Object.defineProperty(Storage.prototype, 'setItem', { configurable: true, value() { throw new DOMException('Full', 'QuotaExceededError'); } });
  });
  await page.getByRole('button', { name: 'Start experiment' }).click();
  await page.getByText('This browser couldn’t save the request, so it wasn’t sent.', { exact: false }).waitFor();
  await delay(300);
  assert.deepEqual(sent, []);
  assert.equal(await page.evaluate(key => sessionStorage.getItem(key), storageKey), null);
  assert.equal((await api('/experiments')).experiments.length, 0);
  await page.evaluate(() => Object.defineProperty(Storage.prototype, 'setItem', window.__setItem));

  // The controller accepts the first request, but the browser never sees its reply.
  await page.route('**/api/experiments', async route => {
    if (route.request().method() !== 'POST') return route.fallback();
    await route.fetch();
    await route.abort();
  });
  await page.getByRole('button', { name: 'Start experiment' }).click();
  await page.getByText('It uses the same key, so it can’t create a second experiment.', { exact: false }).waitFor();
  await page.unroute('**/api/experiments');
  await page.reload();
  await page.getByText('An experiment request may already have been sent', { exact: false }).waitFor();
  await page.getByRole('button', { name: 'Send it again' }).click();
  await page.waitForURL(/#\/experiments\/[0-9a-f]{32}$/);
  assert.equal(sent.length, 2);
  assert.deepEqual(sent[1], sent[0]);
  assert.deepEqual(sent[0].body.suites, [suite, wording]);
  assert.deepEqual([sent[0].body.training.train_dataset, sent[0].body.training.validation_dataset], [train, validation]);
  assert.equal(sent[0].body.mode, 'pause_after_baseline');
  assert.equal(await page.evaluate(key => sessionStorage.getItem(key), storageKey), null);
  assert.equal((await api('/experiments')).experiments.length, 1);
  const revision = new URL(page.url()).hash.split('/').at(-1);

  await page.getByRole('heading', { name: 'Support experiment' }).waitFor();
  await page.getByRole('heading', { name: /^Base model evaluation/ }).waitFor();
  // A reload picks the experiment up from the controller.
  await page.reload();
  await page.getByRole('button', { name: 'Approve training' }).waitFor({ timeout: 60000 });
  await page.getByText('Approve training to continue.').waitFor();
  assert.match(await page.locator('.experiment-progress').innerText(), /2 of 5 runs finished/);
  assert.equal(await page.getByRole('button', { name: 'Download adapter ZIP' }).count(), 0);
  // A refresh that started before the approval answers after it. Its older view must not replace the newer one.
  await page.route(`**/api/experiments/${revision}`, async route => {
    if (route.request().method() !== 'GET') return route.fallback();
    await delay(3000);
    await route.continue();
  });
  await wake();
  await delay(300);
  const approveTraining = page.getByRole('button', { name: 'Approve training' });
  await approveTraining.click();
  await approveTraining.waitFor({ state: 'detached' });
  for (const end = Date.now() + 4500; Date.now() < end;) {
    assert.equal(await approveTraining.count(), 0, 'a late refresh brought back the state from before the approval');
    await delay(150);
  }
  await page.unrouteAll({ behavior: 'wait' });
  await page.locator('.run-badge').filter({ hasText: 'Ready to compare' }).waitFor({ timeout: 90000 });
  await page.getByText('Every suite can be compared.', { exact: false }).waitFor();
  assert.match(await page.locator('.experiment-progress').innerText(), /5 of 5 runs finished/);

  const results = page.locator('.experiment-suite-result');
  assert.equal(await results.count(), 2);
  for (const ref of [suite, wording]) {
    const section = results.filter({ hasText: ref.version_id.slice(0, 8) });
    await section.getByText('Comparable', { exact: true }).waitFor();
    await section.getByRole('row', { name: /Overall/ }).waitFor();
  }
  const compared = (await api(`/experiments/${revision}/comparisons`)).suites;
  assert.deepEqual(compared.map(item => item.status), ['comparable', 'comparable']);
  const comparisonsPath = `**/api/experiments/${revision}/comparisons`;
  await page.route(comparisonsPath, async route => {
    const response = await route.fetch();
    const data = await response.json();
    data.suites[0].comparison.tuned_overlap = 1;
    await route.fulfill({ response, json: data });
  });
  await page.reload();
  const suiteWarning = results.first().getByRole('note', { name: 'Training or validation overlap' });
  await suiteWarning.waitFor();
  assert.match(await suiteWarning.innerText(), /1 suite case exactly matches a turn/);
  assert.equal(await results.nth(1).getByRole('note', { name: 'Training or validation overlap' }).count(), 0);
  await page.unroute(comparisonsPath);

  const overall = compared[0].comparison.counts.find(count => count.kind === 'overall');
  assert.match(await results.first().getByRole('row', { name: /Overall/ }).innerText(),
    new RegExp(`${overall.base.correct}\\s*/\\s*${overall.base.total}\\s+${overall.tuned.correct}\\s*/\\s*${overall.tuned.total}`));

  const view = await api(`/experiments/${revision}`);
  const trainingRun = view.steps.find(step => step.stage === 'training').run_id;
  const arrived = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Download adapter ZIP' }).click();
  const download = await arrived;
  assert.equal(download.suggestedFilename(), `modelforge-${trainingRun}.zip`);
  const zip = await readFile(await download.path());
  assert.equal(zip.subarray(0, 4).toString('hex'), '504b0304');
  assert(!zip.includes(Buffer.from(privateOutput)));
  // It's the run's own export, checked by the run's readiness route first.
  assert.equal(download.url(), `${origin}/api/runs/${trainingRun}/export`);
  assert.equal(await page.evaluate(async url => (await fetch(url)).status, `/api/runs/${trainingRun}/export/readiness`), 204);
  await page.getByRole('link', { name: 'Open the Model tab' }).waitFor();
  // A reload shows the finished experiment, its comparisons and the download again.
  await page.reload();
  await page.getByRole('button', { name: 'Download adapter ZIP' }).waitFor();
  await page.getByText('Every suite can be compared.', { exact: false }).waitFor();
  assert.equal(await results.count(), 2);
  await results.first().getByRole('link', { name: 'See the changed cases →' }).click();
  await page.getByRole('heading', { name: 'Compatible evaluations' }).waitFor();

  // An adapter trained at another compute precision is reported with the setting that differs, and no counts.
  await plan({ train: { steps: 4, save_every: 2 }, preflight: { precision: 'fp16' } });
  const mismatch = await post('/experiments', { ...view.inputs, mode: 'automatic', suites: [suite] }, 'precision-mismatch');
  await page.goto(`${origin}/#/experiments/${mismatch.revision_id}`);
  const mismatched = page.locator('.experiment-suite-result');
  await mismatched.getByText('Can’t be compared', { exact: true }).waitFor({ timeout: 90000 });
  assert.match(await mismatched.getByRole('row', { name: /precision/ }).innerText(), /precision\s+bf16\s+fp16/);
  assert.match(await mismatched.locator('.experiment-reasons').innerText(), /bf16[\s\S]*fp16|fp16[\s\S]*bf16/);
  assert.equal(await mismatched.getByRole('row', { name: /Overall/ }).count(), 0);
  await page.getByText('1 of 1 suites can’t be compared.', { exact: false }).waitFor();
  await page.getByRole('link', { name: 'base results' }).waitFor();

  // An interrupted baseline is retried only after a confirmation that names the attempt, event and start.
  const retryPosts = [];
  page.on('request', request => {
    if (request.method() === 'POST' && request.url().endsWith('/retry')) retryPosts.push(request.postDataJSON());
  });
  const interrupted = async (key, chosen) => {
    await plan({ train: { steps: 4, save_every: 2 }, evaluate: { runtime_fault: true } });
    const created = await post('/experiments', { ...view.inputs, mode: 'automatic', suites: [chosen] }, key);
    await page.goto(`${origin}/#/experiments/${created.revision_id}`);
    const button = page.getByRole('button', { name: /^Retry base model evaluation on / });
    await button.waitFor({ timeout: 60000 });
    await page.getByText('Retry the interrupted run to continue', { exact: false }).waitFor();
    const runId = (await api(`/experiments/${created.revision_id}`)).steps.find(step => step.stage === 'baseline').run_id;
    const run = await api(`/runs/${runId}`);
    assert.equal(run.state, 'interrupted');
    const { events: [event] } = await api(`/runs/${runId}/events?after=${run.last_sequence - 1}&limit=1`);
    assert.equal(event.sequence, run.last_sequence);
    // Later stages read the plan when they start, so the retry and everything after it succeeds.
    await plan({ train: { steps: 4, save_every: 2 } });
    return { revision: created.revision_id, button, runId, run, event };
  };
  const first = await interrupted('retry-1', suite);
  await first.button.click();
  const confirmation = page.locator('.experiment-confirm');
  await page.getByRole('heading', { name: 'Retry base model evaluation on Support test?' }).waitFor();
  await focusedIs('Don’t retry', 'the safe choice has focus');
  const shown = await confirmation.innerText();
  assert.match(shown, /starts attempt 2 of the run, after attempt 1 was interrupted/);
  assert.match(shown, /from the beginning/);
  assert(shown.includes(`since event ${first.run.last_sequence}`), shown);
  // Nothing about it survives a reload, so it has to be opened and read again.
  await page.reload();
  await first.button.waitFor();
  assert.equal(await confirmation.count(), 0);
  await first.button.click();
  await page.getByRole('button', { name: 'Don’t retry' }).click();
  assert.equal(await confirmation.count(), 0);
  await focusedIs('Retry base model evaluation on Support test', 'focus returns to the button');
  assert.deepEqual(retryPosts, []);
  await first.button.click();
  await page.getByRole('button', { name: 'Yes, start attempt 2' }).click();
  await until(() => retryPosts.length === 1, 'the retry to be sent');
  assert.deepEqual(retryPosts, [{
    run_id: first.runId, expected_attempt_id: first.run.attempt_id, expected_event: first.event, start_from: 'beginning',
  }]);
  await page.locator('.run-badge').filter({ hasText: 'Ready to compare' }).waitFor({ timeout: 120000 });
  assert.equal((await api(`/runs/${first.runId}`)).attempt_number, 2);

  // If the run changes while the confirmation is open, it closes, and nothing is sent.
  const second = await interrupted('retry-2', wording);
  await second.button.click();
  await page.getByRole('button', { name: 'Don’t retry' }).waitFor();
  await post(`/experiments/${second.revision}/retry`, {
    run_id: second.runId, expected_attempt_id: second.run.attempt_id, expected_event: second.event, start_from: 'beginning',
  });
  await wake();
  await page.getByText(/The (run|experiment) changed, so the retry confirmation was closed and nothing was sent\./).waitFor();
  assert.equal(await confirmation.count(), 0);
  assert.equal(retryPosts.length, 1);
  assert.equal(await page.getByRole('button', { name: /^Retry / }).count(), 0);

  // Manual mode waits for the first approval, and cancel asks first.
  const manual = await post('/experiments', { ...view.inputs, mode: 'manual', suites: [wording] }, 'manual');
  await page.goto(`${origin}/#/experiments/${manual.revision_id}`);
  await page.getByText('Approve baseline evaluation to continue.').waitFor();
  const cancelButton = page.getByRole('button', { name: 'Cancel experiment' });
  await cancelButton.click();
  await page.getByRole('heading', { name: 'Cancel this experiment?' }).waitFor();
  await focusedIs('Keep it running', 'the safe choice has focus');
  await page.getByRole('button', { name: 'Keep it running' }).click();
  assert.equal(await confirmation.count(), 0);
  await focusedIs('Cancel experiment', 'focus returns to the button');
  assert.equal((await api(`/experiments/${manual.revision_id}`)).cancel_requested, false);
  // Approved from another tab while the confirmation is open: it closes, because it would now stop a different run.
  await cancelButton.click();
  await page.getByRole('heading', { name: 'Cancel this experiment?' }).waitFor();
  await post(`/experiments/${manual.revision_id}/approve`, { stage: 'baseline' });
  await wake();
  await page.getByText('The experiment changed, so the cancel confirmation was closed and nothing was sent.', { exact: false }).waitFor();
  assert.equal(await confirmation.count(), 0);
  await focusedIs('Cancel experiment');
  assert.equal((await api(`/experiments/${manual.revision_id}`)).cancel_requested, false);
  await cancelButton.click();
  await page.getByRole('button', { name: 'Yes, cancel the experiment' }).click();
  await page.getByText('This experiment was cancelled.', { exact: false }).waitFor({ timeout: 60000 });
  await page.locator('.run-badge').filter({ hasText: 'Cancelled' }).first().waitFor();
  assert.equal(await page.getByRole('button', { name: /^Approve/ }).count(), 0);
  assert.equal(await cancelButton.count(), 0);
  const manualSteps = (await api(`/experiments/${manual.revision_id}`)).steps;
  assert.deepEqual(manualSteps.map(step => [step.stage, step.run_id !== null]), [['baseline', true], ['training', false], ['tuned', false]]);

  await page.goto(`${origin}/#/experiments`);
  const listed = page.getByRole('list', { name: 'Experiments' }).getByRole('listitem');
  await until(async () => (await listed.count()) === 5, 'five experiments in the list');
  await page.goto(`${origin}/#/experiments/${'0'.repeat(32)}`);
  await page.getByText('This experiment revision isn’t saved on this controller.').waitFor();
  assert.equal(await page.getByText(privateOutput, { exact: true }).count(), 0);
  assert.deepEqual(errors, []);
});
