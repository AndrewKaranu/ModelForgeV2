import assert from 'node:assert/strict';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { setTimeout as delay } from 'node:timers/promises';
import { chromium } from 'playwright-core';
import { controller, controllerPython, freePort, root, stop } from './support.mjs';

const realRecipe = JSON.parse(await readFile(join(root, 'runtimes/unsloth/recipes/llama-3.2-1b-instruct-qlora.json'), 'utf8'));
const pendingKey = 'modelforge.pending-run.v1';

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
async function start(t, { training = true } = {}) {
  const python = controllerPython();
  const port = await freePort();
  const origin = `http://127.0.0.1:${port}`;
  const folder = await mkdtemp(join(tmpdir(), 'modelforge-start-browser-'));
  const control = join(folder, 'control');
  await mkdir(control);
  await writeFile(join(control, 'plan.json'), JSON.stringify({ train: { steps: 4, save_every: 2 } }));
  // Keep this test's GPU lock separate from any real training.
  const env = { XDG_STATE_HOME: join(folder, 'state'), MODELFORGE_TEST_CONTROL: control, MODELFORGE_SFT_RUNTIME: '' };
  const trainingApp = ['--app-dir', join(root, 'tests'), 'sft_controller:create'];
  let worker = await controller(python, join(folder, 'data'), port, origin, { app: training ? trainingApp : undefined, env });
  // Start the controller again on the same data, with or without training.
  const restart = async withTraining => {
    await stop(worker);
    worker = await controller(python, join(folder, 'data'), port, origin, { app: withTraining ? trainingApp : undefined, env });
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
      // Workers outlive the page, so end every run and confirm that its worker has exited.
      for (const run of (await api('/runs')).runs) {
        if (['succeeded', 'failed', 'cancelled'].includes(run.state)) continue;
        const { events: [event] } = await api(`/runs/${run.run_id}/events?after=${run.last_sequence - 1}&limit=1`);
        await fetch(`${origin}/api/runs/${run.run_id}/cancel`, {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ expected_attempt_id: run.attempt_id, expected_event: event }),
        });
      }
      await until(async () => (await api('/runs')).runs.every(run => !run.worker_active), 'every worker to exit', 60);
    }
    await stop(worker);
    await rm(folder, { recursive: true, force: true });
  });
  const errors = [];
  const context = await browser.newContext({ viewport: { width: 1200, height: 900 } });
  const open = async (path = '#/runs/new') => {
    const page = await context.newPage();
    page.setDefaultTimeout(8000);
    page.on('pageerror', error => errors.push(error.message));
    await page.goto(`${origin}/${path}`);
    return page;
  };
  return { origin, api, open, errors, restart };
}

/** Import and save a small dataset under this name. */
async function publish(api, name) {
  const content = await readFile(join(root, 'runtimes/unsloth/fixtures/spike-validation.messages.jsonl'));
  const body = new FormData();
  body.set('file', new Blob([content]), `${name}.jsonl`);
  body.set('format_hint', 'messages_jsonl');
  const { import_id: importId } = await api('/datasets/imports', { method: 'POST', body });
  await until(async () => (await api(`/datasets/imports/${importId}`)).state === 'ready', 'the import');
  const { dataset_id, version_id } = await api(`/datasets/imports/${importId}/publish`, {
    method: 'POST', body: JSON.stringify({ name }), headers: { 'Content-Type': 'application/json', 'Idempotency-Key': name },
  });
  return api(`/datasets/${dataset_id}/versions/${version_id}/ref`);
}

const field = (page, name) => page.locator(`#start-${name}`);

/** Fill in the form and open the review. */
async function review(page, { train = 'Training', validation = null, label = '', settings = {} } = {}) {
  await field(page, 'train').waitFor();
  await field(page, 'train').selectOption({ label: train });
  if (validation) await field(page, 'validation').selectOption({ label: validation });
  if (label) await field(page, 'label').fill(label);
  const advanced = page.locator('details.advanced');
  if (Object.keys(settings).length && await advanced.getAttribute('open') === null) await advanced.locator('summary').click();
  for (const [name, value] of Object.entries(settings)) await field(page, name).fill(value);
  await page.getByRole('button', { name: 'Review' }).click();
  await page.getByRole('heading', { name: 'Check the run' }).waitFor();
}

/** Every POST to /api/runs that the page sends, with its key and body. */
function watchSubmissions(page) {
  const sent = [];
  page.on('request', request => {
    if (request.method() === 'POST' && new URL(request.url()).pathname === '/api/runs') {
      sent.push({ key: request.headers()['idempotency-key'], body: request.postDataJSON() });
    }
  });
  return sent;
}

test('Start Run sends the reviewed SSH worker ID and no connection settings', { timeout: 120000 }, async t => {
  const { api, open } = await start(t);
  await publish(api, 'Training');
  const page = await open('#/runs');
  const options = await api('/training/options');
  await page.route('**/api/training/options', route => route.fulfill({ json: {
    ...options, local_available: false, workers: [{ worker_id: 'wsl-test' }],
  } }));
  await page.route('**/api/runs', route => route.request().method() === 'POST' ? route.abort() : route.fallback());
  await page.getByRole('link', { name: '+ Start a run' }).click();
  const sent = watchSubmissions(page);
  await field(page, 'train').waitFor();
  await page.getByText(/never fall back to this computer/).waitFor();
  await page.getByRole('button', { name: 'Review' }).click();
  await page.getByText('Choose an SSH worker. This controller has no local training runtime.').waitFor();
  assert.deepEqual(sent, []);
  await page.getByLabel('Training worker').selectOption('wsl-test');
  await review(page);
  await page.locator('.start-review').getByText('wsl-test', { exact: true }).waitFor();
  await page.getByRole('button', { name: 'Start run', exact: true }).click();
  await until(() => sent.length === 1, 'one targeted submission');
  assert.equal(sent[0].body.worker_id, 'wsl-test');
  assert.deepEqual(Object.keys(sent[0].body).sort(), ['kind', 'sft', 'worker_id']);
});

test('a recipe verified on this controller cannot be reviewed for an SSH worker', { timeout: 120000 }, async t => {
  const { api, open } = await start(t);
  await publish(api, 'Training');
  const page = await open('#/runs');
  const options = await api('/training/options');
  const local = { ...options.recipes[0], recipe_id: 'local-hf-' + 'a'.repeat(24), local_worker_sha256: '1'.repeat(64) };
  await page.route('**/api/training/options', route => route.fulfill({ json: {
    ...options, recipes: [options.recipes[0], local], workers: [{ worker_id: 'wsl-test' }],
  } }));
  await page.getByRole('link', { name: '+ Start a run' }).click();
  const sent = watchSubmissions(page);
  await field(page, 'train').selectOption({ label: 'Training' });
  await field(page, 'recipe').selectOption(local.recipe_id);
  await page.getByLabel('Training worker').selectOption('wsl-test');
  await page.getByRole('button', { name: 'Review' }).click();
  await page.getByText('This recipe was tested on this machine. Use the local worker or choose a built-in recipe for SSH.').waitFor();
  assert.equal(await page.locator('.start-review').count(), 0);
  assert.deepEqual(sent, []);
  await page.getByLabel('Training worker').selectOption('');
  await page.getByRole('button', { name: 'Review' }).click();
  await page.locator('.start-review').waitFor();
});

test('a run can be started from the browser alone, with only the changed settings', { timeout: 120000 }, async t => {
  const { origin, api, open, errors } = await start(t);
  const train = await publish(api, 'Training');
  const validation = await publish(api, 'Validation');
  const page = await open('#/runs');
  await page.getByRole('link', { name: '+ Start a run' }).click();
  await page.waitForURL(`${origin}/#/runs/new`);
  const sent = watchSubmissions(page);
  // Evaluation is offered only with a validation dataset, and unsupported choices aren't offered at all.
  await field(page, 'train').waitFor();
  await page.getByText('Advanced settings').click();
  assert.equal(await field(page, 'eval_every_steps').count(), 0);
  assert.deepEqual([await field(page, 'quantization').count(), await field(page, 'packing').count()], [0, 0]);
  await review(page, { validation: 'Validation', label: '<b>Ticket helper</b>', settings: { lora_r: '32', eval_every_steps: '2' } });
  assert.deepEqual(await page.locator('.changed-settings li').allTextContents(), [
    `LoRA rank: 32 (recipe default ${realRecipe.defaults.lora_r})`, `Evaluate every (steps): 2 (recipe default ${realRecipe.defaults.eval_every_steps})`]);
  await page.getByText(train.version_id, { exact: true }).waitFor();

  // A second click before the reply never sends a second request.
  await page.getByRole('button', { name: 'Start run' }).dblclick();
  await page.waitForURL(/#\/runs\/[0-9a-f]{32}$/);
  await page.getByRole('heading', { name: '<b>Ticket helper</b>', exact: true }).waitFor();
  assert.equal(sent.length, 1);
  const runId = page.url().split('/').at(-1);
  const run = await api(`/runs/${runId}`);
  // The server saved exactly what the review showed, with the references it gave out.
  assert.deepEqual(run.request.sft, {
    acknowledge_unverified_recipe: false, method: 'sft_lora', output_label: '<b>Ticket helper</b>', schema_version: 1,
    recipe: { recipe_id: realRecipe.recipe_id, recipe_version: realRecipe.recipe_version },
    settings: { ...Object.fromEntries(Object.keys(run.request.sft.settings).map(name => [name, null])), lora_r: 32, eval_every_steps: 2 },
    train_dataset: train, validation_dataset: validation,
  });
  assert.equal(await page.evaluate(key => sessionStorage.getItem(key), pendingKey), null);
  await page.locator('.run-summary .run-badge').getByText('Succeeded', { exact: true }).waitFor({ timeout: 60000 });
  assert.deepEqual(errors, []);
});

test('a lost reply is sent again with the same request and key, even after a reload', { timeout: 120000 }, async t => {
  const { api, open, errors } = await start(t);
  await publish(api, 'Training');
  const page = await open();
  const sent = watchSubmissions(page);
  // The controller saves the run, but the reply never arrives.
  await page.route('**/api/runs', async route => {
    if (route.request().method() !== 'POST') return route.fallback();
    await route.fetch();
    await route.abort();
  }, { times: 1 });
  await review(page, { settings: { seed: '7' } });
  await page.getByRole('button', { name: 'Start run' }).click();
  const notice = page.getByText('The request may not have reached the controller.', { exact: false });
  await notice.waitFor();
  assert.equal((await api('/runs')).runs.length, 1);
  // A reload keeps the request, and nothing new can start until it's resolved.
  await page.reload();
  await page.getByText('A run request may already have been sent', { exact: false }).waitFor();
  assert.equal(await page.getByRole('button', { name: 'Review' }).isDisabled(), true);
  await page.getByRole('button', { name: 'Send it again' }).click();
  await page.waitForURL(/#\/runs\/[0-9a-f]{32}$/);
  assert.deepEqual([sent.length, sent[1].key, sent[1].body], [2, sent[0].key, sent[0].body]);
  const { runs } = await api('/runs');
  assert.deepEqual([runs.length, page.url().split('/').at(-1)], [1, runs[0].run_id]);

  // A request that never reached the controller is sent again the same way, and starts one run.
  await page.goto(page.url().replace(/#.*/, '#/runs/new'));
  await page.route('**/api/runs', route => (route.request().method() === 'POST' ? route.abort() : route.fallback()), { times: 1 });
  await review(page);
  await page.getByRole('button', { name: 'Start run' }).click();
  await notice.waitFor();
  assert.equal((await api('/runs')).runs.length, 1);
  await page.getByRole('button', { name: 'Send it again' }).click();
  await page.waitForURL(/#\/runs\/[0-9a-f]{32}$/);
  assert.deepEqual([sent.length, sent[3].key, sent[3].body], [4, sent[2].key, sent[2].body]);
  assert.notEqual(sent[2].key, sent[0].key);
  assert.equal((await api('/runs')).runs.length, 2);
  assert.deepEqual(errors, []);
});

test('refusals go beside their fields, and only a refusal clears the saved request', { timeout: 120000 }, async t => {
  const { api, open, errors } = await start(t);
  await publish(api, 'Training');
  const page = await open();
  const refusal = (issues, total = issues.length) => ({ status: 422, json: { code: 'config_invalid', message: 'Check the training settings and try again.', issues, total_issues: total } });
  await page.route('**/api/runs', route => (route.request().method() === 'POST' ? route.fulfill(refusal([
    { code: 'invalid_value', message: 'LoRA rank is too high for this GPU.', field_path: ['settings', 'lora_r'] },
    { code: 'dataset_incompatible', message: 'Something else is wrong.', field_path: [] },
  ], 5)) : route.fallback()), { times: 1 });
  await review(page, { settings: { lora_r: '512' } });
  await page.getByRole('button', { name: 'Start run' }).click();
  await page.locator('[data-field="lora_r"] .field-problem').getByText('LoRA rank is too high for this GPU.').waitFor();
  const alert = page.getByRole('alert');
  await alert.getByText('Check the training settings and try again. 5 problems were found, and 2 are shown.').waitFor();
  await alert.getByText('Something else is wrong.').waitFor();
  assert.equal(await field(page, 'lora_r').getAttribute('aria-invalid'), 'true');
  assert.equal(await page.evaluate(key => sessionStorage.getItem(key), pendingKey), null);

  // A key used for a different request is a conflict. Nothing new starts until the saved request is dismissed.
  await page.route('**/api/runs', route => (route.request().method() === 'POST'
    ? route.fulfill({ status: 409, json: { code: 'idempotency_conflict', message: 'This key was used for a different request.' } }) : route.fallback()), { times: 1 });
  await page.getByRole('button', { name: 'Review' }).click();
  await page.getByRole('button', { name: 'Start run' }).click();
  await page.getByText('This key was used for a different request. No run was started with this request.', { exact: false }).waitFor();
  assert.notEqual(await page.evaluate(key => sessionStorage.getItem(key), pendingKey), null);
  assert.equal(await page.getByRole('button', { name: 'Start run' }).isDisabled(), true);
  await page.getByRole('button', { name: 'Dismiss it' }).click();
  assert.equal(await page.evaluate(key => sessionStorage.getItem(key), pendingKey), null);

  // A saved request whose resend is refused never started a run, and the page says so.
  await page.route('**/api/runs', route => (route.request().method() === 'POST' ? route.abort() : route.fallback()), { times: 1 });
  await page.getByRole('button', { name: 'Start run' }).click();
  await page.getByRole('button', { name: 'Send it again' }).waitFor();
  await page.route('**/api/runs', route => (route.request().method() === 'POST' ? route.fulfill(refusal([])) : route.fallback()), { times: 1 });
  await page.getByRole('button', { name: 'Send it again' }).click();
  await page.getByText('The earlier request was never confirmed, and no run was started with it.', { exact: false }).waitFor();
  assert.equal(await page.evaluate(key => sessionStorage.getItem(key), pendingKey), null);
  assert.equal((await api('/runs')).runs.length, 0);
  assert.deepEqual(errors, []);
});

test('unverified recipes, many datasets, unavailable training and broken storage are all handled', { timeout: 120000 }, async t => {
  const { origin, open, errors } = await start(t, { training: false });
  // Without a training runtime, the form says why it can't start a run.
  const unavailable = await open();
  await unavailable.getByRole('heading', { name: 'Training isn’t available' }).waitFor();
  assert.equal(await unavailable.locator('form').count(), 0);

  // A controller with an unverified recipe, and more datasets than fit on one page.
  const page = await open('#/runs');
  const datasets = Array.from({ length: 120 }, (_, index) => ({ dataset_id: `d${index}`, latest_version_id: `v${index}`, name: `Dataset ${index}` }));
  const unverified = { ...realRecipe, status: 'unverified', recipe_id: 'b-unverified', display_name: 'Unverified recipe' };
  await page.route('**/api/training/options', route => route.fulfill({ json: { available: true, recipes: [realRecipe, unverified] } }));
  await page.route('**/api/datasets?*', route => {
    const offset = Number(new URL(route.request().url()).searchParams.get('offset'));
    route.fulfill({ json: { datasets: datasets.slice(offset, offset + 50), next_offset: offset + 50 < datasets.length ? offset + 50 : null } });
  });
  await page.route('**/api/datasets/*/versions/*/ref', route => {
    const [, , , id, , version] = new URL(route.request().url()).pathname.split('/');
    route.fulfill({ json: { dataset_id: id, version_id: version, manifest: { sha256: 'a'.repeat(64), size_bytes: 10 } } });
  });
  // Storage refuses to save, as in some private windows.
  await page.addInitScript(() => { Storage.prototype.setItem = () => { throw new Error('blocked'); }; });
  // Only a new document runs the script, and changing the hash doesn't load one.
  await page.goto(`${origin}/#/runs/new`);
  await page.reload();
  await field(page, 'train').waitFor();
  assert.equal(await field(page, 'train').locator('option').count(), 121);
  await field(page, 'train').selectOption({ label: 'Dataset 119' });
  await page.getByText('Open it').waitFor();
  assert.equal(await page.getByText('Open it').getAttribute('href'), '#/data/d119/versions/v119');

  // An unverified recipe needs its own confirmation, and choosing another recipe clears it.
  await field(page, 'recipe').selectOption({ label: 'Unverified recipe' });
  await page.getByRole('button', { name: 'Review' }).click();
  await page.locator('[data-field="recipe"] .field-problem').getByText('Confirm that you want to use a recipe', { exact: false }).waitFor();
  const confirm = page.getByLabel('I understand this recipe hasn’t been verified', { exact: false });
  await confirm.check();
  await field(page, 'recipe').selectOption({ label: realRecipe.display_name });
  await field(page, 'recipe').selectOption({ label: 'Unverified recipe' });
  assert.equal(await confirm.isChecked(), false);
  await confirm.check();
  await page.route('**/api/runs', route => (route.request().method() === 'POST' ? route.abort() : route.fallback()));
  await page.getByRole('button', { name: 'Review' }).click();
  await page.getByRole('button', { name: 'Start run' }).click();
  await page.getByText('This browser couldn’t save the request, so it can’t be sent again after a reload.').waitFor();
  // It can still be sent again from this page.
  await page.getByRole('button', { name: 'Send it again' }).waitFor();
  assert.deepEqual(errors, []);
});

test('a saved request can still be sent again after training stops being available', { timeout: 120000 }, async t => {
  const { api, open, errors, restart } = await start(t);
  await publish(api, 'Training');
  const page = await open();
  // The controller saves the run, but the reply never arrives.
  await page.route('**/api/runs', async route => {
    if (route.request().method() !== 'POST') return route.fallback();
    await route.fetch();
    await route.abort();
  }, { times: 1 });
  await review(page);
  await page.getByRole('button', { name: 'Start run' }).click();
  // The saved request appears before the reply is lost, so wait for both the lost reply and the run.
  await page.getByText('The request may not have reached the controller.', { exact: false }).waitFor();
  const [saved] = await until(async () => { const { runs } = await api('/runs'); return runs.length === 1 && runs; }, 'the saved run');
  // The controller comes back without the training runtime.
  await restart(false);
  await page.reload();
  await page.getByRole('heading', { name: 'Training isn’t available' }).waitFor();
  await page.getByRole('button', { name: 'Send it again' }).click();
  // The same request and key still return the run that was saved.
  await page.waitForURL(new RegExp(`#/runs/${saved.run_id}$`));
  assert.equal((await api('/runs')).runs.length, 1);
  assert.deepEqual(errors, []);
});

test('a late reply never clears a newer request, or opens its own run', { timeout: 120000 }, async t => {
  const { origin, api, open, errors } = await start(t);
  await publish(api, 'Training');
  const page = await open();
  const held = Promise.withResolvers();
  let sent = 0;
  await page.route('**/api/runs', async route => {
    if (route.request().method() !== 'POST') return route.fallback();
    sent += 1;
    // Request A waits. Request B is lost.
    if (sent === 1) {
      await held.promise;
      return route.continue();
    }
    return route.abort();
  });
  await review(page, { label: 'A' });
  await page.getByRole('button', { name: 'Start run' }).click();
  await until(() => sent === 1, 'request A to be sent');
  // Leave while A is waiting, come back, dismiss it, and send B.
  await page.goto(`${origin}/#/runs`);
  await page.getByRole('heading', { name: 'Runs', exact: true }).waitFor();
  await page.goto(`${origin}/#/runs/new`);
  await page.getByRole('heading', { name: 'Start a run', exact: true }).waitFor();
  await page.getByRole('button', { name: 'Dismiss it' }).click();
  await review(page, { label: 'B' });
  await page.getByRole('button', { name: 'Start run' }).click();
  await page.getByRole('button', { name: 'Send it again' }).waitFor();
  const saved = () => page.evaluate(key => JSON.parse(sessionStorage.getItem(key))?.body.sft.output_label, pendingKey);
  assert.equal(await saved(), 'B');
  // A's reply arrives now.
  held.resolve();
  await until(async () => (await api('/runs')).runs.length === 1, 'run A to be saved');
  await delay(1500);
  assert.equal(await saved(), 'B');
  assert.equal(page.url(), `${origin}/#/runs/new`);
  assert.deepEqual(errors, []);
});

test('the form can’t change while the review is loading', { timeout: 60000 }, async t => {
  const { origin, open, errors } = await start(t, { training: false });
  const page = await open('#/runs');
  const other = { ...realRecipe, recipe_id: 'b-other', display_name: 'Other recipe' };
  await page.route('**/api/training/options', route => route.fulfill({ json: { available: true, recipes: [realRecipe, other] } }));
  await page.route('**/api/datasets?*', route => route.fulfill({ json: { datasets: [{ dataset_id: 'd1', latest_version_id: 'v1', name: 'Training' }], next_offset: null } }));
  const held = Promise.withResolvers();
  await page.route('**/api/datasets/*/versions/*/ref', async route => {
    await held.promise;
    route.fulfill({ json: { dataset_id: 'd1', version_id: 'v1', manifest: { sha256: 'a'.repeat(64), size_bytes: 10 } } });
  });
  await page.goto(`${origin}/#/runs/new`);
  await field(page, 'recipe').selectOption({ label: realRecipe.display_name });
  await field(page, 'train').selectOption({ label: 'Training' });
  await page.getByRole('button', { name: 'Review' }).click();
  // While the references load, nothing on the form can change.
  for (const name of ['recipe', 'train', 'label', 'length']) assert.equal(await field(page, name).isDisabled(), true, name);
  held.resolve();
  await page.getByRole('heading', { name: 'Check the run' }).waitFor();
  const reviewText = await page.locator('.start-review').innerText();
  assert(reviewText.includes(realRecipe.display_name) && reviewText.includes(realRecipe.recipe_id), reviewText);
  assert.deepEqual(errors, []);
});

test('a refusal for a page that was left never removes a resend of the same request', { timeout: 120000 }, async t => {
  const { origin, api, open, errors } = await start(t);
  await publish(api, 'Training');
  const page = await open();
  const first = Promise.withResolvers();
  const second = Promise.withResolvers();
  let sent = 0;
  await page.route('**/api/runs', async route => {
    if (route.request().method() !== 'POST') return route.fallback();
    sent += 1;
    if (sent === 1) {
      // The first copy is refused, but only after the page has been left.
      await first.promise;
      return route.fulfill({ status: 503, json: { code: 'training_unavailable', message: 'Training isn’t available on this controller yet.' } });
    }
    if (sent === 2) {
      // The resend is saved by the controller, but its reply is lost.
      await second.promise;
      await route.fetch();
      return route.abort();
    }
    return route.fallback();
  });
  await review(page);
  await page.getByRole('button', { name: 'Start run' }).click();
  await until(() => sent === 1, 'the first copy to be sent');
  const saved = () => page.evaluate(key => JSON.parse(sessionStorage.getItem(key))?.key ?? null, pendingKey);
  const key = await saved();
  // Leave, come back, and send the same request and key again.
  await page.goto(`${origin}/#/runs`);
  await page.getByRole('heading', { name: 'Runs', exact: true }).waitFor();
  await page.goto(`${origin}/#/runs/new`);
  await page.getByRole('heading', { name: 'Start a run', exact: true }).waitFor();
  await page.getByRole('button', { name: 'Send it again' }).click();
  await until(() => sent === 2, 'the resend');
  // The refusal for the page that was left arrives while the resend is still waiting.
  first.resolve();
  await delay(1000);
  assert.equal(await saved(), key);
  second.resolve();
  await until(async () => (await api('/runs')).runs.length === 1, 'the resend to be saved');
  await page.getByText('The request may not have reached the controller.', { exact: false }).waitFor();
  // After a reload, it can still be sent again, and that finds the run it saved.
  await page.reload();
  await page.getByRole('button', { name: 'Send it again' }).click();
  const [run] = (await api('/runs')).runs;
  await page.waitForURL(new RegExp(`#/runs/${run.run_id}$`));
  assert.equal((await api('/runs')).runs.length, 1);
  assert.deepEqual(errors, []);
});

test('a reply never changes the address after the user has gone somewhere else', { timeout: 120000 }, async t => {
  const { origin, api, open, errors } = await start(t);
  await publish(api, 'Training');
  const page = await open();
  const held = Promise.withResolvers();
  let sent = false;
  await page.route('**/api/runs', async route => {
    if (route.request().method() !== 'POST') return route.fallback();
    sent = true;
    await held.promise;
    return route.continue();
  });
  await review(page);
  await page.getByRole('button', { name: 'Start run' }).click();
  await until(() => sent, 'the request');
  // The address already points somewhere else, but the page hasn't closed yet.
  await page.evaluate(() => history.replaceState(null, '', '#/data'));
  held.resolve();
  await until(async () => (await api('/runs')).runs.length === 1, 'the run to be saved');
  await delay(1500);
  assert.equal(page.url(), `${origin}/#/data`);
  assert.deepEqual(errors, []);
});

test('a public Hugging Face ID can be pinned without credentials and the page shows the smoke command', { timeout: 30000 }, async t => {
  const { open, errors } = await start(t);
  const page = await open();
  const modelId = 'example/model';
  const recipeId = 'local-hf-' + 'a'.repeat(24);
  let calls = 0;
  await page.route('**/api/local-recipes', async route => {
    calls += 1;
    assert.equal(route.request().method(), 'POST');
    assert.deepEqual(route.request().postDataJSON(), { model_id: modelId });
    await route.fulfill({ status: 201, json: {
      recipe_id: recipeId, model_id: modelId, revision: 'b'.repeat(40), status: 'untested',
    } });
  });
  await page.getByText('Add a Hugging Face model', { exact: true }).click();
  await page.getByLabel('Hugging Face model ID').fill(modelId);
  await page.getByRole('button', { name: 'Add local recipe' }).click();
  await page.getByRole('status').filter({ hasText: 'Saved as untested' }).waitFor();
  await page.getByText(`modelforge recipe verify ${recipeId}`, { exact: true }).waitFor();
  await page.getByRole('button', { name: 'Refresh recipes after verification' }).click();
  assert.equal(calls, 1);
  assert.deepEqual(errors, []);
});
