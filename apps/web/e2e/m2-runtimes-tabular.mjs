import assert from 'node:assert/strict';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { setTimeout as delay } from 'node:timers/promises';
import { chromium } from 'playwright-core';
import { controller, controllerPython, freePort, root, stop } from './support.mjs';

async function until(check, name, seconds = 30) {
  const deadline = Date.now() + seconds * 1000;
  while (Date.now() < deadline) {
    const result = await check();
    if (result) return result;
    await delay(60);
  }
  assert.fail(`Timed out waiting for ${name}`);
}

test('M2 Pluggable Runtimes: Engines panel recommendations and Classical ML Baseline on ExperimentPage', { timeout: 120000 }, async t => {
  const python = controllerPython();
  const browser = await chromium.launch();
  t.after(() => browser.close());

  const port = await freePort();
  const origin = `http://127.0.0.1:${port}`;
  const folder = await mkdtemp(join(tmpdir(), 'modelforge-m2-browser-'));
  const control = join(folder, 'control');
  await mkdir(control);
  await writeFile(join(control, 'plan.json'), JSON.stringify({ train: { steps: 2, save_every: 2 } }));
  const app = ['--app-dir', join(root, 'tests'), 'sft_controller:create'];
  const env = { XDG_STATE_HOME: join(folder, 'state'), MODELFORGE_TEST_CONTROL: control, MODELFORGE_SFT_RUNTIME: '' };
  const worker = await controller(python, join(folder, 'data'), port, origin, { app, env });

  const api = async (path, options) => {
    const response = await fetch(`${origin}/api${path}`, options);
    assert(response.ok, `${path}: ${response.status} ${response.ok ? '' : await response.text()}`);
    return response.json();
  };

  t.after(async () => {
    await stop(worker);
    await rm(folder, { recursive: true, force: true });
  });

  const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  page.setDefaultTimeout(10000);
  const errors = [];
  page.on('pageerror', err => errors.push(err.message));

  // 1) Verify Compute & Agents -> Pluggable Training Engines panel & dynamic recommendation
  await page.goto(`${origin}/#/settings/compute`);
  const engines = page.locator('[data-testid=engines-panel]');
  await engines.waitFor();
  await engines.locator('[data-testid=engines-list]').getByText('Hugging Face TRL + PEFT + Accelerate').waitFor();
  await engines.getByLabel('Goal method').selectOption('dpo');
  await engines.locator('[data-testid=engine-recommendation]').getByText('hf_trl').waitFor();
  await engines.getByLabel('Goal method').selectOption('classical_ml');
  await engines.locator('[data-testid=engine-recommendation]').getByText('tabular_ml').waitFor();

  // 2) Publish classification train & test datasets, create manual experiment, and run Classical ML baseline
  async function publishRows(name, pairs) {
    const body = new FormData();
    const lines = pairs.map(([u, a]) => JSON.stringify({ messages: [{ role: 'user', content: u }, { role: 'assistant', content: a }] })).join('\n') + '\n';
    body.set('file', new Blob([lines]), `${name}.jsonl`);
    body.set('format_hint', 'messages_jsonl');
    const { import_id: id } = await api('/datasets/imports', { method: 'POST', body });
    await until(async () => (await api(`/datasets/imports/${id}`)).state === 'ready', `${name} import`);
    const { dataset_id, version_id } = await api(`/datasets/imports/${id}/publish`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Idempotency-Key': `m2-pub-${id}` },
      body: JSON.stringify({ name }),
    });
    return api(`/datasets/${dataset_id}/versions/${version_id}/ref`);
  }

  const train = await publishRows('M2 ML Train', [
    ['Invoice charge failed billing', 'billing'],
    ['Monthly credit card billing error', 'billing'],
    ['Refund my broken order please', 'refund'],
    ['Requesting full refund on subscription', 'refund'],
  ]);
  const testSuite = await publishRows('M2 ML Test', [
    ['Credit card invoice billing question', 'billing'],
    ['Need refund for broken item', 'refund'],
  ]);
  const options = await api('/training/options');
  const recipe = options.recipes[0];
  const exp = await api('/experiments', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'Idempotency-Key': 'm2-exp-1' },
    body: JSON.stringify({
      schema_version: 1,
      mode: 'manual',
      training: {
        schema_version: 1,
        method: 'sft_lora',
        recipe: { recipe_id: recipe.recipe_id, recipe_version: recipe.recipe_version },
        train_dataset: train,
        output_label: 'M2 Baseline Check',
        settings: {},
      },
      suites: [testSuite],
      max_new_tokens: 64,
    }),
  });

  await page.goto(`${origin}/#/experiments/${exp.revision_id}`);
  const mlPanel = page.locator('[data-testid=tabular-baseline-panel]');
  await mlPanel.waitFor();
  await mlPanel.getByRole('button', { name: 'Run Classical ML baseline' }).click();
  const mlResult = mlPanel.locator('[data-testid=tabular-baseline-result]');
  await mlResult.waitFor();
  await mlResult.getByText('100.0%').first().waitFor();

  assert.deepEqual(errors, []);
});
