import assert from 'node:assert/strict';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { setTimeout as delay } from 'node:timers/promises';
import { chromium } from 'playwright-core';
import { controller, controllerPython, freePort, root, stop } from './support.mjs';

async function until(check, name, seconds = 60) {
  const deadline = Date.now() + seconds * 1000;
  while (Date.now() < deadline) {
    const result = await check();
    if (result) return result;
    await delay(70);
  }
  assert.fail(`Timed out waiting for ${name}`);
}

test('M6 Failure-Driven Synthetic Data Factory flywheel publishes immutable Dataset v2 from ComparisonPage', { timeout: 180000 }, async t => {
  const python = controllerPython();
  const browser = await chromium.launch();
  t.after(() => browser.close());
  const port = await freePort();
  const origin = `http://127.0.0.1:${port}`;
  const folder = await mkdtemp(join(tmpdir(), 'modelforge-m6-browser-'));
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
    try {
      for (const { revision_id } of (await api('/experiments')).experiments) {
        await fetch(`${origin}/api/experiments/${revision_id}/cancel`, { method: 'POST' });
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
    const { dataset_id, version_id } = await api(`/datasets/imports/${id}/publish`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Idempotency-Key': `pub-${id}` },
      body: JSON.stringify({ name }),
    });
    return api(`/datasets/${dataset_id}/versions/${version_id}/ref`);
  }

  const train = await publish('spike-train.messages.jsonl', 'M6 Train');
  const validation = await publish('spike-validation.messages.jsonl', 'M6 Validation');
  const suite = await publish('spike-test.messages.jsonl', 'M6 Test');
  const options = await api('/training/options');
  const recipe = options.recipes[0];

  const exp = await api('/experiments', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'Idempotency-Key': 'm6-exp-1' },
    body: JSON.stringify({
      schema_version: 1,
      mode: 'automatic',
      training: {
        schema_version: 1,
        method: 'sft_lora',
        recipe: { recipe_id: recipe.recipe_id, recipe_version: recipe.recipe_version },
        train_dataset: train,
        validation_dataset: validation,
        output_label: 'M6 Flywheel Check',
        settings: {},
      },
      suites: [suite],
      max_new_tokens: 64,
    }),
  });

  const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  page.setDefaultTimeout(10000);
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));

  await page.goto(`${origin}/#/experiments/${exp.revision_id}`);
  await page.locator('.run-badge').filter({ hasText: 'Ready to compare' }).waitFor({ timeout: 90000 });
  await page.locator('.experiment-suite-result').first().getByRole('link', { name: 'See the changed cases →' }).click();
  const panel = page.locator('[data-testid=failure-synthesis-panel]');
  await panel.waitFor();

  await page.locator('[data-testid=synth-recipe-select]').selectOption('structured_tool_use');
  await page.locator('[data-testid=synth-failures-btn]').click();

  const result = page.locator('[data-testid=synth-latest-result]');
  await result.waitFor();
  const text = await result.textContent();
  assert.match(text, /Published immutable Dataset v2:/);
  assert.match(text, /6 rows accepted/);

  // Clicking "Inspect published dataset" opens the newly created immutable Dataset v2
  await page.locator('[data-testid=synth-view-dataset-link]').click();
  await page.locator('h1').waitFor();
  await until(async () => page.url().includes('#/data/ds_syn_'), 'dataset detail navigation', 10);

  assert.deepEqual(errors, []);
});
