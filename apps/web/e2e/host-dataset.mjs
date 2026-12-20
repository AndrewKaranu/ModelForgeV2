import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdtemp, open, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { chromium } from 'playwright-core';
import { controller, controllerPython, freePort, root, stop } from './support.mjs';

// Default quick CI fixture, plus the exact 250 MiB operator acceptance with MF_LARGE_DATASET_ACCEPTANCE=1.
test('host-staged JSONL: immutable snapshot, explicit rejection review, one saved version', { timeout: 240000 }, async t => {
  const python = process.env.MODELFORGE_TEST_PYTHON || controllerPython();
  const port = await freePort();
  const origin = `http://127.0.0.1:${port}`;
  const scratch = await mkdtemp(join(tmpdir(), 'mf-host-jsonl-'));
  const data = join(scratch, 'controller');
  let worker, browser;
  t.after(async () => { await browser?.close(); await stop(worker); await rm(scratch, {recursive: true, force: true}); });
  const source = join(scratch, 'training.jsonl');
  const size = process.env.MF_LARGE_DATASET_ACCEPTANCE === '1' ? 250 * 1024 * 1024 : 8192 * 48;
  const count = size / 8192;
  const digest = createHash('sha256');
  const file = await open(source, 'wx');
  try {
    for (let i = 0; i < count; i++) {
      const content = i === 1 ? '{"wrong":true}' : JSON.stringify({question: `task ${i}`, answer: 'a'.repeat(8110)});
      const line = Buffer.from(content.padEnd(8191, ' ') + '\n');
      digest.update(line);
      await file.writeFile(line);
    }
  } finally { await file.close(); }
  worker = await controller(python, data, port, origin);
  const output = execFileSync(python, ['-m', 'modelforge', 'dataset', 'stage', source, '--prompt', 'question',
    '--response', 'answer', '--data-dir', data], {cwd: root, encoding: 'utf8'});
  const id = output.trim().split('\n').at(-1);
  assert.match(id, /^[0-9a-f]{32}$/);
  // Save/preview must operate from the snapshot, not the path provided by the operator.
  await rm(source);
  browser = await chromium.launch(process.env.MODELFORGE_TEST_CHROMIUM ? {executablePath: process.env.MODELFORGE_TEST_CHROMIUM} : {});
  const page = await browser.newPage();
  page.setDefaultTimeout(120000);
  await page.goto(origin + '/#/data/import');
  await page.getByLabel('Source type').selectOption('host');
  await page.getByLabel('Review ID').fill(id);
  await page.getByRole('button', {name:'Open staged review'}).click();
  await page.getByRole('heading', {name:'Row preview'}).waitFor();
  assert.deepEqual(await page.locator('.row-counts dd').allTextContents(), [String(count), String(count - 1), '1']);
  const save = page.getByRole('button', {name: /Save .* valid rows/});
  assert(await save.isDisabled());
  await page.getByRole('checkbox', {name:'Exclude 1 invalid row'}).check();
  const [response] = await Promise.all([page.waitForResponse(r => r.url().endsWith('/publish')), save.click()]);
  assert.equal(response.status(), 201);
  const version = await response.json();
  assert.equal(version.sources[0].artifact.sha256, digest.digest('hex'));
  assert.equal(version.sources[0].artifact.size_bytes, size);
  assert.equal(version.sources[0].mapping.prompt, 'question');
  assert.equal(version.validation.accepted_rows, count - 1);
  await page.getByRole('heading', {name:'Saved rows'}).waitFor();
  const list = await (await page.request.get(origin + '/api/datasets')).json();
  assert.equal(list.datasets.length, 1);
});
