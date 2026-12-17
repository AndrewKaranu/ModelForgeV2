import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { chromium } from 'playwright-core';
import { controller, controllerPython, freePort, stop } from './support.mjs';

test('Kaggle source uses the shared mapper and reopens a saved pinned version', { timeout: 45000 }, async t => {
  const python = controllerPython();
  const port = await freePort();
  const origin = 'http://127.0.0.1:' + port;
  const data = await mkdtemp(join(tmpdir(), 'modelforge-kaggle-browser-'));
  const settings = { app: ['e2e_kaggle_app:app', '--app-dir', 'tests'] };
  let worker;
  let browser;
  t.after(async () => {
    await browser?.close();
    await stop(worker);
    await rm(data, { recursive: true, force: true });
  });
  worker = await controller(python, data, port, origin, settings);
  browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 390, height: 844 } });
  page.setDefaultTimeout(8000);
  await page.goto(origin);
  await page.getByRole('navigation').getByRole('link', { name: 'Import dataset' }).click();
  await page.getByLabel('Source type').selectOption('kaggle');
  await page.getByLabel('Kaggle dataset URL or ID').fill('example/brief-qa');
  await page.getByLabel('Dataset version').fill('3');
  await page.getByLabel('Exact file path').fill('files/train.csv');
  await page.getByRole('button', { name: 'Inspect Kaggle file' }).click();
  await page.getByRole('group', { name: /Map columns/ }).waitFor();
  assert.equal(await page.getByLabel('User prompt').inputValue(), 'question');
  assert.equal(await page.getByLabel('Assistant response').inputValue(), 'answer');
  await page.getByRole('button', { name: 'Validate source' }).click();
  await page.getByRole('heading', { name: 'Row preview' }).waitFor();
  assert.deepEqual(await page.locator('.row-counts dd').allTextContents(), ['2', '1', '1']);
  await page.getByRole('textbox', { name: 'Dataset name' }).fill('Pinned Kaggle QA');
  await page.getByRole('checkbox', { name: /Exclude 1 invalid row/ }).check();
  const [saved] = await Promise.all([
    page.waitForResponse(response => response.request().method() === 'POST' && response.url().endsWith('/publish')),
    page.getByRole('button', { name: /Save 1 valid row/ }).click(),
  ]);
  assert.equal(saved.status(), 201);
  const manifest = await saved.json();
  assert.equal(manifest.sources[0].provenance.revision, '3');
  await page.getByRole('heading', { name: 'Pinned Kaggle QA' }).waitFor();
  const url = page.url();
  await stop(worker);
  worker = await controller(python, data, port, origin, settings);
  await page.goto(url);
  await page.getByRole('heading', { name: 'Pinned Kaggle QA' }).waitFor();
  await page.locator('.source-provenance').getByText('example/brief-qa').waitFor();
  await page.locator('.source-provenance').getByText('files/train.csv').waitFor();
});
