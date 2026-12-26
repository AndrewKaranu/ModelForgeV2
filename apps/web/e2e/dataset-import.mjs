import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { chromium } from 'playwright-core';
import { controller, controllerPython, freePort, root, stop } from './support.mjs';

const mixed = join(root, 'docs/tasks/fixtures/mf-001b-mixed-conversations.jsonl');
const alpaca = join(root, 'docs/tasks/fixtures/mf-001b-legacy-alpaca.jsonl');

async function selectFile(page, path) {
  await page.getByRole('navigation', { name: 'Workbench' }).getByRole('link', { name: 'Datasets' }).click();
  await page.getByRole('link', { name: '+ Import dataset' }).click();
  await page.locator('input[type=file]').setInputFiles(path);
  await page.getByRole('button', { name: 'Validate file' }).click();
  await page.getByRole('heading', { name: 'Row preview' }).waitFor();
}

const counts = page => page.locator('.row-counts dd').allTextContents();
const publishResponse = response => response.request().method() === 'POST' && response.url().endsWith('/publish');

test('browser imports, inspects, saves, and reopens real datasets across a controller restart', { timeout: 75000 }, async (t) => {
  const python = controllerPython();
  const port = await freePort();
  const origin = `http://127.0.0.1:${port}`;
  const data = await mkdtemp(join(tmpdir(), 'modelforge-live-browser-'));
  let worker;
  let browser;
  t.after(async () => {
    await browser?.close();
    await stop(worker);
    await rm(data, { recursive: true, force: true });
  });

  worker = await controller(python, data, port, origin);
  browser = await chromium.launch();
  const page = await browser.newPage({ acceptDownloads: true, viewport: { width: 1200, height: 900 } });
  page.setDefaultTimeout(6500);
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.goto(`${origin}/#/data`);
  await page.getByRole('heading', { name: 'No datasets yet' }).waitFor();
  await selectFile(page, mixed);
  assert.deepEqual(await counts(page), ['5', '2', '3']);
  await page.getByRole('button', { name: 'Invalid', exact: true }).click();
  await page.locator('summary').filter({ hasText: 'Line 4' }).click();
  await page.getByText('messages[2].tool_call_id', { exact: true }).waitFor();
  assert.equal(await page.locator('.rows > details').count(), 3);
  const [download] = await Promise.all([
    page.waitForEvent('download'), page.getByRole('button', { name: 'Download errors' }).click(),
  ]);
  assert.equal(download.suggestedFilename(), 'rejected-rows.jsonl');
  const report = await readFile(await download.path(), 'utf8');
  assert.deepEqual(report.trimEnd().split('\n').map(line => JSON.parse(line).source.line_number), [3, 4, 5]);
  assert(await page.getByRole('button', { name: 'Save 2 valid rows' }).isDisabled());
  await page.getByRole('textbox', { name: 'Dataset name' }).fill('Browser restart test');
  await page.getByRole('checkbox', { name: 'Exclude 3 invalid rows' }).check();
  const [published] = await Promise.all([
    page.waitForResponse(publishResponse), page.getByRole('button', { name: 'Save 2 valid rows' }).click(),
  ]);
  assert.equal(published.status(), 201);
  const manifest = await published.json();
  const pinned = `/api/datasets/${manifest.dataset_id}/versions/${manifest.version_id}`;
  const versionURL = `${origin}/#/data/${manifest.dataset_id}/versions/${manifest.version_id}`;
  await page.waitForURL(versionURL, { waitUntil: 'commit' });
  await page.getByRole('heading', { name: 'Saved rows' }).waitFor();
  assert.deepEqual(await counts(page), ['5', '2', '3']);

  await stop(worker);
  await page.getByText('Local controller offline').waitFor();
  await page.getByRole('link', { name: '← Datasets' }).click();
  await page.getByRole('alert').getByText(/Could not reach the local controller/).waitFor();
  worker = await controller(python, data, port, origin);
  await page.getByRole('button', { name: 'Retry', exact: true }).click();
  await page.getByRole('link', { name: /Browser restart test/ }).click();
  await page.waitForURL(versionURL, { waitUntil: 'commit' });

  const fresh = await browser.newPage();
  await fresh.goto(versionURL);
  await fresh.getByRole('heading', { name: 'Browser restart test', exact: true }).waitFor();
  await fresh.locator('summary').filter({ hasText: 'Line 2' }).click();
  assert.equal(await fresh.locator('.rows > details').count(), 2);
  assert.deepEqual(await fresh.locator('.row[open] .message-meta > span').allTextContents(),
    ['User', 'Assistant', 'Tool result', 'Assistant']);
  assert.deepEqual(await fresh.locator('.row[open] .tool-call code, .row[open] .message-tool code').allTextContents(),
    ['call_order_1', 'call_order_1']);
  assert.equal(await (await fresh.request.get(origin + pinned + '/rejections')).text(), report);

  // Let the controller commit a second dataset and withhold its response from the tab.
  await selectFile(page, alpaca);
  await page.getByRole('textbox', { name: 'Dataset name' }).fill('Browser restart test');
  await page.getByRole('checkbox', { name: 'Exclude 1 invalid row' }).check();
  let lost;
  let originalKey;
  await page.route('**/publish', async route => {
    originalKey = route.request().headers()['idempotency-key'];
    const response = await route.fetch();
    lost = await response.json();
    await route.abort();
  }, { times: 1 });
  await page.getByRole('button', { name: 'Save 2 valid rows' }).click();
  await page.getByRole('button', { name: 'Retry save' }).waitFor();
  assert.equal(await page.getByRole('textbox', { name: 'Dataset name' }).inputValue(), 'Browser restart test');
  await page.reload();
  await page.getByRole('heading', { name: 'Recover interrupted save' }).waitFor();
  const [recovered] = await Promise.all([
    page.waitForResponse(publishResponse), page.getByRole('button', { name: 'Recover save' }).click(),
  ]);
  assert.equal(recovered.status(), 201);
  assert.equal(recovered.request().headers()['idempotency-key'], originalKey);
  assert.deepEqual(await recovered.json(), lost);
  await page.getByRole('heading', { name: 'Browser restart test', exact: true }).waitFor();
  await page.getByRole('link', { name: '← Datasets' }).click();
  for (const version of [manifest, lost]) {
    await page.getByRole('link', { name: new RegExp(`Browser restart test.*${version.version_id}`) }).waitFor();
  }
  assert.equal(await page.locator('.dataset-list li').count(), 2);

  for (const [status, code] of [[410, 'import_expired'], [404, 'import_not_found']]) {
    await selectFile(page, mixed);
    await page.route('**/publish', route => route.fulfill({
      status, json: { code, message: 'Review unavailable' },
    }), { times: 1 });
    await page.getByRole('checkbox', { name: 'Exclude 3 invalid rows' }).check();
    await page.getByRole('button', { name: 'Save 2 valid rows' }).click();
    await page.getByRole('alert').getByText(/Select Validate file to review it again/).waitFor();
    assert.equal(await page.getByRole('heading', { name: 'Row preview' }).count(), 0);
    assert.equal(await page.getByRole('button', { name: 'Retry save' }).count(), 0);
    await page.getByText('mf-001b-mixed-conversations.jsonl', { exact: true }).waitFor();
    await page.getByRole('button', { name: 'Validate file' }).click();
    await page.getByRole('heading', { name: 'Row preview' }).waitFor();
  }

  // A conflicting key on the recovery screen allows a new import.
  await page.route('**/publish', route => route.abort(), { times: 1 });
  await page.getByRole('checkbox', { name: 'Exclude 3 invalid rows' }).check();
  await page.getByRole('button', { name: 'Save 2 valid rows' }).click();
  await page.getByRole('button', { name: 'Retry save' }).waitFor();
  await page.reload();
  await page.getByRole('heading', { name: 'Recover interrupted save' }).waitFor();
  await page.route('**/publish', route => route.fulfill({
    status: 409, json: { code: 'idempotency_conflict', message: 'This key is associated with different publish inputs.' },
  }), { times: 1 });
  await page.getByRole('button', { name: 'Recover save' }).click();
  await page.getByRole('alert').getByText(/key is associated with different publish inputs/).waitFor();
  assert.equal(await page.getByRole('button', { name: 'Recover save' }).count(), 0);
  assert.equal(await page.getByText(/Change the dataset name/).count(), 0);
  await page.getByRole('button', { name: 'Start new import' }).click();
  await page.getByRole('heading', { name: 'Source file' }).waitFor();
  assert.deepEqual(errors, []);
});

test('keep failed inspection actionable, then map an extensionless CSV and save and reopen the mapping', { timeout: 35000 }, async t => {
  const port = await freePort();
  const origin = `http://127.0.0.1:${port}`;
  const data = await mkdtemp(join(tmpdir(), 'modelforge-mapping-'));
  let worker;
  let browser;
  t.after(async () => {
    await browser?.close();
    await stop(worker);
    await rm(data, { recursive: true, force: true });
  });
  worker = await controller(controllerPython(), data, port, origin);
  browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 390, height: 844 } });
  page.setDefaultTimeout(7000);
  await page.goto(origin + '/#/data/import');
  const picker = page.locator('input[type=file]');
  const validate = page.getByRole('button', { name: 'Validate file' });
  const posts = [];
  page.on('request', request => {
    if (request.method() === 'POST' && new URL(request.url()).pathname.startsWith('/api/datasets/imports')) {
      posts.push(new URL(request.url()).pathname);
    }
  });
  await picker.setInputFiles({ name: 'headers.csv', mimeType: 'text/csv', buffer: Buffer.from('question,answer\n') });
  await page.getByRole('alert').getByText(/column headers but no data rows/).waitFor();
  assert(await validate.isDisabled());
  assert.deepEqual(posts, ['/api/datasets/imports/inspect']);

  // A transient inspection failure can retry the same selected bytes, without starting validation.
  await page.route('**/api/datasets/imports/inspect', route => route.abort(), { times: 1 });
  await picker.setInputFiles({ name: 'no-extension', mimeType: 'text/plain',
    buffer: Buffer.from('ask,response,context,category\nQuestion,Answer,Info,Other\nMissing,,Info,Other') });
  await page.getByText('no-extension', { exact: true }).waitFor();
  await page.getByRole('button', { name: 'Retry inspection' }).waitFor();
  assert(await validate.isDisabled());
  await page.getByRole('button', { name: 'Retry inspection' }).click();
  await page.getByText('Map columns · CSV').waitFor();
  assert.deepEqual(posts, Array(3).fill('/api/datasets/imports/inspect'));
  assert(await validate.isDisabled());
  await page.getByLabel('User prompt').selectOption('ask');
  assert.equal(await page.getByLabel('Assistant response').inputValue(), 'response');
  await validate.click();
  await page.getByRole('heading', { name: 'Row preview' }).waitFor();
  assert.deepEqual(await counts(page), ['2', '1', '1']);
  await page.getByLabel('Context (optional)').selectOption('');
  assert.equal(await page.getByRole('heading', { name: 'Row preview' }).count(), 0);
  await validate.click();
  await page.getByRole('checkbox', { name: 'Exclude 1 invalid row' }).check();
  await page.getByRole('button', { name: 'Save 1 valid row' }).click();
  await page.getByRole('heading', { name: 'Saved rows' }).waitFor();
  await page.reload();
  await page.getByText('CSV · ask → User prompt · response → Assistant response').waitFor();
  await page.getByRole('navigation', { name: 'Workbench' }).getByRole('link', { name: 'Datasets' }).click();
  await page.getByRole('link', { name: '+ Import dataset' }).click();
  await picker.setInputFiles({ name: 'dolly.json', mimeType: 'application/json',
    buffer: Buffer.from(JSON.stringify([{instruction: 'Summarize', context: 'Text', response: 'Summary'}])) });
  await page.getByText('Map columns · JSON array').waitFor();
  assert.equal(await page.getByLabel('User prompt').inputValue(), 'instruction');
  assert.equal(await page.getByLabel('Context (optional)').inputValue(), 'context');
  await validate.click();
  await page.getByRole('heading', { name: 'Row preview' }).waitFor();
  assert.deepEqual(await counts(page), ['1', '1', '0']);
});

test('Hugging Face: explicit sample selection, mapping, save, restart, and pinned file pull', { timeout: 60000 }, async t => {
  const port = await freePort();
  const origin = `http://127.0.0.1:${port}`;
  const data = await mkdtemp(join(tmpdir(), 'modelforge-hf-browser-'));
  const python = controllerPython();
  const options = { app: ['apps.web.e2e.fixtures.hugging_face_controller:app'] };
  let worker;
  let browser;
  t.after(async () => {
    await browser?.close();
    await stop(worker);
    await rm(data, { recursive: true, force: true });
  });
  worker = await controller(python, data, port, origin, options);
  browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 390, height: 844 } });
  page.setDefaultTimeout(7000);
  await page.goto(origin + '/#/data/import');

  async function findDataset() {
    await page.getByLabel('Source type').selectOption('hugging_face');
    await page.getByLabel('Dataset ID').fill('fixture/dolly');
    await page.getByRole('button', { name: 'Find dataset' }).click();
    await page.getByText(/Found fixture\/dolly at/).waitFor();
  }

  await page.getByLabel('Source type').selectOption('hugging_face');
  await page.getByLabel('Dataset ID').fill('https://huggingface.co/datasets/fixture/dolly');
  await page.getByRole('button', { name: 'Find dataset' }).click();
  await page.getByRole('alert').filter({ hasText: 'not a URL' }).waitFor();
  await page.getByLabel('Dataset ID').fill('fixture/dolly');
  await page.getByLabel('Revision (optional)').fill('../main');
  await page.getByRole('button', { name: 'Find dataset' }).click();
  await page.getByRole('alert').filter({ hasText: 'Enter a supported revision' }).waitFor();
  await page.getByLabel('Revision (optional)').fill('');
  await findDataset();
  await page.getByLabel('Configuration').fill('   ');
  await page.getByRole('button', { name: 'Fetch for review' }).click();
  await page.getByRole('alert').filter({ hasText: 'Enter a Dataset Viewer configuration' }).waitFor();
  await page.getByLabel('Configuration').fill('fixture-config');
  await page.getByLabel('Split', { exact: true }).fill('test');
  await page.getByLabel('Rows to fetch').fill('2');
  await page.getByLabel('Starting row (zero-based)').fill('25');
  await page.getByRole('button', { name: 'Fetch for review' }).click();
  await page.getByRole('alert').filter({ hasText: 'Import an original file instead' }).waitFor();
  await page.getByLabel('Starting row (zero-based)').fill('24');
  await page.getByRole('button', { name: 'Fetch for review' }).click();
  await page.getByText('Map columns · JSONL').waitFor();
  assert.equal(await page.getByLabel('Context (optional)').inputValue(), 'context');
  await page.getByRole('button', { name: 'Validate source' }).click();
  await page.getByRole('heading', { name: 'Row preview' }).waitFor();
  assert.deepEqual(await counts(page), ['2', '1', '1']);
  const save = page.getByRole('button', { name: 'Save 1 valid row' });
  assert(await save.isDisabled());
  await page.getByRole('checkbox', { name: 'Exclude 1 invalid row' }).check();
  await save.click();
  await page.getByRole('heading', { name: 'Saved rows' }).waitFor();
  const savedURL = page.url();
  await stop(worker);
  worker = await controller(python, data, port, origin);
  await page.goto(savedURL);
  await page.getByText(/Sample of 2 rows starting at 24/).waitFor();
  await page.getByText(/instruction → User prompt.*response → Assistant response/).waitFor();

  // Original files use the same review, but no synthetic sample/config provenance.
  await page.getByRole('navigation', { name: 'Workbench' }).getByRole('link', { name: 'Datasets' }).click();
  await page.getByRole('link', { name: '+ Import dataset' }).click();
  await stop(worker);
  worker = await controller(python, data, port, origin, options);
  await findDataset();
  await page.getByLabel('Import selection').selectOption('file');
  assert.equal(await page.getByRole('combobox', { name: 'Original file' }).inputValue(), 'fixture/dolly.jsonl');
  await page.getByRole('combobox', { name: 'Original file' }).selectOption({ label: 'Enter another file path' });
  await page.getByLabel('Exact repository file path').fill('fixture/z-original.jsonl');
  await page.getByRole('button', { name: 'Fetch for review' }).click();
  await page.getByRole('button', { name: 'Validate source' }).click();
  await page.getByRole('heading', { name: 'Row preview' }).waitFor();
  assert.deepEqual(await counts(page), ['1', '1', '0']);
});
