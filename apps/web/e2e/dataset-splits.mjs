import assert from 'node:assert/strict';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { chromium } from 'playwright-core';
import { controller, controllerPython, freePort, stop } from './support.mjs';

const tool = { type: 'function', function: { name: 'lookup_order', description: 'Find a synthetic order.', parameters: { type: 'object' } } };

/** 104 valid synthetic rows: 8 end with a tool result, and one text conversation appears three times with a fourth linked extension. */
function syntheticRows() {
  const lines = [];
  for (let index = 0; index < 104; index += 1) {
    const topic = index < 4 ? 0 : index;
    const user = { role: 'user', content: `Synthetic question ${topic}?` };
    const call = { id: `call_${topic}`, type: 'function', function: { name: 'lookup_order', arguments: `{"order_id":"SYN-${topic}"}` } };
    // Kind follows the topic, so the first three rows are byte-for-byte copies of one conversation.
    const kind = index >= 96 ? 'unscored' : ['text', 'json', 'tool_call'][topic % 3];
    if (index === 3) {
      lines.push(JSON.stringify({ messages: [
        user, { role: 'assistant', content: 'Synthetic answer 0.' },
        { role: 'user', content: 'Synthetic follow-up for the longer conversation?' },
        { role: 'assistant', content: 'Synthetic follow-up answer.' },
      ] }));
      continue;
    }
    lines.push(JSON.stringify(
      kind === 'text' ? { messages: [user, { role: 'assistant', content: `Synthetic answer ${topic}.` }] }
        : kind === 'json' ? { messages: [user, { role: 'assistant', content: `{"order":"SYN-${topic}"}` }] }
          : kind === 'tool_call' ? { tools: [tool], messages: [user, { role: 'assistant', content: null, tool_calls: [call] }] }
            : { tools: [tool], messages: [user, { role: 'assistant', content: null, tool_calls: [call] }, { role: 'tool', tool_call_id: call.id, content: 'shipped' }] },
    ));
  }
  return `${lines.join('\n')}\n`;
}

const tableRows = page => page.locator('.split-table tbody tr').evaluateAll(rows => rows.map(row => (
  [...row.children].map(cell => cell.textContent)
)));
const splitPublish = response => response.request().method() === 'POST' && /\/splits$/.test(new URL(response.url()).pathname);

test('one click previews splits, and a lost save response recovers the same three versions', { timeout: 60000 }, async t => {
  const python = controllerPython();
  const port = await freePort();
  const origin = `http://127.0.0.1:${port}`;
  const data = await mkdtemp(join(tmpdir(), 'modelforge-split-browser-'));
  let worker;
  let browser;
  t.after(async () => {
    await browser?.close();
    await stop(worker);
    await rm(data, { recursive: true, force: true });
  });
  const source = join(data, 'synthetic-splits.jsonl');
  await writeFile(source, syntheticRows());

  worker = await controller(python, join(data, 'controller'), port, origin);
  browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1200, height: 900 } });
  page.setDefaultTimeout(6500);
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.goto(`${origin}/#/data/import`);
  await page.locator('input[type=file]').setInputFiles(source);
  await page.getByRole('button', { name: 'Validate file' }).click();
  await page.getByRole('heading', { name: 'Row preview' }).waitFor();
  // Every row is valid, so the importer reports no rejects and the button saves the whole dataset.
  assert.deepEqual(await page.locator('.row-counts dd').allTextContents(), ['104', '104', '0']);
  await page.getByRole('button', { name: 'Save dataset' }).click();
  await page.getByRole('heading', { name: 'Train, validation, and test splits' }).waitFor();
  const parentHash = new URL(page.url()).hash;
  const [, datasetId, versionId] = /^#\/data\/([^/]+)\/versions\/([^/]+)$/.exec(parentHash);
  const refUrl = `${origin}/api/datasets/${datasetId}/versions/${versionId}/ref`;
  const parentRef = await (await fetch(refUrl)).json();

  await page.getByRole('button', { name: 'Preview splits' }).click();
  await page.locator('.split-table').waitFor();
  const [train, validation, test_] = await tableRows(page);
  assert.deepEqual([train, validation, test_].map(row => row.slice(0, 3)), [
    ['Train', '84', '84'], ['Validation', '10', '10'], ['Test', '10', '10'],
  ]);
  // Rows that can't be scored stay in train.
  assert.deepEqual([train[6], validation[6], test_[6]], ['8', '0', '0']);
  await page.getByText('8 rows can’t be scored, so they stay in train.').waitFor();
  await page.getByText('3 rows are exact copies of 1 conversation.', { exact: false }).waitFor();
  await page.getByText('4 rows belong to groups linked by the same assistant reply and preceding context.', { exact: false }).waitFor();

  await page.getByRole('checkbox', { name: 'Balance test kinds' }).check();
  assert.equal(await page.locator('.split-table').count(), 0);
  await page.getByRole('button', { name: 'Preview splits' }).click();
  await page.getByText('Test takes JSON, tool-call, and text rows in turn', { exact: false }).waitFor();

  let dropped = false;
  await page.route(/\/splits$/, async route => {
    if (dropped) return route.continue();
    dropped = true;
    await route.fetch();
    await route.abort('connectionreset');
  });
  await page.getByRole('button', { name: 'Save 3 splits' }).click();
  await page.getByText('Could not reach the local controller', { exact: false }).waitFor();
  const [saved] = await Promise.all([page.waitForResponse(splitPublish), page.getByRole('button', { name: 'Save 3 splits' }).click()]);
  assert.equal(saved.status(), 201);
  const publication = await saved.json();
  await page.getByRole('heading', { name: 'Splits saved' }).waitFor();
  const listed = await (await fetch(`${origin}/api/datasets`)).json();
  assert.equal(listed.datasets.length, 4);
  assert.deepEqual(await (await fetch(refUrl)).json(), parentRef);
  for (const role of ['train', 'validation', 'test']) {
    const split = publication[role];
    const reply = await fetch(`${origin}/api/datasets/${split.dataset_id}/versions/${split.version_id}/rows?limit=100`);
    assert(reply.ok);
    const { rows } = await reply.json();
    const shared = rows.filter(row => row.messages[0].content === 'Synthetic question 0?');
    assert.equal(shared.length, role === 'train' ? 4 : 0);
  }

  await page.getByRole('link', { name: 'Open test split →' }).click();
  await page.getByRole('heading', { name: /· test$/ }).waitFor();
  assert.equal(new URL(page.url()).hash, `#/data/${publication.test.dataset_id}/versions/${publication.test.version_id}`);
  assert.equal(await page.getByRole('heading', { name: 'Train, validation, and test splits' }).count(), 0);
  assert.equal(await page.locator('.row-counts dd').first().textContent(), '10');
  await page.getByRole('link', { name: 'Parent version' }).click();
  await page.waitForURL(url => url.hash === parentHash);
  assert.deepEqual(errors, []);
});
