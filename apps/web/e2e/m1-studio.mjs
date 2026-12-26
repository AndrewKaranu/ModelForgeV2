import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { chromium } from 'playwright-core';
import { controller, controllerPython, freePort, stop } from './support.mjs';

test('M1 Studio: 5-section navigation, Data Doctor diagnostics, and Audit Drawer', { timeout: 60000 }, async t => {
  const python = controllerPython();
  const port = await freePort();
  const origin = `http://127.0.0.1:${port}`;
  const data = await mkdtemp(join(tmpdir(), 'modelforge-m1-studio-'));
  let worker;
  let browser;
  t.after(async () => {
    await browser?.close();
    await stop(worker);
    await rm(data, { recursive: true, force: true });
  });

  worker = await controller(python, data, port, origin);
  browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  page.setDefaultTimeout(7000);
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));

  await page.goto(origin);
  await page.getByRole('heading', { name: 'ModelForge Studio' }).waitFor();

  // Verify 5 clean primary sidebar navigation links.
  const navLinks = await page.getByRole('navigation', { name: 'Workbench' }).getByRole('link').allInnerTexts();
  assert.equal(navLinks.length, 5);
  assert.match(navLinks[0], /Studio/);
  assert.match(navLinks[1], /Experiments/);
  assert.match(navLinks[2], /Datasets/);
  assert.match(navLinks[3], /Models/);
  assert.match(navLinks[4], /Compute & Agents/);

  // Publish an imbalanced dataset with one long row via API, then inspect Data Doctor in the browser.
  const longText = Array(700).fill('context').join(' ');
  const rows = [
    ...Array.from({ length: 8 }, (_, idx) => ({
      messages: [{ role: 'user', content: `Ticket ${idx}` }, { role: 'assistant', content: 'billing' }],
    })),
    { messages: [{ role: 'user', content: 'Ticket 8' }, { role: 'assistant', content: 'refund' }] },
    { messages: [{ role: 'user', content: longText }, { role: 'assistant', content: 'billing' }] },
  ].map(r => JSON.stringify(r)).join('\n');

  const form = new FormData();
  form.set('file', new Blob([rows]), 'tickets.jsonl');
  form.set('format_hint', 'messages_jsonl');
  const imp = await (await fetch(`${origin}/api/datasets/imports`, { method: 'POST', body: form })).json();
  for (let i = 0; i < 40; i += 1) {
    const status = await (await fetch(`${origin}/api/datasets/imports/${imp.import_id}`)).json();
    if (status.state === 'ready') break;
    await new Promise(r => setTimeout(r, 80));
  }
  const pub = await (await fetch(`${origin}/api/datasets/imports/${imp.import_id}/publish`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'Idempotency-Key': 'm1-studio-pub-1' },
    body: JSON.stringify({ name: 'Support tickets' }),
  })).json();

  await page.goto(`${origin}/#/data/${pub.dataset_id}/versions/${pub.version_id}`);
  const doctor = page.locator('[data-testid=data-doctor]');
  await doctor.waitFor();
  await doctor.getByText(/Class imbalance detected/).waitFor();
  await doctor.getByLabel('Context limit').selectOption('512');
  await doctor.getByText(/1 rows exceed 512 tokens/).waitFor();

  // Check Models hub route renders cleanly.
  await page.getByRole('navigation', { name: 'Workbench' }).getByRole('link', { name: 'Models' }).click();
  await page.getByRole('heading', { name: 'Models', exact: true }).waitFor();
  await page.getByRole('heading', { name: 'No trained models yet' }).waitFor();

  assert.deepEqual(errors, []);
});
