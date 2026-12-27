import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { chromium } from 'playwright-core';
import { controller, controllerPython, freePort, stop } from './support.mjs';

test('M4 Sandboxed Script Studio: create script, edit, view unified diff, and approve', { timeout: 120000 }, async t => {
  const python = controllerPython();
  const browser = await chromium.launch();
  t.after(() => browser.close());

  const port = await freePort();
  const origin = `http://127.0.0.1:${port}`;
  const folder = await mkdtemp(join(tmpdir(), 'modelforge-m4-browser-'));
  const worker = await controller(python, join(folder, 'data'), port, origin, {
    env: { MODELFORGE_SFT_RUNTIME: '' },
  });
  t.after(async () => {
    await stop(worker);
    await rm(folder, { recursive: true, force: true });
  });

  const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  page.setDefaultTimeout(10000);
  const errors = [];
  page.on('pageerror', err => errors.push(err.message));

  await page.goto(`${origin}/#/studio`);
  const panel = page.locator('[data-testid=code-diff-drawer]');
  await panel.waitFor();

  await panel.getByLabel('Script title').fill('Custom PyTorch Smoke Loop');
  await panel.getByRole('button', { name: 'New Sandboxed Script' }).click();

  const card = panel.locator('[data-testid=selected-script-card]');
  await card.waitFor();
  await card.getByText('No network (--unshare-net)').waitFor();

  // Edit source and view unified diff
  const editor = card.getByLabel('Sandboxed Python script source');
  const original = await editor.inputValue();
  await editor.fill(`# Custom note\n${original}`);
  await card.getByRole('button', { name: 'View Unified Diff' }).click();
  await card.locator('[data-testid=script-unified-diff]').getByText('+ # Custom note').waitFor();

  // Save revision & approve
  await card.getByRole('button', { name: 'Save Revision' }).click();
  await card.getByRole('button', { name: 'Approve Script' }).click();
  await card.getByText('Approved', { exact: true }).waitFor();

  assert.deepEqual(errors, []);
});
