import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { chromium } from 'playwright-core';
import { controller, controllerPython, freePort, stop } from './support.mjs';

test('M5 Agent Studio: Compute & Agents settings, Coder script approval, and Independent Auditor verdict', { timeout: 120000 }, async t => {
  const python = controllerPython();
  const browser = await chromium.launch();
  t.after(() => browser.close());

  const port = await freePort();
  const origin = `http://127.0.0.1:${port}`;
  const folder = await mkdtemp(join(tmpdir(), 'modelforge-m5-browser-'));
  const worker = await controller(python, join(folder, 'data'), port, origin, {
    env: { MODELFORGE_SFT_RUNTIME: '' },
  });
  t.after(async () => {
    await stop(worker);
    await rm(folder, { recursive: true, force: true });
  });

  const page = await browser.newPage({ viewport: { width: 1360, height: 900 } });
  page.setDefaultTimeout(10000);
  const errors = [];
  page.on('pageerror', err => errors.push(err.message));

  // 1) Verify Compute & Agents settings panel (detected backends + MCP guides + 0600 API key store)
  await page.goto(`${origin}/#/settings/compute`);
  const settingsPanel = page.locator('[data-testid=agents-settings-panel]');
  await settingsPanel.waitFor();
  await settingsPanel.locator('[data-testid=agent-backends-list]').getByText('OpenAI Codex (codex app-server)').waitFor();
  await settingsPanel.locator('[data-testid=mcp-guides]').getByText('Claude Code (Pro / Max subscription via MCP)').waitFor();
  await settingsPanel.getByLabel('API key').fill('sk-or-e2e-test-9999');
  await settingsPanel.getByRole('button', { name: 'Save Key' }).click();
  await settingsPanel.getByText('local_store (…9999)').waitFor();
  await settingsPanel.getByRole('button', { name: 'Remove' }).click();
  await settingsPanel.getByText('Removed local openrouter API key.').waitFor();

  // 2) Open the Embedded Agent Studio Drawer on Studio Home
  await page.goto(`${origin}/#/studio`);
  await page.locator('[data-testid=agent-studio-toggle]').click();
  const drawer = page.locator('[data-testid=agent-studio-drawer]');
  await drawer.waitFor();

  // 3) Launch Researcher session -> Approve Researcher Proposal
  await drawer.getByLabel('New ML goal').fill('Classify support tickets into billing and refund with Macro-F1');
  await drawer.getByRole('button', { name: 'Start Researcher Session' }).click();
  const propCard = drawer.locator('[data-testid=permission-card-proposal_approval]');
  await propCard.waitFor();
  await propCard.getByRole('button', { name: 'Approve' }).click();
  await drawer.locator('[data-testid=permission-card-proposal_approval][data-status=approved]').waitFor();

  // 4) Draft Coder Script -> Edit & Approve Script Diff
  await drawer.getByRole('button', { name: 'Draft Coder Script' }).click();
  const scriptCard = drawer.locator('[data-testid=permission-card-script_execution]');
  await scriptCard.waitFor();
  await scriptCard.getByRole('button', { name: 'Edit Script' }).click();
  await scriptCard.getByRole('button', { name: 'Save Edit & Approve' }).click();
  await drawer.locator('[data-testid=permission-card-script_execution][data-status=edited]').waitFor();

  // 5) Run Independent Auditor -> Verify zero-shared-history verdict card renders
  await drawer.getByRole('button', { name: 'Run Independent Auditor' }).click();
  const verdict = drawer.locator('[data-testid=auditor-verdict]');
  await verdict.waitFor();
  await verdict.getByText('Zero-shared-history session', { exact: false }).waitFor();

  assert.deepEqual(errors, []);
});
