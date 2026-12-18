import assert from 'node:assert/strict';
import { execFileSync, spawn } from 'node:child_process';
import { setTimeout as delay } from 'node:timers/promises';
import { lstat, mkdtemp, readlink, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { chromium } from 'playwright-core';
import { controller, controllerPython, freePort, root, stop } from './support.mjs';

const route = '/api/compute/runtime-apply';
test('Apply stays hidden by default and needs separate install and activation consent', { timeout: 60000 }, async t => {
  const port = await freePort();
  const origin = `http://127.0.0.1:${port}`;
  const folder = await mkdtemp(join(tmpdir(), 'mf-apply-browser-'));
  const server = await controller(controllerPython(), folder, port, origin, { env: { MODELFORGE_SFT_RUNTIME: '', MODELFORGE_RUNTIME_APPLY_CONFIG: '', MODELFORGE_RUNTIME_DESCRIPTOR_SHA256: '' } });
  t.after(async () => { await stop(server); await rm(folder, { recursive: true, force: true }); });
  const browser = await chromium.launch();
  t.after(() => browser.close());
  const page = await browser.newPage();
  const target = `${origin}/#/settings/compute`;
  const url = `${origin}${route}`;
  const absent = page.waitForResponse(r => r.url() === url + '/recovery');
  await page.goto(target);
  assert.equal((await absent).status(), 404);
  assert.equal(await page.getByRole('button', { name: 'Apply install' }).count(), 0);

  await stop(server);
  const enabled = await controller(controllerPython(), folder, port, origin, {
    app: ['--app-dir', join(root, 'tests'), 'runtime_apply_controller:create'],
    env: { MODELFORGE_SFT_RUNTIME: '', MODELFORGE_TEST_APPLY_PENDING: '1' },
  });
  t.after(() => stop(enabled));
  const writes = [];
  page.on('request', request => {
    if (request.method() === 'POST' && request.url().startsWith(url + '/')) {
      writes.push({ path: new URL(request.url()).pathname, body: request.postDataJSON() });
    }
  });
  const offered = page.waitForResponse(r => r.url() === url && r.ok());
  await page.reload();
  const { confirmation_id, plan_digest, bundle_digest, descriptor_sha256 } = await (await offered).json();
  const consent = { confirmation_id, plan_digest, bundle_digest, descriptor_sha256, confirmed: true };
  const install = page.getByRole('button', { name: 'Apply install' });
  await install.waitFor();
  assert(await install.isDisabled());
  assert.equal(writes.length, 0);
  await page.getByRole('checkbox', { name: 'I agree to install this locked runtime.' }).check();
  await install.click();
  await page.getByRole('alert').getByText('The install was refused before it started.', { exact: false }).waitFor();
  const recovered = page.waitForResponse(r => r.url() === url + '/recovery' && r.ok());
  await page.reload();
  const pending = await (await recovered).json();
  assert.equal(pending.status.install, 'pending');
  assert.equal(pending.proposal.confirmation_id, confirmation_id);
  assert.equal(writes.length, 1); // Reload did not launch or activate anything.
  const retry = page.getByRole('button', { name: 'Retry install' });
  await retry.waitFor();
  await retry.click();
  const activate = page.getByRole('button', { name: 'Activate runtime' });
  await activate.waitFor();
  assert(await activate.isDisabled());
  const installWrite = { path: route + '/install', body: { ...consent, operation: 'install' } };
  assert.deepEqual(writes, [installWrite, installWrite]);
  await page.getByRole('checkbox', { name: /I agree to activate/ }).check();
  await activate.click();
  await page.getByText('Restart the controller to use the activated runtime.').waitFor();
  assert.deepEqual(writes, [installWrite, installWrite, { path: route + '/activate', body: { ...consent, operation: 'activate' } }]);
  const status = await (await fetch(`${url}/${confirmation_id}`)).json();
  assert.equal(status.install, 'succeeded');
  assert.equal(status.activation, 'active');
  assert.equal(status.gpu_verification, 'not_verified');
  await page.getByRole('region', { name: /Apply locked runtime/ }).getByText('Not verified', { exact: true }).waitFor();
});

test('normal launcher recovers running and installed jobs across Settings reloads, then pins after consent and restart', {
  timeout: 65000, skip: process.platform !== 'linux' || process.arch !== 'x64',
}, async t => {
  const python = controllerPython();
  const port = await freePort();
  const origin = `http://127.0.0.1:${port}`;
  const folder = await mkdtemp(join(tmpdir(), 'mf-apply-normal-browser-'));
  const data = join(folder, 'data');
  let server;
  let browser;
  t.after(async () => {
    await browser?.close();
    await stop(server);
    await rm(folder, { recursive: true, force: true });
  });
  const config = JSON.parse(execFileSync(python, [join(root, 'tests/runtime_apply_launch_fixture.py'), folder, '--pause-install'], {
    cwd: root, encoding: 'utf8',
  }));
  async function start() {
    server = spawn(python, ['-m', 'modelforge', 'start', '--port', String(port), '--data-dir', data], {
      cwd: root,
      env: { ...process.env, ...config, MODELFORGE_WEB_DIST: join(root, 'apps/web/dist'), MODELFORGE_SFT_RUNTIME: '' },
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    let log = '';
    server.stdout.on('data', chunk => { log += chunk; });
    server.stderr.on('data', chunk => { log += chunk; });
    const deadline = Date.now() + 15000;
    while (server.exitCode === null && Date.now() < deadline) {
      const healthy = await fetch(`${origin}/api/health`, { signal: AbortSignal.timeout(500) }).catch(() => null);
      if (healthy?.ok) return;
      await delay(75);
    }
    throw new Error(`Normal launcher failed to start: ${log}`);
  }
  const options = async () => (await fetch(`${origin}/api/training/options`)).json();
  await start();
  assert.deepEqual((await options()).recipes, []);
  browser = await chromium.launch();
  const page = await browser.newPage();
  const writes = [];
  page.on('request', request => {
    if (request.method() === 'POST' && request.url().includes(route + '/')) writes.push(request.postDataJSON());
  });
  const panel = page.getByRole('region', { name: /Apply locked runtime/ });
  function reopen() {
    return page.waitForResponse(response => response.url() === origin + route + '/recovery' && response.ok())
      .then(response => response.json());
  }
  const activationPath = join(data, 'runtime-apply/active');
  const proposed = page.waitForResponse(response => response.url() === `${origin}${route}` && response.ok());
  await page.goto(`${origin}/#/settings/compute`);
  const { confirmation_id } = await (await proposed).json();
  await page.getByText('fixture-linux-release', { exact: true }).waitFor();
  await assert.rejects(lstat(activationPath), { code: 'ENOENT' });
  await page.getByRole('checkbox', { name: /I agree to install/ }).check();
  await page.getByRole('button', { name: 'Apply install' }).click();
  await panel.getByText('running', { exact: true }).waitFor();
  const resuming = reopen();
  await page.reload();
  const running = await resuming;
  assert.deepEqual([running.proposal.confirmation_id, running.status.install], [confirmation_id, 'running']);
  await panel.getByText('running', { exact: true }).waitFor();
  assert.deepEqual(writes.map(item => [item.operation, item.confirmation_id]), [['install', confirmation_id]]);
  assert.equal(await page.getByRole('button', { name: 'Activate runtime' }).count(), 0);
  await assert.rejects(lstat(activationPath), { code: 'ENOENT' });
  await writeFile(join(folder, 'finish-install'), '');
  const activate = page.getByRole('button', { name: 'Activate runtime' });
  const acceptActivation = page.getByRole('checkbox', { name: /I agree to activate/ });
  await activate.waitFor();
  await acceptActivation.check();
  // This checkbox was only local UI state, never a durable or automatic activation.
  const reopened = reopen();
  await page.reload();
  const installed = await reopened;
  assert.deepEqual([installed.proposal.confirmation_id, installed.status.install, installed.status.activation],
    [confirmation_id, 'succeeded', 'not_started']);
  await activate.waitFor();
  assert(await activate.isDisabled());
  assert.equal(await acceptActivation.isChecked(), false);
  assert.equal(writes.length, 1);
  await assert.rejects(lstat(activationPath), { code: 'ENOENT' });
  await acceptActivation.check();
  await activate.click();
  await page.getByText('Restart the controller to use the activated runtime.').waitFor();
  assert.deepEqual(writes.map(item => [item.operation, item.confirmation_id]), [
    ['install', confirmation_id], ['activate', confirmation_id],
  ]);
  assert.equal(await readlink(activationPath), 'runtimes/fixture-linux-release');
  // Same process still has no local training recipe. Restart must read the approved installed release, not the mutable symlink.
  assert.deepEqual((await options()).recipes, []);
  await stop(server);
  await start();
  assert((await options()).recipes.some(recipe => recipe.recipe_id === 'llama-3.2-1b-instruct-qlora'));
  const status = await (await fetch(`${origin}${route}/${confirmation_id}`)).json();
  assert.deepEqual([status.install, status.activation, status.gpu_verification], ['succeeded', 'active', 'not_verified']);
});
