import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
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
  const server = await controller(controllerPython(), folder, port, origin, { env: { MODELFORGE_SFT_RUNTIME: '' } });
  t.after(async () => { await stop(server); await rm(folder, { recursive: true, force: true }); });
  const browser = await chromium.launch();
  t.after(() => browser.close());
  const page = await browser.newPage();
  const target = `${origin}/#/settings/compute`;
  const url = `${origin}${route}`;
  const absent = page.waitForResponse(r => r.url() === url);
  await page.goto(target);
  assert.equal((await absent).status(), 404);
  assert.equal(await page.getByRole('button', { name: 'Apply install' }).count(), 0);

  await stop(server);
  const enabled = await controller(controllerPython(), folder, port, origin, {
    app: ['--app-dir', join(root, 'tests'), 'runtime_apply_controller:create'],
    env: { MODELFORGE_SFT_RUNTIME: '' },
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
  const activate = page.getByRole('button', { name: 'Activate runtime' });
  await activate.waitFor();
  assert(await activate.isDisabled());
  assert.deepEqual(writes, [{ path: `${route}/install`, body: consent }]);
  await page.getByRole('checkbox', { name: /I agree to activate/ }).check();
  await activate.click();
  await page.getByText('Restart the controller to use the activated runtime.').waitFor();
  assert.deepEqual(writes, [{ path: `${route}/install`, body: consent }, { path: `${route}/activate`, body: consent }]);
  const status = await (await fetch(`${url}/${confirmation_id}`)).json();
  assert.equal(status.install, 'succeeded');
  assert.equal(status.activation, 'active');
  assert.equal(status.gpu_verification, 'not_verified');
  await page.getByRole('region', { name: /Apply locked runtime/ }).getByText('Not verified', { exact: true }).waitFor();
});
