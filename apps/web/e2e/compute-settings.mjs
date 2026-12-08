import assert from 'node:assert/strict';
import { once } from 'node:events';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { createServer as createHttpServer } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { chromium } from 'playwright-core';
import { controller, controllerPython, freePort, root, stop } from './support.mjs';

/** A real controller with a scripted host probe, and a real browser. */
async function start(t, { training = false, recheckSeconds = 0 } = {}) {
  const python = controllerPython();
  const port = await freePort();
  const origin = `http://127.0.0.1:${port}`;
  const folder = await mkdtemp(join(tmpdir(), 'modelforge-compute-browser-'));
  const control = join(folder, 'control');
  await mkdir(control);
  const host = codes => writeFile(join(control, 'host.json'), JSON.stringify({ codes }));
  await host([]);
  const env = {
    XDG_STATE_HOME: join(folder, 'state'), MODELFORGE_TEST_CONTROL: control, MODELFORGE_SFT_RUNTIME: '',
    MODELFORGE_TEST_TRAINING: training ? '1' : '0', MODELFORGE_TEST_RECHECK_SECONDS: String(recheckSeconds),
  };
  const app = ['--app-dir', join(root, 'tests'), 'compute_controller:create'];
  const worker = await controller(python, join(folder, 'data'), port, origin, { app, env });
  const browser = await chromium.launch();
  t.after(async () => {
    await browser.close();
    await stop(worker);
    await rm(folder, { recursive: true, force: true });
  });
  const errors = [];
  const context = await browser.newContext({ viewport: { width: 1200, height: 900 } });
  const open = async (path = '#/settings/compute') => {
    const page = await context.newPage();
    page.setDefaultTimeout(8000);
    page.on('pageerror', error => errors.push(error.message));
    await page.goto(`${origin}/${path}`);
    return page;
  };
  const probes = async () => (await readFile(join(control, 'probes.log'), 'utf8').catch(() => '')).split('\n').filter(Boolean).length;
  const gpus = (...devices) => writeFile(join(control, 'gpus.json'), JSON.stringify({ status: devices.length ? 'detected' : 'not_found', gpus: devices }));
  const gpuTest = script => writeFile(join(control, 'gputest.json'), JSON.stringify(script));
  const gpuTests = async () => (await readFile(join(control, 'gputests.log'), 'utf8').catch(() => '')).split('\n').filter(Boolean).length;
  return { origin, folder, host, open, errors, probes, worker, context, gpus, gpuTest, gpuTests };
}

test('Settings shows what can be done next, and rechecking follows a changed machine', async t => {
  const { open, host, folder, errors } = await start(t);
  const page = await open('#/data');
  // The sidebar leads to the page.
  await page.getByRole('link', { name: 'Compute & Storage' }).click();
  await page.getByRole('heading', { name: 'Compute & Storage' }).waitFor();
  assert.equal(await page.locator('[data-testid=training]').getAttribute('data-state'), 'runtime_missing');
  assert.match(await page.locator('[data-testid=cpu]').innerText(), /Available/);
  const next = page.locator('[data-testid=next-action]');
  assert.equal(await next.getAttribute('data-code'), 'install_runtime');
  assert.match(await next.locator('code').innerText(), /uv sync --locked/);
  assert.match(await next.innerText(), /app doesn’t run it/);

  // What was measured, what is only configured, and what no one has checked yet are labelled differently.
  const row = name => page.locator(`[data-check=${name}]`);
  assert.equal(await row('gpu_driver').getAttribute('data-evidence'), 'observed');
  assert.match(await row('gpu_driver').innerText(), /Checked on this machine just now/);
  assert.equal(await row('gpu_runtime').getAttribute('data-evidence'), 'not_checked');
  assert.match(await row('gpu_runtime').innerText(), /Checked when a run starts/);
  assert.equal(await page.locator('.compute-storage').getAttribute('data-status'), 'ok');

  // The machine changes. The page doesn't until the user rechecks, then it shows the new concrete step.
  await host(['driver_unavailable']);
  assert.equal(await page.locator('[data-testid=training]').getAttribute('data-state'), 'runtime_missing');
  await page.getByRole('button', { name: 'Recheck' }).click();
  await page.locator('[data-testid=training][data-state=hardware_unavailable]').waitFor();
  assert.equal(await next.getAttribute('data-code'), 'install_driver');
  assert.equal(await row('gpu_driver').getAttribute('data-status'), 'problem');
  assert.match(await page.getByRole('status').filter({ hasText: 'Rechecked' }).innerText(), /Rechecked/);
  // CPU runs stay usable whatever the hardware.
  assert.match(await page.locator('[data-testid=cpu]').innerText(), /Available/);

  await host(['unsupported_platform']);
  await page.getByRole('button', { name: 'Recheck' }).click();
  await page.locator('[data-testid=training][data-state=unsupported_platform]').waitFor();
  assert.equal(await row('build_tools').getAttribute('data-evidence'), 'not_checked');

  // Nothing about this machine's folders, or the probe's own text, reaches the page.
  const text = await page.locator('body').innerText();
  for (const secret of [folder, 'should-not-be-copied', '/private/', '/Users/', '/home/']) assert.ok(!text.includes(secret), secret);
  assert.deepEqual(errors, []);
});

test('rechecking too often is held back, says when to try again, and keeps the last result', async t => {
  const { open, host, probes, errors } = await start(t, { recheckSeconds: 4 });
  const page = await open();
  await page.locator('[data-testid=training][data-state=runtime_missing]').waitFor();
  assert.equal(await probes(), 1);
  const button = page.getByRole('button', { name: /^Recheck/ });

  await host(['driver_unavailable']);
  await button.click();
  await page.locator('[data-testid=training][data-state=hardware_unavailable]').waitFor();
  assert.equal(await probes(), 2);

  // Rechecking again right away is refused by the controller. That isn't shown as an error.
  await host([]);
  await button.click().catch(() => {});
  await page.getByRole('button', { name: /^Recheck in \d+s$/ }).waitFor();
  assert.equal(await page.getByRole('button', { name: /^Recheck in \d+s$/ }).isDisabled(), true);
  assert.match(await page.getByRole('status').filter({ hasText: 'newest result' }).innerText(), /Another recheck is possible in \d+ seconds?/);
  assert.equal(await page.getByRole('alert').count(), 0);
  assert.equal(await page.locator('[data-testid=training]').getAttribute('data-state'), 'hardware_unavailable');
  assert.equal(await probes(), 2);

  // When the wait ends, the button comes back and the recheck sees the changed machine.
  await page.getByRole('button', { name: 'Recheck', exact: true }).waitFor({ timeout: 8000 });
  await page.getByRole('button', { name: 'Recheck', exact: true }).click();
  await page.locator('[data-testid=training][data-state=runtime_missing]').waitFor();
  assert.equal(await probes(), 3);
  assert.deepEqual(errors.filter(message => !/429/.test(message)), []);
});

test('a configured runtime is shown as configured, not as working', async t => {
  const { open, errors } = await start(t, { training: true });
  const page = await open();
  await page.locator('[data-testid=training][data-state=configured]').waitFor();
  const runtime = page.locator('[data-check=runtime]');
  assert.equal(await runtime.getAttribute('data-evidence'), 'configured');
  assert.match(await runtime.innerText(), /not yet shown to work/);
  assert.equal(await page.locator('[data-check=gpu_runtime]').getAttribute('data-evidence'), 'not_checked');
  assert.equal(await page.locator('[data-testid=next-action]').getAttribute('data-code'), 'start_run');
  await page.locator('[data-testid=next-action]').getByRole('link', { name: 'Start a run' }).waitFor();
  assert.deepEqual(errors, []);
});

test('the start page points to Settings when training is unavailable', async t => {
  const { open } = await start(t);
  const page = await open('#/runs/new');
  await page.getByRole('link', { name: /what this machine can do/ }).click();
  await page.getByRole('heading', { name: 'Compute & Storage' }).waitFor();
});

test('a lost controller keeps the last result and says so', async t => {
  const { open, worker } = await start(t);
  const page = await open();
  await page.locator('[data-testid=training]').waitFor();
  await stop(worker);
  await page.getByRole('button', { name: 'Recheck' }).click();
  await page.getByRole('alert').filter({ hasText: 'Showing the last result' }).waitFor();
  assert.equal(await page.locator('[data-testid=training]').getAttribute('data-state'), 'runtime_missing');
});

test('another site can neither read the inventory nor start a probe', async t => {
  const { open, origin, probes, host } = await start(t);
  const page = await open();
  await page.locator('[data-testid=training]').waitFor();
  assert.equal(await probes(), 1);
  await host(['driver_unavailable']);

  // A page on another local port, as an attacker's page would be.
  const attacker = createHttpServer((request, response) => {
    response.setHeader('Content-Type', 'text/html');
    response.end('<!doctype html><title>other site</title>');
  });
  attacker.listen(0, '127.0.0.1');
  await once(attacker, 'listening');
  t.after(() => attacker.close());
  const other = await page.context().newPage();
  await other.goto(`http://127.0.0.1:${attacker.address().port}/`);
  const result = await other.evaluate(async target => {
    const attempts = {};
    for (const [name, options] of Object.entries({
      read: { method: 'GET' }, readNoCors: { method: 'GET', mode: 'no-cors' },
      recheck: { method: 'POST' }, recheckNoCors: { method: 'POST', mode: 'no-cors' },
    })) {
      const path = name.startsWith('recheck') ? '/api/compute/inventory/recheck' : '/api/compute/inventory';
      try {
        const response = await fetch(`${target}${path}`, options);
        // A no-cors response is opaque, so the page can't read the inventory from it.
        attempts[name] = { type: response.type, status: response.status, body: response.type === 'opaque' ? null : await response.text() };
      } catch (error) {
        attempts[name] = { error: error.name };
      }
    }
    return attempts;
  }, origin);
  for (const attempt of Object.values(result)) {
    assert.ok(!JSON.stringify(attempt).includes('training'), JSON.stringify(attempt));
    assert.ok(attempt.error || attempt.type === 'opaque' || attempt.status === 403, JSON.stringify(attempt));
  }
  // The cross-origin reads are refused by CORS or by the Origin check, and no recheck got through.
  assert.equal(await probes(), 1);
  assert.equal(await page.locator('[data-testid=training]').getAttribute('data-state'), 'runtime_missing');
});

const CARD = { name: 'NVIDIA GeForce RTX 4090', memory_mib: 24564 };

test('Recheck shows the detected GPU model and VRAM, and a configured runtime is not called verified', async t => {
  const { open, gpus, gpuTests, errors } = await start(t, { training: true });
  await gpus();
  const page = await open();
  await page.locator('[data-testid=training][data-state=configured]').waitFor();
  assert.equal(await page.locator('[data-testid=gpu]').getAttribute('data-detection'), 'not_found');
  assert.equal(await page.locator('[data-testid=gpu-list]').count(), 0);

  await gpus(CARD);
  await page.getByRole('button', { name: 'Recheck' }).click();
  await page.locator('[data-testid=gpu][data-detection=detected]').waitFor();
  const list = await page.locator('[data-testid=gpu-list]').innerText();
  assert.match(list, /NVIDIA GeForce RTX 4090/);
  assert.match(list, /24\.0 GiB VRAM/);

  // Two different badges: the runtime is Configured, and execution is Not verified.
  assert.equal(await page.locator('[data-check=runtime] .run-badge').innerText(), 'Configured');
  assert.equal(await page.locator('[data-check=gpu_runtime] .run-badge').innerText(), 'Not verified');
  // Detecting never ran a test, and nothing claims one.
  assert.equal(await gpuTests(), 0);
  assert.match(await page.locator('[data-testid=gpu-test-none]').innerText(), /No GPU test/);
  assert.deepEqual(errors, []);
});

test('Test GPU runs once per click, shows the result, time and scope, and never claims training works', async t => {
  const { open, gpus, gpuTest, gpuTests, errors } = await start(t, { training: true });
  await gpus(CARD);
  await gpuTest({ status: 'passed', name: CARD.name, delay: 0.6 });
  const page = await open();
  await page.locator('[data-testid=gpu][data-detection=detected]').waitFor();
  assert.equal(await gpuTests(), 0, 'Opening the page must not test the GPU');

  await page.getByRole('button', { name: 'Test GPU' }).click();
  // While it runs, nothing else can start another test.
  await page.getByRole('button', { name: 'Testing GPU…' }).waitFor();
  assert.equal(await page.getByRole('button', { name: 'Testing GPU…' }).isDisabled(), true);
  assert.equal(await page.getByRole('button', { name: /^Recheck/ }).isDisabled(), true);
  await page.locator('[data-testid=gpu-test][data-status=passed]').waitFor();
  assert.equal(await gpuTests(), 1);
  const result = await page.locator('[data-testid=gpu-test]').innerText();
  assert.match(result, /Passed/);
  assert.match(result, /NVIDIA GeForce RTX 4090/);
  assert.match(result, /took \d+(\.\d)? (ms|s)/);
  assert.match(result, /session/);
  assert.match(result, /doesn’t show|doesn't show/);
  // The execution check is still not verified: a tiny computation isn't training.
  assert.equal(await page.locator('[data-check=gpu_runtime] .run-badge').innerText(), 'Not verified');

  // Evidence is kept for this runtime and GPU: reloading shows the same result without another test.
  await page.reload();
  await page.locator('[data-testid=gpu-test][data-status=passed]').waitFor();
  assert.equal(await gpuTests(), 1);

  // A different GPU after a recheck is a different scope, so the old result isn't shown.
  await gpus({ name: 'NVIDIA Other', memory_mib: 8192 });
  await page.getByRole('button', { name: 'Recheck' }).click();
  await page.locator('[data-testid=gpu-test-none]').waitFor();
  assert.deepEqual(errors, []);
});

test('failed, busy and missing-runtime GPU tests each say what happened', async t => {
  const { open, gpus, gpuTest, gpuTests } = await start(t, { training: true });
  await gpus(CARD);
  const page = await open();
  await page.locator('[data-testid=gpu][data-detection=detected]').waitFor();
  const cases = [
    ['cuda_unavailable', /Failed/, /CUDA isn.t available/],
    ['torch_missing', /Failed/, /couldn.t import torch/],
    ['timed_out', /Timed out/, /stopped/],
    ['gpu_busy', /GPU busy, not run/, /holds the GPU lock[\s\S]*nothing was interrupted/],
    ['runtime_missing', /not run/, /No training runtime/],
  ];
  let count = 0;
  for (const [status, badge, message] of cases) {
    await gpuTest({ status, name: null });
    await page.getByRole('button', { name: 'Test GPU' }).click();
    await page.locator(`[data-testid=gpu-test][data-status=${status}]`).waitFor();
    const text = await page.locator('[data-testid=gpu-test]').innerText();
    assert.match(text, badge, status);
    assert.match(text, message, status);
    assert.equal(await gpuTests(), ++count);
  }
});

test('Test GPU is unavailable without a configured runtime', async t => {
  const { open, gpus, gpuTests } = await start(t);
  await gpus(CARD);
  const page = await open();
  await page.locator('[data-testid=gpu][data-detection=detected]').waitFor();
  assert.equal(await page.getByRole('button', { name: 'Test GPU' }).isDisabled(), true);
  assert.match(await page.locator('[data-testid=gpu]').innerText(), /Needs a configured training runtime/);
  assert.equal(await gpuTests(), 0);
});

test('another site cannot start a GPU test', async t => {
  const { open, origin, gpus, gpuTest, gpuTests } = await start(t, { training: true });
  await gpus(CARD);
  await gpuTest({ status: 'passed', name: CARD.name });
  const page = await open();
  await page.locator('[data-testid=gpu][data-detection=detected]').waitFor();
  const attacker = createHttpServer((request, response) => {
    response.setHeader('Content-Type', 'text/html');
    response.end('<!doctype html><title>other site</title>');
  });
  attacker.listen(0, '127.0.0.1');
  await once(attacker, 'listening');
  t.after(() => attacker.close());
  const other = await page.context().newPage();
  await other.goto(`http://127.0.0.1:${attacker.address().port}/`);
  const result = await other.evaluate(async target => {
    const attempts = {};
    for (const [name, options] of Object.entries({ cors: { method: 'POST' }, noCors: { method: 'POST', mode: 'no-cors' } })) {
      try {
        const response = await fetch(`${target}/api/compute/gpu-test`, options);
        attempts[name] = { type: response.type, status: response.status };
      } catch (error) {
        attempts[name] = { error: error.name };
      }
    }
    return attempts;
  }, origin);
  for (const attempt of Object.values(result)) {
    assert.ok(attempt.error || attempt.status === 403 || attempt.type === 'opaque', JSON.stringify(attempt));
  }
  assert.equal(await gpuTests(), 0, 'The GPU test must not run for another site');
});
