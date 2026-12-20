import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { once } from 'node:events';
import { chmod, mkdir, mkdtemp, readFile, realpath, rm, writeFile } from 'node:fs/promises';
import { createServer as createHttpServer } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { chromium } from 'playwright-core';
import { controller, controllerPython, freePort, root, stop } from './support.mjs';

/** A real controller with a scripted host probe, and a real browser. */
async function start(t, { training = false, recheckSeconds = 0, enrollment = false } = {}) {
  const python = controllerPython();
  const port = await freePort();
  const origin = `http://127.0.0.1:${port}`;
  const folder = await realpath(await mkdtemp(join(tmpdir(), 'modelforge-compute-browser-')));
  const control = join(folder, 'control');
  await mkdir(control);
  const host = codes => writeFile(join(control, 'host.json'), JSON.stringify({ codes }));
  await host([]);
  const env = {
    XDG_STATE_HOME: join(folder, 'state'), MODELFORGE_TEST_CONTROL: control, MODELFORGE_SFT_RUNTIME: '',
    MODELFORGE_TEST_TRAINING: training ? '1' : '0', MODELFORGE_TEST_RECHECK_SECONDS: String(recheckSeconds),
    // A fixed amount of free space, so the real disk can't decide the install preview's outcome.
    MODELFORGE_TEST_FREE_GIB: '100', MODELFORGE_SSH_ENROLLMENT: '',
  };
  const hostKey = Buffer.concat([Buffer.from('0000000b7373682d6564323535313900000020', 'hex'), Buffer.alloc(32, 7)]);
  const fingerprint = `SHA256:${createHash('sha256').update(hostKey).digest('base64').replace(/=$/, '')}`;
  if (enrollment) {
    const identity = join(control, 'private-identity');
    const knownHosts = join(control, 'trusted-known-hosts');
    await writeFile(identity, 'fake-private-identity', { mode: 0o600 });
    await writeFile(knownHosts, `worker.example ssh-ed25519 ${hostKey.toString('base64')}\n`);
    env.MODELFORGE_SSH_ENROLLMENT = JSON.stringify({ 'Browser-Worker': {
      host: 'worker.example', user: 'test-operator', identity_file: identity, known_hosts: knownHosts,
    } });
  }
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
  // What the install preview finds in the runtime folder. Nothing real is read, and nothing is ever installed.
  const facts = value => writeFile(join(control, 'facts.json'), JSON.stringify(value));
  const plans = async () => (await readFile(join(control, 'plans.log'), 'utf8').catch(() => '')).split('\n').filter(Boolean).length;
  // What a saved worker's Test connection ends as. The fake never reads a profile or contacts a host.
  const recheck = script => writeFile(join(control, 'recheck.json'), JSON.stringify(script));
  const rechecks = async () => (await readFile(join(control, 'rechecks.log'), 'utf8').catch(() => '')).split('\n').filter(Boolean).length;
  const enrollments = async () => (await readFile(join(control, 'enrollments.log'), 'utf8').catch(() => ''))
    .split('\n').filter(Boolean).map(line => JSON.parse(line));
  return { origin, folder, host, open, errors, probes, worker, context, gpus, gpuTest, gpuTests, facts, plans, recheck, rechecks, fingerprint, enrollments };
}

test('SSH enrollment requires explicit fingerprint confirmation and refreshes saved workers after verification', async t => {
  const { open, fingerprint, enrollments, errors, folder } = await start(t, { enrollment: true });
  const page = await open();
  const posts = [];
  page.on('request', request => {
    if (request.method() === 'POST' && request.url().endsWith('/ssh-workers/enrollment')) posts.push(request.postDataJSON());
  });
  const form = page.locator('.compute-enrollment');
  const worker = form.getByLabel('Worker ID');
  const pin = form.getByLabel('SSH host fingerprint');
  const confirm = form.getByRole('checkbox', { name: /independently verified/ });
  const submit = form.getByRole('button', { name: 'Verify and enroll' });
  await worker.selectOption('Browser-Worker');
  assert.equal(await submit.isDisabled(), true);
  await pin.fill(fingerprint);
  assert.equal(await submit.isDisabled(), true);
  assert.deepEqual(posts, []);
  assert.deepEqual(await enrollments(), []);

  // Editing a confirmed fingerprint requires another confirmation before the controller can compare it.
  await confirm.check();
  await pin.fill(`SHA256:${'a'.repeat(43)}`);
  assert.equal(await confirm.isChecked(), false);
  assert.equal(await submit.isDisabled(), true);
  await confirm.check();
  await submit.click();
  await form.getByRole('alert').filter({ hasText: 'No connection was made' }).waitFor();
  assert.deepEqual(await enrollments(), []);
  assert.equal(await confirm.isChecked(), false);

  await pin.fill(fingerprint);
  await confirm.check();
  await submit.click();
  await form.getByRole('status').filter({ hasText: 'SSH worker verified and saved' }).waitFor();
  await page.locator('[data-worker="Browser-Worker"]').waitFor();
  assert.deepEqual(await enrollments(), [{ version: 1, operation: 'handshake', host_id: 'Browser-Worker' }]);
  assert.equal(posts.length, 2);
  assert.deepEqual(Object.keys(posts[1]).sort(), ['confirmation_token', 'confirmed', 'fingerprint', 'worker_id']);
  assert.equal(posts[1].confirmed, true);
  assert.notEqual(posts[0].confirmation_token, posts[1].confirmation_token);
  assert.equal(await pin.inputValue(), '');
  const text = await page.locator('body').innerText();
  for (const secret of [folder, 'worker.example', 'test-operator', fingerprint]) assert.ok(!text.includes(secret), secret);
  assert.deepEqual(errors, []);
});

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

const step = (page, id) => page.locator(`[data-step=${id}]`);

test('the install preview shows what is missing, its size and scope, and only reads', async t => {
  const { open, folder, errors, plans } = await start(t);
  const page = await open();
  // Every request the page makes is recorded from here on, including the ones after the first load.
  const writes = [];
  page.on('request', request => {
    if (request.url().includes('/api/') && request.method() !== 'GET') writes.push(`${request.method()} ${new URL(request.url()).pathname}`);
  });
  await page.reload();
  const plan = page.locator('[data-testid=install-plan]');
  await plan.waitFor();
  assert.equal(await plan.getAttribute('data-outcome'), 'app_steps_pending');
  assert.match(await page.locator('[data-testid=plan-readonly]').innerText(), /Read-only[\s\S]*installs nothing, downloads nothing and runs no command/);

  // Already present, missing, and not checked are told apart, and the OS steps are the user's own.
  for (const id of ['platform', 'nvidia_driver', 'build_tools', 'uv', 'runtime_files', 'storage']) {
    assert.equal(await step(page, id).getAttribute('data-state'), 'present', id);
    assert.equal(await step(page, id).getAttribute('data-owner'), 'user', id);
  }
  assert.match(await step(page, 'uv').innerText(), /Already present/);
  for (const id of ['managed_python', 'runtime_env']) {
    assert.equal(await step(page, id).getAttribute('data-state'), 'missing', id);
    assert.equal(await step(page, id).getAttribute('data-owner'), 'app', id);
    assert.match(await step(page, id).innerText(), /App-managed|Missing/);
  }
  assert.equal(await step(page, 'download_cache').getAttribute('data-state'), 'unknown');
  assert.match(await step(page, 'download_cache').innerText(), /Not checked/);

  // The size is a labeled lockfile estimate that says what it leaves out, and what can't be known says unknown.
  assert.equal(await page.locator('[data-testid=plan-download]').innerText(), 'Lockfile package estimate: about 5.0 GiB');
  assert.match(await plan.innerText(), /leaves out Python, anything built from source, base models and uv.s cache/);
  assert.doesNotMatch(await plan.innerText(), /Up to 5|ceiling/);
  assert.match(await step(page, 'managed_python').locator('[data-testid=step-download]').innerText(), /Unknown/);
  assert.match(await step(page, 'download_cache').locator('[data-testid=step-download]').innerText(), /Unknown/);

  // The exact scope: one folder the app owns, and what is shared or left alone.
  assert.equal(await page.locator('[data-testid=plan-writes] code').allInnerTexts().then(items => items.join()), 'runtimes/unsloth/.venv');
  const scope = await page.locator('[data-testid=plan-scope]').innerText();
  assert.match(scope, /Shared, owned by uv: uv.s own managed Python folder/);
  assert.match(scope, /Not touched: Your ModelForge data folder/);
  assert.match(scope, /Not touched: System packages, the NVIDIA driver/);

  // The user runs the install. The page offers no way to apply it, and it made no write.
  assert.match(await plan.locator('pre code').innerText(), /uv sync --locked/);
  assert.match(await plan.innerText(), /The app doesn.t run this command/);
  assert.equal(await plan.getByRole('button').count(), 0);
  assert.equal(await page.getByRole('button', { name: /apply|install/i }).count(), 0);
  assert.deepEqual(writes, []);

  const text = await page.locator('body').innerText();
  for (const secret of [folder, '/private/', '/Users/', '/home/']) assert.ok(!text.includes(secret), secret);
  assert.ok(await plans() >= 1);
  assert.deepEqual(errors, []);
});

test('an environment that exists is found but not verified, and a different Python is blocked, never repaired', async t => {
  const { open, facts, errors } = await start(t);
  await facts({ env_python_present: true, env_python_version: '3.12.8', package_estimate: 5 * 2 ** 30 });
  const page = await open();
  const plan = page.locator('[data-testid=install-plan]');
  await plan.waitFor();
  assert.equal(await plan.getAttribute('data-outcome'), 'environment_unverified');
  assert.match(await plan.innerText(), /Found, not verified/);
  assert.equal(await step(page, 'managed_python').getAttribute('data-state'), 'unknown');
  assert.equal(await step(page, 'runtime_env').getAttribute('data-state'), 'unknown');
  assert.match(await step(page, 'runtime_env').innerText(), /weren.t compared with the lock[\s\S]*isn.t verified/);
  assert.doesNotMatch(await step(page, 'runtime_env').innerText(), /Already present/);
  assert.doesNotMatch(await step(page, 'managed_python').innerText(), /Already present|Download: None/);
  assert.doesNotMatch(await plan.innerText(), /Nothing to install|up to date/i);
  assert.equal(await page.locator('[data-testid=plan-download]').innerText(), 'Unknown');
  assert.equal(await plan.locator('pre').count(), 0);

  await facts({ env_python_present: true, env_python_version: '3.11.9' });
  await page.getByRole('button', { name: 'Recheck', exact: true }).click();
  await page.locator('[data-testid=install-plan][data-outcome=user_action_needed]').waitFor();
  assert.equal(await step(page, 'managed_python').getAttribute('data-state'), 'blocked');
  assert.equal(await step(page, 'runtime_env').getAttribute('data-state'), 'blocked');
  assert.match(await step(page, 'managed_python').innerText(), /Python 3\.11\.9[\s\S]*never deletes or recreates/);
  assert.equal(await page.locator('[data-testid=plan-download]').innerText(), 'Unknown');
  assert.equal(await plan.getByRole('button').count(), 0);
  assert.deepEqual(errors, []);
});

test('OS steps that need the user are separate from the app’s own, and an unsupported platform installs nothing', async t => {
  const { open, host, facts, errors } = await start(t);
  await host(['compiler_missing']);
  await facts({ uv_found: false });
  const page = await open();
  const plan = page.locator('[data-testid=install-plan]');
  await plan.waitFor();
  assert.equal(await plan.getAttribute('data-outcome'), 'user_action_needed');
  assert.equal(await step(page, 'build_tools').getAttribute('data-state'), 'missing');
  assert.match(await step(page, 'build_tools').innerText(), /Needs you/);
  assert.match(await step(page, 'build_tools').locator('code').innerText(), /sudo apt-get install -y build-essential/);
  assert.equal(await step(page, 'uv').getAttribute('data-state'), 'missing');
  assert.match(await step(page, 'uv').innerText(), /docs\.astral\.sh[\s\S]*ModelForge doesn.t install it/);
  assert.match(await page.locator('[data-testid=plan-headline]').innerText(), /2 steps need you: .*C compiler.*uv/);
  // The app's steps are still described, so the user sees the whole plan. They say what they need first.
  assert.equal(await step(page, 'runtime_env').getAttribute('data-state'), 'missing');
  assert.match(await step(page, 'runtime_env').innerText(), /Needs: platform, uv, runtime_files, storage/);
  assert.match(await plan.innerText(), /The app doesn.t run this command/);

  await host(['driver_unavailable']);
  await facts({ uv_found: true });
  await page.getByRole('button', { name: 'Recheck', exact: true }).click();
  await page.locator('[data-step=nvidia_driver][data-state=missing]').waitFor();
  assert.match(await step(page, 'nvidia_driver').innerText(), /Needs you/);
  assert.match(await step(page, 'nvidia_driver').innerText(), /This can block training[\s\S]*doesn.t necessarily block every package install/);

  await host(['unsupported_platform']);
  await page.getByRole('button', { name: 'Recheck', exact: true }).click();
  await page.locator('[data-testid=install-plan][data-outcome=unsupported]').waitFor();
  assert.equal(await step(page, 'platform').getAttribute('data-state'), 'blocked');
  for (const id of ['managed_python', 'runtime_env']) assert.equal(await step(page, id).getAttribute('data-state'), 'blocked', id);
  assert.equal(await page.locator('[data-testid=plan-download]').innerText(), 'None');
  assert.equal(await plan.locator('pre').count(), 0);
  assert.equal(await plan.getByRole('button').count(), 0);
  assert.deepEqual(errors, []);
});

test('a failed preview refresh shows the failure and clears the older plan instead of leaving it as if current', async t => {
  const { open, facts } = await start(t);
  const page = await open();
  const plan = page.locator('[data-testid=install-plan]');
  await plan.waitFor();
  await facts({ fail: true });
  await page.getByRole('button', { name: 'Recheck', exact: true }).click();
  await page.locator('[data-testid=install-plan-error]').waitFor();
  assert.equal(await plan.count(), 0);
  assert.equal(await page.locator('[data-step]').count(), 0);
  // The inventory itself is still shown, since only the preview failed.
  assert.ok(await page.locator('[data-testid=training]').count() > 0);
  // Fixing the cause and rechecking brings a fresh plan back.
  await facts({});
  await page.getByRole('button', { name: 'Recheck', exact: true }).click();
  await plan.waitFor();
  assert.equal(await page.locator('[data-testid=install-plan-error]').count(), 0);
});

test('no other site or script can apply a plan, because the controller has no such route', async t => {
  const { open, origin } = await start(t);
  const page = await open();
  await page.locator('[data-testid=install-plan]').waitFor();
  const schema = await (await page.request.get(`${origin}/openapi.json`)).json();
  const paths = Object.entries(schema.paths).filter(([path]) => /install|apply/i.test(path));
  assert.deepEqual(paths.map(([path, methods]) => [path, Object.keys(methods)]), [['/api/compute/install-plan', ['get']]]);
  // A write to the preview's route, or a guessed apply route, is refused or doesn't exist. Nothing is created.
  for (const [method, path] of [['post', '/api/compute/install-plan'], ['post', '/api/compute/install'], ['put', '/api/compute/install-plan']]) {
    const response = await page.request.fetch(`${origin}${path}`, { method, data: { command: 'touch /tmp/should-not-exist' } });
    assert.ok([403, 404, 405].includes(response.status()), `${method} ${path} gave ${response.status()}`);
  }
});

/** Scratch profiles only. They live in the test's own data folder, and no host named in them is ever contacted. */
async function profiles(folder, entries) {
  const store = join(folder, 'data', 'ssh-workers');
  await mkdir(store, { recursive: true, mode: 0o700 });
  await chmod(join(folder, 'data'), 0o700);
  await chmod(store, 0o700);
  for (const [name, content] of Object.entries(entries)) {
    const path = join(store, name);
    await writeFile(path, typeof content === 'string' ? content : JSON.stringify(content), { mode: 0o600 });
    await chmod(path, 0o600);
  }
  return store;
}

const scratchKey = 'AAAAC3NzaC1lZDI1NTE5AAAAIAABAgMEBQYHCAkKCwwNDg8QERITFBUWFxgZGhscHR4f';
const scratchProfile = (id, overrides = {}) => ({
  schema_version: 1, host_id: id, host: 'scratch-host.invalid', port: 2222, user: 'scratch-user',
  host_key_pin: `[scratch-host.invalid]:2222 ssh-ed25519 ${scratchKey}\n`, identity_file: '/scratch/private-key', timeout: 5,
  protocol_version: 1, agent_version: '1.2.3', capabilities: ['probe', 'request_stop'], ...overrides,
});

const PRIVATE = ['scratch-host.invalid', 'scratch-user', scratchKey, '/scratch/private-key', '2222'];
const savedState = state => `[data-testid=saved-workers][data-state=${state}]`;

test('Saved SSH workers: nothing saved says so, and the panel offers no actions', async t => {
  const { open, errors } = await start(t);
  const page = await open();
  await page.locator(savedState('empty')).waitFor();
  assert.match(await page.locator('[data-testid=saved-workers-summary]').innerText(), /No SSH workers are saved/);
  assert.match(await page.locator('[data-testid=saved-workers-notice]').innerText(), /Nothing here connects/);
  assert.equal(await page.locator('[data-testid=saved-workers]').locator('button, a, input, select').count(), 0);
  assert.deepEqual(errors, []);
});

test('Saved SSH workers: a listed worker shows only public facts, and loading connects to nothing', async t => {
  const { open, folder, errors, context, rechecks } = await start(t);
  await profiles(folder, { 'scratch-a.json': scratchProfile('scratch-a'), 'scratch-b.json': scratchProfile('scratch-b', { agent_version: '2.0.0' }) });
  const requests = [];
  context.on('request', request => requests.push(`${request.method()} ${new URL(request.url()).pathname}`));
  const page = await open();
  await page.locator(savedState('listed')).waitFor();
  assert.match(await page.locator('[data-testid=saved-workers-summary]').innerText(), /2 saved SSH workers/);
  const row = page.locator('[data-worker=scratch-a]');
  assert.match(await row.innerText(), /Saved, not connected/);
  assert.match(await row.innerText(), /agent 1\.2\.3/);
  assert.match(await row.innerText(), /Check an attempt, Ask an attempt to stop/);
  assert.match(await page.locator('[data-worker=scratch-b]').innerText(), /agent 2\.0\.0/);
  // The only controls are one Test connection button per worker, and nothing has been clicked.
  const controls = page.locator('[data-testid=saved-workers]').locator('button, a, input, select');
  assert.equal(await controls.count(), 2);
  assert.deepEqual(await controls.allInnerTexts(), ['Test connection', 'Test connection']);
  assert.match(await page.locator('[data-testid=saved-workers-test-note]').innerText(), /starts no training and does not change the saved profile/);
  const text = await page.locator('body').innerText();
  for (const secret of [...PRIVATE, folder]) assert.ok(!text.includes(secret), secret);
  assert.ok(!/scratch-host|scratch-pin|private-key/.test(await page.content()));
  // The page asked for the list with a GET, and loading connected to nothing: no write went to any worker route.
  const listed = requests.filter(line => line.includes('/api/compute/ssh-workers'));
  assert.deepEqual(listed.sort(), ['GET /api/compute/ssh-workers', 'GET /api/compute/ssh-workers/enrollment']);
  assert.equal(await rechecks(), 0);
  assert.deepEqual(errors, []);
});

test('Saved SSH workers: invalid entries are counted and never shown', async t => {
  const { open, folder, errors } = await start(t);
  await profiles(folder, {
    'good.json': scratchProfile('good'),
    'broken.json': '{not json',
    'wrong-name.json': scratchProfile('someone-else'),
    'extra-field.json': scratchProfile('extra-field', { password: 'scratch-secret' }),
  });
  const page = await open();
  await page.locator(savedState('listed')).waitFor();
  assert.match(await page.locator('[data-testid=saved-workers-summary]').innerText(), /1 saved SSH worker\./);
  assert.match(await page.locator('[data-testid=saved-workers-invalid]').innerText(), /3 saved entries are not a valid worker profile and are ignored/);
  assert.equal(await page.locator('[data-testid=saved-workers-list] li').count(), 1);
  const text = await page.locator('body').innerText();
  for (const hidden of ['broken', 'wrong-name', 'extra-field', 'someone-else', 'scratch-secret', ...PRIVATE]) assert.ok(!text.includes(hidden), hidden);
  assert.deepEqual(errors, []);
});

test('Saved SSH workers: only invalid entries still reads as listed, with no workers', async t => {
  const { open, folder } = await start(t);
  await profiles(folder, { 'broken.json': '[]' });
  const page = await open();
  await page.locator(savedState('listed')).waitFor();
  assert.match(await page.locator('[data-testid=saved-workers-summary]').innerText(), /none is a valid worker profile/);
  assert.match(await page.locator('[data-testid=saved-workers-invalid]').innerText(), /1 saved entry is not a valid worker profile and is ignored/);
  assert.equal(await page.locator('[data-testid=saved-workers-list]').count(), 0);
});

test('Saved SSH workers: a folder with too many entries says the list may be incomplete', async t => {
  const { open, folder } = await start(t);
  const entries = {};
  for (let index = 0; index < 70; index += 1) {
    const id = `w${String(index).padStart(2, '0')}`;
    entries[`${id}.json`] = scratchProfile(id);
  }
  await profiles(folder, entries);
  const page = await open();
  await page.locator(savedState('listed')).waitFor();
  assert.match(await page.locator('[data-testid=saved-workers-truncated]').innerText(), /may be incomplete/);
  assert.equal(await page.locator('[data-testid=saved-workers-list] li').count(), 64);
});

test('Saved SSH workers: an unsafe folder is unavailable, and the rest of the page still works', async t => {
  const { open, folder, errors } = await start(t);
  const store = await profiles(folder, { 'good.json': scratchProfile('good') });
  await chmod(store, 0o755);
  const page = await open();
  await page.locator(savedState('unavailable')).waitFor();
  assert.match(await page.locator('[data-testid=saved-workers-summary]').innerText(), /could not be read safely/);
  assert.equal(await page.locator('[data-testid=saved-workers-list]').count(), 0);
  assert.equal(await page.locator('[data-testid=training]').getAttribute('data-state'), 'runtime_missing');
  assert.deepEqual(errors, []);
});

test('Saved SSH workers: a failed request shows an error with Retry, without hiding the rest of the page', async t => {
  const { open, folder, errors } = await start(t);
  await profiles(folder, { 'good.json': scratchProfile('good') });
  const page = await open('#/data');
  let fail = true;
  await page.route('**/api/compute/ssh-workers', route => (fail
    ? route.fulfill({ status: 503, contentType: 'application/json', body: JSON.stringify({ code: 'inventory_unavailable', message: 'The saved workers couldn’t be read. Try again.' }) })
    : route.continue()));
  await page.getByRole('link', { name: 'Compute & Storage' }).click();
  const error = page.locator('[data-testid=saved-workers-error]');
  await error.waitFor();
  assert.match(await error.innerText(), /saved workers couldn’t be read/);
  assert.equal(await page.locator(savedState('error')).count(), 1);
  assert.equal(await page.locator('[data-testid=training]').getAttribute('data-state'), 'runtime_missing');
  fail = false;
  await error.getByRole('button', { name: 'Retry' }).click();
  await page.locator(savedState('listed')).waitFor();
  assert.equal(await page.locator('[data-testid=saved-workers-error]').count(), 0);
  assert.deepEqual(errors.filter(message => !/503/.test(message)), []);
});

const row = (page, id) => page.locator(`[data-worker=${id}]`);

test('Test connection: one click is one POST for that ID, shows checking then success, and saves nothing', async t => {
  const { open, folder, errors, context, recheck, rechecks } = await start(t);
  await profiles(folder, { 'scratch-a.json': scratchProfile('scratch-a'), 'scratch-b.json': scratchProfile('scratch-b') });
  await recheck({ state: 'verified', delay: 0.8 });
  const posts = [];
  context.on('request', request => {
    if (request.method() !== 'GET') posts.push({ line: `${request.method()} ${new URL(request.url()).pathname}`, body: request.postData() });
  });
  const before = await readFile(join(folder, 'data', 'ssh-workers', 'scratch-a.json'), 'utf8');
  const page = await open();
  await page.locator(savedState('listed')).waitFor();
  const a = row(page, 'scratch-a');
  await a.getByRole('button', { name: 'Test connection for scratch-a' }).click();
  // While it runs: it says what it is doing, and no other worker can be tested.
  await page.locator('[data-worker=scratch-a][data-check=checking]').waitFor();
  assert.match(await a.locator('[data-testid=test-result]').innerText(), /Checking… .*starts no training and changes no saved profile/);
  assert.equal(await row(page, 'scratch-b').getByRole('button').isDisabled(), true);
  assert.equal(await a.getByRole('button').isDisabled(), true);
  await page.locator('[data-worker=scratch-a][data-check=success]').waitFor();
  assert.match(await a.innerText(), /Matches enrollment/);
  assert.match(await a.locator('[data-testid=test-result]').innerText(), /matches what was saved at enrollment/);
  assert.equal(await row(page, 'scratch-b').getAttribute('data-check'), 'none');
  assert.equal(await a.getByRole('button').innerText(), 'Test again');
  // One POST, to the exact ID, with no body. Nothing was saved or changed.
  assert.deepEqual(posts, [{ line: 'POST /api/compute/ssh-workers/scratch-a/recheck', body: null }]);
  assert.equal(await rechecks(), 1);
  assert.equal(await readFile(join(folder, 'data', 'ssh-workers', 'scratch-a.json'), 'utf8'), before);
  const text = await page.locator('body').innerText();
  for (const secret of [...PRIVATE, folder]) assert.ok(!text.includes(secret), secret);
  assert.deepEqual(errors, []);
});

test('Test connection: unavailable and changed are shown, nothing retries by itself, and Test again is explicit', async t => {
  const { open, folder, errors, recheck, rechecks } = await start(t);
  await profiles(folder, { 'scratch-a.json': scratchProfile('scratch-a') });
  const page = await open();
  await page.locator(savedState('listed')).waitFor();
  const a = row(page, 'scratch-a');
  for (const [state, wording, badge] of [
    ['timed_out', /could not be verified, so it is unavailable/, /Unavailable/],
    ['verification_failed', /could not be verified, so it is unavailable/, /Unavailable/],
    ['profile_unavailable', /could not be verified, so it is unavailable/, /Unavailable/],
    ['verification_changed', /differ from what was saved\. Nothing was updated/, /Changed/],
  ]) {
    await recheck({ state });
    const done = await rechecks();
    await a.getByRole('button').click();
    await page.locator(`[data-worker=scratch-a][data-check]:not([data-check=checking]):not([data-check=none])`).waitFor();
    assert.match(await a.locator('[data-testid=test-result]').innerText(), wording, state);
    assert.match(await a.innerText(), badge, state);
    assert.doesNotMatch(await a.innerText(), /Matches enrollment|connected now|reachable|ready/i, state);
    assert.equal(await a.getByRole('button').innerText(), 'Test again');
    assert.equal(await a.getByRole('button').isEnabled(), true);
    // No automatic retry, however long the page sits there.
    await page.waitForTimeout(500);
    assert.equal(await rechecks(), done + 1, state);
  }
  await recheck({ state: 'verified' });
  await a.getByRole('button', { name: 'Test again for scratch-a' }).click();
  await page.locator('[data-worker=scratch-a][data-check=success]').waitFor();
  assert.equal(await rechecks(), 5);
  assert.deepEqual(errors, []);
});

test('Test connection: a check that came too soon says when to retry, and the controller was not asked again', async t => {
  const { open, folder, errors, recheck, rechecks } = await start(t, { recheckSeconds: 4 });
  await profiles(folder, { 'scratch-a.json': scratchProfile('scratch-a') });
  await recheck({ state: 'verified' });
  const page = await open();
  await page.locator(savedState('listed')).waitFor();
  const a = row(page, 'scratch-a');
  await a.getByRole('button').click();
  await page.locator('[data-worker=scratch-a][data-check=success]').waitFor();
  await a.getByRole('button').click();
  await page.locator('[data-worker=scratch-a][data-check=too_soon]').waitFor();
  assert.match(await a.locator('[data-testid=test-result]').innerText(), /Try again in [1-4] seconds?/);
  assert.match(await a.innerText(), /Not tried/);
  assert.equal(await rechecks(), 1);
  assert.equal(await a.getByRole('button').isEnabled(), true);
  assert.deepEqual(errors.filter(message => !/429/.test(message)), []);
});

test('Test connection: the controller allows one check at a time and refuses anything but the saved ID', async t => {
  const { open, folder, origin, context, recheck, rechecks } = await start(t);
  await profiles(folder, { 'scratch-a.json': scratchProfile('scratch-a'), 'scratch-b.json': scratchProfile('scratch-b') });
  await recheck({ state: 'verified', delay: 1.5 });
  const page = await open();
  await page.locator(savedState('listed')).waitFor();
  await row(page, 'scratch-a').getByRole('button').click();
  await page.locator('[data-worker=scratch-a][data-check=checking]').waitFor();
  const url = id => `${origin}/api/compute/ssh-workers/${id}/recheck`;
  // Same-origin requests, as the page itself makes them. A second check while one runs is refused, not queued.
  const busy = await context.request.post(url('scratch-b'), { headers: { Origin: origin } });
  assert.equal(busy.status(), 409);
  assert.equal((await busy.json()).code, 'ssh_recheck_running');
  await page.locator('[data-worker=scratch-a][data-check=success]').waitFor();
  assert.equal(await rechecks(), 1);
  // Not a body, a query, another site, a bad ID, or a GET.
  const body = await context.request.post(url('scratch-b'), { data: { host: 'evil.invalid' } });
  assert.equal((await body.json()).code, 'invalid_request');
  const query = await context.request.post(`${url('scratch-b')}?host=evil.invalid`);
  assert.equal((await query.json()).code, 'invalid_request');
  const bad = await context.request.post(`${origin}/api/compute/ssh-workers/user%40evil.invalid/recheck`);
  assert.equal(bad.status(), 422);
  const crossSite = await context.request.post(url('scratch-b'), { headers: { 'Sec-Fetch-Site': 'cross-site' } });
  assert.equal(crossSite.status(), 403);
  const foreign = await context.request.post(url('scratch-b'), { headers: { Origin: 'https://evil.invalid' } });
  assert.equal(foreign.status(), 403);
  // The bundled controller may turn an unmatched API method into a 404; it must not dispatch a recheck.
  assert.ok([404, 405].includes((await context.request.get(url('scratch-b'))).status()));
  assert.equal(await rechecks(), 1);
});

test('dashboard sharing shows read-only and full-control paths without changing network settings', async t => {
  const { open, context, origin, errors } = await start(t);
  const page = await open();
  const panel = page.getByRole('region', { name: 'Access ModelForge over your tailnet' });
  const writes = [];
  page.on('request', request => { if (request.method() !== 'GET') writes.push(request.url()); });
  await panel.getByText('Watch progress from a phone or laptop (private HTTPS)').click();
  await panel.getByLabel('Controller port').fill('65536');
  await panel.getByRole('alert').filter({ hasText: 'between 1 and 65535' }).waitFor();
  assert.equal(await panel.getByRole('button', { name: 'Copy command' }).count(), 0);
  await panel.getByLabel('Controller port').fill('8000');
  await context.grantPermissions(['clipboard-read', 'clipboard-write'], { origin });
  const watch = panel.locator('details').first();
  await watch.getByRole('button', { name: 'Copy command' }).click();
  assert.equal(await page.evaluate(() => navigator.clipboard.readText()), 'modelforge share --port 8000');
  await panel.getByText('Use the full dashboard from another computer (SSH tunnel)').click();
  const ssh = panel.locator('details').last();
  await ssh.getByLabel('SSH destination').fill('-v');
  assert.equal(await ssh.getByRole('button').count(), 0);
  await ssh.getByLabel('SSH destination').fill('owner@gpu-machine');
  await ssh.getByRole('button').click();
  assert.equal(await page.evaluate(() => navigator.clipboard.readText()), 'ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18080:127.0.0.1:8000 owner@gpu-machine');
  assert.deepEqual(writes, []); assert.deepEqual(errors, []);
});
