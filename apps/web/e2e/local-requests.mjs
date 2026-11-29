import assert from 'node:assert/strict';
import { once } from 'node:events';
import { mkdtemp, rm } from 'node:fs/promises';
import { createServer as createHttpServer } from 'node:http';
import { connect, createServer as createTcpServer } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { chromium } from 'playwright-core';
import { createServer as createViteServer } from 'vite';
import { controller, controllerPython, freePort, root, stop } from './support.mjs';

async function listen(server) {
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  return server.address().port;
}

// Runs in the page, so the browser sets Host, Origin, and Sec-Fetch-Site.
async function useApi() {
  const json = async (path, options) => {
    const response = await fetch(path, options);
    return [response.status, await response.json()];
  };
  const form = new FormData();
  form.append('file', new Blob(['{"messages":[]}\n']), 'rows.jsonl');
  const [uploaded] = await json('/api/datasets/imports', { method: 'POST', body: form });
  const [submitted, run] = await json('/api/runs', {
    method: 'POST', body: JSON.stringify({ kind: 'cpu_test', steps: 200 }),
    headers: { 'Content-Type': 'application/json', 'Idempotency-Key': crypto.randomUUID() },
  });
  const [cancelled, { state }] = await json(`/api/runs/${run.run_id}/cancel`, { method: 'POST' });
  return { uploaded, submitted, cancelled, state };
}

// Runs in an attacking page. These requests need no CORS preflight.
async function attack({ target, runId }) {
  const cancel = `${target}/api/runs/${runId}/cancel`;
  const form = new FormData();
  form.append('file', new Blob(['{}\n']), 'attack.jsonl');
  await fetch(cancel, { method: 'POST', mode: 'no-cors' });
  await fetch(`${target}/api/datasets/imports`, { method: 'POST', mode: 'no-cors', body: form });

  // A sandboxed frame sends "Origin: null".
  const frame = document.createElement('iframe');
  frame.sandbox = 'allow-scripts allow-forms';
  frame.srcdoc = `<form method="post" action="${cancel}"></form><script>document.forms[0].submit()</script>`;
  document.body.append(frame);

  return fetch(`${target}/api/runs`).then(() => 'read', () => 'blocked');
}

test('real browsers can use the app but not reach it from other pages', { timeout: 75000 }, async (t) => {
  const data = await mkdtemp(join(tmpdir(), 'modelforge-requests-browser-'));
  const port = await freePort();
  const origin = `http://127.0.0.1:${port}`;
  let worker;
  let vite;
  let browser;
  const sockets = new Set();
  // Like an SSH tunnel, the relay changes the port and leaves the headers unchanged.
  const relay = createTcpServer(socket => {
    const upstream = connect(port, '127.0.0.1');
    for (const end of [socket, upstream]) {
      sockets.add(end);
      end.on('error', () => { socket.destroy(); upstream.destroy(); });
    }
    socket.pipe(upstream).pipe(socket);
  });
  const attacker = createHttpServer((_, response) => {
    response.setHeader('Content-Type', 'text/html');
    response.end('<!doctype html><title>Other page</title><body></body>');
  });
  const previousTarget = process.env.MODELFORGE_API_ORIGIN;
  t.after(async () => {
    await browser?.close();
    await vite?.close();
    sockets.forEach(socket => socket.destroy());
    relay.close();
    attacker.close();
    if (previousTarget === undefined) delete process.env.MODELFORGE_API_ORIGIN;
    else process.env.MODELFORGE_API_ORIGIN = previousTarget;
    await stop(worker);
    await rm(data, { recursive: true, force: true });
  });

  worker = await controller(controllerPython(), data, port, origin);
  const relayPort = await listen(relay);
  const attackerPort = await listen(attacker);
  const vitePort = await freePort();
  // Use the real config, with the settings documented for a second worktree.
  process.env.MODELFORGE_API_ORIGIN = origin;
  vite = await createViteServer({ root: join(root, 'apps/web'), logLevel: 'error', server: { port: vitePort } });
  await vite.listen();
  browser = await chromium.launch({ args: ['--host-resolver-rules=MAP rebind.example 127.0.0.1'] });

  for (const host of ['127.0.0.1', 'localhost']) {
    for (const [name, appPort] of [['built app', port], ['tunnel', relayPort], ['Vite proxy', vitePort]]) {
      await t.test(`${name} works at ${host}`, async () => {
        const page = await browser.newPage();
        await page.goto(`http://${host}:${appPort}`);
        await page.getByText('Local controller connected').waitFor();
        assert.deepEqual(await page.evaluate(useApi), {
          uploaded: 202, submitted: 201, cancelled: 200, state: 'cancelled',
        });
        await page.close();
      });
    }
  }

  const submitted = await fetch(`${origin}/api/runs`, {
    method: 'POST', body: JSON.stringify({ kind: 'cpu_test', steps: 200 }),
    headers: { 'Content-Type': 'application/json', 'Idempotency-Key': 'target' },
  });
  assert.equal(submitted.status, 201);
  const { run_id: runId } = await submitted.json();

  for (const [name, target] of [['controller', origin], ['Vite proxy', `http://127.0.0.1:${vitePort}`]]) {
    for (const host of ['127.0.0.1', 'rebind.example']) {
      await t.test(`a page at ${host} on another port cannot use the ${name}`, async () => {
        const page = await browser.newPage();
        const writes = [];
        const finished = new Promise(resolve => {
          page.on('response', response => {
            if (response.request().method() === 'POST') writes.push(response);
            if (writes.length === 3) resolve();
          });
        });
        await page.goto(`http://${host}:${attackerPort}`);
        assert.equal(await page.evaluate(attack, { target, runId }), 'blocked');
        await finished;
        const cancel = `${target}/api/runs/${runId}/cancel`;
        assert.deepEqual(writes.map(response => [response.url(), response.status()]).sort(), [
          [`${target}/api/datasets/imports`, 403], [cancel, 403], [cancel, 403],
        ]);
        await page.close();
      });
    }
  }

  await t.test('DNS rebinding cannot read the app, schema, docs, or data', async () => {
    const page = await browser.newPage();
    for (const path of ['/', '/docs', '/openapi.json', '/api/runs']) {
      const response = await page.goto(`http://rebind.example:${port}${path}`);
      assert.equal(response.status(), 400, path);
      assert.equal((await response.json()).code, 'invalid_host');
    }
    // Vite accepts every .localhost name, so the controller must see and refuse the browser's Host.
    const proxied = await page.goto(`http://evil.localhost:${vitePort}/api/runs`);
    assert.equal(proxied.status(), 400);
    assert.equal((await proxied.json()).code, 'invalid_host');
    assert.equal((await page.goto(`http://rebind.example:${vitePort}/api/runs`)).status(), 403);
    await page.close();
  });

  await t.test('links from other sites still open the app', async () => {
    const page = await browser.newPage();
    await page.goto(`http://rebind.example:${attackerPort}`);
    await page.evaluate(href => { window.location.href = href; }, origin);
    await page.getByText('Local controller connected').waitFor();
    await page.close();
  });

  const run = await (await fetch(`${origin}/api/runs/${runId}`)).json();
  assert.notEqual(run.state, 'cancelled');
});
