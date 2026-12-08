import assert from 'node:assert/strict';
import { test } from 'node:test';
import { moduleLoader } from './support.mjs';

const passed = {
  status: 'passed', message: 'A small CUDA computation ran. It doesn’t show that training works.', device_name: 'NVIDIA GeForce RTX 4090',
  tested_at: '2026-12-07T10:00:00Z', duration_ms: 1840, scope: 'This runtime and GPU, this session.',
};

test('a configured runtime is badged Configured and an unrun GPU check Not verified, never OK', async t => {
  const { checkBadge } = await (await moduleLoader(t))('/src/settings/compute-data.ts');
  const base = { id: 'runtime', label: 'x', detail: 'x' };
  assert.deepEqual(checkBadge({ ...base, status: 'ok', evidence: 'configured' }), { label: 'Configured', tone: 'neutral' });
  assert.deepEqual(checkBadge({ ...base, status: 'unknown', evidence: 'not_checked' }), { label: 'Not verified', tone: 'neutral' });
  assert.deepEqual(checkBadge({ ...base, status: 'ok', evidence: 'observed' }), { label: 'OK', tone: 'good' });
  assert.deepEqual(checkBadge({ ...base, status: 'problem', evidence: 'configured' }), { label: 'Problem', tone: 'bad' });
  assert.deepEqual(checkBadge({ ...base, status: 'problem', evidence: 'observed' }), { label: 'Problem', tone: 'bad' });
});

test('GPU sizes and times read plainly, and only a pass is good news', async t => {
  const { formatVram, formatDuration, gpuTestBadge } = await (await moduleLoader(t))('/src/settings/compute-data.ts');
  assert.equal(formatVram(24564), '24.0 GiB');
  assert.equal(formatVram(8192), '8.0 GiB');
  assert.equal(formatDuration(0), '0 ms');
  assert.equal(formatDuration(840), '840 ms');
  assert.equal(formatDuration(1840), '1.8 s');
  assert.equal(formatDuration(-5), '0 ms');
  assert.equal(gpuTestBadge('passed').tone, 'good');
  for (const status of ['cuda_unavailable', 'torch_missing', 'compute_failed', 'wrong_result', 'could_not_run', 'timed_out']) {
    assert.equal(gpuTestBadge(status).tone, 'bad', status);
  }
  // A test that never started says so, and doesn't blame the GPU.
  for (const status of ['gpu_busy', 'runtime_missing', 'unsupported_platform']) {
    assert.equal(gpuTestBadge(status).tone, 'neutral', status);
    assert.match(gpuTestBadge(status).label, /not run/i, status);
  }
  assert.equal(new Set(['passed', 'cuda_unavailable', 'gpu_busy', 'timed_out'].map(s => gpuTestBadge(s).label)).size, 4);
});

test('Test GPU posts once to the GPU test route and returns the controller’s answer, failures included', async t => {
  const load = await moduleLoader(t);
  const { runGpuTest } = await load('/src/settings/compute-data.ts');
  const { createClient } = await load('/src/api/generated/runs/client/index.ts');
  const sent = [];
  const client = createClient({
    baseUrl: 'http://localhost',
    fetch: async request => {
      sent.push([request.method, new URL(request.url).pathname]);
      return Response.json(sent.length === 1 ? passed : { ...passed, status: 'cuda_unavailable', device_name: null, message: 'CUDA isn’t available.' });
    },
  });
  assert.deepEqual(await runGpuTest(client), passed);
  assert.equal((await runGpuTest(client)).status, 'cuda_unavailable');
  assert.deepEqual(sent, [['POST', '/api/compute/gpu-test'], ['POST', '/api/compute/gpu-test']]);
});

test('a second test, a refusal and a lost connection each become a message', async t => {
  const load = await moduleLoader(t);
  const { runGpuTest, GpuTestRunning } = await load('/src/settings/compute-data.ts');
  const { createClient } = await load('/src/api/generated/runs/client/index.ts');
  const running = createClient({
    baseUrl: 'http://localhost',
    fetch: async () => Response.json({ code: 'gpu_test_running', message: 'A GPU test is already running.' }, { status: 409 }),
  });
  await assert.rejects(runGpuTest(running), error => error instanceof GpuTestRunning && /already running/.test(error.message));
  const refused = createClient({
    baseUrl: 'http://localhost',
    fetch: async () => Response.json({ code: 'cross_origin_request', message: 'This request came from another site.' }, { status: 403 }),
  });
  await assert.rejects(runGpuTest(refused), /another site/);
  const lost = createClient({ baseUrl: 'http://localhost', fetch: async () => { throw new TypeError('network'); } });
  await assert.rejects(runGpuTest(lost), /Could not reach the local controller/);
  const wrong = createClient({ baseUrl: 'http://localhost', fetch: async () => Response.json({ hello: 'world' }) });
  await assert.rejects(runGpuTest(wrong), /Could not reach the local controller/);
});
