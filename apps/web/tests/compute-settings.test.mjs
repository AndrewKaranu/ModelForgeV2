import assert from 'node:assert/strict';
import { test } from 'node:test';
import { moduleLoader } from './support.mjs';

const GIB = 2 ** 30;

/** What the controller returns for a machine that can train but has no runtime yet. */
function inventory(overrides = {}) {
  return {
    checked_at: '2026-12-07T10:00:00Z',
    host: { os: 'linux', architecture: 'x86_64' },
    cpu: { available: true, detail: 'CPU test runs need no GPU or training runtime.' },
    training: { state: 'runtime_missing', headline: 'This machine looks able to train, but no training runtime is set up.' },
    checks: [
      { id: 'platform', label: 'Platform', status: 'ok', evidence: 'observed', detail: 'Linux on x86_64.' },
      { id: 'gpu_driver', label: 'NVIDIA driver', status: 'ok', evidence: 'observed', detail: 'The NVIDIA driver loaded.' },
      { id: 'build_tools', label: 'Build tools', status: 'ok', evidence: 'observed', detail: 'A C compiler built a test file.' },
      { id: 'runtime', label: 'Training runtime', status: 'problem', evidence: 'configured', detail: 'No training runtime is configured.' },
      { id: 'gpu_runtime', label: 'GPU, CUDA and model', status: 'unknown', evidence: 'not_checked', detail: 'Checked when a run starts.' },
    ],
    storage: { status: 'ok', free_bytes: 100 * GIB, required_bytes: GIB, recommended_training_bytes: 20 * GIB, detail: '100.0 GiB is free.' },
    next_action: { code: 'install_runtime', message: 'Install the training runtime.', command: '(cd runtimes/unsloth && uv sync --locked)' },
    ...overrides,
  };
}

test('settings links open the compute page, and anything else under settings is not found', async t => {
  const { parseSettingsRoute, computePath, settingsPath } = await (await moduleLoader(t))('/src/settings/compute-data.ts');
  assert.equal(computePath, '#/settings/compute');
  for (const hash of [settingsPath, `${settingsPath}/`, computePath]) assert.deepEqual(parseSettingsRoute(hash), { page: 'compute' }, hash);
  for (const hash of ['#/settings/compute/', '#/settings/Compute', '#/settings/other', '#/settings/compute/x', '#/settings/__proto__']) {
    assert.deepEqual(parseSettingsRoute(hash), { page: 'not-found' }, hash);
  }
  for (const hash of ['', '#/data', '#/runs', '#/settingsx']) assert.equal(parseSettingsRoute(hash), null, hash);
});

test('what was observed is told apart from what is only configured or not yet checked', async t => {
  const { evidenceLabel, checkTone } = await (await moduleLoader(t))('/src/settings/compute-data.ts');
  const labels = ['observed', 'configured', 'not_checked'].map(evidenceLabel);
  assert.equal(new Set(labels).size, 3);
  assert.match(evidenceLabel('observed'), /this machine/i);
  assert.match(evidenceLabel('configured'), /not (yet )?(shown|proven|demonstrated)/i);
  assert.match(evidenceLabel('not_checked'), /run starts/i);
  // A configured runtime is good news, but it never looks as certain as something measured.
  const base = { id: 'runtime', label: 'x', detail: 'x' };
  assert.equal(checkTone({ ...base, status: 'ok', evidence: 'observed' }), 'good');
  assert.equal(checkTone({ ...base, status: 'ok', evidence: 'configured' }), 'neutral');
  assert.equal(checkTone({ ...base, status: 'problem', evidence: 'observed' }), 'bad');
  assert.equal(checkTone({ ...base, status: 'unknown', evidence: 'not_checked' }), 'neutral');
});

test('sizes are shown in GiB and an unmeasured size says so', async t => {
  const { formatBytes } = await (await moduleLoader(t))('/src/settings/compute-data.ts');
  assert.equal(formatBytes(100 * GIB), '100.0 GiB');
  assert.equal(formatBytes(GIB / 2), '0.5 GiB');
  assert.equal(formatBytes(null), 'Unknown');
});

test('loading reads the inventory, and rechecking posts to the recheck route', async t => {
  const load = await moduleLoader(t);
  const { loadInventory } = await load('/src/settings/compute-data.ts');
  const { createClient } = await load('/src/api/generated/runs/client/index.ts');
  const sent = [];
  const client = createClient({
    baseUrl: 'http://localhost',
    fetch: async request => {
      sent.push([request.method, new URL(request.url).pathname]);
      return Response.json(inventory());
    },
  });
  const read = await loadInventory(client, false);
  assert.equal(read.training.state, 'runtime_missing');
  await loadInventory(client, true);
  assert.deepEqual(sent, [['GET', '/api/compute/inventory'], ['POST', '/api/compute/inventory/recheck']]);
});

test('a refused or lost request becomes a message the page can show', async t => {
  const load = await moduleLoader(t);
  const { loadInventory } = await load('/src/settings/compute-data.ts');
  const { createClient } = await load('/src/api/generated/runs/client/index.ts');
  const refused = createClient({
    baseUrl: 'http://localhost',
    fetch: async () => Response.json({ code: 'inventory_unavailable', message: 'The compute check couldn’t run.' }, { status: 503 }),
  });
  await assert.rejects(loadInventory(refused, true), /compute check couldn’t run/);
  const lost = createClient({ baseUrl: 'http://localhost', fetch: async () => { throw new TypeError('network'); } });
  await assert.rejects(loadInventory(lost, false), /Could not reach the local controller/);
  const wrong = createClient({ baseUrl: 'http://localhost', fetch: async () => Response.json({ hello: 'world' }) });
  // The shared request helper treats a complete but unusable answer like a lost connection.
  await assert.rejects(loadInventory(wrong, false), /Could not reach the local controller/);
});

test('a recheck that came too soon says how long to wait, and is not treated as a failure', async t => {
  const load = await moduleLoader(t);
  const { loadInventory, RecheckLimited, recheckLabel } = await load('/src/settings/compute-data.ts');
  const { createClient } = await load('/src/api/generated/runs/client/index.ts');
  const limited = createClient({
    baseUrl: 'http://localhost',
    fetch: async () => Response.json(
      { code: 'recheck_too_soon', message: 'This machine was just rechecked.', retry_after_seconds: 3 },
      { status: 429, headers: { 'Retry-After': '3' } },
    ),
  });
  await assert.rejects(loadInventory(limited, true), error => error instanceof RecheckLimited && error.retryAfter === 3);
  // Reading isn't limited, so a 429 there is an ordinary failure.
  await assert.rejects(loadInventory(limited, false), error => !(error instanceof RecheckLimited));
  // A made-up or missing wait never leaves the button disabled for ever.
  for (const body of [{ retry_after_seconds: 99999 }, {}, { retry_after_seconds: 0 }]) {
    const odd = createClient({
      baseUrl: 'http://localhost',
      fetch: async () => Response.json({ code: 'recheck_too_soon', message: 'x', ...body }, { status: 429 }),
    });
    await assert.rejects(loadInventory(odd, true), error => error instanceof RecheckLimited && error.retryAfter >= 1 && error.retryAfter <= 60);
  }
  assert.equal(recheckLabel(false, 0), 'Recheck');
  assert.equal(recheckLabel(true, 0), 'Rechecking…');
  assert.equal(recheckLabel(false, 3), 'Recheck in 3s');
});
