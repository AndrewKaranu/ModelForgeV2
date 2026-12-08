import assert from 'node:assert/strict';
import { test } from 'node:test';
import { moduleLoader } from './support.mjs';

const none = { kind: 'none', size_bytes: null, detail: 'Nothing is downloaded.' };
const plan = {
  read_only: true, apply_available: false, outcome: 'app_steps_pending', headline: 'Not installed.', notice: 'Preview only.',
  scope: { writes: ['runtimes/unsloth/.venv'], shared_by_uv: [], untouched: [] }, download: none, steps: [], manual_command: null,
};

test('sizes are a labeled lockfile estimate, never "up to" or a total, and unknown never becomes a number', async t => {
  const { formatDownload, formatSize } = await (await moduleLoader(t))('/src/settings/compute-data.ts');
  assert.equal(formatSize(5 * 2 ** 30), '5.0 GiB');
  assert.equal(formatSize(300 * 2 ** 20), '300 MiB');
  assert.equal(formatSize(1024), '0 MiB');
  assert.equal(formatDownload({ kind: 'lock_estimate', size_bytes: 6.5 * 2 ** 30, detail: 'x' }), 'Lockfile package estimate: about 6.5 GiB');
  assert.equal(formatDownload({ kind: 'unknown', size_bytes: null, detail: 'x' }), 'Unknown');
  assert.equal(formatDownload({ kind: 'lock_estimate', size_bytes: null, detail: 'x' }), 'Unknown');
  assert.equal(formatDownload(none), 'None');
});

test('present, missing, blocked and unknown steps read differently, and only your own work is a problem', async t => {
  const { stepBadge, ownerLabel, outcomeBadge } = await (await moduleLoader(t))('/src/settings/compute-data.ts');
  assert.deepEqual(stepBadge({ owner: 'app', state: 'present' }), { label: 'Already present', tone: 'good' });
  assert.deepEqual(stepBadge({ owner: 'app', state: 'missing' }), { label: 'Missing', tone: 'neutral' });
  assert.deepEqual(stepBadge({ owner: 'user', state: 'missing' }), { label: 'Needs you', tone: 'bad' });
  assert.deepEqual(stepBadge({ owner: 'app', state: 'blocked' }), { label: 'Blocked', tone: 'bad' });
  assert.deepEqual(stepBadge({ owner: 'app', state: 'unknown' }), { label: 'Not checked', tone: 'neutral' });
  assert.notEqual(ownerLabel('app'), ownerLabel('user'));
  const outcomes = ['environment_unverified', 'app_steps_pending', 'user_action_needed', 'unsupported'];
  assert.equal(new Set(outcomes.map(outcome => outcomeBadge(outcome).label)).size, 4);
  // A found environment is never green: nothing verified it.
  assert.notEqual(outcomeBadge('environment_unverified').tone, 'good');
  assert.match(outcomeBadge('environment_unverified').label, /not verified/);
  for (const outcome of outcomes) assert.notEqual(outcomeBadge(outcome).tone, 'good', outcome);
});

test('the preview is a single GET and refuses a reply that isn’t read-only', async t => {
  const load = await moduleLoader(t);
  const { loadInstallPlan } = await load('/src/settings/compute-data.ts');
  const { createClient } = await load('/src/api/generated/runs/client/index.ts');
  const sent = [];
  const client = body => createClient({
    baseUrl: 'http://localhost',
    fetch: async request => {
      sent.push([request.method, new URL(request.url).pathname]);
      return Response.json(body);
    },
  });
  assert.deepEqual(await loadInstallPlan(client(plan)), plan);
  assert.deepEqual(sent, [['GET', '/api/compute/install-plan']]);
  // A reply that offers to apply, or doesn't promise to be read-only, is not shown.
  await assert.rejects(loadInstallPlan(client({ ...plan, apply_available: true })));
  await assert.rejects(loadInstallPlan(client({ ...plan, read_only: false })));
  await assert.rejects(loadInstallPlan(client({ hello: 'world' })));
  const unavailable = createClient({
    baseUrl: 'http://localhost',
    fetch: async () => Response.json({ code: 'inventory_unavailable', message: 'The compute check couldn’t run.' }, { status: 503 }),
  });
  await assert.rejects(loadInstallPlan(unavailable), /couldn’t run/);
});

test('the generated client has no way to apply a plan', async t => {
  const load = await moduleLoader(t);
  const sdk = await load('/src/api/generated/runs/index.ts');
  assert.equal(typeof sdk.getComputeInstallPlan, 'function');
  const names = Object.keys(sdk).filter(name => /install|apply/i.test(name));
  assert.deepEqual(names, ['getComputeInstallPlan']);
});
