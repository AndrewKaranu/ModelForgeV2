import assert from 'node:assert/strict';
import { test } from 'node:test';
import { moduleLoader } from './support.mjs';

/** What the controller returns for the saved SSH workers. Scratch values only: no real host, user, key path or pin. */
function savedList(overrides = {}) {
  return {
    read_only: true, state: 'listed', invalid_count: 0, truncated: false,
    notice: 'Saved when each worker was enrolled. Nothing here connects to a worker.',
    workers: [{ worker_id: 'scratch-a', protocol_version: 1, agent_version: '1.2.3', capabilities: ['probe', 'request_stop'] }],
    ...overrides,
  };
}

async function savedClient(t, reply, sent = []) {
  const load = await moduleLoader(t);
  const { createClient } = await load('/src/api/generated/runs/client/index.ts');
  const client = createClient({
    baseUrl: 'http://localhost',
    fetch: async request => {
      sent.push([request.method, new URL(request.url).pathname]);
      return typeof reply === 'function' ? reply(request) : Response.json(reply);
    },
  });
  return { client, data: await load('/src/settings/compute-data.ts') };
}

test('saved workers are read with one GET, keep only the public fields, and drop anything extra', async t => {
  const sent = [];
  const leaky = savedList({
    workers: [{
      worker_id: 'scratch-a', protocol_version: 1, agent_version: '1.2.3', capabilities: ['probe', 'request_stop'],
      host: 'scratch.invalid', user: 'scratch-user', identity_file: '/scratch/key', host_key_pin: 'SHA256:scratch', port: 2222,
    }],
  });
  const { client, data } = await savedClient(t, leaky, sent);
  const saved = await data.loadSavedWorkers(client);
  assert.deepEqual(sent, [['GET', '/api/compute/ssh-workers']]);
  assert.deepEqual(saved.workers, [{ workerId: 'scratch-a', protocolVersion: 1, agentVersion: '1.2.3', capabilities: ['probe', 'request_stop'] }]);
  const text = JSON.stringify(saved);
  for (const secret of ['scratch.invalid', 'scratch-user', '/scratch/key', 'SHA256', '2222']) assert.ok(!text.includes(secret), secret);
});

test('each saved-workers state has its own wording, and a listed worker is never called connected', async t => {
  const { client, data } = await savedClient(t, savedList());
  const { savedWorkersSummary, capabilityLabel } = data;
  const listed = await data.loadSavedWorkers(client);
  assert.match(savedWorkersSummary(listed), /^1 saved SSH worker\.$/);
  assert.match(savedWorkersSummary({ ...listed, workers: [...listed.workers, ...listed.workers] }), /^2 saved SSH workers\.$/);
  assert.match(savedWorkersSummary({ ...listed, state: 'empty', workers: [] }), /No SSH workers are saved/);
  assert.match(savedWorkersSummary({ ...listed, state: 'listed', workers: [], invalidCount: 3 }), /none is a valid worker profile/);
  assert.match(savedWorkersSummary({ ...listed, state: 'unavailable', workers: [] }), /could not be read safely/);
  for (const state of ['empty', 'listed', 'unavailable']) {
    assert.doesNotMatch(savedWorkersSummary({ ...listed, state, workers: [] }), /connected|reachable|ready|online/i, state);
  }
  assert.equal(capabilityLabel('probe'), 'Check an attempt');
  assert.equal(capabilityLabel('request_stop'), 'Ask an attempt to stop');
});

test('the empty, invalid, truncated and unavailable replies are carried through as they are', async t => {
  const empty = await savedClient(t, savedList({ state: 'empty', workers: [] }));
  assert.deepEqual(await empty.data.loadSavedWorkers(empty.client), {
    state: 'empty', workers: [], invalidCount: 0, truncated: false, notice: savedList().notice,
  });
  const partial = await savedClient(t, savedList({ invalid_count: 2, truncated: true }));
  const found = await partial.data.loadSavedWorkers(partial.client);
  assert.equal(found.invalidCount, 2);
  assert.equal(found.truncated, true);
  assert.equal(found.workers.length, 1);
  const unavailable = await savedClient(t, savedList({ state: 'unavailable', workers: [] }));
  assert.equal((await unavailable.data.loadSavedWorkers(unavailable.client)).state, 'unavailable');
});

test('a refused, lost or unusable saved-workers reply is an error, never an empty list', async t => {
  const refused = await savedClient(t, () => Response.json({ code: 'inventory_unavailable', message: 'The saved workers couldn’t be read. Try again.' }, { status: 503 }));
  await assert.rejects(refused.data.loadSavedWorkers(refused.client), /saved workers couldn’t be read/);
  const lost = await savedClient(t, () => { throw new TypeError('network'); });
  await assert.rejects(lost.data.loadSavedWorkers(lost.client), /Could not reach the local controller/);
  for (const bad of [
    { hello: 'world' },
    savedList({ read_only: false }),
    savedList({ state: 'connected' }),
    savedList({ workers: 'none' }),
    savedList({ invalid_count: -1 }),
    savedList({ truncated: 'no' }),
    savedList({ notice: null }),
    savedList({ workers: [{ worker_id: 'scratch-a' }] }),
  ]) {
    const odd = await savedClient(t, bad);
    await assert.rejects(odd.data.loadSavedWorkers(odd.client), Error, JSON.stringify(bad));
  }
});
