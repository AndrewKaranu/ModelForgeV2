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
      return typeof reply === 'function' ? reply(request) : reply instanceof Response ? reply.clone() : Response.json(reply);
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

/** The controller's answer to Test connection. Scratch values only. */
function checkReply(state, overrides = {}) {
  return {
    state, worker_id: 'scratch-a', message: 'Fixed text from the controller.',
    notice: 'This opened one read-only connection with the saved host key.',
    worker: state === 'verified' ? { worker_id: 'scratch-a', protocol_version: 1, agent_version: '1.2.3', capabilities: ['probe', 'request_stop'] } : null,
    ...overrides,
  };
}

test('Test connection sends one POST with only the ID in the path and no body', async t => {
  const sent = [];
  const { client, data } = await savedClient(t, request => {
    sent.push([request.method, new URL(request.url).pathname, new URL(request.url).search, request.headers.get('content-type')]);
    return Response.json(checkReply('verified'));
  });
  const outcome = await data.testSavedWorker(client, 'scratch-a');
  assert.equal(outcome.kind, 'success');
  assert.deepEqual(sent, [['POST', '/api/compute/ssh-workers/scratch-a/recheck', '', null]]);
});

test('each outcome has its own fixed wording, and success needs the exact state and ID', async t => {
  const expected = { verified: 'success', verification_changed: 'changed', timed_out: 'unavailable', verification_failed: 'unavailable', profile_unavailable: 'unavailable' };
  for (const [state, kind] of Object.entries(expected)) {
    const { client, data } = await savedClient(t, Response.json(checkReply(state, { message: 'Connected to secret-host.invalid' })));
    const outcome = await data.testSavedWorker(client, 'scratch-a');
    assert.equal(outcome.kind, kind, state);
    assert.doesNotMatch(outcome.message, /secret-host/, state);
  }
  for (const bad of [checkReply('connected'), checkReply('verified', { worker_id: 'scratch-b' }), { hello: 'world' }]) {
    const { client, data } = await savedClient(t, Response.json(bad));
    assert.equal((await data.testSavedWorker(client, 'scratch-a')).kind, 'failed', JSON.stringify(bad));
  }
});

test('busy, too-soon and lost requests are results that wait for another click, and none is retried', async t => {
  let count = 0;
  const busy = await savedClient(t, () => { count += 1; return Response.json({ code: 'ssh_recheck_running', message: 'x' }, { status: 409 }); });
  assert.equal((await busy.data.testSavedWorker(busy.client, 'scratch-a')).kind, 'busy');
  const soon = await savedClient(t, () => { count += 1; return Response.json({ code: 'ssh_recheck_too_soon', message: 'x', retry_after_seconds: 3 }, { status: 429 }); });
  const early = await soon.data.testSavedWorker(soon.client, 'scratch-a');
  assert.deepEqual([early.kind, early.retryAfter], ['too_soon', 3]);
  assert.match(early.message, /in 3 seconds/);
  const lost = await savedClient(t, () => { count += 1; throw new TypeError('network'); });
  assert.equal((await lost.data.testSavedWorker(lost.client, 'scratch-a')).kind, 'failed');
  const broken = await savedClient(t, () => { count += 1; return Response.json({ code: 'inventory_unavailable', message: 'x' }, { status: 503 }); });
  assert.equal((await broken.data.testSavedWorker(broken.client, 'scratch-a')).kind, 'failed');
  assert.equal(count, 4);
});

test('an ID that is not a saved-worker ID is never sent', async t => {
  const sent = [];
  const { client, data } = await savedClient(t, request => { sent.push(request.url); return Response.json(checkReply('verified')); });
  for (const id of ['', 'a/b', '../x', 'a b', 'user@host', 'x?y=1', 'a'.repeat(129)]) {
    assert.equal((await data.testSavedWorker(client, id)).kind, 'failed', id);
  }
  assert.deepEqual(sent, []);
});

test('the Test connection note says it starts no training and changes no saved profile', async t => {
  const { data } = await savedClient(t, {});
  assert.match(data.testConnectionNote, /starts no training/);
  assert.match(data.testConnectionNote, /does not change the saved profile/);
  assert.match(data.checkingMessage, /^Checking…/);
  assert.equal(data.workerCheckBadge('success').tone, 'good');
  for (const kind of ['checking', 'busy', 'too_soon', 'failed']) assert.notEqual(data.workerCheckBadge(kind).tone, 'good', kind);
});
