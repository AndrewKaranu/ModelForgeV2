import assert from 'node:assert/strict';
import { test } from 'node:test';
import { gpuRun, moduleLoader, readJson } from './support.mjs';

const fixture = readJson('contracts/fixtures/runs/run-api.json');
const runs = Object.fromEntries(fixture.runs.runs.map(run => [run.run_id, run]));
const history = fixture.events.events;

test('run links open exactly one run, and anything else is not found', async t => {
  const { parseRunRoute, runPath } = await (await moduleLoader(t))('/src/runs/run-ui.ts');
  for (const id of ['run_e', 'a/b', 'a b', 'café ☕', '100%', '?x#y', '%2F', 'settings']) {
    assert.deepEqual(parseRunRoute(runPath(id)), { page: 'run', runId: id, tab: 'overview' }, id);
    for (const tab of ['overview', 'settings', 'checkpoints', 'model', 'output']) {
      assert.deepEqual(parseRunRoute(runPath(id, tab)), { page: 'run', runId: id, tab }, `${id} ${tab}`);
    }
  }
  assert.equal(runPath('a/b', 'model'), '#/runs/a%2Fb/model');
  assert.equal(runPath('run_e', 'overview'), '#/runs/run_e');
  for (const hash of ['#/runs', '#/runs/']) assert.deepEqual(parseRunRoute(hash), { page: 'list' }, hash);
  // "new" is the start form, never a run.
  assert.deepEqual(parseRunRoute('#/runs/new'), { page: 'start' });
  for (const hash of [
    '#/runs/run_e/', '#/runs//run_e', '#/runs/%', '#/runs/%E0%A4%A', '#/runs/.', '#/runs/..', '#/runs/%2E%2E',
    // Overview has no tab name.
    '#/runs/run_e/overview', '#/runs/run_e/output/x', '#/runs/run_e/Settings', '#/runs/run_e/settings/', '#/runs/run_e/model/x',
    '#/runs/new/settings', '#/runs/%2E%2E/model', '#/runs/run_e/constructor', '#/runs/run_e/__proto__',
  ]) assert.deepEqual(parseRunRoute(hash), { page: 'not-found' }, hash);
  for (const hash of ['', '#/data', '#/data/import', '#/runsomething']) assert.equal(parseRunRoute(hash), null, hash);
});

test('every example run shows its saved state, and its worker separately', async t => {
  const ui = await (await moduleLoader(t))('/src/runs/run-ui.ts');
  const label = 'support-assistant-r32';
  const expected = {
    run_queued: [label, 'Queued', 'Waiting for a worker', null, true],
    run_training: [label, 'Training', 'Worker connected', null, true],
    run_unreachable: [label, 'Training', 'The worker hasn’t been heard from', null, true],
    run_stopping: [label, 'Cancelled', 'The worker is still stopping', 'A cancelled run can’t be resumed.', true],
    run_interrupted: [label, 'Interrupted', 'The worker has stopped', 'This run can be retried.', false],
    run_e: [label, 'Training', 'Worker connected', null, true],
    run_waiting: [label, 'Queued', 'Waiting for the previous worker to stop', null, true],
    run_bad_worker: [label, 'Interrupted', 'The worker has stopped', 'This run can be retried.', false],
    run_d: [label, 'Failed', 'The worker has stopped',
      'This run can’t be retried. Fix the problem, then start a new run.', false],
    run_trained: [label, 'Succeeded', 'The worker has stopped', null, false],
    run_cpu_active: ['CPU test run', 'Running', null, null, true],
    run_cpu: ['CPU test run', 'Succeeded', null, null, false],
    run_unreadable: ['Training run', 'Failed', 'No worker contact',
      'This run can’t be retried. Fix the problem, then start a new run.', false],
  };
  assert.deepEqual(Object.keys(runs).toSorted(), Object.keys(expected).toSorted());
  for (const [id, run] of Object.entries(runs)) {
    const worker = ui.workerStatus(run);
    assert.deepEqual([
      ui.runName(run), ui.stateStatus(run.state, run.kind).label, worker?.label ?? null, ui.nextStep(run), ui.isLive(run),
    ], expected[id], id);
    assert.equal(worker?.lastContact ?? null, run.worker?.last_contact_at ?? null, id);
  }
});

test('the worker never changes the training state', async t => {
  const ui = await (await moduleLoader(t))('/src/runs/run-ui.ts');
  const contact = health => health && { worker_id: 'local', health, last_contact_at: '2026-11-28T10:00:00Z' };
  for (const state of ['queued', 'validating', 'running', 'finalizing', 'succeeded', 'failed', 'cancelled', 'interrupted']) {
    const seen = new Set();
    for (const health of [null, 'connected', 'stale', 'disconnected']) {
      for (const worker_active of [true, false]) {
        const run = { ...runs.run_training, state, worker: contact(health), worker_active };
        seen.add(JSON.stringify([
          ui.stateStatus(run.state, run.kind), ui.hasEnded(run), ui.nextStep(run), ui.stages(run, history, run.attempt_id),
        ]));
        if (worker_active) assert(ui.isLive(run));
      }
    }
    assert.equal(seen.size, 1, state);
  }
  // A normal exit isn't a warning, but a lost worker is.
  assert.equal(ui.workerStatus(runs.run_trained).tone, 'neutral');
  assert.equal(ui.workerStatus(runs.run_unreachable).tone, 'warning');
  assert.equal(ui.workerStatus({ ...runs.run_training, worker: contact('stale') }).label, 'No recent contact from the worker');
  assert.equal(ui.workerStatus({ ...runs.run_training, worker: null }).label, 'Waiting for the worker’s first contact');
});

const statuses = list => Object.fromEntries(list.map(stage => [stage.label, stage.status]));

test('stages come only from the events of one attempt', async t => {
  const { stages, attemptState } = await (await moduleLoader(t))('/src/runs/run-ui.ts');
  const g8 = gpuRun('g8');
  const [first, refused, last] = g8.attempts.map(attempt => attempt.attempt_id);
  assert.deepEqual(statuses(stages(g8.run, g8.events, first)), {
    Queued: 'complete', Checks: 'complete', Training: 'stopped', Verifying: 'pending', Done: 'pending',
  });
  // This attempt was refused before it trained, even though the other two did train.
  assert.deepEqual(statuses(stages(g8.run, g8.events, refused)), {
    Queued: 'complete', Checks: 'stopped', Training: 'pending', Verifying: 'pending', Done: 'pending',
  });
  assert.deepEqual(new Set(Object.values(statuses(stages(g8.run, g8.events, last)))), new Set(['complete']));
  assert.deepEqual([first, refused, last].map(id => attemptState(g8.run, g8.events, id)),
    ['interrupted', 'interrupted', 'succeeded']);

  // Before events load, only the run's saved state is known.
  assert.deepEqual(statuses(stages(runs.run_training, [], 'att_training1')), {
    Queued: 'pending', Checks: 'pending', Training: 'current', Verifying: 'pending', Done: 'pending',
  });
  assert.deepEqual(statuses(stages(runs.run_trained, [], 'att_trained1')), {
    Queued: 'pending', Checks: 'pending', Training: 'pending', Verifying: 'pending', Done: 'complete',
  });
  assert.equal(runs.run_trained.attempt_id, 'att_trained1');
  assert.equal(attemptState(runs.run_e, [], 'att_e1'), null);
  assert.deepEqual(Object.keys(statuses(stages(runs.run_cpu, [], 'att_cpu1'))),
    ['Queued', 'Checks', 'Running', 'Finishing', 'Done']);

  // Cancelling an interrupted run doesn't change where it stopped.
  const cancelled = { ...g8.run, state: 'cancelled', attempt_id: refused };
  const change = (from_state, to_state) => ({ attempt_id: refused, payload: { type: 'state_changed', from_state, to_state } });
  const events = [change('interrupted', 'queued'), change('queued', 'validating'), change('validating', 'interrupted'),
    change('interrupted', 'cancelled')];
  assert.equal(statuses(stages(cancelled, events, refused)).Checks, 'stopped');
});

test('progress uses only the current attempt, and never guesses the total', async t => {
  const { progress } = await (await moduleLoader(t))('/src/runs/run-ui.ts');
  const g5 = gpuRun('g5');
  assert.equal(progress(g5.run, g5.events, g5.attempts), 'Step 120 of 120');
  const second = g5.run.attempt_id;
  const pinned = g5.events.findIndex(event => event.attempt_id === second && event.payload.type === 'attempt_pinned');
  // The first attempt had reached step 34, but this one restarts from step 30.
  assert.equal(progress(g5.run, g5.events.slice(0, pinned), g5.attempts), null);
  assert.equal(progress(g5.run, g5.events.slice(0, pinned + 1), g5.attempts), 'Starting from step 30');
  const later = g5.events.findIndex(event => event.attempt_id === second && event.payload.type === 'metric');
  assert.equal(progress(g5.run, g5.events.slice(0, later + 1), g5.attempts), 'Step 31 of 120');
  assert.equal(progress(g5.run, g5.events.slice(0, later + 1), []), 'Step 31');

  const byEpoch = g5.attempts.map(attempt => ({
    ...attempt, resolved_config: { ...attempt.resolved_config, settings: { max_steps: null, epochs: 3 } },
  }));
  const { epoch } = g5.events[later].payload;
  assert.equal(progress(g5.run, g5.events.slice(0, later + 1), byEpoch), `Step 31 · Epoch ${epoch.toFixed(1)} of 3`);
});

test('activity is newest first, and leaves out metrics', async t => {
  const { activity } = await (await moduleLoader(t))('/src/runs/run-ui.ts');
  const g8 = gpuRun('g8');
  const all = activity(g8.events, 'sft', null);
  assert.equal(all.length, g8.events.filter(event => event.payload.type !== 'metric').length);
  assert.deepEqual(all.map(item => item.sequence), all.map(item => item.sequence).toSorted((a, b) => b - a));
  assert.equal(all[0].title, 'Run succeeded');
  assert.equal(all.at(-1).title, 'Run queued');
  const refused = activity(g8.events, 'sft', g8.attempts[1].attempt_id);
  assert.deepEqual(refused.map(item => item.title), ['Run interrupted', 'Checks started', 'Retry queued']);
  assert.match(refused[0].details[0], /missing or damaged/);
  const titles = all.map(item => item.title);
  for (const title of [
    'Training started', 'Verifying the model', 'Model saved', 'Checks passed', 'Starting from the beginning',
    'Resuming from step 10', 'Checkpoint saved at step 10', 'Resuming from step 10 of 30.',
  ]) assert(titles.includes(title), title);

  // The event can list only some dataset problems, so use its total.
  const failed = activity([{ sequence: 1, attempt_id: 'a', at: '2026-11-28T10:00:00Z', payload: {
    type: 'preflight_completed', passed: false, worker_issues: [{ code: 'gpu_busy', message: 'The GPU is busy.' }],
    dataset_issues: [], total_dataset_issues: 120,
  } }], 'sft', null);
  assert.deepEqual([failed[0].title, failed[0].details],
    ['Checks found 121 problems', ['The GPU is busy.', '120 dataset problems']]);
  const cpu = kind => activity([{ sequence: 1, attempt_id: 'a', at: '', payload: { type: 'artifact_ready' } }], kind, null);
  assert.deepEqual([cpu('cpu_test')[0].title, cpu('sft')[0].title], ['Test result saved', 'Model saved']);
});

test('request errors never show raw browser errors', async t => {
  const { controllerUnavailable, errorCode, requestError } = await (await moduleLoader(t))('/src/requests.ts');
  const failed = new Response('', { status: 503 });
  const typed = { code: 'run_storage_unavailable', message: 'Run storage is unavailable.' };
  assert.equal(requestError({ error: typed, response: failed }, 'Fallback'), typed.message);
  assert.equal(errorCode({ error: typed }), 'run_storage_unavailable');
  assert.equal(requestError({ error: 'private details', response: failed }, 'Fallback'), 'Fallback');
  assert.equal(requestError({ error: new TypeError('private details') }, 'Fallback'), controllerUnavailable);
  // A connection can drop after a successful response starts.
  assert.equal(requestError({ error: new TypeError('private details'), response: new Response('') }, 'Fallback'),
    controllerUnavailable);
  // But if all of it arrived and it isn't valid JSON, the controller did answer.
  assert.equal(requestError({ error: new SyntaxError('private details'), response: new Response('') }, 'Fallback'), 'Fallback');
  // A browser timeout has a code too, but it's a number.
  const timeout = new DOMException('private details', 'TimeoutError');
  assert.equal(typeof timeout.code, 'number');
  assert.equal(errorCode({ error: timeout }), null);
  assert.equal(requestError({ error: timeout, response: failed }, 'Fallback'), 'Fallback');
});
