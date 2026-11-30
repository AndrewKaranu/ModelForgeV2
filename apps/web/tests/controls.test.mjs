import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { gpuRun, moduleLoader, readJson } from './support.mjs';

const examples = readJson('contracts/fixtures/runs/run-api.json').runs.runs;
const error = code => ({ code, message: code, retryable: true });

/** A run with these attempts. Each is [start checkpoint, error code, whether it trained]. */
function history(...parts) {
  const attempts = parts.map(([start], index) => ({ attempt_id: `a${index + 1}`, number: index + 1, start_checkpoint_id: start }));
  const events = parts.flatMap(([, code, trained], index) => [
    ...(trained ? [{ type: 'metric', step: 1 }] : []),
    { type: 'state_changed', from_state: 'validating', to_state: 'interrupted', error: error(code) },
  ].map(payload => ({ attempt_id: `a${index + 1}`, payload })));
  return { run: { kind: 'sft', state: 'interrupted', attempt_id: attempts.at(-1).attempt_id, attempt_number: attempts.length }, attempts, events };
}

const checkpoint = (attempt, step, available = true) => ({
  checkpoint_id: `${attempt}-${step}`, attempt_id: attempt, global_step: step, created_at: '2026-11-30T00:00:00Z', available,
});

test('runs can be cancelled until they end, and only interrupted runs can be retried', async t => {
  const { cancelEffect, canCancel, canRetry } = await (await moduleLoader(t))('/src/runs/controls.ts');
  for (const run of examples) {
    const final = ['succeeded', 'failed', 'cancelled'].includes(run.state);
    assert.deepEqual([canCancel(run), canRetry(run)], [!final, run.state === 'interrupted'], run.run_id);
  }
  const effect = (kind, state) => cancelEffect({ kind, state });
  assert.equal(effect('sft', 'queued'), 'This attempt won’t start.');
  assert.equal(effect('sft', 'interrupted'), 'You won’t be able to retry it.');
  assert.equal(effect('sft', 'finalizing'), 'Training stops, and no model is saved.');
  assert.equal(effect('cpu_test', 'running'), 'The test stops, and no result is saved.');
});

test('after G8’s newest checkpoint was refused, the user has to choose, and it’s marked', async t => {
  const { retryRequest, startOptions } = await (await moduleLoader(t))('/src/runs/controls.ts');
  const saved = gpuRun('g8');
  const [first, second] = saved.attempts;
  const checkpoints = saved.checkpoints.filter(item => item.attempt_id === first.attempt_id)
    .map(item => ({ ...item, available: true })).toSorted((a, b) => b.global_step - a.global_step);
  const at = (attempt, last) => startOptions(
    { ...saved.run, state: 'interrupted', attempt_id: attempt.attempt_id, attempt_number: attempt.number },
    saved.attempts.slice(0, attempt.number), checkpoints, saved.events.slice(0, last));

  const before = at(first, 33);
  assert.deepEqual(before.options.map(option => [option.step, option.attempt, option.refusedBy]), [[20, 1, null], [10, 1, null], [0, null, null]]);
  assert.deepEqual([before.suggested, before.reason], [checkpoints[0].checkpoint_id, null]);

  // The controller's `latest` would use the same damaged checkpoint again.
  const after = at(second, 36);
  assert.deepEqual(after.options.map(option => [option.step, option.refusedBy]), [[20, 2], [10, null], [0, null]]);
  assert.deepEqual([after.suggested, after.reason], [null, 'Attempt 2 couldn’t start from the step 20 checkpoint.']);

  assert.deepEqual(retryRequest(after.options[1].id), { start_from: 'checkpoint', checkpoint_id: checkpoints[1].checkpoint_id });
  assert.deepEqual(retryRequest(after.options[2].id), { start_from: 'beginning' });
});

test('the suggestion follows the current attempt, never a checkpoint the user skipped', async t => {
  const { startOptions } = await (await moduleLoader(t))('/src/runs/controls.ts');
  const suggest = ({ run, attempts, events }, checkpoints) => {
    const { suggested, reason } = startOptions(run, attempts, checkpoints, events);
    return [suggested, reason];
  };
  // A later step from an earlier attempt isn't the newest checkpoint of this one.
  const own = history([null, 'runtime_error', true], ['a1-10', 'runtime_error', true]);
  assert.deepEqual(suggest(own, [checkpoint('a2', 15), checkpoint('a1', 20), checkpoint('a1', 10)]), ['a2-15', null]);
  // Without one of its own, it's where the attempt started. Newest means saved last.
  assert.deepEqual(suggest(own, [checkpoint('a1', 20), checkpoint('a1', 10)]), ['a1-10', null]);
  assert.deepEqual(suggest(own, [checkpoint('a2', 15, false), checkpoint('a1', 10)]), ['a1-10', null]);
  // A removed start is never replaced with something else.
  assert.deepEqual(suggest(own, [checkpoint('a1', 20), checkpoint('a1', 10, false)]),
    [null, 'The checkpoint that attempt 2 started from was removed.']);
  const restarted = history([null, 'runtime_error', true], [null, 'worker_incompatible', false]);
  assert.deepEqual(suggest(restarted, [checkpoint('a1', 20)]), ['', null]);
  // Nothing is suggested until the current attempt has loaded.
  assert.deepEqual(suggest({ ...own, attempts: own.attempts.slice(0, 1) }, [checkpoint('a1', 20)]), [null, null]);
  assert.deepEqual(startOptions({ ...own.run, kind: 'cpu_test' }, [], [checkpoint('a1', 20)], []).options.map(option => option.id), ['']);
});

test('only an attempt that never trained can have refused its starting checkpoint', async t => {
  const { startOptions } = await (await moduleLoader(t))('/src/runs/controls.ts');
  const refusedBy = (...parts) => {
    const { run, attempts, events } = history([null, 'runtime_error', true], ...parts);
    return startOptions(run, attempts, [checkpoint('a1', 10)], events).options[0].refusedBy;
  };
  for (const code of ['checkpoint_invalid', 'checkpoint_incompatible']) {
    assert.equal(refusedBy(['a1-10', code, false]), 2, code);
    // It trained, so saving a later checkpoint failed instead.
    assert.equal(refusedBy(['a1-10', code, true]), null, code);
    // It never tried this checkpoint.
    assert.equal(refusedBy([null, code, false]), null, code);
  }
  assert.equal(refusedBy(['a1-10', 'worker_disconnected', false]), null);
  // A later attempt that trained from it shows that it works. One that never reached it shows nothing.
  assert.equal(refusedBy(['a1-10', 'checkpoint_invalid', false], ['a1-10', 'runtime_error', true]), null);
  assert.equal(refusedBy(['a1-10', 'checkpoint_invalid', false], ['a1-10', 'worker_incompatible', false]), 2);
  assert.equal(refusedBy(['a1-10', 'checkpoint_invalid', false], ['a1-10', 'checkpoint_incompatible', false]), 3);
});

test('only progress made after loading a checkpoint shows that it works', async t => {
  const { startOptions } = await (await moduleLoader(t))('/src/runs/controls.ts');
  // As if attempt 3 resumed from the last step, which records no measurements.
  const refusedBy = payload => {
    const { run, attempts, events } = history(
      [null, 'runtime_error', true], ['a1-10', 'checkpoint_invalid', false], ['a1-10', 'artifact_invalid', false]);
    return startOptions(run, attempts, [checkpoint('a1', 10)], [...events, { attempt_id: 'a3', payload }]).options[0].refusedBy;
  };
  for (const payload of [
    { type: 'state_changed', from_state: 'running', to_state: 'finalizing' }, { type: 'checkpoint_saved' }, { type: 'metric' },
  ]) assert.equal(refusedBy(payload), null, payload.type);
  // These happen before the worker loads the checkpoint, so it could still be refused.
  for (const payload of [
    { type: 'attempt_pinned' }, { type: 'preflight_completed' }, { type: 'log' },
    { type: 'state_changed', from_state: 'validating', to_state: 'running' },
  ]) assert.equal(refusedBy(payload), 2, payload.type);
});

test('an attempt can only produce output until its worker has stopped', async t => {
  const { canProduceOutput } = await (await moduleLoader(t))('/src/runs/controls.ts');
  const run = (state, worker_active) => ({ attempt_id: 'a2', state, worker_active });
  assert.equal(canProduceOutput(run('queued', false), 'a2', undefined), true);
  assert.equal(canProduceOutput(run('cancelled', true), 'a2', undefined), true);
  assert.equal(canProduceOutput(run('interrupted', false), 'a2', undefined), false);
  // An earlier attempt doesn't depend on the current one, once its details have loaded.
  const earlier = (launched_at, released_at) => canProduceOutput(run('running', true), 'a1', { launched_at, released_at });
  assert.deepEqual([earlier('1', null), earlier('1', '2'), earlier(null, null)], [true, false, false]);
  assert.deepEqual([true, false].map(active => canProduceOutput(run('queued', active), 'a1', undefined)), [true, false]);
});

test('the retry panel never chooses a start by itself when one was refused or the details aren’t ready', async t => {
  const load = await moduleLoader(t);
  const { RetryPanel } = await load('/src/runs/run-controls.tsx');
  const { emptyRun } = await load('/src/runs/run-data.ts');
  const render = ({ run, attempts, events }, checkpoints, change = {}) => renderToStaticMarkup(createElement(RetryPanel, {
    run, snapshot: { ...emptyRun, run, attempts, events, checkpoints, detailsReady: true, ...change },
    busy: false, onConfirm: () => {}, onClose: () => {},
  }));
  const stopped = history([null, 'runtime_error', true]);
  const checkpoints = [checkpoint('a1', 20), checkpoint('a1', 10)];
  const ready = render(stopped, checkpoints);
  assert.match(ready, /aria-disabled="false">Start attempt 2 from step 20</);
  assert.match(ready, /checked=""[^>]*value="a1-20"|value="a1-20"[^>]*checked=""/);

  const refused = render(history([null, 'runtime_error', true], ['a1-20', 'checkpoint_invalid', false]), checkpoints);
  assert.doesNotMatch(refused, /checked=""/);
  assert.match(refused, /aria-disabled="true"[^>]*>Start attempt 3</);
  assert.match(refused, /Attempt 2 couldn’t start from the step 20 checkpoint\. Choose where to start\./);

  const loading = render(stopped, checkpoints, { detailsReady: false });
  assert.doesNotMatch(loading, /type="radio"/);
  assert.match(loading, /aria-disabled="true"[^>]*>Start attempt 2</);
  const offline = render(stopped, checkpoints, { problem: { offline: true, message: 'Offline' } });
  assert.match(offline, /aria-disabled="true"[^>]*>Start attempt 2 from step 20</);
  assert.match(render({ ...stopped, run: { ...stopped.run, worker_active: true } }, checkpoints), /The previous worker is still stopping\./);
});

test('earlier warnings stay on the page while another request is pending', async t => {
  const load = await moduleLoader(t);
  const { RunControls } = await load('/src/runs/run-controls.tsx');
  const { emptyRun } = await load('/src/runs/run-data.ts');
  const { run } = history([null, 'runtime_error', true]);
  const render = action => renderToStaticMarkup(createElement(RunControls, {
    run, snapshot: { ...emptyRun, run, action }, heading: { current: null }, onCancel: () => {}, onRetry: () => {},
  }));
  for (const status of ['sending', 'checking']) {
    const html = render({ kind: 'cancel', status, message: null, warning: 'It could still arrive.', uncertain: false });
    assert.match(html, /role="status">Cancelling the run…<\/p><p class="notice">It could still arrive\.<\/p>/, status);
  }
  // Once it's finished, the message includes the warning.
  const html = render({ kind: 'cancel', status: 'finished', message: 'It could still arrive.', warning: null, uncertain: true });
  assert.equal(html.split('It could still arrive.').length, 2);
});
