import assert from 'node:assert/strict';
import { test } from 'node:test';
import { gpuRun, moduleLoader } from './support.mjs';

const range = (first, last) => Array.from({ length: last - first + 1 }, (_, index) => first + index);
/** Which attempt number each point on the path came from, as runs of steps. */
function sources({ points }, attempts) {
  const numbers = new Map(attempts.map(attempt => [attempt.attempt_id, attempt.number]));
  const result = [];
  for (const point of points) {
    const number = numbers.get(point.attemptId);
    if (result.at(-1)?.attempt === number) result.at(-1).to = point.step;
    else result.push({ attempt: number, from: point.step, to: point.step });
  }
  return result;
}

test('G8 resumes attempt 1 at step 10, and never uses attempt 2 or attempt 1’s later steps', async t => {
  const { metricPath } = await (await moduleLoader(t))('/src/runs/metrics.ts');
  const { events, attempts } = gpuRun('g8');
  const [first, second, third] = attempts;
  const path = metricPath(events, attempts, third.attempt_id);
  assert.equal(path.problem, null);
  assert.deepEqual(sources(path, attempts), [{ attempt: 1, from: 1, to: 10 }, { attempt: 3, from: 11, to: 30 }]);
  assert.deepEqual(path.points.map(point => point.step), range(1, 30));
  // Attempt 1 evaluated at step 20 too, after the checkpoint that attempt 3 resumed from.
  assert.deepEqual(path.points.filter(point => point.evalLoss !== null).map(point => [point.step, point.attemptId]),
    [[10, first.attempt_id], [20, third.attempt_id], [30, third.attempt_id]]);
  // Training and evaluation values at step 10 came from separate events.
  const tenth = path.points[9];
  assert(tenth.loss !== null && tenth.evalLoss !== null && tenth.learningRate !== null);

  // Attempt 2 was refused before training, so its path is attempt 1 up to its starting checkpoint.
  const refused = metricPath(events, attempts, second.attempt_id);
  assert.deepEqual(sources(refused, attempts), [{ attempt: 1, from: 1, to: 20 }]);
  assert.deepEqual(sources(metricPath(events, attempts, first.attempt_id), attempts), [{ attempt: 1, from: 1, to: 22 }]);
});

test('G5 and the 900-step run follow their own attempts', async t => {
  const { metricPath } = await (await moduleLoader(t))('/src/runs/metrics.ts');
  const g5 = gpuRun('g5');
  const path = metricPath(g5.events, g5.attempts, g5.run.attempt_id);
  assert.deepEqual(sources(path, g5.attempts), [{ attempt: 1, from: 1, to: 30 }, { attempt: 2, from: 31, to: 120 }]);
  assert.deepEqual(path.points.map(point => point.step), range(1, 120));
  const long = gpuRun('browsers');
  const longPath = metricPath(long.events, long.attempts, long.run.attempt_id);
  assert.deepEqual(longPath.points.map(point => point.step), range(1, 900));
  assert.equal(longPath.points.filter(point => point.evalLoss !== null).length, 3);
});

test('a broken path shows only the chosen attempt, and says why', async t => {
  const { metricPath } = await (await moduleLoader(t))('/src/runs/metrics.ts');
  const { events, attempts } = gpuRun('g8');
  const third = attempts[2];
  const only = [{ attempt: 3, from: 11, to: 30 }];
  const check = (path, pattern) => {
    assert.match(path.problem, pattern);
    assert.deepEqual(sources(path, attempts), only);
    assert.deepEqual(path.segments, [{ attemptId: third.attempt_id, after: 10, upTo: null }]);
  };

  const missing = events.filter(event => event.payload.checkpoint_id !== third.start_checkpoint_id);
  check(metricPath(missing, attempts, third.attempt_id), /attempt 3 started from isn’t in this run’s history/);
  // The attempts haven't loaded, so there's no way to know where any attempt started.
  const unknown = metricPath(events, [], third.attempt_id);
  assert.match(unknown.problem, /haven’t loaded/);
  assert.deepEqual(unknown.points.map(point => point.step), range(11, 30));
  // The attempt says it started at another step.
  const moved = events.map(event => (event.attempt_id === third.attempt_id && event.payload.type === 'attempt_pinned'
    ? { ...event, payload: { ...event.payload, start_step: 12 } } : event));
  const shifted = metricPath(moved, attempts, third.attempt_id);
  assert.match(shifted.problem, /doesn’t match/);
  assert.deepEqual(shifted.points.map(point => point.step), range(13, 30));

  // Two attempts that each start from the other's checkpoint.
  const saved = (attempt, id, step) => ({ attempt_id: attempt, sequence: 0, payload: { type: 'checkpoint_saved', checkpoint_id: id, global_step: step } });
  const loop = [
    { attempt_id: 'a', number: 1, start_checkpoint_id: 'from-b' }, { attempt_id: 'b', number: 2, start_checkpoint_id: 'from-a' },
  ];
  for (const steps of [[5, 5], [5, 9], [9, 5]]) {
    const path = metricPath([saved('a', 'from-a', steps[0]), saved('b', 'from-b', steps[1])], loop, 'b');
    assert.match(path.problem, /^Attempt [12]’s starting step doesn’t match its checkpoint/, String(steps));
  }
});

test('several retries follow each checkpoint back to the beginning', async t => {
  const { metricPath, latest } = await (await moduleLoader(t))('/src/runs/metrics.ts');
  const metric = (attempt, step, values) => ({ attempt_id: attempt, payload: { type: 'metric', step, epoch: step / 10, ...values } });
  const saved = (attempt, id, step) => ({ attempt_id: attempt, payload: { type: 'checkpoint_saved', checkpoint_id: id, global_step: step } });
  const pinned = (attempt, step) => ({ attempt_id: attempt, payload: { type: 'attempt_pinned', start_step: step } });
  const events = [
    pinned('a1', 0), ...range(1, 8).map(step => metric('a1', step, { loss: step })), saved('a1', 'c4', 4), saved('a1', 'c8', 8),
    // Attempt 2 resumes from step 4, saves at 6, then stops at step 7.
    pinned('a2', 4), ...range(5, 7).map(step => metric('a2', step, { loss: 20 + step })), saved('a2', 'c6', 6),
    // Attempt 3 resumes attempt 2 at step 6. A training and an evaluation event share a step.
    pinned('a3', 6), metric('a3', 7, { loss: 37 }), metric('a3', 7, { loss: null, eval_loss: 1.5 }), metric('a3', 8, { loss: 38, eval_loss: null }),
    metric('a3', 8, { loss: 39 }),
  ];
  const attempts = [
    { attempt_id: 'a1', number: 1, start_checkpoint_id: null }, { attempt_id: 'a2', number: 2, start_checkpoint_id: 'c4' },
    { attempt_id: 'a3', number: 3, start_checkpoint_id: 'c6' },
  ];
  const path = metricPath(events, attempts, 'a3');
  assert.equal(path.problem, null);
  assert.deepEqual(sources(path, attempts), [{ attempt: 1, from: 1, to: 4 }, { attempt: 2, from: 5, to: 6 }, { attempt: 3, from: 7, to: 8 }]);
  assert.deepEqual(path.points.map(point => point.loss), [1, 2, 3, 4, 25, 26, 37, 39]);
  // A missing value never replaces a saved one, but a later value does.
  assert.deepEqual([path.points[6].evalLoss, path.points[7].evalLoss], [1.5, null]);
  assert.deepEqual(latest(path.points).evalLoss, { value: 1.5, step: 7 });
  assert.deepEqual(latest(path.points).loss, { value: 39, step: 8 });
  // A new attempt that hasn't recorded anything yet shows only the steps it continues.
  const fresh = metricPath(events, [...attempts, { attempt_id: 'a4', number: 4, start_checkpoint_id: 'c8' }], 'a4');
  assert.deepEqual(sources(fresh, attempts), [{ attempt: 1, from: 1, to: 8 }]);
  assert.equal(latest([]).step, null);
});

test('lines never join across missing steps, and thinning keeps the first, last, lowest and highest values', async t => {
  const { lines, thin } = await (await moduleLoader(t))('/src/runs/metrics.ts');
  const point = (step, loss, evalLoss = null) => ({ step, loss, evalLoss });
  const points = [...range(1, 5).map(step => point(step, step)), ...range(9, 12).map(step => point(step, step, step % 3 ? null : step))];
  assert.deepEqual(lines(points, 'loss').map(line => line.points.map(item => item.step)), [range(1, 5), range(9, 12)]);
  // Evaluation every three steps is normal, not missing.
  assert.deepEqual(lines(points, 'evalLoss').map(line => line.points.map(item => item.step)), [[9, 12]]);
  assert.deepEqual(lines([], 'loss'), []);

  const values = range(1, 1000).map(step => ({ step, value: Math.sin(step / 40) + (step === 500 ? 5 : 0) - (step === 777 ? 5 : 0) }));
  const thinned = thin({ points: values }, 200);
  assert(thinned.points.length <= 200, String(thinned.points.length));
  assert.deepEqual([thinned.points[0], thinned.points.at(-1)], [values[0], values.at(-1)]);
  const all = values.map(item => item.value);
  const kept = thinned.points.map(item => item.value);
  assert.deepEqual([Math.min(...kept), Math.max(...kept)], [Math.min(...all), Math.max(...all)]);
  assert(thinned.points.every((item, index) => index === 0 || item.step > thinned.points[index - 1].step));
  assert.equal(thin({ points: values.slice(0, 10) }, 200).points.length, 10);
});

test('the loss axis always reaches the highest value, and tiny losses stay readable', async t => {
  const { linearTicks, formatValue } = await (await moduleLoader(t))('/src/runs/loss-chart.tsx');
  // G8's highest training loss is about 1.6, which a top tick of 1.5 would cut off.
  assert.deepEqual(linearTicks(1.62), [0, 0.5, 1, 1.5, 2]);
  assert.deepEqual(linearTicks(0.3), [0, 0.1, 0.2, 0.3]);
  assert.deepEqual(linearTicks(30, 5), [0, 10, 20, 30]);
  assert.deepEqual(linearTicks(900, 5), [0, 200, 400, 600, 800, 1000]);
  assert.deepEqual([linearTicks(0), linearTicks(Number.NaN)], [[0, 1], [0, 1]]);
  for (const top of [0.0007, 1.62, 13, 99, 120, 916]) {
    const ticks = linearTicks(top);
    assert(ticks.at(-1) >= top && ticks.at(-2) < top, String(top));
  }
  assert.deepEqual([1.3727777, 0.0121, 0.00026903540128841996, 0, 30].map(formatValue), ['1.373', '0.0121', '2.69E-4', '0', '30']);
});
