import assert from 'node:assert/strict';
import { test } from 'node:test';
import { gpuRun, moduleLoader, readJson } from './support.mjs';

const fixture = readJson('contracts/fixtures/runs/run-api.json');
const runs = Object.fromEntries(fixture.runs.runs.map(run => [run.run_id, run]));

test('settings show what was requested, what was used, and where it came from', async t => {
  const { settingRows } = await (await moduleLoader(t))('/src/runs/details.ts');
  const { run, attempts } = gpuRun('g8');
  const used = settingRows(run, attempts[2]);
  assert.equal(used.length, attempts[2].resolved_config.resolutions.length);
  const row = field => used.find(item => item.field === field);
  assert.deepEqual(row('max_steps'), { field: 'max_steps', name: 'Steps', requested: 'Not set', resolved: '30', source: 'Recipe default' });
  assert.deepEqual(row('precision'), { field: 'precision', name: 'Precision', requested: 'Not set', resolved: 'bf16', source: 'Chosen for the hardware' });
  assert.deepEqual([row('packing').resolved, row('quantization').resolved, row('loss_target').resolved, row('epochs').resolved],
    ['Off', '4-bit', 'Assistant messages only', '—']);

  // Before checks pass, only the request is known. Unset values use the recipe's default, which isn't guessed.
  const requested = settingRows(runs.run_d, undefined);
  assert(requested.every(item => item.resolved === null));
  assert.deepEqual(requested.find(item => item.field === 'max_steps'), { field: 'max_steps', name: 'Steps', requested: '96', resolved: null, source: 'Chosen' });
  assert.deepEqual(requested.find(item => item.field === 'epochs'), { field: 'epochs', name: 'Epochs', requested: 'Recipe default', resolved: null, source: 'Recipe default' });
  // A setting this version doesn't know is still shown, and an unreadable request isn't guessed at.
  const unknown = { ...attempts[2], resolved_config: { ...attempts[2].resolved_config, resolutions: [{ field: 'new_setting', requested: 2, resolved: 2, source: 'requested' }] } };
  assert.deepEqual(settingRows(run, unknown), [{ field: 'new_setting', name: 'new_setting', requested: '2', resolved: '2', source: 'Chosen' }]);
  assert.equal(settingRows(runs.run_unreadable, undefined), null);
});

test('names that JavaScript objects already have are shown as they are', async t => {
  const { reasonName, settingName, settingRows, settingValue } = await (await moduleLoader(t))('/src/runs/details.ts');
  for (const name of ['__proto__', 'constructor', 'toString']) {
    assert.deepEqual([settingName(name), settingValue(name), reasonName(name)], [name, name, name]);
    const attempt = { resolved_config: { resolutions: [{ field: name, requested: name, resolved: name, value: name, source: name }] } };
    assert.equal(settingRows({}, attempt)[0].source, name);
  }
});

test('checks say whether they passed, failed, are still running, never finished, or haven’t loaded', async t => {
  const { checkStatus, issues } = await (await moduleLoader(t))('/src/runs/details.ts');
  const g8 = gpuRun('g8');
  const [first, refused, third] = g8.attempts;
  assert.deepEqual(checkStatus(g8.run, g8.events, g8.reports, third.attempt_id), { status: 'passed', report: g8.reports[third.attempt_id] });
  // Attempt 2 started its checks, but stopped before they finished.
  assert.deepEqual(checkStatus(g8.run, g8.events, g8.reports, refused.attempt_id), { status: 'skipped' });
  // Finished, but the full report hasn't loaded. It's never shown as passed without saying so.
  assert.deepEqual(checkStatus(g8.run, g8.events, {}, first.attempt_id), { status: 'unavailable', passed: true });
  // The current attempt hasn't finished its checks yet.
  const queued = g8.events.findIndex(event => event.attempt_id === third.attempt_id);
  assert.deepEqual(checkStatus({ ...g8.run, state: 'validating' }, g8.events.slice(0, queued + 2), {}, third.attempt_id), { status: 'pending' });

  const g1 = gpuRun('g1-no-compiler');
  const failed = checkStatus(g1.run, g1.events, g1.reports, g1.run.attempt_id);
  assert.equal(failed.status, 'failed');
  assert.deepEqual(issues(failed.report).worker.map(issue => issue.code), ['compiler_missing']);
  const report = readJson('contracts/fixtures/runs/preflight-report.json');
  const mixed = { ...report, dataset_issues: [{ code: 'invalid_value', message: 'No.', field_path: ['settings', 'seed'] }, ...report.dataset_issues] };
  const grouped = issues(mixed);
  assert.deepEqual([grouped.worker.length, grouped.rows.length, grouped.other.length], [0, 3, 1]);
  assert(grouped.rows.every(issue => issue.row));
});

test('checkpoints are newest first, with the attempts that started from each one', async t => {
  const { checkpointRows, fileSize, memory, fieldPath, reasonName, splitName } = await (await moduleLoader(t))('/src/runs/details.ts');
  const { checkpoints, attempts } = gpuRun('g8');
  const rows = checkpointRows([...checkpoints].reverse(), attempts);
  assert.deepEqual(rows.map(row => [row.checkpoint.global_step, row.attempt, row.checkpoint.available, row.startedFrom]),
    [[30, 3, true, []], [20, 3, true, []], [20, 1, true, [2]], [10, 1, false, [3]]]);
  assert.equal(checkpointRows(checkpoints, [])[0].attempt, null);

  assert.deepEqual([0, 1, 999, 1000, 45118424, 17209920, 3e12].map(fileSize),
    ['0 bytes', '1 byte', '999 bytes', '1 KB', '45.1 MB', '17.2 MB', '3 TB']);
  assert.equal(memory(8191), '8,191 MiB');
  assert.deepEqual([fieldPath(['settings', 'max_steps']), fieldPath([]), fieldPath(undefined)], ['settings.max_steps', null, null]);
  assert.deepEqual([reasonName('too_long'), reasonName('something_new'), splitName('validation'), splitName('train')],
    ['Too long', 'something_new', 'Validation', 'Training']);
});
