import assert from 'node:assert/strict';
import { test } from 'node:test';
import { moduleLoader, readJson } from './support.mjs';

const recipe = readJson('runtimes/unsloth/recipes/llama-3.2-1b-instruct-qlora.json');
const ref = (dataset, version = `${dataset}-v1`) => ({
  dataset_id: dataset, version_id: version, manifest: { sha256: 'a'.repeat(64), size_bytes: 10 },
});
const failed = (status, error) => ({ error, response: new Response('', { status }) });

async function load(t) {
  const load = await moduleLoader(t);
  return { ...(await load('/src/experiments/experiment-data.ts')), ...(await load('/src/runs/start-run.ts')) };
}

const step = (stage, dataset, state = null, extra = {}) => ({
  stage, dataset: ref(dataset), run_id: state ? `${stage}-${dataset}` : null, state, worker_active: false, blocked: false, error: null, ...extra,
});

function view(steps, extra = {}) {
  return {
    experiment_id: 'e1', revision_id: 'r1', number: 1, mode: 'automatic', baseline_quantization: '4bit',
    created_at: '2026-12-07T12:00:00Z', cancel_requested: false, superseded: false, approvals: [], phase: 'baseline',
    actions: [], revise_waiting: false, steps,
    inputs: {
      schema_version: 1, mode: 'automatic', max_new_tokens: 256, suites: [ref('s1'), ref('s2')],
      training: { schema_version: 1, method: 'sft_lora', recipe: { recipe_id: recipe.recipe_id, recipe_version: recipe.recipe_version }, train_dataset: ref('train'), settings: {} },
    },
    ...extra,
  };
}

test('experiment routes are parsed strictly', async t => {
  const { parseExperimentRoute, experimentPath, revisePath } = await load(t);
  assert.deepEqual(parseExperimentRoute('#/experiments'), { page: 'list' });
  assert.deepEqual(parseExperimentRoute('#/experiments/new'), { page: 'start', revise: null });
  assert.deepEqual(parseExperimentRoute(revisePath('r 1')), { page: 'start', revise: 'r 1' });
  assert.deepEqual(parseExperimentRoute(experimentPath('a/b')), { page: 'experiment', revisionId: 'a/b' });
  for (const hash of ['#/experiments/x/y', '#/experiments/..', '#/experiments/%E0', '#/experiments/new?other=1']) {
    assert.deepEqual(parseExperimentRoute(hash), { page: 'not-found' }, hash);
  }
  assert.equal(parseExperimentRoute('#/runs'), null);
});

test('the form needs 1 to 4 distinct suites that differ from the training data, and a reply limit', async t => {
  const { checkExperiment, emptyExperiment } = await load(t);
  const form = {
    ...emptyExperiment, training: { ...emptyExperiment.training, trainId: 'train', validationId: 'val' },
    trainVersion: 'train-v1', validationVersion: 'val-v1', suites: [{ datasetId: 's1', versionId: 's1-v1' }],
  };
  assert.deepEqual(checkExperiment(form), {});
  assert.deepEqual(checkExperiment({
    ...form, tokens: '0',
    suites: [{ datasetId: 's1', versionId: 's1-v1' }, { datasetId: 's1', versionId: 's1-v1' }, { datasetId: 'train', versionId: 'train-v1' }, { datasetId: '', versionId: '' }],
  }), {
    'suite-1': 'This version is already a suite.',
    'suite-2': 'Choose a version different from the training and validation data.',
    'suite-3': 'Choose a saved suite version.',
    tokens: 'Enter a whole number from 1 to 2048.',
  });
  assert.equal(checkExperiment({ ...form, suites: [] }).suites, 'Choose from 1 to 4 test suites.');
  assert.equal(checkExperiment({ ...form, suites: Array.from({ length: 5 }, (_, i) => ({ datasetId: `s${i}`, versionId: 'v' })) }).suites,
    'Choose from 1 to 4 test suites.');
  assert.equal(checkExperiment({ ...form, tokens: '2049' }).tokens, 'Enter a whole number from 1 to 2048.');
  assert.equal(checkExperiment({ ...form, tokens: '1.5' }).tokens, 'Enter a whole number from 1 to 2048.');
});

test('one dataset can supply the training and validation versions if they differ, while a run still refuses it', async t => {
  const { buildExperiment, buildRequest, checkExperiment, chooseRecipe, emptyExperiment } = await load(t);
  const training = chooseRecipe({ ...emptyExperiment.training, trainId: 'train', validationId: 'train' }, recipe);
  const form = { ...emptyExperiment, training, trainVersion: 'train-v2', validationVersion: 'train-v1', suites: [{ datasetId: 's1', versionId: 's1-v1' }] };
  const built = buildExperiment(form, recipe);
  assert.deepEqual(built.problems, {});
  assert.equal(built.request?.kind, 'sft');
  assert.equal(buildExperiment({ ...form, validationVersion: 'train-v2' }, recipe).problems.validation, 'Choose a different version, or none.');
  assert.equal(checkExperiment({ ...form, validationVersion: '' }).validation, 'Choose a saved version.');
  // Other training problems still arrive, on their field.
  assert.equal(buildExperiment({ ...form, training: { ...training, length: { unit: 'steps', value: '0' } } }, recipe).problems.length, 'Enter a whole number greater than 0.');
  // The standalone run form picks whole datasets, so there it stays refused.
  const standalone = buildRequest(training, recipe);
  assert.deepEqual([standalone.problems.validation, standalone.request], ['Choose a different dataset, or none.', null]);
  assert.deepEqual(buildRequest(training, recipe, { sameDataset: 'allowed' }).problems, {});
});

test('server problems are placed on the field they name', async t => {
  const { experimentFieldFor } = await load(t);
  const at = field_path => experimentFieldFor({ code: 'invalid_value', message: 'x', field_path });
  assert.equal(at(['suites', 2]), 'suite-2');
  assert.equal(at(['suites']), 'suites');
  assert.equal(at(['max_new_tokens']), 'tokens');
  assert.equal(at(['training', 'settings', 'lora_r']), 'lora_r');
  assert.equal(at(['training', 'settings', 'max_steps']), 'length');
  assert.equal(at(['training', 'train_dataset']), 'train');
  assert.equal(at(['settings', 'learning_rate']), 'learning_rate');
  assert.equal(at(['training']), null);
  assert.equal(at([]), null);
});

test('a revision’s inputs fill the form, and building it again sends the same training request', async t => {
  const { formFrom, buildRequest, withDatasets } = await load(t);
  const training = {
    schema_version: 1, method: 'sft_lora', output_label: 'Helper', acknowledge_unverified_recipe: false,
    recipe: { recipe_id: recipe.recipe_id, recipe_version: recipe.recipe_version },
    train_dataset: ref('train'), validation_dataset: ref('val'), settings: { max_steps: 4, lora_r: 32 },
  };
  const form = formFrom({ schema_version: 1, mode: 'manual', training, suites: [ref('s1'), ref('s2', 's2-v3')], max_new_tokens: 64 }, recipe);
  assert.equal(form.mode, 'manual');
  assert.deepEqual(form.suites, [{ datasetId: 's1', versionId: 's1-v1' }, { datasetId: 's2', versionId: 's2-v3' }]);
  assert.deepEqual([form.trainVersion, form.validationVersion, form.tokens], ['train-v1', 'val-v1', '64']);
  assert.deepEqual(form.training.length, { unit: 'steps', value: '4' });
  const built = buildRequest(form.training, recipe);
  assert.deepEqual(built.problems, {});
  assert.deepEqual(withDatasets(built.request, ref('train'), ref('val')).sft, training);
});

test('only answers that prove nothing was created clear a saved request', async t => {
  const { sendOutcome } = await load(t);
  assert.deepEqual(sendOutcome({ data: { revision_id: 'r2' }, response: new Response('', { status: 201 }) }), { kind: 'created', revisionId: 'r2' });
  const issues = [{ code: 'dataset_incompatible', message: 'Overlap.', field_path: ['suites', 0] }];
  assert.deepEqual(sendOutcome(failed(422, { code: 'config_invalid', message: 'Check it.', issues, total_issues: 1 })),
    { kind: 'refused', code: 'config_invalid', message: 'Check it.', issues, total: 1 });
  assert.equal(sendOutcome(failed(409, { code: 'experiment_changed', message: 'Changed.' })).kind, 'refused');
  assert.equal(sendOutcome(failed(409, { code: 'idempotency_conflict', message: 'Used.' })).kind, 'conflict');
  assert.equal(sendOutcome(failed(503, { code: 'experiment_storage_unavailable', message: 'Storage.' })).kind, 'unknown');
  assert.equal(sendOutcome(failed(502, 'Bad gateway')).kind, 'unknown');
  assert.deepEqual(sendOutcome({ error: new TypeError('Failed to fetch') }), { kind: 'unknown', message: 'The request may not have reached the controller.' });
});

test('the timeline shows each stage’s progress, and the next step names what to do', async t => {
  const { timeline, progress, nextAction, isActive } = await load(t);
  const running = view([step('baseline', 's1', 'succeeded'), step('baseline', 's2', 'running'), step('training', 'train'), step('tuned', 's1'), step('tuned', 's2')]);
  assert.deepEqual(timeline(running).map(item => [item.stage, item.done, item.status]), [['baseline', 1, 'current'], ['training', 0, 'pending'], ['tuned', 0, 'pending']]);
  assert.deepEqual(progress(running), { done: 1, total: 5 });
  assert.equal(isActive(running), true);
  assert.match(nextAction(running, null), /continues even if you close this page/);

  const waiting = { ...running, phase: 'awaiting_approval', steps: running.steps.map(item => item.stage === 'baseline' ? { ...item, state: 'succeeded', run_id: 'b' } : item),
    actions: [{ kind: 'approve', stage: 'training' }] };
  assert.equal(nextAction(waiting, null), 'Approve training to continue.');
  assert.equal(isActive(waiting), false);

  const queued = { ...running, steps: [...running.steps.slice(0, 2), step('training', 'train', null, { error: { code: 'dispatch_failed', message: 'Storage is busy.' } })] };
  assert.match(nextAction(queued, null), /couldn’t be queued yet: Storage is busy\. The controller tries again/);

  const interrupted = view([step('baseline', 's1', 'interrupted', { blocked: true })], {
    phase: 'needs_attention', actions: [{ kind: 'retry', stage: 'baseline', run_id: 'baseline-s1', dataset: ref('s1') }],
  });
  assert.equal(timeline(interrupted)[0].status, 'stopped');
  assert.match(nextAction(interrupted, null), /^Retry the interrupted run/);
  const failedTraining = view([step('training', 'train', 'failed', { blocked: true })], { phase: 'needs_attention', actions: [{ kind: 'revise' }] });
  assert.match(nextAction(failedTraining, null), /Revise the experiment/);
  assert.match(nextAction({ ...failedTraining, actions: [], revise_waiting: true }, null), /once the experiment’s other runs stop/);
  assert.match(nextAction({ ...running, superseded: true }, null), /newer revision/);
});

test('a retry names the exact checkpoint that “latest” would use, and never sends “latest” itself', async t => {
  const { plannedStart, retryBody, agrees, retryStale } = await load(t);
  const run = extra => ({
    run_id: 'r', kind: 'sft', state: 'interrupted', attempt_id: 'a2', attempt_number: 2, last_sequence: 9,
    updated_at: '2026-12-07T12:00:00Z', error: { code: 'worker_lost', message: 'Stopped.', retryable: true }, ...extra,
  });
  const attempts = [{ attempt_id: 'a1', number: 1, start_checkpoint_id: null }, { attempt_id: 'a2', number: 2, start_checkpoint_id: 'c2' }];
  const checkpoint = (id, attempt, step, available = true) => ({ checkpoint_id: id, attempt_id: attempt, global_step: step, available, run_id: 'r' });
  // Newest first, as the API lists them.
  const own = [checkpoint('c4', 'a2', 4), checkpoint('c2', 'a1', 2)];
  assert.deepEqual(plannedStart(run(), attempts, own), { start: { start_from: 'checkpoint', checkpoint_id: 'c4' }, step: 4 });
  // Without its own checkpoint, the attempt starts where the interrupted one did.
  assert.deepEqual(plannedStart(run(), attempts, [checkpoint('c4', 'a2', 4, false), checkpoint('c2', 'a1', 2)]),
    { start: { start_from: 'checkpoint', checkpoint_id: 'c2' }, step: 2 });
  // If that checkpoint is gone, there's no obvious start, and nothing is guessed.
  assert.equal(plannedStart(run(), attempts, [checkpoint('c2', 'a1', 2, false)]), null);
  assert.equal(plannedStart(run(), [attempts[0]], []), null, 'an unknown attempt is never retried blindly');
  assert.deepEqual(plannedStart(run({ attempt_id: 'a1', attempt_number: 1 }), attempts, []), { start: { start_from: 'beginning' }, step: 0 });
  assert.deepEqual(plannedStart(run({ kind: 'eval' }), [], own), { start: { start_from: 'beginning' }, step: 0 }, 'evaluations restart');

  const event = { run_id: 'r', sequence: 9, attempt_id: 'a2', payload: { type: 'state_changed', to_state: 'interrupted' } };
  assert.equal(agrees(run(), event), true);
  assert.equal(agrees(run(), undefined), false);
  assert.equal(agrees(run(), { ...event, sequence: 8 }), false);
  assert.equal(agrees(run(), { ...event, attempt_id: 'a1' }), false);
  const plan = { runId: 'r', run: run(), event, ...plannedStart(run(), attempts, own) };
  assert.deepEqual(retryBody(plan), {
    run_id: 'r', expected_attempt_id: 'a2', expected_event: event, start_from: 'checkpoint', checkpoint_id: 'c4',
  });
  assert.equal(retryStale(plan, run()), false);
  assert.equal(retryStale(plan, run({ attempt_id: 'a3', attempt_number: 3 })), true, 'a new attempt');
  assert.equal(retryStale(plan, run({ last_sequence: 10 })), true, 'a new event');
  assert.equal(retryStale(plan, run({ state: 'cancelled' })), true, 'a new state');
});

test('cancel is offered while a run could still happen, and its confirmation is about one state of the experiment', async t => {
  const { canCancel, cancelEffectKey, offersRetry } = await load(t);
  const waiting = view([step('baseline', 's1', 'succeeded'), step('training', 'train'), step('tuned', 's1')],
    { phase: 'awaiting_approval', actions: [{ kind: 'approve', stage: 'training' }] });
  assert.equal(canCancel(waiting), true);
  assert.equal(canCancel({ ...waiting, cancel_requested: true, phase: 'cancelling' }), false);
  assert.equal(canCancel({ ...waiting, cancel_requested: true }), false);
  const finished = view([step('baseline', 's1', 'succeeded'), step('training', 'train', 'failed')], { phase: 'needs_attention' });
  assert.equal(canCancel(finished), false, 'nothing left to stop');
  assert.equal(canCancel({ ...finished, steps: [finished.steps[0], step('training', 'train', 'interrupted')] }), true, 'cancelling ends a retry');

  const opened = cancelEffectKey(waiting);
  const approved = { ...waiting, phase: 'training', actions: [], steps: waiting.steps.map(item => (item.stage === 'training' ? step('training', 'train', 'queued') : item)) };
  assert.notEqual(cancelEffectKey(approved), opened, 'the phase changed');
  const running = { ...approved, steps: approved.steps.map(item => (item.stage === 'training' ? step('training', 'train', 'running') : item)) };
  assert.equal(cancelEffectKey(running), cancelEffectKey(approved), 'queued and running runs are both stopped by a cancel');
  const trained = { ...running, steps: running.steps.map(item => (item.stage === 'training' ? step('training', 'train', 'succeeded') : item)) };
  assert.notEqual(cancelEffectKey(trained), cancelEffectKey(running), 'a finished run would now be kept');
  assert.notEqual(cancelEffectKey({ ...waiting, cancel_requested: true }), opened);

  const interrupted = view([step('baseline', 's1', 'interrupted', { blocked: true })], {
    phase: 'needs_attention', actions: [{ kind: 'retry', stage: 'baseline', run_id: 'baseline-s1', dataset: ref('s1') }],
  });
  assert.equal(offersRetry(interrupted, 'baseline-s1'), true);
  assert.equal(offersRetry(interrupted, 'other'), false);
  assert.equal(offersRetry({ ...interrupted, superseded: true }, 'baseline-s1'), false);
  assert.equal(offersRetry({ ...interrupted, actions: [] }, 'baseline-s1'), false);
});

test('the adapter is offered once training succeeded and no suite is still pending', async t => {
  const { downloadableRun, nextAction } = await load(t);
  const finished = view(['baseline', 'tuned'].flatMap(stage => ['s1', 's2'].map(suite => step(stage, suite, 'succeeded')))
    .concat(step('training', 'train', 'succeeded')), { phase: 'compare', actions: [{ kind: 'compare' }] });
  const comparable = { suite: ref('s1'), status: 'comparable', base_run_id: 'b', tuned_run_id: 't', comparison: { counts: [], rows: [] } };
  const incomparable = { suite: ref('s2'), status: 'incomparable', base_run_id: 'b2', tuned_run_id: 't2',
    differences: [{ setting: 'precision', base: 'bf16', tuned: 'fp16' }], reasons: ['Precision differs.'] };
  assert.equal(downloadableRun(finished, null), null);
  assert.equal(downloadableRun(finished, [comparable]), null, 'every suite must have an answer');
  assert.equal(downloadableRun(finished, [comparable, { ...incomparable, status: 'pending' }]), null);
  assert.equal(downloadableRun(finished, [comparable, incomparable]), 'training-train');
  assert.equal(downloadableRun({ ...finished, superseded: true }, [comparable, incomparable]), null);
  const untrained = { ...finished, steps: finished.steps.map(item => item.stage === 'training' ? { ...item, state: 'failed' } : item) };
  assert.equal(downloadableRun(untrained, [comparable, incomparable]), null);
  assert.match(nextAction(finished, [comparable, incomparable]), /^1 of 2 suites can’t be compared/);
  assert.match(nextAction(finished, [comparable, { ...comparable, suite: ref('s2') }]), /^Every suite can be compared/);
});
