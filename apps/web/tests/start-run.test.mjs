import assert from 'node:assert/strict';
import { test } from 'node:test';
import { moduleLoader, readJson } from './support.mjs';

// The real runtime's recipe: verified, with a default of 30 steps.
const recipe = readJson('runtimes/unsloth/recipes/llama-3.2-1b-instruct-qlora.json');
// The API example's recipe: not verified, with a default of 2 epochs.
const [example] = readJson('contracts/fixtures/runs/run-api.json').training_options.recipes;
const failed = (status, error) => ({ error, response: new Response('', { status }) });

async function rules(t) {
  return (await moduleLoader(t))('/src/runs/start-run.ts');
}

test('only settings that differ from the recipe’s defaults are sent', async t => {
  const { buildRequest, chooseRecipe, emptyForm } = await rules(t);
  const form = { ...chooseRecipe(emptyForm, recipe), trainId: 'train' };
  assert.deepEqual(form.length, { unit: 'steps', value: String(recipe.defaults.max_steps) });
  const plain = buildRequest(form, recipe);
  assert.deepEqual([plain.problems, plain.changed], [{}, []]);
  assert.deepEqual(plain.request, {
    kind: 'sft', sft: {
      schema_version: 1, method: 'sft_lora', output_label: null,
      recipe: { recipe_id: recipe.recipe_id, recipe_version: recipe.recipe_version },
      acknowledge_unverified_recipe: false, settings: {},
    },
  });

  // The same values typed differently are still the defaults.
  const same = buildRequest({ ...form, label: '  ', settings: { learning_rate: String(recipe.defaults.learning_rate * 10 / 10), seed: ` ${recipe.defaults.seed} ` } }, recipe);
  assert.deepEqual([same.request.sft.settings, same.changed, same.request.sft.output_label], [{}, [], null]);

  const changed = buildRequest({
    ...form, label: ' Ticket helper ', length: { unit: 'epochs', value: '3' },
    settings: { learning_rate: '1e-4', lora_r: '32', seed: '0', warmup_steps: '0' },
  }, recipe);
  assert.deepEqual(changed.request.sft.settings, { epochs: 3, learning_rate: 0.0001, lora_r: 32, seed: 0, warmup_steps: 0 });
  assert.equal(changed.request.sft.output_label, 'Ticket helper');
  assert.deepEqual(changed.changed.map(item => [item.name, item.value]), [
    ['epochs', '3'], ['learning_rate', '0.0001'], ['warmup_steps', '0'], ['lora_r', '32'], ['seed', '0']]);
  assert.equal(changed.changed[0].recipeDefault, `${recipe.defaults.max_steps} steps`);

  // A recipe set by epochs starts with its epochs, and steps are a change.
  const byEpochs = { ...chooseRecipe(emptyForm, example), trainId: 'train', acknowledged: true };
  assert.deepEqual(byEpochs.length, { unit: 'epochs', value: '2' });
  assert.deepEqual(buildRequest(byEpochs, example).request.sft.settings, {});
  assert.deepEqual(buildRequest({ ...byEpochs, length: { unit: 'steps', value: '2' } }, example).request.sft.settings, { max_steps: 2 });
});

test('settings the recipe can’t use are never offered or sent', async t => {
  const { buildRequest, chooseRecipe, emptyForm, offered } = await rules(t);
  assert.deepEqual(recipe.allowed_quantization, ['4bit']);
  assert.equal(recipe.supports_packing, false);
  const form = { ...chooseRecipe(emptyForm, recipe), trainId: 'train' };
  assert.deepEqual(['quantization', 'packing', 'eval_every_steps', 'lora_r'].map(name => offered(name, recipe, false)), [false, false, false, true]);
  // Values typed for settings that aren't offered are ignored.
  const hidden = buildRequest({ ...form, settings: { packing: 'true', quantization: 'none', eval_every_steps: '5' } }, recipe);
  assert.deepEqual([hidden.request.sft.settings, hidden.problems], [{}, {}]);
  // Evaluation is offered with a validation dataset.
  const withValidation = buildRequest({ ...form, validationId: 'validation', settings: { eval_every_steps: '5' } }, recipe);
  assert.deepEqual(withValidation.request.sft.settings, { eval_every_steps: 5 });
  // A recipe that allows more choices offers them, but only its own.
  const flexible = { ...recipe, allowed_quantization: ['none', '4bit'], supports_packing: true };
  assert.deepEqual([offered('quantization', flexible, false), offered('packing', flexible, false)], [true, true]);
  const choice = buildRequest({ ...form, settings: { quantization: 'none', packing: 'true' } }, flexible);
  assert.deepEqual(choice.request.sft.settings, { quantization: 'none', packing: true });
  assert.equal(buildRequest({ ...form, settings: { quantization: '8bit' } }, flexible).problems.quantization, 'Choose one of the listed options.');
});

test('values the server would refuse are explained beside their fields first', async t => {
  const { buildRequest, chooseRecipe, emptyForm } = await rules(t);
  const form = chooseRecipe(emptyForm, recipe);
  const problems = settings => buildRequest({ ...form, trainId: 'train', settings }, recipe).problems;
  assert.deepEqual(buildRequest(form, recipe).problems, { train: 'Choose a training dataset.' });
  assert.equal(buildRequest(form, recipe).request, null);
  assert.deepEqual(buildRequest({ ...form, trainId: 'same', validationId: 'same' }, recipe).problems, { validation: 'Choose a different dataset, or none.' });
  assert.deepEqual(problems({ lora_r: '0', per_device_batch_size: '2.5', learning_rate: '-1', lora_dropout: '1', warmup_steps: 'x' }), {
    lora_r: 'Enter a value greater than 0.', per_device_batch_size: 'Enter a whole number.', learning_rate: 'Enter a number.',
    lora_dropout: 'Enter a value below 1.', warmup_steps: 'Enter a whole number.',
  });
  assert.deepEqual(problems({ max_seq_length: String(recipe.max_seq_length_limit + 1) }), { max_seq_length: `This recipe allows up to ${recipe.max_seq_length_limit}.` });
  // Numbers that JSON can't send, or that would be rounded, are refused instead of changing silently.
  assert.deepEqual(problems({ learning_rate: '1e309', seed: '9007199254740993', lora_r: '1e400' }), {
    learning_rate: 'Enter a number.', seed: 'Enter a whole number.', lora_r: 'Enter a whole number.',
  });
  for (const value of ['', '0', '1.5', 'many', '1e309', '9007199254740993']) {
    assert.equal(buildRequest({ ...form, trainId: 'train', length: { unit: 'steps', value } }, recipe).problems.length, 'Enter a whole number greater than 0.', value);
  }
});

test('an unverified recipe needs its own confirmation, which a new recipe clears', async t => {
  const { buildRequest, chooseRecipe, emptyForm } = await rules(t);
  const unverified = { ...recipe, status: 'unverified' };
  const form = { ...chooseRecipe(emptyForm, unverified), trainId: 'train' };
  assert.match(buildRequest(form, unverified).problems.recipe, /hasn’t been verified/);
  const confirmed = buildRequest({ ...form, acknowledged: true }, unverified);
  assert.equal(confirmed.request.sft.acknowledge_unverified_recipe, true);
  assert.equal(chooseRecipe({ ...form, acknowledged: true, settings: { lora_r: '8' } }, recipe).acknowledged, false);
  assert.deepEqual(chooseRecipe({ ...form, acknowledged: true, settings: { lora_r: '8' } }, recipe).settings, {});
  // A verified recipe never sends the confirmation.
  assert.equal(buildRequest({ ...form, acknowledged: true }, recipe).request.sft.acknowledge_unverified_recipe, false);
});

test('problems from the server go beside the field they’re about', async t => {
  const { fieldFor } = await rules(t);
  const issue = field_path => ({ code: 'invalid_value', message: 'No.', field_path });
  assert.deepEqual([
    ['settings', 'lora_r'], ['settings', 'max_steps'], ['settings', 'epochs'], ['settings', 'new_setting'], ['train_dataset'],
    ['validation_dataset', 'manifest'], ['recipe', 'recipe_version'], ['acknowledge_unverified_recipe'], ['output_label'], [], undefined,
  ].map(path => fieldFor(issue(path))), ['lora_r', 'length', 'length', null, 'train', 'validation', 'recipe', 'recipe', 'label', null, null]);
});

test('only responses that the contract says created no run are treated as refusals', async t => {
  const { outcome } = await rules(t);
  const error = (code, extra = {}) => ({ code, message: `${code} message`, ...extra });
  assert.deepEqual(outcome({ data: { run_id: 'run_1' }, response: new Response('') }), { kind: 'started', runId: 'run_1' });
  const issues = [{ code: 'invalid_value', message: 'No.', field_path: ['settings', 'lora_r'] }];
  assert.deepEqual(outcome(failed(422, error('config_invalid', { issues, total_issues: 3 }))),
    { kind: 'refused', message: 'config_invalid message', issues, total: 3 });
  for (const [status, code] of [[400, 'invalid_request'], [503, 'training_unavailable']]) {
    assert.equal(outcome(failed(status, error(code))).kind, 'refused', code);
  }
  assert.deepEqual(outcome(failed(409, error('idempotency_conflict'))), { kind: 'conflict', message: 'idempotency_conflict message' });
  // These may have created a run.
  for (const result of [
    failed(503, error('run_storage_unavailable')), failed(500, 'Internal Server Error'), { error: new TypeError('offline') },
    { error: new TypeError('dropped'), response: new Response('') }, { error: new SyntaxError('bad JSON'), response: new Response('') },
    { data: {}, response: new Response('') },
  ]) assert.equal(outcome(result).kind, 'unknown', JSON.stringify(result.error ?? result.data));
  assert.equal(outcome({ error: new TypeError('offline') }).message, 'The request may not have reached the controller.');
});

test('the request is saved before sending, and only while it might need sending again', async t => {
  const { forgetRun, pendingRun, rememberRun } = await rules(t);
  const store = new Map();
  const use = storage => Object.defineProperty(globalThis, 'sessionStorage', { value: storage, configurable: true });
  t.after(() => delete globalThis.sessionStorage);
  use({ getItem: key => store.get(key) ?? null, setItem: (key, value) => store.set(key, value), removeItem: key => store.delete(key) });
  const pending = { key: 'key-1', body: { kind: 'sft', sft: { recipe: { recipe_id: 'r' }, train_dataset: { version_id: 'v' } } } };
  assert.equal(pendingRun(), null);
  assert.equal(rememberRun(pending), true);
  assert.deepEqual(pendingRun(), pending);
  assert.equal(rememberRun(null), true);
  assert.equal(pendingRun(), null);
  // An old request's reply only clears its own saved request, never a newer one.
  const newer = { ...pending, key: 'key-2' };
  rememberRun(newer);
  forgetRun('key-1');
  assert.deepEqual(pendingRun(), newer);
  forgetRun('key-2');
  assert.equal(pendingRun(), null);
  for (const damaged of ['not json', '{}', JSON.stringify({ ...pending, key: '' }), JSON.stringify({ ...pending, body: { kind: 'cpu_test' } })]) {
    store.set('modelforge.pending-run.v1', damaged);
    assert.equal(pendingRun(), null, damaged);
  }
  // Storage can be unavailable, for example in a private window.
  use({ getItem: () => { throw new Error('blocked'); }, setItem: () => { throw new Error('blocked'); }, removeItem: () => { throw new Error('blocked'); } });
  assert.deepEqual([pendingRun(), rememberRun(pending), rememberRun(null)], [null, false, false]);
});
