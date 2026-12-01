// MF-004a's GPU session: checks E1, E2 and E4–E8 through the real page. E3 is a separate script.
//
//     node ui_session.mjs CONFIG.json [CHECK...]
//
// Every action goes through the page: importing, training, evaluating, retrying, cancelling and comparing.
// The API is read only to compare it with the page, except for one refusal in E7 that the page already blocks.
// The only actions outside the page simulate crashes: E4 kills a worker group, and E5 kills the controller.
// Those run on the training machine through target.py. Each check passes only if all its conditions do. The
// script stops at the first check that fails, and saves every result it reached. Model outputs are never saved:
// conditions compare them by SHA-256.

import { createHash } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { join } from 'node:path';
import { isDeepStrictEqual } from 'node:util';

const config = JSON.parse(await readFile(process.argv[2], 'utf8'));
const only = new Set(process.argv.slice(3));
const require = createRequire(join(config.web, 'package.json'));
const { chromium } = require('playwright-core');
const rehearsal = config.mode === 'rehearsal';
const delay = milliseconds => new Promise(resolve => setTimeout(resolve, milliseconds));
const sha256 = text => createHash('sha256').update(text).digest('hex');

// ==================== Helpers ====================

async function api(path, options) {
  const response = await fetch(`${config.origin}/api${path}`, options);
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  return response.json();
}

async function events(runId) {
  const found = [];
  for (;;) {
    const page = await api(`/runs/${runId}/events?after=${found.length}&limit=100`);
    found.push(...page.events);
    if (!page.has_more) return found;
  }
}

async function suiteRowIds(ref) {
  const ids = [];
  for (let offset = 0; offset !== null;) {
    const page = await api(`/datasets/${ref.dataset_id}/versions/${ref.version_id}/rows?offset=${offset}`);
    ids.push(...page.rows.map(row => row.row_id));
    offset = page.next_offset;
  }
  return ids;
}

/** Run a target.py command on the training machine. */
function target(command, ...args) {
  const [program, ...rest] = config.target;
  const result = spawnSync(program, [...rest, command, config.session, ...args], { encoding: 'utf8' });
  if (result.status !== 0) throw new Error(`target.py ${command}: ${result.stderr.trim() || result.status}`);
  return JSON.parse(result.stdout.trim().split('\n').at(-1));
}

async function until(condition, what, seconds = 60) {
  const deadline = Date.now() + seconds * 1000;
  for (;;) {
    const found = await condition();
    if (found) return found;
    if (Date.now() > deadline) throw new Error(`Timed out waiting for ${what}`);
    await delay(250);
  }
}

const active = ['validating', 'running', 'finalizing'];
const ended = run => ['succeeded', 'failed', 'cancelled', 'interrupted'].includes(run.state) && !run.worker_active;
const finished = (runId, seconds) => until(async () => { const run = await api(`/runs/${runId}`); return ended(run) && run; }, `run ${runId}`, seconds);
const losses = (list, attemptId) => Object.fromEntries(list
  .filter(event => event.payload.type === 'metric' && event.payload.loss !== null && (!attemptId || event.attempt_id === attemptId))
  .map(event => [event.payload.step, event.payload.loss]));
const evalLosses = list => Object.fromEntries(list
  .filter(event => event.payload.type === 'metric' && event.payload.eval_loss !== null)
  .map(event => [event.payload.step, event.payload.eval_loss]));
const progress = (list, attemptId) => list
  .filter(event => event.attempt_id === attemptId && event.payload.type === 'eval_progress').map(event => event.payload.done);
/** Each case's output, by SHA-256 only. */
const outputs = report => Object.fromEntries(report.results.map(result => [result.row_id, sha256(result.output)]));
const counts = report => ({
  overall: report.metrics.overall, json: report.metrics.json_cases, tool_call: report.metrics.tool_call, text: report.metrics.text,
});

async function reference(name) {
  if (rehearsal) return null;
  const text = await readFile(config.references[name], 'utf8');
  return text.trimEnd().split('\n').map(line => JSON.parse(line));
}

const results = [];
class Check {
  constructor(name) {
    Object.assign(this, { name, conditions: [], details: {}, started: new Date().toISOString() });
  }

  expect(label, actual, expected) {
    const passed = isDeepStrictEqual(actual, expected);
    this.conditions.push({ label, passed, ...(passed ? {} : { actual: summarize(actual), expected: summarize(expected) }) });
    return passed;
  }

  ok(label, passed, detail) {
    this.conditions.push({ label, passed: Boolean(passed), ...(passed || detail === undefined ? {} : { detail: summarize(detail) }) });
    return passed;
  }

  get passed() {
    return this.conditions.length > 0 && this.conditions.every(condition => condition.passed);
  }
}

/** Keep failure details short. Callers never pass model output here, only hashes and counts. */
function summarize(value) {
  const text = JSON.stringify(value) ?? String(value);
  return text.length > 400 ? `${text.slice(0, 400)}…` : value;
}

async function save() {
  await mkdir(config.results, { recursive: true });
  const scripts = {};
  for (const name of ['ui_session.mjs', 'target.py', 'e3_diagnostic.py']) {
    scripts[name] = sha256(await readFile(new URL(name, import.meta.url)));
  }
  await writeFile(join(config.results, 'results.json'), `${JSON.stringify({
    mode: config.mode, commit: config.commit, scripts, runs, checks: results.map(item => ({ ...item, passed: item.passed })),
  }, null, 2)}\n`);
}

async function check(name, run) {
  if (only.size && !only.has(name)) return;
  const current = new Check(name);
  results.push(current);
  try {
    await run(current);
  } catch (error) {
    current.ok('finished without an error', false, error.message);
  }
  current.finished = new Date().toISOString();
  await save();
  console.log(`${current.passed ? 'PASS' : 'FAIL'} ${name}: ${current.conditions.filter(item => item.passed).length}/${current.conditions.length}`);
  if (!current.passed) {
    for (const condition of current.conditions.filter(item => !item.passed)) console.log(`  ✗ ${condition.label}`);
    throw new Error(`${name} failed`);
  }
}

// ==================== The page ====================

const browser = await chromium.launch();
const pageErrors = [];
async function newPage(path = '') {
  const context = await browser.newContext({ viewport: { width: 1280, height: 900 } });
  const page = await context.newPage();
  page.setDefaultTimeout(20000);
  page.on('pageerror', error => pageErrors.push(error.message));
  await page.goto(`${config.origin}/${path}`);
  return page;
}

function plan(label) {
  if (config.plans?.[label]) target('plan', JSON.stringify(config.plans[label]));
}

async function importDataset(page, path, name) {
  await page.goto(`${config.origin}/#/data/import`);
  await page.locator('input[type=file]').setInputFiles(path);
  await page.getByRole('button', { name: 'Validate file' }).click();
  // With no invalid rows, the button says "Save dataset".
  const button = page.getByRole('button', { name: /^Save (dataset|\d+ valid rows?)$/ });
  await button.waitFor({ timeout: 60000 });
  await page.getByLabel('Dataset name').fill(name);
  await button.click();
  await page.waitForURL(/#\/data\/[^/]+\/versions\/[^/]+$/, { timeout: 60000 });
}

/** Start a training run with the recipe's settings, and return its ID. */
async function startRun(page, label) {
  plan(label);
  await page.goto(`${config.origin}/#/runs/new`);
  await page.locator('#start-train').waitFor();
  await page.locator('#start-train').selectOption({ label: 'train' });
  await page.locator('#start-validation').selectOption({ label: 'validation' });
  await page.locator('#start-label').fill(label);
  await page.getByRole('button', { name: 'Review' }).click();
  await page.getByRole('heading', { name: 'Check the run' }).waitFor();
  await page.getByRole('button', { name: 'Start run' }).click();
  await page.waitForURL(/#\/runs\/[0-9a-f]{32}$/, { timeout: 60000 });
  return page.url().split('/').at(-1);
}

/**
 * Start an evaluation of the held-out suite, and return its ID. An adapter evaluation starts from the
 * training run's Model tab, as a user would.
 */
async function startEvaluation(page, { label, adapter = null, suite = refs.test }) {
  plan(label);
  if (adapter) {
    await page.goto(`${config.origin}/#/runs/${adapter}/model`);
    await page.getByRole('link', { name: 'Evaluate this adapter' }).click();
  } else {
    await page.goto(`${config.origin}/#/evaluate`);
  }
  await page.getByLabel(/^Dataset/).selectOption(suite.dataset_id);
  await page.getByLabel('Saved version').selectOption(suite.version_id);
  await page.getByLabel('Run name').fill(label);
  await page.getByRole('button', { name: 'Start evaluation', exact: true }).click();
  await page.waitForURL(/#\/runs\/[0-9a-f]{32}$/, { timeout: 60000 });
  return page.url().split('/').at(-1);
}

const badge = page => page.locator('.run-summary .run-badge');
const rowText = async (page, name) => (await page.getByRole('row', { name: new RegExp(`^${name}`) }).innerText()).replace(/\s+/g, ' ');

// ==================== Checks ====================

const runs = {};
const refs = {};
const reports = {};
let recipe;

await check('E1', async check => {
  const page = await newPage('#/data/import');
  for (const name of ['train', 'validation', 'test']) await importDataset(page, config.fixtures[name], name);
  for (const item of (await api('/datasets')).datasets) {
    refs[item.name] = await api(`/datasets/${item.dataset_id}/versions/${item.latest_version_id}/ref`);
  }
  check.expect('all three datasets were saved through the page', Object.keys(refs).sort(), ['test', 'train', 'validation']);
  [recipe] = (await api('/training/options')).recipes;

  // Train with G3's settings: the recipe's verified defaults.
  const trainId = runs.adapter = await startRun(page, 'adapter');
  const trained = await finished(trainId, 900);
  check.expect('the training run succeeded', [trained.state, trained.error], ['succeeded', null]);
  check.expect('training used only the recipe’s settings', Object.values(trained.request.sft.settings).filter(value => value !== null), []);
  const trainEvents = await events(trainId);
  const steps = Object.keys(losses(trainEvents)).map(Number);
  if (!rehearsal) {
    const g3 = await reference('short');
    check.expect('every training loss matches G3', losses(trainEvents), losses(g3));
    check.expect('every evaluation loss matches G3', evalLosses(trainEvents), evalLosses(g3));
    const model = await api(`/runs/${trainId}/artifact`);
    const expected = JSON.parse(await readFile(config.references.model, 'utf8')).model;
    const adapterFile = files => files.find(file => file.path === 'adapter_model.safetensors')?.artifact;
    check.expect('the adapter matches G3', adapterFile(model.files), adapterFile(expected.files));
  } else {
    check.ok('training reported losses', steps.length > 0);
  }

  const base = runs.base = await startEvaluation(page, { label: 'base' });
  const baseRun = await finished(base, 1800);
  const tuned = runs.tuned = await startEvaluation(page, { label: 'tuned', adapter: trainId });
  const tunedRun = await finished(tuned, 1800);
  check.expect('both evaluations succeeded on their first attempt',
    [baseRun.state, baseRun.attempt_number, tunedRun.state, tunedRun.attempt_number], ['succeeded', 1, 'succeeded', 1]);
  check.expect('the base request is exactly what the page showed', baseRun.request, {
    kind: 'eval', suite: refs.test, // No quantization was chosen, so the recipe's default applies.
    target: { kind: 'base', recipe: { recipe_id: recipe.recipe_id, recipe_version: recipe.recipe_version }, quantization: null },
    max_new_tokens: 256, output_label: 'base',
  });
  check.expect('the adapter request names the training run', tunedRun.request, {
    kind: 'eval', suite: refs.test, target: { kind: 'adapter', run_id: trainId }, max_new_tokens: 256, output_label: 'tuned',
  });

  const before = reports.base = await api(`/runs/${base}/artifact`);
  const after = reports.tuned = await api(`/runs/${tuned}/artifact`);
  const rows = (await suiteRowIds(refs.test)).sort();
  check.expect('every suite row has exactly one base result', before.results.map(result => result.row_id).sort(), rows);
  check.expect('every suite row has exactly one adapter result', after.results.map(result => result.row_id).sort(), rows);
  check.expect('both reports have the same protocol checksum', after.protocol_sha256, before.protocol_sha256);
  const trainedModel = await api(`/runs/${trainId}/artifact`);
  check.expect('the protocol pins greedy decoding, the reply limit and the recipe’s sequence limit',
    [before.protocol.decoding, before.protocol.batch_size, before.protocol.max_new_tokens, before.protocol.max_seq_length],
    ['greedy', 1, 256, recipe.max_seq_length_limit]);
  check.expect('both use the adapter’s quantization and precision',
    [before.protocol.quantization, before.protocol.precision, after.protocol.quantization, after.protocol.precision],
    Array(2).fill([trainedModel.resolved_config.settings.quantization, trainedModel.resolved_config.precision]).flat());
  check.expect('the adapter report is the training run’s saved adapter',
    [after.model.kind, after.model.run_id, after.model.manifest], ['adapter', trainId, trained.artifact]);
  check.expect('both use the exact pinned base model', [before.model.base_model, after.model.base_model], [recipe.base_model, recipe.base_model]);
  check.expect('the adapter’s training data doesn’t overlap the suite', [before.overlap, after.overlap], [null, 0]);
  const changed = Object.entries(outputs(after)).filter(([id, hash]) => outputs(before)[id] !== hash).length;
  check.ok('the adapter changes at least one output', changed > 0, changed);
  check.details.scores = { base: before.metrics.overall, adapter: after.metrics.overall, changed_outputs: changed };
  check.details.precision = before.protocol.precision;
  check.details.seconds = {};
  for (const [name, id] of [['base', base], ['adapter', tuned]]) {
    const list = await events(id);
    const at = type => Date.parse(list.find(event => event.payload.type === 'state_changed' && event.payload.to_state === type).at);
    check.details.seconds[name] = Math.round((at('succeeded') - at('running')) / 1000);
  }

  const compared = await api(`/evaluations/compare?base=${base}&tuned=${tuned}`);
  check.ok('the API says the pair is comparable', compared.comparable === true, compared.reasons);
  const byKind = Object.fromEntries((compared.counts ?? []).map(item => [item.kind, item]));
  check.expect('the comparison’s counts are the reports’ counts',
    Object.fromEntries(Object.keys(counts(before)).map(kind => [kind, [byKind[kind]?.base, byKind[kind]?.tuned]])),
    Object.fromEntries(Object.keys(counts(before)).map(kind => [kind, [counts(before)[kind], counts(after)[kind]]])));
  const correct = report => Object.fromEntries(report.results.map(result => [result.row_id, result.correct === true]));
  const expectedChanges = Object.fromEntries(before.results.map(({ row_id: id }) => [id,
    { 'false,true': 'fixed', 'true,false': 'regressed', 'true,true': 'still_correct', 'false,false': 'still_wrong' }[`${correct(before)[id]},${correct(after)[id]}`]]));
  check.expect('each row’s change follows the two reports', Object.fromEntries((compared.rows ?? []).map(row => [row.row_id, row.change])), expectedChanges);

  // The pages: Results, then the comparison chosen from the adapter's results.
  await page.goto(`${config.origin}/#/runs/${tuned}/results`);
  await page.getByRole('heading', { name: 'Cases', exact: true }).waitFor({ timeout: 60000 });
  const shownCounts = metrics => `${metrics.correct} / ${metrics.total} ${metrics.incorrect} ${metrics.unparsed} ${metrics.truncated} ${metrics.failed}`;
  check.expect('the adapter’s Results show its counts', await rowText(page, 'Overall'), `Overall ${shownCounts(after.metrics.overall)}`);
  await page.getByRole('button', { name: 'Compare with a baseline' }).click();
  const baselines = page.getByLabel('Compatible baseline');
  await baselines.waitFor({ timeout: 60000 });
  check.expect('the only compatible baseline offered is the base evaluation',
    await baselines.locator('option').evaluateAll(options => options.map(option => option.value)), ['', base]);
  await baselines.selectOption(base);
  await page.getByRole('link', { name: 'Open comparison' }).click();
  await page.getByRole('heading', { name: 'Compatible evaluations', exact: true }).waitFor({ timeout: 60000 });
  const delta = after.metrics.overall.correct - before.metrics.overall.correct;
  check.expect('the comparison page shows both scores and the change', await rowText(page, 'Overall'),
    `Overall ${before.metrics.overall.correct} / ${before.metrics.overall.total} ${after.metrics.overall.correct} / ${after.metrics.overall.total} ${delta > 0 ? `+${delta}` : delta}`);
  const group = change => (compared.rows ?? []).filter(row => row.change === change).length;
  check.expect('the page lists the improved and regressed cases', [
    await page.getByRole('heading', { name: /^Improved \(/ }).textContent(), await page.getByRole('heading', { name: /^Regressed \(/ }).textContent(),
  ], [`Improved (${group('fixed')})`, `Regressed (${group('regressed')})`]);
  check.expect('the page had no errors', pageErrors, []);
  await page.context().close();
});

await check('E2', async check => {
  const page = await newPage();
  const again = runs.baseAgain = await startEvaluation(page, { label: 'base-again' });
  const run = await finished(again, 1800);
  check.expect('the repeat evaluation succeeded', run.state, 'succeeded');
  const report = reports.baseAgain = await api(`/runs/${again}/artifact`);
  check.expect('it used the same protocol', report.protocol_sha256, reports.base.protocol_sha256);
  check.expect('every output is identical, by SHA-256', outputs(report), outputs(reports.base));
  check.expect('every count is identical', counts(report), counts(reports.base));
  check.expect('the page had no errors', pageErrors, []);
  await page.context().close();
});

await check('E4', async check => {
  const page = await newPage();
  const runId = runs.interrupted = await startEvaluation(page, { label: 'interrupted' });
  const first = (await api(`/runs/${runId}`)).attempt_id;
  await until(async () => Math.max(0, ...progress(await events(runId), first)) >= config.killAfterCase, 'cases before the kill', 900);
  const kill = target('kill-group', first);
  check.expect('every worker process was in the supervisor’s group', kill.groups, [kill.leader]);
  check.expect('the workers stopped and the GPU lock is free', [kill.remaining, kill.gpu_lock_held], [0, false]);
  const run = await finished(runId, 120);
  check.expect('the evaluation is interrupted, and can be retried', [run.state, run.error?.code, run.error?.retryable, run.artifact],
    ['interrupted', 'worker_disconnected', true, null]);
  await page.goto(`${config.origin}/#/runs/${runId}`);
  await badge(page).getByText('Interrupted', { exact: true }).waitFor({ timeout: 30000 });
  check.ok('the page shows the error', await page.getByText(run.error.message, { exact: true }).count() > 0);

  plan('interrupted-retry');
  await page.getByRole('button', { name: 'Retry run' }).click();
  await page.getByText('Evaluation restarts from the first case.').waitFor();
  await page.getByRole('button', { name: 'Start attempt 2 from the beginning' }).click();
  const done = await until(async () => { const found = await api(`/runs/${runId}`); return found.attempt_number === 2 && ended(found) && found; }, 'the retry', 1800);
  check.expect('the retry succeeded', done.state, 'succeeded');
  const list = await events(runId);
  check.expect('the retry evaluated every case once, from case 1', progress(list, done.attempt_id),
    Array.from({ length: reports.base.results.length }, (_, index) => index + 1));
  const report = await api(`/runs/${runId}/artifact`);
  check.expect('the report belongs to the retry', report.attempt_id, done.attempt_id);
  check.expect('its outputs match E1’s base evaluation', outputs(report), outputs(reports.base));
  check.expect('the page had no errors', pageErrors, []);
  await page.context().close();
});

await check('E5', async check => {
  let page = await newPage();
  const runId = runs.restart = await startEvaluation(page, { label: 'restart', adapter: runs.adapter });
  const run = await api(`/runs/${runId}`);
  await until(async () => Math.max(0, ...progress(await events(runId), run.attempt_id)) >= config.restartAfterCase, 'cases before the restart', 900);
  // Wait until the page itself has seen the evaluation running, so its last known state is Evaluating.
  await page.goto(`${config.origin}/#/runs/${runId}`);
  await badge(page).getByText('Evaluating', { exact: true }).waitFor({ timeout: 60000 });
  const killed = target('controller-kill');
  check.expect('the controller stopped', killed.answers, false);
  const offline = page.locator('[data-testid="outdated"]');
  await offline.waitFor({ timeout: 30000 });
  check.ok('the page keeps the last saved state while the controller is down',
    ['Evaluating', 'Saving'].includes(await badge(page).textContent()), await badge(page).textContent());
  check.ok('old worker status is labelled as last known', await page.getByText('Last known worker status').count() === 1);
  const started = target('controller-start');
  check.ok('the controller started again', started.started);
  if (rehearsal) target('release', 'resume');
  await offline.waitFor({ state: 'detached', timeout: 60000 });
  const done = await finished(runId, 1800);
  check.expect('the evaluation succeeded on the same attempt', [done.state, done.attempt_id, done.attempt_number], ['succeeded', run.attempt_id, 1]);
  const list = await events(runId);
  check.expect('the events are complete and in order', list.map(event => event.sequence), list.map((_, index) => index + 1));
  check.expect('every event belongs to the first attempt', [...new Set(list.map(event => event.attempt_id))], [run.attempt_id]);
  check.expect('every case was counted once', progress(list, run.attempt_id),
    Array.from({ length: reports.tuned.results.length }, (_, index) => index + 1));
  check.expect('its outputs match E1’s adapter evaluation', outputs(await api(`/runs/${runId}/artifact`)), outputs(reports.tuned));
  await page.goto(`${config.origin}/#/runs/${runId}`);
  await badge(page).getByText('Succeeded', { exact: true }).waitFor({ timeout: 60000 });
  check.expect('the page had no errors', pageErrors, []);
  await page.context().close();
});

await check('E6', async check => {
  const page = await newPage();
  const trainId = runs.queueTrain = await startRun(page, 'queue-train');
  await until(async () => Object.keys(losses(await events(trainId))).length >= config.queueAfterSteps, 'training to get going', 600);
  const evalId = runs.queued = await startEvaluation(page, { label: 'queued' });
  const seen = [];
  let together = 0;
  for (;;) {
    const [training, evaluation] = await Promise.all([api(`/runs/${trainId}`), api(`/runs/${evalId}`)]);
    seen.push([training.state, evaluation.state]);
    if (active.includes(training.state) && active.includes(evaluation.state)) together += 1;
    if (ended(training) && ended(evaluation)) break;
    await delay(200);
  }
  check.expect('the evaluation waited in the queue while training ran', seen[0], ['running', 'queued']);
  check.expect('the two were never active together', together, 0);
  const [trainAttempt] = (await api(`/runs/${trainId}/attempts`)).attempts;
  const [evalAttempt] = (await api(`/runs/${evalId}/attempts`)).attempts;
  check.ok('the evaluation launched only after the training worker was released',
    Date.parse(evalAttempt.launched_at) >= Date.parse(trainAttempt.released_at), [trainAttempt.released_at, evalAttempt.launched_at]);
  check.expect('both succeeded', [(await api(`/runs/${trainId}`)).state, (await api(`/runs/${evalId}`)).state], ['succeeded', 'succeeded']);
  check.details.polls = seen.length;
  check.expect('the page had no errors', pageErrors, []);
  await page.context().close();
});

await check('E7', async check => {
  const page = await newPage();
  const runId = runs.cancel = await startEvaluation(page, { label: 'cancel' });
  const attempt = (await api(`/runs/${runId}`)).attempt_id;
  await until(async () => progress(await events(runId), attempt).length >= config.cancelAfterCase, 'cases before the cancel', 900);
  // Cancel what the page shows. A cancel confirmed while it still showed Queued is refused once the run is evaluating.
  await badge(page).getByText('Evaluating', { exact: true }).waitFor({ timeout: 60000 });
  await page.getByRole('button', { name: 'Cancel run', exact: true }).click();
  await page.getByRole('button', { name: 'Yes, cancel run' }).click();
  await badge(page).getByText('Cancelled', { exact: true }).waitFor();
  const run = await finished(runId, 120);
  check.expect('cancelled, with the worker gone and no report', [run.state, run.worker_active, run.artifact], ['cancelled', false, null]);
  check.expect('there’s no retry button', await page.getByRole('button', { name: 'Retry run' }).count(), 0);
  await page.goto(`${config.origin}/#/runs/${runId}/results`);
  await page.getByText('This attempt didn’t save an evaluation report.').waitFor();
  check.ok('Results say no report was saved', true);

  // The page refuses an adapter's own training data before anything is sent.
  await page.goto(`${config.origin}/#/runs/${runs.adapter}/model`);
  await page.getByRole('link', { name: 'Evaluate this adapter' }).click();
  await page.getByLabel(/^Dataset/).selectOption(refs.train.dataset_id);
  await page.getByText('Choose a version different', { exact: false }).waitFor();
  check.expect('the page won’t start an evaluation of the training data',
    await page.getByRole('button', { name: 'Start evaluation', exact: true }).isDisabled(), true);
  // The controller refuses it too, before queueing anything. This is the one action sent outside the page.
  const before = (await api('/runs')).runs.length;
  const response = await fetch(`${config.origin}/api/runs`, {
    method: 'POST', headers: { 'Content-Type': 'application/json', 'Idempotency-Key': 'e7-training-data' },
    body: JSON.stringify({ kind: 'eval', suite: refs.train, target: { kind: 'adapter', run_id: runs.adapter } }),
  });
  const body = await response.json();
  check.expect('the controller refuses the training data as a suite', [response.status, body.code, body.issues?.map(issue => issue.field_path)],
    [422, 'config_invalid', [['suite']]]);
  check.expect('no run was created', (await api('/runs')).runs.length, before);
  check.expect('the page had no errors', pageErrors, []);
  await page.context().close();
});

await check('E8', async check => {
  const page = await newPage();
  for (const [name, runId] of [['base', runs.base], ['adapter', runs.tuned]]) {
    const report = name === 'base' ? reports.base : reports.tuned;
    await page.goto(`${config.origin}/#/runs/${runId}/results`);
    await page.getByRole('heading', { name: 'Cases', exact: true }).waitFor({ timeout: 60000 });
    const metric = { Overall: 'overall', 'JSON extraction': 'json_cases', 'Tool calls': 'tool_call', 'Text answers': 'text' };
    const expected = Object.entries(metric).map(([label, key]) => {
      const item = report.metrics[key];
      return `${label} ${item.correct} / ${item.total} ${item.incorrect} ${item.unparsed} ${item.truncated} ${item.failed}`;
    });
    check.expect(`the ${name} Results show every count`, await Promise.all(Object.keys(metric).map(label => rowText(page, label))), expected);
    await page.getByText('Model and evaluation protocol').click();
    check.ok(`the ${name} Results show the protocol checksum`, await page.getByText(report.protocol_sha256, { exact: true }).count() === 1);
  }
  // A distinctive output must appear only on the Results and comparison pages.
  const sample = [...reports.base.results, ...reports.tuned.results].map(result => result.output.trim()).find(text => text.length >= 20);
  const visits = ['#/runs', `#/runs/${runs.tuned}`, `#/runs/${runs.tuned}/settings`, `#/runs/${runs.base}`, `#/runs/${runs.base}/settings`];
  for (const path of visits) {
    await page.goto(`${config.origin}/${path}`);
    await page.locator('main h1').first().waitFor();
    await delay(1000);
    check.ok(`no output on ${path}`, !sample || !(await page.content()).includes(sample.slice(0, 60)));
  }
  check.expect('nothing is in browser storage', await page.evaluate(() => [localStorage.length, sessionStorage.length]), [0, 0]);
  check.ok('no output is in the address', !sample || !decodeURIComponent(page.url()).includes(sample.slice(0, 20)));
  const ports = target('listening');
  check.ok('the controller listens only on loopback', ports.addresses.length > 0
    && ports.addresses.every(address => address.startsWith('127.0.0.1:') || address.startsWith('[::1]:')), ports.addresses);
  check.expect('the page had no errors', pageErrors, []);
  await page.context().close();
});

await check('after', async check => {
  for (const run of (await api('/runs')).runs) {
    if (['succeeded', 'failed', 'cancelled'].includes(run.state)) continue;
    const { events: [event] } = await api(`/runs/${run.run_id}/events?after=${run.last_sequence - 1}&limit=1`);
    await fetch(`${config.origin}/api/runs/${run.run_id}/cancel`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ expected_attempt_id: run.attempt_id, expected_event: event }),
    });
  }
  await until(async () => (await api('/runs')).runs.every(run => !run.worker_active), 'every worker to exit', 120);
  check.expect('no worker is active', (await api('/runs')).runs.filter(run => run.worker_active).length, 0);
  target('controller-kill');
  check.expect('no session process is left', target('leftovers').processes, []);
});

await browser.close();
console.log(`Saved ${results.length} results in ${config.results}`);
