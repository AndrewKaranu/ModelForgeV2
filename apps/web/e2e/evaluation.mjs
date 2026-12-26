import assert from 'node:assert/strict';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { setTimeout as delay } from 'node:timers/promises';
import { chromium } from 'playwright-core';
import { controller, controllerPython, freePort, root, stop } from './support.mjs';

const privateOutput = 'SYNTHETIC CONFIDENTIAL OUTPUT';
const storageKey = 'modelforge.pending-evaluation.v1';

async function until(check, name, seconds = 30) {
  const deadline = Date.now() + seconds * 1000;
  while (Date.now() < deadline) {
    const result = await check();
    if (result) return result;
    await delay(70);
  }
  assert.fail(`Timed out waiting for ${name}`);
}

test('evaluate an exact base and adapter, recover a lost submission, and compare their scored cases', { timeout: 120000 }, async t => {
  const python = controllerPython();
  const browser = await chromium.launch();
  t.after(() => browser.close());
  const port = await freePort();
  const origin = `http://127.0.0.1:${port}`;
  const folder = await mkdtemp(join(tmpdir(), 'modelforge-evaluate-browser-'));
  const control = join(folder, 'control');
  await mkdir(control);
  await writeFile(join(control, 'plan.json'), JSON.stringify({ train: { steps: 4, save_every: 2 }, evaluate: { wait_for: 'go', fail_base_case: 2 } }));
  const app = ['--app-dir', join(root, 'tests'), 'sft_controller:create'];
  const env = { XDG_STATE_HOME: join(folder, 'state'), MODELFORGE_TEST_CONTROL: control, MODELFORGE_SFT_RUNTIME: '' };
  const worker = await controller(python, join(folder, 'data'), port, origin, { app, env });

  const fetchApi = (path, options) => fetch(`${origin}/api${path}`, options);
  const api = async (path, options) => {
    const response = await fetchApi(path, options);
    assert(response.ok, `${path}: ${response.status} ${response.ok ? '' : await response.text()}`);
    return response.json();
  };
  const post = (path, body, key) => api(path, {
    method: 'POST', body: JSON.stringify(body),
    headers: { 'Content-Type': 'application/json', ...(key ? { 'Idempotency-Key': key } : {}) },
  });

  t.after(async () => {
    try {
      for (const run of (await api('/runs')).runs) {
        if (['succeeded', 'failed', 'cancelled'].includes(run.state)) continue;
        const { events: [event] } = await api(`/runs/${run.run_id}/events?after=${run.last_sequence - 1}&limit=1`);
        await fetchApi(`/runs/${run.run_id}/cancel`, {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ expected_attempt_id: run.attempt_id, expected_event: event }),
        });
      }
      await until(async () => (await api('/runs')).runs.every(run => !run.worker_active), 'workers to exit', 60);
    } finally {
      await stop(worker);
      await rm(folder, { recursive: true, force: true });
    }
  });

  async function publish(split) {
    const content = await readFile(join(root, 'runtimes/unsloth/fixtures', `spike-${split}.messages.jsonl`));
    const body = new FormData();
    body.set('file', new Blob([content]), `${split}.jsonl`);
    body.set('format_hint', 'messages_jsonl');
    const { import_id: id } = await api('/datasets/imports', { method: 'POST', body });
    await until(async () => (await api(`/datasets/imports/${id}`)).state === 'ready', `${split} import`);
    const { dataset_id, version_id } = await post(`/datasets/imports/${id}/publish`, { name: split }, split);
    return api(`/datasets/${dataset_id}/versions/${version_id}/ref`);
  }

  const suite = await publish('test');
  const train = await publish('train');
  const validation = await publish('validation');
  const { recipes: [recipe] } = await api('/training/options');
  const ref = { recipe_id: recipe.recipe_id, recipe_version: recipe.recipe_version };
  const trained = await post('/runs', { kind: 'sft', sft: {
    schema_version: 1, method: 'sft_lora', recipe: ref, train_dataset: train, validation_dataset: validation,
    output_label: 'Support adapter',
  } }, 'training');
  const finished = id => until(async () => {
    const run = await api(`/runs/${id}`);
    assert(!['failed', 'interrupted', 'cancelled'].includes(run.state), JSON.stringify(run.error));
    return run.state === 'succeeded' && !run.worker_active ? run : null;
  }, `run ${id} to finish`);
  await finished(trained.run_id);

  const context = await browser.newContext();
  const page = await context.newPage();
  const errors = [];
  const sent = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.goto(`${origin}/#/evaluate`);
  await page.getByLabel(/^Dataset/).selectOption(suite.dataset_id);
  await page.getByLabel('Saved version').selectOption(suite.version_id);
  await page.getByLabel('Run name').fill('Exact baseline');

  // The controller accepts the first request, but the browser never sees its response.
  await page.route('**/api/runs', async route => {
    if (route.request().method() !== 'POST') return route.fallback();
    await route.fetch();
    await route.abort();
  });
  page.on('request', request => {
    if (request.method() === 'POST' && new URL(request.url()).pathname === '/api/runs') {
      sent.push({ key: request.headers()['idempotency-key'], body: request.postDataJSON() });
    }
  });
  await page.getByRole('button', { name: 'Start evaluation', exact: true }).click();
  await page.getByText('Send the saved request again to check.', { exact: false }).waitFor();
  await page.unroute('**/api/runs');
  await page.reload();
  await page.getByRole('button', { name: 'Send it again' }).click();
  await page.waitForURL(/#\/runs\/[0-9a-f]{32}$/);
  assert.equal(sent.length, 2);
  assert.deepEqual(sent[1], sent[0]);
  assert.deepEqual(sent[0].body.suite, suite);
  const base = new URL(page.url()).hash.split('/').at(-1);
  await page.getByText('Case 1 of 32', { exact: false }).waitFor();
  assert.equal(await page.getByText(privateOutput, { exact: true }).count(), 0);
  await writeFile(join(control, 'go'), '');
  await finished(base);
  await page.getByRole('link', { name: 'Results', exact: true }).click();
  await page.getByRole('heading', { name: 'Cases', exact: true }).waitFor();
  await page.getByRole('row', { name: /Overall/ }).waitFor();
  assert.match(await page.getByRole('row', { name: /Overall/ }).innerText(), /30\s*\/\s*32/);
  await page.getByLabel(/^Outcome/).selectOption('unparsed');
  await page.getByRole('button', { name: /JSON extraction.*Unparsed/ }).click();
  await page.getByRole('heading', { name: 'Prompt messages' }).waitFor();
  await page.getByRole('heading', { name: 'Expected answer' }).waitFor();
  await page.getByText(privateOutput, { exact: true }).waitFor();
  assert.equal(await page.evaluate(key => sessionStorage.getItem(key), storageKey), null);
  // The only wrong case is unparsed, so it appears under that outcome and not under Incorrect.
  await page.getByLabel(/^Outcome/).selectOption('incorrect');
  await page.getByText('No cases match these filters.').waitFor();
  // An evaluation has no checkpoints or model, and its worker log isn't training output.
  for (const tab of ['checkpoints', 'model']) {
    await page.goto(`${origin}/#/runs/${base}/${tab}`);
    await page.getByText('This evaluation doesn’t have that page.').waitFor();
  }
  await page.goto(`${origin}/#/runs/${base}/output`);
  await page.getByRole('heading', { name: /^Worker output/ }).waitFor();
  await page.getByRole('button', { name: 'Show worker output' }).waitFor();

  const mismatch = await post('/runs', { kind: 'eval', suite, target: { kind: 'base', recipe: ref }, max_new_tokens: 64 }, 'different-protocol');
  await finished(mismatch.run_id);
  await page.goto(`${origin}/#/runs/${trained.run_id}/model`);
  await page.getByRole('link', { name: 'Evaluate this adapter' }).click();
  assert.equal(await page.getByLabel(/^Training run/).inputValue(), trained.run_id);
  await page.getByLabel(/^Dataset/).selectOption(train.dataset_id);
  await page.getByText('Choose a version different', { exact: false }).waitFor();
  assert.equal(await page.getByRole('button', { name: 'Start evaluation', exact: true }).isDisabled(), true);
  await page.getByLabel(/^Dataset/).selectOption(suite.dataset_id);
  await page.getByLabel('Saved version').selectOption(suite.version_id);
  await page.getByRole('button', { name: 'Start evaluation', exact: true }).click();
  await page.waitForURL(/#\/runs\/[0-9a-f]{32}$/);
  const tuned = new URL(page.url()).hash.split('/').at(-1);
  await finished(tuned);
  await page.getByRole('link', { name: 'Results', exact: true }).click();
  await page.getByRole('button', { name: 'Compare with a baseline' }).click();
  const baselines = page.getByLabel('Compatible baseline');
  await baselines.selectOption(base);
  assert.deepEqual(await baselines.locator('option').evaluateAll(options => options.map(option => option.value)), ['', base]);
  await page.getByRole('link', { name: 'Open comparison' }).click();
  await page.getByRole('heading', { name: 'Compatible evaluations', exact: true }).waitFor();
  const compared = await api(`/evaluations/compare?base=${base}&tuned=${tuned}`);
  assert.equal(compared.counts[0].delta_correct, 2);
  assert.equal(compared.counts[0].paired_total, 31);
  assert.equal(compared.counts[0].paired_delta_correct, 1);
  assert.equal(compared.tuned_overlap, 0);
  await page.getByText('No exact training or validation matches were recorded.', { exact: false }).waitFor();
  const comparisonRequest = /\/api\/evaluations\/compare\?/;
  await page.route(comparisonRequest, async route => {
    const response = await route.fetch();
    const saved = await response.json();
    await route.fulfill({ response, json: { ...saved, tuned_overlap: 2 } });
  });
  await page.reload();
  const historical = page.getByRole('note', { name: 'Training or validation overlap' });
  await historical.waitFor();
  await page.getByRole('status').filter({ hasText: 'Scores may be inflated' }).waitFor();
  assert.match(await historical.innerText(), /2 suite cases exactly match a turn/);
  assert.match(await historical.innerText(), /scores below are unchanged/);
  assert.match(await historical.innerText(), /can miss other contamination/);
  await page.unroute(comparisonRequest);

  await page.route(comparisonRequest, async route => {
    const rows = Array.from({ length: 1001 }, (_, i) => ({ row_id: `failed-${i}`, change: 'not_paired', kind: 'text' }));
    await route.fulfill({ json: { ...compared, rows, tuned_overlap: null } });
  });
  await page.reload();
  const pages = page.getByRole('navigation', { name: 'Not scored by both models cases' });
  await pages.waitFor();
  const toggles = page.locator('.evaluation-changes .evaluation-case-toggle');
  assert.equal(await toggles.count(), 50);
  await pages.getByRole('button', { name: 'Next' }).click();
  assert.match(await toggles.first().innerText(), /failed-50/);
  const previous = pages.getByRole('button', { name: 'Previous' });
  await previous.focus();
  await page.keyboard.press('Enter');
  assert.equal(await previous.evaluate(button => button === document.activeElement), true);
  assert.equal(await previous.isDisabled(), true);
  await page.keyboard.press('Enter');
  assert.match(await pages.ariaSnapshot(), /1–50 of 1001/);
  assert.match(await toggles.first().innerText(), /failed-0/);
  await page.getByText(/overlap was not reported/).waitFor();
  await page.unroute(comparisonRequest);
  await page.reload();

  await page.getByRole('heading', { name: 'Not scored by both models (1)', exact: true }).waitFor();
  assert.match(await page.getByRole('row', { name: /Overall/ }).innerText(), /30\s*\/\s*31\s+31\s*\/\s*31\s+\+1\s+31\s*\/\s*32\s+1\s*\/\s*0/u);
  await page.locator('.evaluation-changes').filter({ has: page.getByRole('heading', { name: 'Improved (1)', exact: true }) })
    .getByRole('button', { name: /JSON extraction/ }).click();
  await page.getByRole('heading', { name: /Base output/ }).waitFor();
  await page.getByRole('heading', { name: /Tuned output/ }).waitFor();
  await page.getByText(privateOutput, { exact: true }).waitFor();
  assert(!decodeURIComponent(page.url()).includes(privateOutput));

  await page.evaluate(() => {
    const random = crypto.getRandomValues.bind(crypto);
    crypto.getRandomValues = array => (array.byteLength === 1 ? (array[0] = 0, array) : random(array));
  });
  await page.getByText(/Start blind review before exposing the labeled case outputs/).waitFor();
  await page.getByRole('link', { name: 'Start blind review' }).click();
  await page.getByRole('heading', { name: 'Blind review', exact: true }).waitFor();
  await page.getByRole('heading', { name: 'Response A', exact: true }).waitFor();
  await page.getByRole('heading', { name: 'Response B', exact: true }).waitFor();
  assert.equal(await page.getByRole('heading', { name: /Response.*\((?:base|tuned)\)/ }).count(), 0);
  assert.equal(await page.getByRole('heading', { name: 'Expected answer' }).count(), 0);
  assert.equal(await page.getByRole('table').count(), 0);
  const ballot = page.getByRole('region', { name: 'Case 1 of 31' });
  const choices = ballot.getByRole('group', { name: 'Which reply better answers the prompt?' });
  const blindTree = await ballot.ariaSnapshot();
  assert.match(blindTree, /heading "Response A"/);
  assert.match(blindTree, /heading "Response B"/);
  assert.doesNotMatch(blindTree, /heading "(?:Response [AB] \(|Expected answer)/);
  const assignment = await page.evaluate(() => Object.entries(localStorage).find(([key]) => key.startsWith('modelforge.blind-vote.v1:')));
  assert(assignment);
  assert.deepEqual(JSON.parse(assignment[1]), { aIsBase: true });
  const firstShown = await page.locator('.evaluation-output pre').allTextContents();
  await page.getByRole('button', { name: 'Skip to next case', exact: true }).click();
  // The failed base generation remains in the evaluation, but not in blind voting.
  await page.getByRole('heading', { name: 'Case 2 of 31', exact: true }).waitFor();
  await page.evaluate(() => {
    const random = crypto.getRandomValues.bind(crypto);
    crypto.getRandomValues = array => (array.byteLength === 1 ? (array[0] = 1, array) : random(array));
  });
  await page.getByRole('button', { name: 'Previous case', exact: true }).click();
  await page.getByRole('heading', { name: 'Response A', exact: true }).waitFor();
  assert.deepEqual(await page.locator('.evaluation-output pre').allTextContents(), firstShown);
  await page.addInitScript(() => {
    const random = crypto.getRandomValues.bind(crypto);
    crypto.getRandomValues = array => (array.byteLength === 1 ? (array[0] = 1, array) : random(array));
  });
  await page.reload();
  await page.getByRole('heading', { name: 'Response A', exact: true }).waitFor();
  assert.deepEqual(await page.locator('.evaluation-output pre').allTextContents(), firstShown);
  assert.equal(await page.evaluate(key => localStorage.getItem(key), assignment[0]), assignment[1]);
  const otherTab = await context.newPage();
  await otherTab.addInitScript(() => {
    const random = crypto.getRandomValues.bind(crypto);
    crypto.getRandomValues = array => (array.byteLength === 1 ? (array[0] = 1, array) : random(array));
  });
  await otherTab.goto(page.url());
  await otherTab.getByRole('heading', { name: 'Response A', exact: true }).waitFor();
  const beforeVote = await otherTab.locator('.evaluation-output pre').allTextContents();
  assert.deepEqual(beforeVote, firstShown);
  const keyboardVote = choices.getByRole('button', { name: 'Prefer A', exact: true });
  await keyboardVote.focus();
  for (const name of ['Prefer B', 'Tie', 'Neither is satisfactory']) {
    await page.keyboard.press('Tab');
    assert(await choices.getByRole('button', { name, exact: true }).evaluate(element => element === document.activeElement));
  }
  for (let index = 0; index < 3; index++) await page.keyboard.press('Shift+Tab');
  assert(await keyboardVote.evaluate(element => element === document.activeElement));
  await page.keyboard.press('Enter');
  const confirmation = ballot.getByRole('status').filter({ hasText: 'Vote recorded: Prefer A.' });
  await until(() => confirmation.evaluate(element => element === document.activeElement), 'keyboard focus on vote confirmation status');
  await page.keyboard.press('Tab');
  assert(await ballot.getByRole('button', { name: 'Next case', exact: true }).evaluate(element => element === document.activeElement));
  await otherTab.getByText(/Preference totals \(1 of 31 voted\)/).waitFor();
  // A vote from another tab refreshes the counts, but should not reveal this tab's ballot.
  await otherTab.getByRole('heading', { name: 'Response A', exact: true }).waitFor();
  await otherTab.getByRole('button', { name: 'Prefer B', exact: true }).click();
  await otherTab.getByText(/A vote was already recorded in this browser/).waitFor();
  await otherTab.getByRole('heading', { name: 'Response A (base)', exact: true }).waitFor();
  await otherTab.getByText(/Prefer A was the saved choice/).waitFor();
  assert.deepEqual(await otherTab.locator('.evaluation-output pre').allTextContents(), beforeVote);
  await otherTab.close();
  const identity = await page.getByRole('heading', { name: /^Response A \(/ }).innerText();
  assert.match(identity, /^Response A \((?:base|tuned)\)$/);
  await page.reload();
  assert.equal(await page.getByRole('heading', { name: identity, exact: true }).innerText(), identity);
  await page.getByRole('button', { name: 'Next case', exact: true }).press('Enter');
  const caseHeading = page.getByRole('heading', { name: 'Case 2 of 31', exact: true });
  await until(() => caseHeading.evaluate(element => element === document.activeElement), 'keyboard focus on next case heading');
  await page.getByRole('heading', { name: 'Response A', exact: true }).waitFor();
  await page.getByRole('button', { name: 'Neither is satisfactory', exact: true }).click();
  await page.getByText('Vote recorded: Neither is satisfactory.', { exact: true }).waitFor();
  await page.getByText(/Preference totals \(2 of 31 voted\)/).click();
  assert.match(await page.getByText(/Base:.*Tuned:/).innerText(), /Neither: 1/);
  const blindHref = new URL(page.url()).hash;
  await page.goto(`${origin}${blindHref.replace(base, mismatch.run_id)}`);
  await page.getByRole('alert').getByText('Blind review needs two compatible evaluation reports.', { exact: false }).waitFor();

  await page.goto(`${origin}/#/evaluations/compare/${mismatch.run_id}/${tuned}`);
  await page.getByRole('heading', { name: 'These evaluations can’t be compared' }).waitFor();
  assert.equal(await page.getByRole('table').count(), 0);
  assert.equal(await page.getByRole('heading', { name: 'Changed cases' }).count(), 0);
  const playgroundRequests = [];
  await page.route('**/api/playground/availability', route => route.fulfill({ json: { available: true } }));
  await page.route('**/api/playground/*', route => {
    if (new URL(route.request().url()).pathname.endsWith('/availability')) return route.fallback();
    playgroundRequests.push({ url: route.request().url(), body: route.request().postDataJSON() });
    return route.fulfill({ json: {
      base: { text: 'Synthetic base answer', finish: 'stop' },
      tuned: { text: 'Synthetic tuned answer', finish: 'length' },
    } });
  });
  await page.getByRole('navigation', { name: 'Workbench' }).getByRole('link', { name: 'Models' }).click();
  await page.getByRole('link', { name: 'Compare a prompt' }).click();
  await page.getByLabel('Saved training run').selectOption(trained.run_id);
  await page.getByLabel('Prompt', { exact: true }).fill('One private example, please.');
  await page.getByLabel('Maximum reply tokens').fill('40');
  await page.getByRole('button', { name: 'Compare replies' }).click();
  await page.getByText('Synthetic base answer', { exact: true }).waitFor();
  await page.getByText('Synthetic tuned answer', { exact: true }).waitFor();
  assert.deepEqual(playgroundRequests, [{
    url: `${origin}/api/playground/${trained.run_id}`,
    body: { prompt: 'One private example, please.', max_new_tokens: 40 },
  }]);
  await page.reload();
  await page.getByLabel('Prompt', { exact: true }).waitFor();
  assert.equal(await page.getByLabel('Prompt', { exact: true }).inputValue(), '');
  assert.equal(await page.getByText('Synthetic tuned answer', { exact: true }).count(), 0);

  await page.goto(`${origin}/#/runs`);
  await page.getByRole('link', { name: /Exact baseline.*Evaluation/ }).waitFor();
  assert.equal(await page.getByText(privateOutput, { exact: true }).count(), 0);
  assert.deepEqual(errors, []);
});
