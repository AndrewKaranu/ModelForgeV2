import assert from 'node:assert/strict';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { setTimeout as delay } from 'node:timers/promises';
import { chromium } from 'playwright-core';
import { controller, controllerPython, freePort, root, stop } from './support.mjs';

async function until(check, name, seconds = 30) {
  const deadline = Date.now() + seconds * 1000;
  while (Date.now() < deadline) {
    const result = await check();
    if (result) return result;
    await delay(70);
  }
  assert.fail(`Timed out waiting for ${name}`);
}

test('launch public diagnostics from a real model artifact and recover pinned-input refusal after reload', { timeout: 120000 }, async t => {
  const python = controllerPython();
  const browser = await chromium.launch(process.env.MODELFORGE_TEST_CHROME ? {executablePath:process.env.MODELFORGE_TEST_CHROME} : {});
  t.after(() => browser.close());
  const port = await freePort();
  const origin = `http://127.0.0.1:${port}`;
  const folder = await mkdtemp(join(tmpdir(), 'modelforge-evaluate-browser-'));
  const control = join(folder, 'control');
  await mkdir(control);
  await writeFile(join(control, 'plan.json'), JSON.stringify({ train: { steps: 4, save_every: 2 }, evaluate: { wait_for: 'go', fail_base_case: 2 } }));
  const app = ['--app-dir', join(root, 'tests'), 'sft_controller:create'];
  const env = { XDG_STATE_HOME: join(folder, 'state'), MODELFORGE_TEST_CONTROL: control, MODELFORGE_SFT_RUNTIME: '', MODELFORGE_BENCHMARK_PYTHON:python, MODELFORGE_BENCHMARK_ARC:join(control,'plan.json'), MODELFORGE_BENCHMARK_IFEVAL:join(control,'plan.json'), MODELFORGE_BENCHMARK_LOCK:join(control,'plan.json') };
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

  const page = await browser.newPage();
  await page.goto(origin+'/#/runs/'+trained.run_id+'/model');
  const open = () => page.getByText('Public benchmarks: compare base and adapter', {exact:true}).click();
  const initial = await api('/runs/'+trained.run_id+'/benchmarks');
  assert.equal(initial.ready,true,JSON.stringify(initial));
  await open();
  await page.getByLabel('Benchmark', {exact:true}).selectOption('arc_challenge');
  const launch=page.getByRole('button',{name:'Start benchmark comparison'});
  const submit = '**/api/runs/' + trained.run_id + '/benchmarks';
  const requests = [];
  await page.route(submit, async route => {
    if (route.request().method() !== 'POST') return route.continue();
    requests.push(route.request().postDataJSON().request_id);
    const response = await route.fetch();
    if (requests.length === 1) return route.abort('failed');
    return route.fulfill({response});
  });
  await launch.click();
  await page.getByText(/does not match the pinned test file checksum/).waitFor({timeout:20000});
  const jobs=await api('/runs/'+trained.run_id+'/benchmarks');
  assert.equal(jobs.jobs.length,1);
  assert.deepEqual(jobs.jobs[0].tasks,['arc_challenge']);
  assert.equal(jobs.jobs[0].status,'failed');
  await page.reload();
  await open();
  await page.getByRole('button',{name:'Resume verified cases'}).waitFor();
  await page.getByLabel('Benchmark', {exact:true}).selectOption('arc_challenge');
  await launch.click();
  await until(async () => requests.length === 2, 'same benchmark request to retry');
  assert.equal(requests[0], requests[1]);
  assert.equal((await api('/runs/'+trained.run_id+'/benchmarks')).jobs.length,1);
});
