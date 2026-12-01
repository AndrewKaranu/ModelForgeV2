import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { moduleLoader, readJson, watch } from './support.mjs';

const fixture = readJson('contracts/fixtures/runs/run-api.json');
const report = fixture.evaluation_report;

test('evaluation routes preserve run IDs and reject malformed comparison links', async t => {
  const load = await moduleLoader(t);
  const { comparePath, evaluationPath, parseEvaluationRoute } = await load('/src/evaluation/evaluation-data.ts');
  const { parseRunRoute, runPath } = await load('/src/runs/run-ui.ts');
  assert.deepEqual(parseEvaluationRoute('#/evaluate'), { page: 'start', adapter: null });
  assert.deepEqual(parseEvaluationRoute(evaluationPath('a/b?c')), { page: 'start', adapter: 'a/b?c' });
  assert.deepEqual(parseEvaluationRoute(comparePath('base/1', 'tuned 2')), { page: 'compare', base: 'base/1', tuned: 'tuned 2' });
  for (const path of ['#/evaluations/compare/x', '#/evaluations/compare//x', '#/evaluations/compare/x/%2E%2E']) {
    assert.deepEqual(parseEvaluationRoute(path), { page: 'not-found' });
  }
  assert.deepEqual(parseRunRoute(runPath('run_x', 'results')), { page: 'run', runId: 'run_x', tab: 'results' });
});

test('evaluation progress and retry use cases from the current attempt', async t => {
  const load = await moduleLoader(t);
  const { progress, runName, stateStatus, stages } = await load('/src/runs/run-ui.ts');
  const { startOptions, cancelEffect } = await load('/src/runs/controls.ts');
  const run = { ...fixture.runs.runs[0], kind: 'eval', request: report.request, state: 'running', attempt_id: 'active' };
  const events = [['older', 19], ['active', 1], ['active', 2]].map(([attempt_id, done]) => ({
    attempt_id, payload: { type: 'eval_progress', done, total: 32 },
  }));
  assert.equal(runName({ ...run, request: null }), 'Evaluation');
  assert.equal(progress(run, [events[0]], []), null);
  assert.equal(progress(run, events, []), 'Case 2 of 32');
  assert.equal(stateStatus('running', run.kind).label, 'Evaluating');
  assert.deepEqual(stages(run, [], run.attempt_id).map(stage => stage.label), ['Queued', 'Checks', 'Evaluating', 'Saving', 'Done']);
  assert.deepEqual(startOptions(run, [], [], []).options.map(option => option.id), ['']);
  assert.equal(cancelEffect(run), 'Evaluation stops, and no report is saved.');
});

test('older saved versions are exposed and mismatched immutable suite references are refused', async t => {
  const load = await moduleLoader(t);
  const { datasetVersions, suiteRows } = await load('/src/evaluation/evaluation-data.ts');
  const { createClient } = await load('/src/api/generated/dataset-import/client/index.ts');
  const paths = [];
  const expected = report.protocol.suite;
  const client = createClient({
    baseUrl: 'http://localhost',
    fetch: async req => {
      const path = new URL(req.url).pathname;
      paths.push(path);
      const version = path.split('/').at(-1);
      if (version === 'ref') return Response.json({ ...expected, manifest: { ...expected.manifest, sha256: 'changed' } });
      return Response.json({
        dataset_id: expected.dataset_id, version_id: version,
        parent_version_id: version === 'v2' ? 'v1' : null,
      });
    },
  });
  const signal = new AbortController().signal;
  assert.deepEqual((await datasetVersions(client, { dataset_id: expected.dataset_id, latest_version_id: 'v2' }, signal))
    .map(version => version.version_id), ['v2', 'v1']);
  await assert.rejects(suiteRows(client, report, signal), /no longer matches/);
  assert.equal(paths.length, 3);
  assert(paths.at(-1).endsWith('/ref'));
});

test('the baseline picker only includes completed reports accepted by the comparison API', async t => {
  const load = await moduleLoader(t);
  const { compatibleBaselines } = await load('/src/evaluation/evaluation-data.ts');
  const { createClient } = await load('/src/api/generated/runs/client/index.ts');
  const candidate = {
    kind: 'eval', state: 'succeeded', artifact: report.protocol.suite.manifest, request: {
      ...report.request, target: { kind: 'base', recipe: report.protocol.recipe }, max_new_tokens: report.protocol.max_new_tokens,
    },
  };
  const calls = [];
  const client = createClient({
    baseUrl: 'http://localhost',
    fetch: async req => {
      const { pathname, searchParams } = new URL(req.url);
      if (pathname === '/api/runs') return Response.json({ runs: [
        { ...candidate, run_id: 'matching' },
        { ...candidate, run_id: 'incompatible' },
        { ...candidate, run_id: 'other-limit', request: { ...candidate.request, max_new_tokens: 1 } },
        { ...candidate, run_id: 'incomplete', state: 'queued' },
      ], next_offset: null });
      assert.equal(searchParams.get('tuned'), report.run_id);
      const base = searchParams.get('base');
      calls.push(base);
      return Response.json(base === 'matching' ? { comparable: true, rows: [], counts: [] } : fixture.evaluation_incomparable);
    },
  });
  const selected = await compatibleBaselines(client, report, new AbortController().signal);
  assert.deepEqual(selected.map(run => run.run_id), ['matching']);
  assert.deepEqual(calls, ['matching', 'incompatible']);
});

test('row output renders as plain text and failure details show without scoring it', async t => {
  const { CaseOutput } = await (await moduleLoader(t))('/src/evaluation/results.tsx');
  const result = report.results[0];
  const html = renderToStaticMarkup(createElement(CaseOutput, {
    result: { ...result, output: '<b>Model text</b>', finish: 'length', parse: 'unparsed', correct: false },
  }));
  assert.match(html, /&lt;b&gt;Model text&lt;\/b&gt;/);
  assert.doesNotMatch(html, /<b>Model text/);
  assert.match(html, /token limit/);
  assert.match(html, /couldn’t parse/);
  const failed = renderToStaticMarkup(createElement(CaseOutput, {
    result: { ...result, finish: 'error', correct: null, error_code: 'generation_failed' },
  }));
  assert.match(failed, /generation_failed/);
  assert.doesNotMatch(failed, /Mismatch|Matched the expected/);
});

test('ordinary evaluation run polling never pulls scored case output', async t => {
  const load = await moduleLoader(t);
  const { watchRun } = await load('/src/runs/run-data.ts');
  const { createClient } = await load('/src/api/generated/runs/client/index.ts');
  const run = {
    ...fixture.runs.runs[0], kind: 'eval', state: 'succeeded', request: report.request,
    run_id: report.run_id, attempt_id: report.attempt_id, last_sequence: 1, worker: null, worker_active: false,
    artifact: report.protocol.suite.manifest, error: null,
  };
  const route = `/api/runs/${run.run_id}`;
  const sent = [];
  const client = createClient({
    baseUrl: 'http://localhost',
    fetch: async req => {
      const { pathname } = new URL(req.url);
      sent.push(pathname);
      if (pathname === route) return Response.json(run);
      if (pathname === route + '/events') return Response.json({
        events: [{
          run_id: run.run_id, attempt_id: run.attempt_id, sequence: 1, at: run.updated_at,
          payload: { type: 'state_changed', from_state: 'finalizing', to_state: 'succeeded', error: null },
        }], next_after: 1, has_more: false,
      });
      if (pathname === route + '/attempts') return Response.json({ attempts: [], next_offset: null });
      if (pathname === route + '/checkpoints') return Response.json({ checkpoints: [], next_offset: null });
      return Response.json(report);
    },
  });
  const watcher = watch((onChange, wait) => watchRun(client, run.run_id, onChange, wait));
  t.after(() => watcher.polling.stop());
  const snapshot = await watcher.idle();
  assert.equal(snapshot.run.kind, 'eval');
  assert.equal(snapshot.run.state, 'succeeded');
  assert.equal(snapshot.artifact, null);
  assert(!sent.includes(route + '/artifact'));
});
