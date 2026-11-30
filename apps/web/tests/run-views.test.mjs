import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { gpuRun, moduleLoader } from './support.mjs';

/** Render the real components to HTML, as the browser would show them before any interaction. */
async function views(t) {
  const load = await moduleLoader(t);
  const { LossChart } = await load('/src/runs/loss-chart.tsx');
  const { SettingsTab } = await load('/src/runs/detail-tabs.tsx');
  const { metricPath } = await load('/src/runs/metrics.ts');
  const chart = (points, numbers = new Map([['a1', 1]])) => renderToStaticMarkup(createElement(LossChart, {
    path: { points, segments: [{ attemptId: 'a1', after: 0, upTo: null }], problem: null }, numbers,
  }));
  const settings = props => renderToStaticMarkup(createElement(SettingsTab, props));
  return { chart, settings, metricPath };
}

const point = (step, loss, evalLoss = null) => ({
  attemptId: 'a1', step, epoch: step, loss, evalLoss, learningRate: null, gradNorm: null, peakVramMib: null,
});
const circles = (html, kind) => (html.match(new RegExp(`<circle class="chart-dot dot-${kind}"`, 'g')) ?? []).length;
const heights = (html, kind) => [...html.matchAll(new RegExp(`<circle class="chart-dot dot-${kind}" cx="[^"]+" cy="([^"]+)"`, 'g'))].map(match => Number(match[1]));

test('a very long run still renders, and draws a limited number of points', async t => {
  const { chart } = await views(t);
  // Chromium refuses about 70,000 arguments to one call, and Node about twice that. This is past both.
  const points = Array.from({ length: 150000 }, (_, index) => point(index + 1, 2 / (index + 1), index % 100 ? null : 1 / (index + 1)));
  const html = chart(points);
  assert.match(html, /Training loss went from 2 at step 1 to 1\.33E-5 at step 150000\./);
  const lines = [...html.matchAll(/<path class="chart-line line-loss" d="([^"]+)"/g)].map(match => match[1].split(/[ML]/).length - 1);
  assert(lines.length === 1 && lines[0] <= 400, String(lines));
  assert.match(html, /on a log scale/);
  // A zero keeps it on a linear scale, which works out its ticks differently.
  const linear = chart([point(0, 0), ...points]);
  assert.match(linear, /Training loss went from 0 at step 0/);
  assert.doesNotMatch(linear, /on a log scale/);
});

test('a training loss with only one step is still drawn', async t => {
  const { chart, metricPath } = await views(t);
  const { events, attempts, run } = gpuRun('limit-short');
  const path = metricPath(events, attempts, run.attempt_id);
  assert.equal(path.points.length, 1);
  const html = chart(path.points, new Map([[run.attempt_id, 1]]));
  assert.equal(circles(html, 'loss'), 1);
  // A one-step part of a longer line is drawn too, but steps on a line don't get markers.
  const split = chart([point(1, 1), point(2, 0.9), point(3, 0.8), point(10, 0.5)]);
  assert.equal(circles(split, 'loss'), 1);
  assert.equal(circles(chart([point(1, 1), point(2, 0.9)]), 'loss'), 0);
});

test('a loss of zero is never drawn at the height of a positive loss', async t => {
  const { chart } = await views(t);
  // Positive values span more than 100 times, which would otherwise start on a log scale.
  const html = chart([point(1, 1, 0), point(2, 0.5), point(3, 0.0001, 0.0001)]);
  assert.doesNotMatch(html, /type="checkbox"/);
  assert.doesNotMatch(html, /on a log scale/);
  const [zero, small] = heights(html, 'eval');
  assert.notEqual(zero, small);
  // Without a zero, a wide range still starts on a log scale.
  assert.match(chart([point(1, 1, 0.5), point(2, 0.5), point(3, 0.0001, 0.0001)]), /Loss by step, on a log scale/);
});

test('checks loaded earlier say when they may be out of date', async t => {
  const { settings } = await views(t);
  const g8 = gpuRun('g8');
  const third = g8.attempts[2];
  const snapshot = (outdated, reports = g8.reports) => ({
    run: g8.run, events: g8.events, attempts: g8.attempts, checkpoints: g8.checkpoints, reports, artifact: g8.model, outdated,
  });
  const props = { run: g8.run, attemptId: third.attempt_id, number: 3, attempt: third };
  const problem = { offline: true, message: 'Could not reach the local controller.' };
  const stale = settings({ ...props, snapshot: snapshot({ reports: problem }) });
  assert.match(stale, /The checks passed\./);
  assert.match(stale, /Could not reach the local controller\. These results may be out of date\./);
  assert.doesNotMatch(settings({ ...props, snapshot: snapshot({}) }), /may be out of date/);
  // Without a report, it says the report hasn't loaded instead.
  const missing = settings({ ...props, snapshot: snapshot({ reports: problem }, {}) });
  assert.match(missing, /the full report hasn’t loaded/);
  assert.doesNotMatch(missing, /These results may be out of date/);
});
