import { readFileSync } from 'node:fs';
import { setTimeout as delay } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';

const root = new URL('../../../', import.meta.url);

export function readJson(path) {
  return JSON.parse(readFileSync(new URL(path, root), 'utf8'));
}

/** A run saved by MF-006b's GPU session. */
export function gpuRun(label) {
  const folder = 'docs/tasks/evidence/mf-006b/runs/';
  const saved = readJson(`${folder}${label}.json`);
  const events = readFileSync(new URL(`${folder}${label}.events.jsonl`, root), 'utf8')
    .trimEnd().split('\n').map(line => JSON.parse(line));
  const attempts = saved.attempts.toSorted((a, b) => a.number - b.number);
  // Each attempt's preflight report, saved as preflight-<attempt number>.
  const reports = Object.fromEntries(attempts.flatMap(attempt => (
    saved[`preflight-${attempt.number}`] ? [[attempt.attempt_id, saved[`preflight-${attempt.number}`]]] : [])));
  return { ...saved, events, attempts, reports, model: saved.model ?? null };
}

/** Load the app's TypeScript modules. */
export async function moduleLoader(t) {
  const server = await createServer({
    root: fileURLToPath(new URL('..', import.meta.url)),
    configFile: false,
    appType: 'custom',
    server: { middlewareMode: true, ws: false },
  });
  t.after(() => server.close());
  return path => server.ssrLoadModule(path);
}

/** Run the watcher, but let the test decide when each wait ends. */
export function watch(start) {
  const updates = [];
  const delays = [];
  let wake = null;
  let waiting = Promise.withResolvers();
  const wait = (milliseconds, signal) => new Promise(resolve => {
    delays.push(milliseconds);
    const done = () => {
      signal.removeEventListener('abort', done);
      resolve();
    };
    wake = done;
    signal.addEventListener('abort', done);
    waiting.resolve();
  });
  const polling = start(update => updates.push(update), wait);
  const idle = async () => {
    await Promise.race([waiting.promise, delay(5000).then(() => { throw new Error('It never finished refreshing'); })]);
    return updates.at(-1);
  };
  return {
    polling, updates, delays, idle,
    /** End the wait, then wait for the next refresh to finish. */
    async next() {
      await idle();
      waiting = Promise.withResolvers();
      wake();
      return idle();
    },
    /** Expect another refresh, such as after `wake`. */
    expect() { waiting = Promise.withResolvers(); },
  };
}
