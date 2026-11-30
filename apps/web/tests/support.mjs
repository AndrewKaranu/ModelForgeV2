import { readFileSync } from 'node:fs';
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
