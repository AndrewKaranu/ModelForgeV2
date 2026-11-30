import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';

const fixture = JSON.parse(
  readFileSync(new URL('../../../contracts/fixtures/runs/run-api.json', import.meta.url), 'utf8'),
);

test('the run client sends what the user last saw, and where a retry starts', async (t) => {
  const server = await createServer({
    root: fileURLToPath(new URL('..', import.meta.url)),
    configFile: false,
    appType: 'custom',
    server: { middlewareMode: true, ws: false },
  });
  t.after(() => server.close());
  const sdk = await server.ssrLoadModule('/src/api/generated/runs/index.ts');
  const { createClient } = await server.ssrLoadModule('/src/api/generated/runs/client/index.ts');

  const sent = [];
  const client = createClient({
    baseUrl: 'http://localhost',
    fetch: async (request) => {
      sent.push([request.method, new URL(request.url).pathname, request.headers.get('Content-Type'), await request.text()]);
      return Response.json(fixture.runs.runs[0]);
    },
  });
  const path = { run_id: 'run_e' };
  const body = fixture.retry_from_checkpoint;
  const latest = { expected_attempt_id: body.expected_attempt_id, expected_event: body.expected_event };
  assert.equal((await sdk.retryRun({ client, path, body: latest })).data.run_id, fixture.runs.runs[0].run_id);
  await sdk.retryRun({ client, path, body });
  await sdk.cancelRun({ client, path, body: latest });
  assert.deepEqual(sent, [
    ['POST', '/api/runs/run_e/retry', 'application/json', JSON.stringify(latest)],
    ['POST', '/api/runs/run_e/retry', 'application/json', JSON.stringify(body)],
    ['POST', '/api/runs/run_e/cancel', 'application/json', JSON.stringify(latest)],
  ]);
});
