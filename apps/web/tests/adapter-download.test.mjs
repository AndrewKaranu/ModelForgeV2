import assert from 'node:assert/strict';
import { test } from 'node:test';
import { moduleLoader } from './support.mjs';

test('adapter download preparation reads readiness only and returns the native download URL', async t => {
  const load = await moduleLoader(t);
  const { prepareAdapterDownload } = await load('/src/runs/adapter-download.tsx');
  const { createClient } = await load('/src/api/generated/runs/client/index.ts');
  const download = reply => {
    const client = createClient({ baseUrl: 'http://127.0.0.1:8000', fetch: request => {
      assert.equal(request.method, 'GET');
      assert.equal(new URL(request.url).pathname, '/api/runs/run-id/export/readiness');
      return reply();
    } });
    return prepareAdapterDownload(client, 'run-id', new AbortController().signal);
  };

  assert.equal(await download(() => new Response(null, { status: 204 })),
    'http://127.0.0.1:8000/api/runs/run-id/export');
  await assert.rejects(download(() => Response.json({
    code: 'export_artifact_invalid', message: 'The saved adapter is damaged.',
  }, { status: 409 })), /saved adapter is damaged/);
});
