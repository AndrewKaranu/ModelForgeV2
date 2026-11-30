import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';

const fixture = JSON.parse(
  readFileSync(new URL('../../../contracts/fixtures/dataset-import.json', import.meta.url), 'utf8'),
);
const report = readFileSync(
  new URL('../../../contracts/fixtures/rejected-rows.jsonl', import.meta.url), 'utf8',
);

test('the browser client reads rejection reports and reopens a previously saved version', async (t) => {
  const server = await createServer({
    root: fileURLToPath(new URL('..', import.meta.url)),
    configFile: false,
    appType: 'custom',
    server: { middlewareMode: true, ws: false },
  });
  t.after(() => server.close());
  const sdk = await server.ssrLoadModule('/src/api/generated/dataset-import/index.ts');
  const browser = await server.ssrLoadModule('/src/api/dataset-import.ts');
  const { createClient } = await server.ssrLoadModule('/src/api/generated/dataset-import/client/index.ts');

  const client = createClient({
    baseUrl: 'http://localhost',
    fetch: async (request) => {
      const path = new URL(request.url).pathname;
      const versionPath = '/api/datasets/returns/versions/returns-v1';
      switch (path) {
        case '/api/datasets/imports/import-1/rejections':
        case `${versionPath}/rejections`:
          return new Response(report, { headers: { 'Content-Type': 'application/x-ndjson' } });
        case '/api/datasets/imports/empty/rejections':
          return new Response('', { headers: { 'Content-Type': 'application/x-ndjson' } });
        case '/api/datasets/imports/expired/rejections':
          return Response.json({ code: 'import_expired', message: 'The import expired' }, { status: 410 });
        case '/api/datasets/imports/import-1/publish':
          assert.equal(request.headers.get('Idempotency-Key'), 'new-key');
          return Response.json(fixture.alreadyPublished, { status: 409 });
        case versionPath:
          return Response.json(fixture.publishedVersion);
        case `${versionPath}/ref`:
          return Response.json(fixture.publishedVersionRef);
        default:
          throw new Error(`Unexpected request ${path}`);
      }
    },
  });

  const importOptions = { client, path: { import_id: 'import-1' } };
  const download = await sdk.downloadImportRejections(importOptions);
  assert.ok(download.data instanceof Blob);
  assert.equal(await download.data.text(), report);
  const stagedReport = await browser.readImportRejections(importOptions);
  assert.equal(stagedReport.data, report);

  const empty = await browser.readImportRejections({ client, path: { import_id: 'empty' } });
  assert.equal(empty.data, '');
  const expired = await browser.readImportRejections({ client, path: { import_id: 'expired' } });
  assert.equal(expired.error?.code, 'import_expired');

  const publish = await sdk.publishDatasetImport({
    ...importOptions,
    body: fixture.publishRequest,
    headers: { 'Idempotency-Key': 'new-key' },
  });
  assert.deepEqual(publish.error, fixture.alreadyPublished);
  const versionOptions = {
    client,
    path: { dataset_id: publish.error.dataset_id, version_id: publish.error.version_id },
  };
  const version = await sdk.getDatasetVersion(versionOptions);
  assert.deepEqual(version.data, fixture.publishedVersion);
  const ref = await sdk.getDatasetVersionRef(versionOptions);
  assert.deepEqual(ref.data, fixture.publishedVersionRef);
  const savedReport = await browser.readDatasetVersionRejections(versionOptions);
  assert.equal(savedReport.data, report);
});
