import assert from 'node:assert/strict';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';

test('the fixture workbench supports both shapes, save retry, and pinned reopen', async (t) => {
  const server = await createServer({
    root: fileURLToPath(new URL('..', import.meta.url)),
    configFile: false, appType: 'custom', server: { middlewareMode: true, ws: false },
  });
  t.after(() => server.close());
  const sdk = await server.ssrLoadModule('/src/api/generated/dataset-import/index.ts');
  const { createFixtureClient, sampleFiles } = await server.ssrLoadModule('/src/data/fixture-client.ts');

  const values = new Map();
  const storage = { getItem: key => values.get(key) ?? null, setItem: (key, value) => values.set(key, value) };
  const client = createFixtureClient(storage, true);
  assert.deepEqual((await sdk.listDatasets({ client })).data.datasets, []);

  const [messages, alpaca] = sampleFiles;
  const file = sample => new File([sample.content], sample.name, { type: 'application/x-ndjson' });
  const start = await sdk.startDatasetImport({ client, body: { file: file(messages), format_hint: 'auto' } });
  assert.equal(start.response.status, 202);
  const path = { import_id: start.data.import_id };
  assert.equal((await sdk.getDatasetImport({ client, path })).data.state, 'validating');
  assert.equal((await sdk.listImportRows({ client, path })).error.code, 'import_not_ready');
  const ready = (await sdk.getDatasetImport({ client, path })).data;
  assert.deepEqual(ready.validation, { total_rows: 5, accepted_rows: 2, rejected_rows: 3 });
  const rejected = (await sdk.listImportRows({ client, path, query: { status: 'rejected', limit: 2 } })).data;
  assert.deepEqual(rejected.rows.map(({ row }) => row.source.line_number), [3, 4]);
  assert.deepEqual(rejected.rows[1].row.issues[0].field_path, ['messages', 2, 'tool_call_id']);
  const last = (await sdk.listImportRows({ client, path, query: { status: 'rejected', offset: rejected.next_offset } })).data;
  assert.deepEqual(last.rows.map(({ row }) => row.source.line_number), [5]);
  const report = await sdk.downloadImportRejections({ client, path });
  assert.equal((await report.data.text()).trimEnd().split('\n').length, 3);

  const send = (key, body, api = client) => sdk.publishDatasetImport({
    client: api, path, body, headers: { 'Idempotency-Key': key },
  });
  assert.equal((await send('declined', { name: 'Returns' })).error.code, 'exclusion_confirmation_required');
  const body = { name: 'Returns', allow_excluded_rows: true };
  assert.equal((await send('initial', body)).response.status, 503);
  assert.deepEqual((await sdk.listDatasets({ client })).data.datasets, []);
  const published = (await send('initial', body)).data;
  const versionPath = { dataset_id: published.dataset_id, version_id: published.version_id };
  const reopened = createFixtureClient(storage);
  assert.deepEqual((await send('initial', body, reopened)).data, published);
  assert.equal((await send('initial', { ...body, name: 'Changed' }, reopened)).error.code, 'idempotency_conflict');
  const conflict = (await send('new-key', body, reopened)).error;
  assert.equal(conflict.code, 'import_already_published');
  assert.equal(conflict.dataset_id, versionPath.dataset_id);
  assert.equal(conflict.version_id, versionPath.version_id);
  assert.deepEqual((await sdk.getDatasetVersion({ client: reopened, path: versionPath })).data, published);
  const rows = (await sdk.listDatasetVersionRows({ client: reopened, path: versionPath })).data.rows;
  const messagesInOrder = rows[1].messages;
  assert.deepEqual(messagesInOrder.map(({ role }) => role), ['user', 'assistant', 'tool', 'assistant']);
  assert.equal(messagesInOrder[1].tool_calls[0].id, messagesInOrder[2].tool_call_id);
  const savedReport = await sdk.downloadDatasetVersionRejections({ client: reopened, path: versionPath });
  assert.equal(await savedReport.data.text(), await report.data.text());

  const alpacaStart = await sdk.startDatasetImport({ client, body: { file: file(alpaca), format_hint: 'alpaca_jsonl' } });
  const alpacaPath = { import_id: alpacaStart.data.import_id };
  await sdk.getDatasetImport({ client, path: alpacaPath });
  const alpacaReady = (await sdk.getDatasetImport({ client, path: alpacaPath })).data;
  assert.equal(alpacaReady.source.format, 'alpaca_jsonl');
  assert.deepEqual(alpacaReady.validation, { total_rows: 3, accepted_rows: 2, rejected_rows: 1 });
  const alpacaRows = (await sdk.listImportRows({ client, path: alpacaPath })).data.rows;
  assert.match(alpacaRows[0].row.messages[0].content, /\n\nProduct: desk lamp/);
  assert.equal(alpacaRows[2].row.issues[0].field_path[0], 'output');

  const unknown = await sdk.startDatasetImport({
    client, body: { file: new File(['{"unrecognized": true}\n'], 'unknown.jsonl') },
  });
  const invalid = (await sdk.getDatasetImport({ client, path: { import_id: unknown.data.import_id } })).data;
  assert.equal(invalid.state, 'failed');
  assert.equal(invalid.error.code, 'unsupported_format');
});
