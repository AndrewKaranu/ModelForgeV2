import assert from 'node:assert/strict';
import { test } from 'node:test';
import { moduleLoader, readJson } from './support.mjs';

const fixture = readJson('contracts/fixtures/dataset-import.json');
const parent = fixture.publishedVersionRef;
const kinds = (json, tool_call, text, not_scoreable) => [
  { kind: 'json', rows: json }, { kind: 'tool_call', rows: tool_call }, { kind: 'text', rows: text },
  { kind: 'not_scoreable', rows: not_scoreable },
];
const preview = {
  parent, splitter_version: 2, seed: 7, balance_test_kinds: true, total_rows: 104, scoreable_rows: 96,
  held_out_eligible_rows: 88, not_scoreable_rows: 8, duplicates: { groups: 2, rows: 6 }, shared_turns: { groups: 1, rows: 4 }, failures: [], plan_sha256: 'a'.repeat(64),
  splits: [
    { role: 'train', target_rows: 84, rows: 84, kinds: kinds(25, 25, 26, 8) },
    { role: 'validation', target_rows: 10, rows: 10, kinds: kinds(3, 3, 4, 0) },
    { role: 'test', target_rows: 10, rows: 10, kinds: kinds(4, 3, 3, 0) },
  ],
};

test('the split preview explains its targets, held-out rows, duplicates, and seed', async t => {
  const { splitNotes } = await (await moduleLoader(t))('/src/data/dataset-ui.ts');
  assert.deepEqual(splitNotes(preview), [
    'Validation and test each aim for 10% of 104 rows, which is 10. Train gets the rest.',
    '96 of 104 rows can be scored. Only rows ending in an assistant reply can be scored.',
    '88 of 104 rows are eligible for validation or test after excluding unscoreable rows and linked conversations.',
    '8 rows can’t be scored, so they stay in train.',
    '6 rows are exact copies of 2 conversations. Every copy stays in train, so validation and test hold distinct conversations and no conversation counts twice in their scores.',
    '4 rows belong to groups linked by the same assistant reply and preceding context. All stay in train, so matching parts of conversations cannot cross splits. This count can include exact copies.',
    'Test takes JSON, tool-call, and text rows in turn, so each kind is as even as the data allows.',
    'Seed 7 gives the same plan every time.',
  ]);
  const plain = splitNotes({ ...preview, balance_test_kinds: false, not_scoreable_rows: 0, duplicates: { groups: 0, rows: 0 }, shared_turns: { groups: 0, rows: 0 } });
  assert.equal(plain.length, 4);
});

test('a pending request survives a hash change and is scoped to the original version', async t => {
  const { pendingSplitAttempt, rememberSplitAttempt, forgetSplitAttempt } = await (await moduleLoader(t))('/src/data/dataset-ui.ts');
  const path = { dataset_id: parent.dataset_id, version_id: parent.version_id };
  const saved = new Map();
  const storage = {
    getItem: name => saved.get(name) ?? null, setItem: (name, value) => saved.set(name, value),
    removeItem: name => saved.delete(name), key: index => [...saved.keys()][index] ?? null,
    get length() { return saved.size; },
  };
  const oldDigest = 'd'.repeat(64);
  const legacy = `modelforge.split-attempt.v1:${JSON.stringify([path.dataset_id, path.version_id, oldDigest])}`;
  storage.setItem(legacy, 'old-key');
  storage.setItem('modelforge.split-attempt.v1:not-json', 'bad-key');
  assert.deepEqual(pendingSplitAttempt(path, storage), { storageName: legacy, plan: oldDigest, body: null, key: 'old-key' });
  assert.equal(pendingSplitAttempt({ ...path, version_id: 'another-version' }, storage), null);

  const original = { seed: 7, balance_test_kinds: true, plan_sha256: preview.plan_sha256 };
  const attempt = rememberSplitAttempt(path, original, storage);
  assert.deepEqual(pendingSplitAttempt(path, storage), attempt);
  forgetSplitAttempt({ ...attempt, key: 'another-key' }, storage);
  assert.deepEqual(pendingSplitAttempt(path, storage), attempt);
  forgetSplitAttempt(attempt, storage);
  assert.equal(pendingSplitAttempt(path, storage).plan, oldDigest);
  forgetSplitAttempt(pendingSplitAttempt(path, storage), storage);
  assert.equal(pendingSplitAttempt(path, storage), null);
  const broken = { getItem() { throw new Error('blocked'); }, setItem() { throw new Error('blocked'); } };
  assert.match(rememberSplitAttempt(path, original, broken).key, /^[0-9a-f-]{36}$/);
  assert.equal(pendingSplitAttempt(path, broken), null);
});

test('the generated client previews and publishes the exact plan with its key', async t => {
  const load = await moduleLoader(t);
  const sdk = await load('/src/api/generated/dataset-import/index.ts');
  const { createClient } = await load('/src/api/generated/dataset-import/client/index.ts');
  const requests = [];
  const publication = { plan_sha256: preview.plan_sha256, train: parent, validation: parent, test: parent };
  const client = createClient({
    baseUrl: 'http://localhost',
    fetch: async request => {
      requests.push([new URL(request.url).pathname, request.headers.get('Idempotency-Key'), request.method === 'POST' ? await request.json() : null]);
      return request.url.endsWith('/preview')
        ? Response.json(preview)
        : Response.json(publication, { status: 201 });
    },
  });
  const path = { dataset_id: 'returns', version_id: 'returns-v1' };
  assert.deepEqual((await sdk.previewDatasetSplits({ client, path, body: { seed: 7, balance_test_kinds: true } })).data, preview);
  const body = { seed: 7, balance_test_kinds: true, plan_sha256: preview.plan_sha256 };
  const saved = await sdk.publishDatasetSplits({ client, path, body, headers: { 'Idempotency-Key': 'split-key' } });
  assert.deepEqual(saved.data, publication);
  const replay = await sdk.recoverDatasetSplits({
    client, path: { ...path, plan_sha256: body.plan_sha256 }, headers: { 'Idempotency-Key': 'original-key' },
  });
  assert.deepEqual(replay.data, publication);
  assert.deepEqual(requests, [
    ['/api/datasets/returns/versions/returns-v1/splits/preview', null, { seed: 7, balance_test_kinds: true }],
    ['/api/datasets/returns/versions/returns-v1/splits', 'split-key', body],
    [`/api/datasets/returns/versions/returns-v1/splits/saved/${body.plan_sha256}`, 'original-key', null],
  ]);
});
