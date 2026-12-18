import assert from 'node:assert/strict';
import { test } from 'node:test';
import { moduleLoader } from './support.mjs';

const row = (id, extra = {}) => ({ row_id: id, kind: 'text', output: 'response', finish: 'stop', prompt_sha256: id, ...extra });
const report = (kind, results) => ({
  run_id: kind, attempt_id: kind + '-attempt', protocol_sha256: 'shared', model: { kind }, results,
});

test('blind pairs use matching prompts and skip missing or failed replies', async t => {
  const load = await moduleLoader(t);
  const { blindPairs } = await load('/src/evaluation/blind-review-data.ts');
  const a = report('base', ['yes', 'different', 'failed', 'empty', 'missing'].map(id => row(id)));
  const b = report('adapter', [row('yes', { finish: 'length' }), row('different', { prompt_sha256: 'other' }),
    row('failed', { finish: 'error' }), row('empty', { output: '  ' })]);
  assert.deepEqual(blindPairs(a, b).map(item => item.id), ['yes']);
  assert.throws(() => blindPairs(a, { ...b, protocol_sha256: 'different' }), /same protocol/);
  assert.throws(() => blindPairs(b, a), /same protocol/);
});

test('vote storage binds inputs and records a blind preference without response text', async t => {
  const load = await moduleLoader(t);
  const { blindPairs, voteKey, preference, readBlindVote, saveBlindVote } = await load('/src/evaluation/blind-review-data.ts');
  const before = report('base', [row('r')]), after = report('adapter', [row('r')]);
  const pair = blindPairs(before, after)[0];
  const key = voteKey(before, after, pair);
  const next = voteKey(before, { ...after, attempt_id: 'next' }, pair);
  assert.notEqual(next, key);
  const entries = new Map();
  const storage = () => ({ getItem: key => entries.get(key), setItem: (key, value) => entries.set(key, value) });
  assert.equal(readBlindVote(key, storage), null);
  const vote = { choice: 'a', aIsBase: false };
  assert.equal(saveBlindVote(key, vote, storage), true);
  assert.deepEqual(readBlindVote(key, storage), vote);
  assert.equal(preference(vote), 'tuned');
  assert.equal(preference({ choice: 'b', aIsBase: false }), 'base');
  assert.equal(preference({ choice: 'tie', aIsBase: true }), 'tie');
  assert.equal(preference({ choice: 'neither', aIsBase: false }), 'neither');
  assert.equal(readBlindVote(next, storage), null);
  assert(!entries.get(key).includes(pair.base.output));
  entries.set(key, '{"choice":"unknown","aIsBase":false}');
  assert.equal(readBlindVote(key, storage), null);
  const denied = () => { throw new Error('Blocked by browser'); };
  assert.equal(saveBlindVote(key, vote, denied), false);
  assert.equal(readBlindVote(key, denied), null);
});

test('blind review routes preserve selected evaluation IDs', async t => {
  const load = await moduleLoader(t);
  const { parseEvaluationRoute, blindReviewPath } = await load('/src/evaluation/evaluation-data.ts');
  assert.deepEqual(parseEvaluationRoute(blindReviewPath('base/a', 'adapt b')), { page: 'blind', base: 'base/a', tuned: 'adapt b' });
  assert.deepEqual(parseEvaluationRoute('#/evaluations/blind/../tuned'), { page: 'not-found' });
});

test('first exposure fixes order before a vote and concurrent tabs retain the first vote', async t => {
  const load = await moduleLoader(t);
  const { exposeBallot, readBlindVote, submitBlindVote } = await load('/src/evaluation/blind-review-data.ts');
  const entries = new Map();
  const storage = () => ({ getItem: key => entries.get(key), setItem: (key, value) => entries.set(key, value) });
  let chain = Promise.resolve();
  const lock = (_key, work) => {
    const next = chain.then(work);
    chain = next.then(() => {}, () => {});
    return next;
  };
  const [a, b] = await Promise.all([
    exposeBallot('pair', storage, lock, () => true), exposeBallot('pair', storage, lock, () => false),
  ]);
  assert.deepEqual(a, { ballot: { aIsBase: true }, persisted: true });
  assert.deepEqual(b, a);
  assert.equal(entries.get('pair'), '{"aIsBase":true}');
  assert.equal(readBlindVote('pair', storage), null);
  const [first, second] = await Promise.all([
    submitBlindVote('pair', { aIsBase: true, choice: 'a' }, storage, lock),
    submitBlindVote('pair', { aIsBase: true, choice: 'b' }, storage, lock),
  ]);
  assert.equal(first.alreadyVoted, false);
  assert.equal(second.alreadyVoted, true);
  assert.deepEqual(second.vote, first.vote);
  assert.deepEqual(readBlindVote('pair', storage), first.vote);
});

test('blocked storage or locks still give the same side order without prompts', async t => {
  const load = await moduleLoader(t);
  const { exposeBallot } = await load('/src/evaluation/blind-review-data.ts');
  const denied = () => { throw new Error('Blocked by browser'); };
  const [a, b] = await Promise.all([
    exposeBallot('pair', denied, denied, () => true), exposeBallot('pair', denied, denied, () => false),
  ]);
  assert.deepEqual(a, b);
  assert.equal(a.persisted, false);
});
