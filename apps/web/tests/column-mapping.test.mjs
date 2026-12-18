import assert from 'node:assert/strict';
import { test } from 'node:test';
import { moduleLoader } from './support.mjs';

test('mapping uses unambiguous fields, permits custom names, and never invents a target', async t => {
  const { suggestColumns, mappingError } = await (await moduleLoader(t))('/src/data/column-mapping.tsx');
  const detect = (...columns) => suggestColumns({ container: 'jsonl', columns });
  assert.equal(detect('Question', 'Answer').prompt, 'Question');
  assert.equal(detect('instruction', 'input', 'output').context, 'input');
  assert.equal(detect('input', 'output').prompt, 'input');
  assert.equal(detect('input', 'output').context, undefined);
  assert.equal(detect('conversations').messages, 'conversations');
  assert.equal(detect('messages', 'prompt').messages, 'messages');
  assert.match(mappingError(detect('prompt', 'answer', 'response')), /Choose a user prompt/);
  assert.match(mappingError(detect('text')), /Missing answers/);
  assert.match(mappingError({ prompt: 'same', response: 'same' }), /different column/);
  assert.equal(mappingError({ prompt: 'src', response: 'tgt' }), '');
});
