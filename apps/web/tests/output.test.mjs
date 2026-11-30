import assert from 'node:assert/strict';
import { test } from 'node:test';
import { setTimeout as delay } from 'node:timers/promises';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { moduleLoader, watch } from './support.mjs';

const ids = { run_id: 'run', attempt_id: 'attempt' };

test('control codes are removed, however the output is split', async t => {
  const { plainText } = await (await moduleLoader(t))('/src/runs/output.ts');
  const cases = [
    ['\x1b[31mred\x1b[0m \x1b[1;38;5;12mbold\x1b[m', 'red bold'],
    ['\x1b[2K\x1b[?25lhidden cursor\x1b[?25h', 'hidden cursor'],
    ['\x1b]0;a title\x07after', 'after'],
    ['\x1b]8;;https://example.com\x1b\\link\x1b]8;;\x1b\\', 'link'],
    ['\x1bP1$r\x1b\\a\x1b_x\x1b\\b\x1b^y\x1b\\c\x1bXz\x1b\\d', 'abcd'],
    ['\x1b(Bplain\x1b7\x1b8\x1b=', 'plain'],
    ['\x9b31mred\x9b0m\x9d0;title\x9cafter\x85\x80', 'redafter'],
    // Cancel, substitute and 8-bit control characters end any code, so the text after them is shown.
    ...['\x1b', '\x1b[3', '\x1b(', '\x1b]0;title', '\x1bPdata', '\x1b]0;title\x1b', '\x9b3', '\x9d0;title'].flatMap(code => (
      ['\x18', '\x1a', '\x85'].map(end => [`${code}${end}after`, 'after']))),
    ['\x1b]0;title\x9b31mred', 'red'],
    // Other control characters don't end a code. A tab inside one is still shown, as in a terminal.
    ['\x1b[3\x071mred', 'red'], ['\x1b\x07[31mred', 'red'], ['\x1b(\x00Bred', 'red'], ['\x1b[3\x7f\x081mred', 'red'],
    ['\x1b[3\t1mred', '\tred'],
    // A new escape ends an unfinished code.
    ['\x1b[3\x1b[31mred', 'red'],
    ['\x1b]0;title\x1b[31mred', 'red'],
    ['\x1b\x1b[31mred', 'red'],
    // An unfinished code never hides the next line, or other letters.
    ['\x1b]0;never finished\nnext line', '\nnext line'],
    ['\x1b]0;never finished\r\nnext line', '\nnext line'],
    ['\x1b[31\nnext line', '\nnext line'],
    ['\x1bé \x1b[3é \x1b(é', 'é é é'],
    // Other control characters are removed, but tabs stay.
    ['a\x00b\x07c\x08d\x7fe\tf\x0bg\x0ch', 'abcde\tfgh'],
    ['one\r\ntwo\r\r\nthree\n\nfour', 'one\ntwo\nthree\n\nfour'],
    // Progress bars keep every update, each on its own line.
    ['\r 0%\r 50%\x1b[K\r\x1b[K100%\nDone\r', ' 0%\n 50%\n100%\nDone'],
    ['日本語 🎉 <b>&amp;</b>', '日本語 🎉 <b>&amp;</b>'],
  ];
  for (const [raw, expected] of cases) {
    assert.equal(plainText()(raw), expected, JSON.stringify(raw));
    const characters = [...raw];
    for (let split = 0; split <= characters.length; split += 1) {
      const clean = plainText();
      const joined = clean(characters.slice(0, split).join('')) + clean(characters.slice(split).join(''));
      assert.equal(joined, expected, `${JSON.stringify(raw)} at ${split}`);
    }
    const clean = plainText();
    assert.equal(characters.map(clean).join(''), expected, JSON.stringify(raw));
  }
});

test('long output keeps its end, and never splits a character', async t => {
  const { keepEnd } = await (await moduleLoader(t))('/src/runs/output.ts');
  assert.equal(keepEnd('abc', 3), 'abc');
  assert.equal(keepEnd('one\ntwo\nthree', 9), 'two\nthree'); // It already starts on a new line.
  assert.equal(keepEnd('one\ntwo\nthree', 8), 'three');
  assert.equal(keepEnd('abcdef', 3), 'def');
  assert.equal(keepEnd('abcdef\n', 3), 'ef\n');
  assert.equal(keepEnd('a🎉bc', 3), 'bc');
  // A very long line is cut instead of removed.
  assert.equal(keepEnd(`${'x'.repeat(30000)}\nend`, 20000).length, 20000);
});

/** Serve this output by byte position, like the controller. Change `output` and `released` as it grows. */
async function setup(t, initial = {}) {
  const load = await moduleLoader(t);
  const { watchOutput } = await load('/src/runs/output.ts');
  const { createClient } = await load('/src/api/generated/runs/client/index.ts');
  const server = { output: '', released: false, live: true, pageSize: 64 * 1024, offsets: [], next: [], ...initial };
  const client = createClient({
    baseUrl: 'http://localhost',
    fetch: async request => {
      const url = new URL(request.url);
      assert.equal(url.pathname, '/api/runs/run/attempts/attempt/output');
      const offset = Number(url.searchParams.get('offset') ?? 0);
      server.offsets.push(offset);
      const respond = () => {
        if (server.output === null) {
          return Response.json({ code: 'output_not_found', message: 'None.', issues: [], total_issues: 0 }, { status: 404 });
        }
        const bytes = Buffer.from(server.output);
        const page = bytes.subarray(offset, offset + server.pageSize);
        const next_offset = offset + page.length;
        return Response.json({ ...ids, offset, next_offset, text: page.toString(), complete: server.released && next_offset >= bytes.length });
      };
      return server.next.length ? server.next.shift()(respond, request) : respond();
    },
  });
  const watcher = watch((onChange, wait) => watchOutput(client, 'run', 'attempt', () => server.live, onChange, wait));
  t.after(() => watcher.polling.stop());
  return { server, watcher };
}

test('output continues from the last byte, with nothing missing or repeated, and stops when complete', async t => {
  const { server, watcher } = await setup(t, { output: 'été 🎉\n' });
  let output = await watcher.idle();
  assert.deepEqual([output.text, output.complete, watcher.delays.at(-1)], ['été 🎉\n', false, 2000]);
  // Nothing new yet.
  output = await watcher.next();
  server.output += 'second\n';
  output = await watcher.next();
  assert.equal(output.text, server.output);
  server.live = false;
  await watcher.next();
  assert.equal(watcher.delays.at(-1), 10000);
  // This request ends partway through a color code, which the next one finishes.
  server.output += '\x1b[3';
  assert.equal((await watcher.next()).text, 'été 🎉\nsecond\n');
  server.output += '1mlast\n';
  server.released = true;
  watcher.updates.length = 0;
  void watcher.next().catch(() => {});
  while (!watcher.updates.at(-1)?.complete) await delay(5);
  assert.equal(watcher.updates.at(-1).text, 'été 🎉\nsecond\nlast\n');
  const bytes = text => Buffer.byteLength(text);
  const first = bytes('été 🎉\n');
  assert.deepEqual(server.offsets, [0, first, first, first + 7, first + 7, first + 10]);
  // It's finished, so waking it requests nothing.
  watcher.polling.wake();
  await delay(20);
  assert.equal(server.offsets.length, 6);
});

test('long output loads in short bursts, and no worker can cause constant requests', async t => {
  const line = `${'x'.repeat(299)}\n`;
  const { server, watcher } = await setup(t, { output: line.repeat(6630) });
  let output = await watcher.idle();
  assert.deepEqual([server.offsets.length, watcher.delays, watcher.updates.length], [16, [500], 1]);
  assert.equal(output.trimmed, true);
  output = await watcher.next();
  assert.deepEqual([server.offsets.length, watcher.delays], [Math.ceil(1989000 / server.pageSize), [500, 2000]]);
  assert.deepEqual([output.trimmed, output.text], [true, line.repeat(1666)]);

  // A short addition fits, but the earlier output is still missing.
  server.output += 'short\n';
  assert.deepEqual([(await watcher.next()).trimmed, watcher.updates.at(-1).text.length], [true, 499806]);

  // New output arrives during each request, but it waits after each small page.
  let requests = server.offsets.length;
  server.next = Array.from({ length: 5 }, () => respond => {
    server.output += line;
    return respond();
  });
  await watcher.next();
  assert.equal(server.offsets.length, requests + 1);

  // Even if every page is full, it pauses after each burst.
  server.next = Array.from({ length: 96 }, () => (_, request) => {
    const offset = Number(new URL(request.url).searchParams.get('offset'));
    return Response.json({ ...ids, offset, next_offset: offset + server.pageSize, text: 'x', complete: false });
  });
  for (let burst = 0; burst < 6; burst += 1) {
    requests = server.offsets.length;
    await watcher.next();
    assert.deepEqual([server.offsets.length - requests, watcher.delays.at(-1)], [16, 500]);
  }
});

test('missing output is only requested while it could still appear', async t => {
  const { server, watcher } = await setup(t, { output: null });
  await watcher.idle();
  // It's checked before the request, because the output could appear just before the attempt ends.
  server.next = [respond => {
    server.live = false;
    return respond();
  }];
  assert.equal((await watcher.next()).missing, true);
  // A failed request doesn't show that there's no output.
  server.next = [() => { throw new TypeError('private network details'); }];
  let output = await watcher.next();
  assert.deepEqual([output.missing, output.problem.offline, watcher.delays.at(-1)], [false, true, 2000]);
  void watcher.next().catch(() => {});
  while (!watcher.updates.at(-1).missing) await delay(5);
  output = watcher.updates.at(-1);
  assert.deepEqual([output.missing, output.problem], [true, null]);
  const requests = server.offsets.length;
  watcher.polling.wake();
  await delay(30);
  assert.deepEqual([requests, server.offsets.length], [4, 4]);
});

test('a missing, failed or incorrect page never adds or removes text', async t => {
  const { server, watcher } = await setup(t, { output: null });
  let output = await watcher.idle();
  assert.deepEqual([output.missing, output.problem], [true, null]);
  server.output = 'first\n';
  output = await watcher.next();
  assert.deepEqual([output.missing, output.text], [false, 'first\n']);

  server.live = false;
  server.output += 'second\n';
  const change = changes => async respond => Response.json({ ...await (respond()).json(), ...changes });
  const bad = [
    () => { throw new TypeError('private network details'); },
    () => new Response('{"private": ', { headers: { 'Content-Type': 'application/json' } }),
    () => new Response(''),
    () => Response.json({ code: 'output_not_found', message: 'None.', issues: [], total_issues: 0 }, { status: 404 }),
    change({ run_id: 'another' }), change({ attempt_id: 'another' }),
    change({ offset: 0 }), change({ offset: 7 }), change({ next_offset: 0 }), change({ next_offset: 6 }),
    change({ next_offset: undefined }), change({ text: null }), change({ next_offset: 13.5 }),
    change({ complete: 'false' }), change({ complete: undefined }),
  ];
  for (const [index, respond] of bad.entries()) {
    server.next = [respond];
    output = await watcher.next();
    assert.deepEqual([output.text, output.complete, output.missing], ['first\n', false, false], String(index));
    assert(output.problem && !output.problem.message.includes('private'), String(index));
    assert.deepEqual([output.problem.offline, watcher.delays.at(-1)], [index === 0, 2000], String(index));
  }
  output = await watcher.next();
  assert.deepEqual([output.text, output.problem], ['first\nsecond\n', null]);
  assert.deepEqual([...new Set(server.offsets)], [0, 6]);
});

test('output that was hidden during a request is never shown', async t => {
  const { server, watcher } = await setup(t, { output: 'first\n' });
  await watcher.idle();
  const held = Promise.withResolvers();
  server.output += 'private\n';
  server.next = [async respond => { await held.promise; return respond(); }];
  watcher.polling.wake();
  while (server.offsets.length < 2) await delay(5);
  const updates = watcher.updates.length;
  watcher.polling.stop();
  held.resolve();
  await delay(30);
  assert.deepEqual([watcher.updates.length, server.offsets.length], [updates, 2]);
});

test('the output tab starts hidden, with a warning, and says what it’s showing', async t => {
  const load = await moduleLoader(t);
  const { OutputStatus, OutputTab } = await load('/src/runs/output-tab.tsx');
  const { emptyOutput } = await load('/src/runs/output.ts');
  // A client with no methods would throw if anything used it.
  const tab = kind => renderToStaticMarkup(createElement(OutputTab, {
    client: {}, run: { kind, run_id: 'run', attempt_id: 'attempt', state: 'running' }, attemptId: 'attempt', number: 1,
  }));
  assert.match(tab('sft'), /It can include text from your datasets and local file paths\..*aria-expanded="false">Show training output</s);
  assert.doesNotMatch(tab('sft'), /<pre|Loading/);
  assert.match(tab('cpu_test'), /CPU test runs don’t have training output\./);
  assert.doesNotMatch(tab('cpu_test'), /<button/);

  const status = (change, waiting = false) => renderToStaticMarkup(createElement(OutputStatus, { output: { ...emptyOutput, ...change }, waiting }));
  assert.match(status({}), /Loading output…/);
  assert.match(status({ missing: true, loadedAt: 1 }, true), /no output yet/);
  assert.match(status({ missing: true, loadedAt: 1 }), /doesn’t have any training output/);
  assert.match(status({ text: 'x', loadedAt: 1 }), /New output appears here automatically\./);
  assert.match(status({ text: 'x', loadedAt: 1, complete: true, trimmed: true }), /is complete\..*Only the most recent output is shown\./);
  assert.match(status({ loadedAt: 1, complete: true }), /finished without any output/);
  // It never says that it's up to date during a problem.
  assert.doesNotMatch(status({ text: 'x', loadedAt: 1, problem: { offline: true, message: 'Offline' } }), /automatically/);
});
