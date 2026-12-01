import { getRunAttemptOutput } from '../api/generated/runs';
import type { Client } from '../api/generated/runs/client';
import { pause, startPolling } from '../polling';
import type { Polling, Wait } from '../polling';
import { idleDelay, liveDelay, problemFrom, request, RequestFailed } from './run-data';
import type { Problem } from './run-data';

/** How much text to keep. Output can be much longer than a page can show smoothly. */
export const maxText = 500_000;
const longestCutLine = 10_000;
// The controller sends up to 64 KiB at a time. After a smaller page, wait for more output to be
// written, so that a busy worker can't cause constant requests.
const largePage = 32 * 1024;
// Then pause before loading more, so that no amount of output can cause constant requests.
const pagesPerRefresh = 16;
export const catchUpDelay = 500;

// ==================== Plain text ====================

/**
 * Remove terminal control codes. A page can end partway through a code or a line ending, so use
 * one of these for all of an attempt's output, in order.
 *
 * Terminals use a carriage return to write over a line, such as for a progress bar. Here it starts
 * a new line instead, so nothing is hidden. An unfinished title or link code ends with its line,
 * so it can't hide the rest of the output. The characters that cancel a code in a terminal, and
 * 8-bit control characters, end one here too. Other control characters don't.
 */
export function plainText(): (text: string) => string {
  let mode: 'text' | 'escape' | 'escape-end' | 'sequence' | 'string' | 'string-escape' = 'text';
  let returned = false;
  let lineHasText = false;

  /** Whether this character is part of a control code. */
  function isControl(character: string, code: number): boolean {
    if (code === 0x18 || code === 0x1a) {
      mode = 'text';
      return true;
    }
    if (code >= 0x80 && code <= 0x9f) mode = 'text';
    if (mode === 'string-escape') {
      if (character === '\\') {
        mode = 'text';
        return true;
      }
      // Any other escape ends the string and starts a new code.
      mode = 'escape';
    }
    if (mode === 'string') {
      if (code === 0x1b) mode = 'string-escape';
      else if (code === 0x07) mode = 'text';
      else if (character === '\n' || character === '\r') {
        mode = 'text';
        return false;
      }
      return true;
    }
    if (code === 0x1b) {
      mode = 'escape';
      return true;
    }
    if (mode !== 'text' && (code < 0x20 || code === 0x7f) && character !== '\n' && character !== '\r') {
      return character !== '\t';
    }
    if (mode === 'escape') {
      if (character === '[') mode = 'sequence';
      else if (']PX^_'.includes(character)) mode = 'string';
      else if (code >= 0x20 && code <= 0x2f) mode = 'escape-end';
      else {
        mode = 'text';
        return code >= 0x30 && code <= 0x7e;
      }
      return true;
    }
    if (mode === 'escape-end' || mode === 'sequence') {
      if (code >= 0x20 && code <= (mode === 'sequence' ? 0x3f : 0x2f)) return true;
      const last = code >= (mode === 'sequence' ? 0x40 : 0x30) && code <= 0x7e;
      mode = 'text';
      if (last) return true;
    }
    if (code === 0x9b) mode = 'sequence';
    else if ([0x90, 0x98, 0x9d, 0x9e, 0x9f].includes(code)) mode = 'string';
    else return false;
    return true;
  }

  return text => {
    let plain = '';
    for (const character of text) {
      const code = character.codePointAt(0)!;
      if (isControl(character, code)) continue;
      if (character === '\r') {
        returned = true;
      } else if (character === '\n') {
        plain += '\n';
        returned = lineHasText = false;
      } else if (character === '\t' || (code >= 0x20 && (code < 0x7f || code > 0x9f))) {
        if (returned && lineHasText) plain += '\n';
        plain += character;
        returned = false;
        lineHasText = true;
      }
    }
    return plain;
  };
}

/** Keep the end of the text. Start on a new line if there's one nearby, and never split a character. */
export function keepEnd(text: string, limit = maxText) {
  if (text.length <= limit) return text;
  const start = text.length - limit;
  const line = text.indexOf('\n', start - 1) + 1;
  if (line > 0 && line < text.length && line - start <= longestCutLine) return text.slice(line);
  const splitsCharacter = text.charCodeAt(start) >= 0xdc00 && text.charCodeAt(start) <= 0xdfff;
  return text.slice(splitsCharacter ? start + 1 : start);
}

// ==================== Loading ====================

export type Output = {
  text: string;
  /** Earlier text was removed to limit how much the page shows. */
  trimmed: boolean;
  /** The controller has no output for this attempt, at least for now. */
  missing: boolean;
  complete: boolean;
  /** When output was last loaded. Null until the first answer. */
  loadedAt: number | null;
  problem: Problem | null;
};

export const emptyOutput: Output = {
  text: '', trimmed: false, missing: false, complete: false, loadedAt: null, problem: null,
};

/**
 * Follow one attempt's raw output until it's complete, there can't be any, or it's stopped. It can
 * include dataset text and local paths, so only start this when the user asks, and never save the
 * text. `expected` says whether the attempt could still produce output.
 */
export function watchOutput(
  client: Client, runId: string, attemptId: string, expected: () => boolean, onChange: (output: Output) => void,
  wait: Wait = pause,
): Polling {
  const fallback = 'The training output could not be loaded.';
  const clean = plainText();
  let output = emptyOutput;
  // This counts bytes in the saved output, not characters.
  let offset = 0;
  let moreToLoad = false;

  async function refresh(signal: AbortSignal) {
    // Check this first. If the attempt has already finished, missing output can't appear later.
    const canAppear = expected();
    moreToLoad = false;
    try {
      for (let pages = 1; pages <= pagesPerRefresh; pages += 1) {
        const page = await request(signal, fallback, signal => getRunAttemptOutput({
          client, signal, path: { run_id: runId, attempt_id: attemptId }, query: { offset },
        }));
        const read = page.next_offset - offset;
        // Never add output from another attempt, or output that would leave a gap or a repeat.
        if (page.run_id !== runId || page.attempt_id !== attemptId || page.offset !== offset
          || !Number.isSafeInteger(page.next_offset) || typeof page.complete !== 'boolean'
          || typeof page.text !== 'string' || !(read > 0 || (read === 0 && !page.text))) {
          throw new RequestFailed({ offline: false, message: fallback });
        }
        const text = output.text + clean(page.text);
        const kept = keepEnd(text);
        offset = page.next_offset;
        output = {
          text: kept, trimmed: output.trimmed || kept.length < text.length, missing: false,
          complete: page.complete, loadedAt: Date.now(), problem: null,
        };
        moreToLoad = !page.complete && read >= largePage;
        if (!moreToLoad) break;
      }
    } catch (error) {
      output = offset === 0 && error instanceof RequestFailed && error.code === 'output_not_found'
        ? { ...emptyOutput, missing: true, loadedAt: Date.now() }
        : { ...output, missing: false, problem: problemFrom(error, fallback) };
    }
    if (!signal.aborted) onChange(output);
    if (output.complete || (output.missing && !canAppear)) polling.stop();
  }

  const polling = startPolling(refresh, () => (
    output.problem ? liveDelay : moreToLoad ? catchUpDelay : expected() ? liveDelay : idleDelay
  ), wait);
  return polling;
}
