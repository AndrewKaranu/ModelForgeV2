import type { ConversationRow } from '../api/generated/dataset-import';
import type { EvalCaseResult } from '../api/generated/runs';

type DiffToken = { kind: 'same' | 'ins' | 'del'; text: string };

function tryParseObject(text: string): Record<string, unknown> | null {
  try {
    const parsed = JSON.parse(text.trim());
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? (parsed as Record<string, unknown>) : null;
  } catch {
    return null;
  }
}

function stableString(value: unknown): string {
  if (value === undefined) return '— (missing)';
  return typeof value === 'string' ? value : JSON.stringify(value);
}

/** Compact word-level LCS diff capped for UI responsiveness. */
function diffWords(before: string, after: string): DiffToken[] {
  const left = before.split(/(\s+)/).filter(Boolean);
  const right = after.split(/(\s+)/).filter(Boolean);
  if (left.length * right.length > 40_000) {
    return [
      ...(before ? [{ kind: 'del' as const, text: before }] : []),
      ...(after ? [{ kind: 'ins' as const, text: after }] : []),
    ];
  }
  const rows = left.length + 1;
  const cols = right.length + 1;
  const dp = new Uint16Array(rows * cols);
  for (let i = left.length - 1; i >= 0; i -= 1) {
    for (let j = right.length - 1; j >= 0; j -= 1) {
      dp[i * cols + j] = left[i] === right[j]
        ? dp[(i + 1) * cols + (j + 1)] + 1
        : Math.max(dp[(i + 1) * cols + j], dp[i * cols + (j + 1)]);
    }
  }
  const out: DiffToken[] = [];
  let i = 0;
  let j = 0;
  while (i < left.length && j < right.length) {
    if (left[i] === right[j]) {
      out.push({ kind: 'same', text: left[i] });
      i += 1;
      j += 1;
    } else if (dp[(i + 1) * cols + j] >= dp[i * cols + (j + 1)]) {
      out.push({ kind: 'del', text: left[i] });
      i += 1;
    } else {
      out.push({ kind: 'ins', text: right[j] });
      j += 1;
    }
  }
  while (i < left.length) out.push({ kind: 'del', text: left[i++] });
  while (j < right.length) out.push({ kind: 'ins', text: right[j++] });
  return out;
}

export function CaseDiff({
  row,
  baseResult,
  tunedResult,
}: {
  row?: ConversationRow;
  baseResult: EvalCaseResult;
  tunedResult: EvalCaseResult;
}) {
  const last = row?.messages[row.messages.length - 1];
  const expectedText = last && last.role === 'assistant' ? (last.content ?? '') : '';

  if (baseResult.kind === 'json') {
    const expObj = tryParseObject(expectedText);
    const baseObj = tryParseObject(baseResult.output);
    const tunedObj = tryParseObject(tunedResult.output);
    if (expObj && (baseObj || tunedObj)) {
      const keys = [...new Set([...Object.keys(expObj), ...Object.keys(baseObj ?? {}), ...Object.keys(tunedObj ?? {})])];
      return (
        <section className="case-diff" aria-label="Structured JSON diff" data-testid="case-diff-json">
          <h4>Structured JSON key diff</h4>
          <div className="table-scroll">
            <table className="diff-table">
              <thead>
                <tr>
                  <th scope="col">Key</th>
                  <th scope="col">Expected</th>
                  <th scope="col">Base</th>
                  <th scope="col">Tuned</th>
                  <th scope="col">Change</th>
                </tr>
              </thead>
              <tbody>
                {keys.map(key => {
                  const exp = stableString(expObj[key]);
                  const baseVal = baseObj ? stableString(baseObj[key]) : '— (unparsed)';
                  const tunedVal = tunedObj ? stableString(tunedObj[key]) : '— (unparsed)';
                  const baseMatch = baseObj !== null && baseVal === exp;
                  const tunedMatch = tunedObj !== null && tunedVal === exp;
                  const state = !baseMatch && tunedMatch ? 'fixed' : baseMatch && !tunedMatch ? 'regressed' : tunedMatch ? 'same' : 'mismatch';
                  return (
                    <tr key={key} className={state === 'fixed' ? 'diff-row-fixed' : state === 'regressed' ? 'diff-row-regressed' : undefined}>
                      <th scope="row"><code>{key}</code></th>
                      <td><code>{exp}</code></td>
                      <td><code>{baseVal}</code></td>
                      <td><code>{tunedVal}</code></td>
                      <td>{state === 'fixed' ? 'Fixed' : state === 'regressed' ? 'Regressed' : state === 'same' ? 'Match' : 'Mismatch'}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      );
    }
  }

  const baseVsTuned = diffWords(baseResult.output, tunedResult.output);
  const tunedVsExpected = expectedText ? diffWords(expectedText, tunedResult.output) : null;

  return (
    <section className="case-diff" aria-label="Inline output diff" data-testid="case-diff-text">
      <h4>Inline diff</h4>
      <div className="diff-inline-grid">
        <div>
          <small className="muted">Base → Tuned changes</small>
          <div className="diff-box">
            {baseVsTuned.map((tok, index) => (
              tok.kind === 'ins' ? <ins key={index} className="diff-ins">{tok.text}</ins>
                : tok.kind === 'del' ? <del key={index} className="diff-del">{tok.text}</del>
                : <span key={index}>{tok.text}</span>
            ))}
          </div>
        </div>
        {tunedVsExpected && (
          <div>
            <small className="muted">Expected → Tuned diff</small>
            <div className="diff-box">
              {tunedVsExpected.map((tok, index) => (
                tok.kind === 'ins' ? <ins key={index} className="diff-ins">{tok.text}</ins>
                  : tok.kind === 'del' ? <del key={index} className="diff-del">{tok.text}</del>
                  : <span key={index}>{tok.text}</span>
              ))}
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
