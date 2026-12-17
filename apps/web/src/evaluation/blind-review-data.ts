import type { EvalCaseResult, EvalReport } from '../api/generated/runs';

export type Preference = 'a' | 'b' | 'tie' | 'neither';
export type BlindVote = { choice: Preference; aIsBase: boolean };
export type BlindPair = { id: string; base: EvalCaseResult; tuned: EvalCaseResult };

/** Compare only answers to the same actual rendered input, not just the same row ID. */
export function blindPairs(base: EvalReport, tuned: EvalReport): BlindPair[] {
  if (base.model.kind !== 'base' || tuned.model.kind !== 'adapter'
    || base.protocol_sha256 !== tuned.protocol_sha256) throw new Error('These reports no longer have the same protocol.');
  const tunedCases = new Map(tuned.results.map(row => [row.row_id, row]));
  return base.results.flatMap(row => {
    const match = tunedCases.get(row.row_id);
    return match?.prompt_sha256 === row.prompt_sha256 && match.kind === row.kind
      && row.finish !== 'error' && match.finish !== 'error' && !!row.output.trim() && !!match.output.trim()
      ? [{ id: row.row_id, base: row, tuned: match }] : [];
  });
}

export function randomBaseFirst() {
  return (crypto.getRandomValues(new Uint8Array(1))[0] & 1) === 0;
}

type StorageAccess = Pick<Storage, 'getItem' | 'setItem'>;
const browserStorage = () => window.localStorage;

export function voteKey(base: EvalReport, tuned: EvalReport, pair: BlindPair) {
  return 'modelforge.blind-vote.v1:' + JSON.stringify([
    base.run_id, base.attempt_id, tuned.run_id, tuned.attempt_id, base.protocol_sha256, pair.id, pair.base.prompt_sha256,
  ]);
}

export function readBlindVote(key: string, storage: () => StorageAccess = browserStorage): BlindVote | null {
  try {
    const saved = JSON.parse(storage().getItem(key) ?? 'null');
    return typeof saved?.aIsBase === 'boolean' && ['a', 'b', 'tie', 'neither'].includes(saved.choice) ? saved : null;
  } catch {
    return null;
  }
}

export function saveBlindVote(key: string, vote: BlindVote, storage: () => StorageAccess = browserStorage) {
  try {
    storage().setItem(key, JSON.stringify(vote));
    return true;
  } catch {
    return false;
  }
}

export function preference(vote: BlindVote): 'base' | 'tuned' | 'tie' | 'neither' {
  if (vote.choice === 'tie' || vote.choice === 'neither') return vote.choice;
  return (vote.choice === 'a') === vote.aIsBase ? 'base' : 'tuned';
}
