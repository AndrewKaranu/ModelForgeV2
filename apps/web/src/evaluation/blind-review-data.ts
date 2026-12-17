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

type BallotState = { aIsBase: boolean; choice?: Preference };
type Lock = <T>(key: string, work: () => T) => Promise<T>;
const browserLock: Lock = async (key, work) => {
  if (!navigator.locks) throw new Error('Browser locks are unavailable.');
  return navigator.locks.request(key, work);
};

function readBlindBallot(key: string, storage: () => StorageAccess): BallotState | null {
  try {
    const saved = JSON.parse(storage().getItem(key) ?? 'null');
    return typeof saved?.aIsBase === 'boolean'
      && (saved.choice === undefined || ['a', 'b', 'tie', 'neither'].includes(saved.choice)) ? saved : null;
  } catch {
    return null;
  }
}

export function readBlindVote(key: string, storage: () => StorageAccess = browserStorage): BlindVote | null {
  const ballot = readBlindBallot(key, storage);
  return ballot?.choice ? { aIsBase: ballot.aIsBase, choice: ballot.choice } : null;
}

function saveBallot(key: string, ballot: BallotState, storage: () => StorageAccess) {
  try {
    storage().setItem(key, JSON.stringify(ballot));
    return true;
  } catch {
    return false;
  }
}

export function saveBlindVote(key: string, vote: BlindVote, storage: () => StorageAccess = browserStorage) {
  return saveBallot(key, vote, storage);
}

function stableBaseFirst(key: string) {
  // Stable fallback when storage or cross-tab locks are unavailable. The paired
  // run IDs already contain random bytes; nothing from the response text is used.
  let hash = 2166136261;
  for (let i = 0; i < key.length; i += 1) hash = Math.imul(hash ^ key.charCodeAt(i), 16777619);
  return (hash & 1) === 0;
}

export async function exposeBallot(key: string, storage = browserStorage, lock = browserLock, randomly = randomBaseFirst):
  Promise<{ ballot: BallotState; persisted: boolean }> {
  const expose = (random: () => boolean) => {
    const saved = readBlindBallot(key, storage);
    if (saved) return { ballot: saved, persisted: true };
    const ballot = { aIsBase: random() };
    return saveBallot(key, ballot, storage)
      ? { ballot, persisted: true }
      : { ballot: { aIsBase: stableBaseFirst(key) }, persisted: false };
  };
  try {
    return await lock(key, () => expose(randomly));
  } catch {
    return expose(() => stableBaseFirst(key));
  }
}

export async function submitBlindVote(key: string, vote: BlindVote, storage = browserStorage, lock = browserLock) {
  const submit = () => {
    const previous = readBlindVote(key, storage);
    if (previous) return { vote: previous, alreadyVoted: true, persisted: true };
    const ballot = readBlindBallot(key, storage);
    // If storage lifetime differs between tabs, preserve the choice's meaning.
    const flipped = ballot && ballot.aIsBase !== vote.aIsBase;
    const choice = flipped && (vote.choice === 'a' || vote.choice === 'b') ? vote.choice === 'a' ? 'b' : 'a' : vote.choice;
    const placed = { choice, aIsBase: ballot?.aIsBase ?? vote.aIsBase };
    return { vote: placed, alreadyVoted: false, persisted: saveBlindVote(key, placed, storage) };
  };
  try {
    return await lock(key, submit);
  } catch {
    return submit();
  }
}

export function preference(vote: BlindVote): 'base' | 'tuned' | 'tie' | 'neither' {
  if (vote.choice === 'tie' || vote.choice === 'neither') return vote.choice;
  return (vote.choice === 'a') === vote.aIsBase ? 'base' : 'tuned';
}
