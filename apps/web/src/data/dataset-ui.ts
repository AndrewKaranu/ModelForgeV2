import type { PublishImportRequest, SplitPreview } from '../api/generated/dataset-import';

export type VersionPath = { dataset_id: string; version_id: string };

export const dataPath = '#/data';
export const importPath = '#/data/import';
export const formatLabels = { messages_jsonl: 'Messages JSONL', alpaca_jsonl: 'Alpaca JSONL', mapped: 'Mapped columns' };

export function versionPath({ dataset_id, version_id }: VersionPath) {
  return `#/data/${encodeURIComponent(dataset_id)}/versions/${encodeURIComponent(version_id)}`;
}

export function parseVersionPath(hash: string): VersionPath | null {
  const match = /^#\/data\/([^/]+)\/versions\/([^/]+)$/.exec(hash);
  if (!match) return null;
  try {
    return { dataset_id: decodeURIComponent(match[1]), version_id: decodeURIComponent(match[2]) };
  } catch {
    return null;
  }
}

export type PublishAttempt = { importId: string; key: string; body: PublishImportRequest };
const attemptKey = 'modelforge.pending-publish.v1';

export function pendingPublish(): PublishAttempt | null {
  try {
    const saved: PublishAttempt | null = JSON.parse(sessionStorage.getItem(attemptKey) ?? 'null');
    return saved && typeof saved.importId === 'string' && typeof saved.key === 'string'
      && typeof saved.body?.name === 'string' && typeof saved.body.allow_excluded_rows === 'boolean'
      ? saved : null;
  } catch {
    return null;
  }
}

export function rememberPublish(attempt: PublishAttempt | null) {
  try {
    if (attempt) sessionStorage.setItem(attemptKey, JSON.stringify(attempt));
    else sessionStorage.removeItem(attemptKey);
  } catch {
    // In-session retries still work when browser storage is unavailable.
  }
}

export const splitLabels = { train: 'Train', validation: 'Validation', test: 'Test' };
export const kindLabels = { json: 'JSON', tool_call: 'Tool call', text: 'Text', not_scoreable: 'Can’t score' };

const rows = (count: number) => `${count} ${count === 1 ? 'row' : 'rows'}`;

/** Explain where the preview's counts come from. */
export function splitNotes(preview: SplitPreview) {
  const target = preview.splits.find(split => split.role === 'test')?.target_rows ?? 0;
  const notes = [
    `Validation and test each aim for 10% of ${rows(preview.total_rows)}, which is ${target}. Train gets the rest.`,
    `Only rows that end with an assistant reply can be scored, so only those are held out. ${preview.scoreable_rows} of ${preview.total_rows} can be scored.`,
  ];
  if (preview.not_scoreable_rows) notes.push(`${rows(preview.not_scoreable_rows)} can’t be scored, so they stay in train.`);
  if (preview.duplicates.groups) {
    notes.push(`${rows(preview.duplicates.rows)} are exact copies of ${preview.duplicates.groups} ${preview.duplicates.groups === 1 ? 'conversation' : 'conversations'}. Every copy stays in train, so validation and test hold distinct conversations and no conversation counts twice in their scores.`);
  }
  if (preview.shared_turns?.groups) {
    notes.push(`${rows(preview.shared_turns.rows)} belong to groups linked by the same assistant reply and preceding context. All stay in train, so matching parts of conversations cannot cross splits. This count can include exact copies.`);
  }
  if (preview.balance_test_kinds) notes.push('Test takes JSON, tool-call, and text rows in turn, so each kind is as even as the data allows.');
  notes.push(`Seed ${preview.seed} gives the same plan every time.`);
  return notes;
}

const splitKeyPrefix = 'modelforge.split-attempt.v1:';

/** Reuse one key per plan, so retrying after a lost response or reload finds the saved splits. */
export function splitAttemptKey(preview: SplitPreview, storage: Pick<Storage, 'getItem' | 'setItem'> | null = sessionStorage) {
  const name = `${splitKeyPrefix}${JSON.stringify([preview.parent.dataset_id, preview.parent.version_id, preview.plan_sha256])}`;
  try {
    const saved = storage?.getItem(name);
    if (saved) return { name, key: saved };
    const key = crypto.randomUUID();
    storage?.setItem(name, key);
    return { name, key };
  } catch {
    return { name, key: crypto.randomUUID() };
  }
}

export function forgetSplitAttempt(name: string) {
  try {
    sessionStorage.removeItem(name);
  } catch {
    // The key only matters for retries in this session.
  }
}

export function downloadFile(file: Blob, name: string) {
  const href = URL.createObjectURL(file);
  const link = document.createElement('a');
  link.href = href;
  link.download = name;
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(href), 1000);
}
