import type { PublishImportRequest, PublishSplitRequest, SplitPreview } from '../api/generated/dataset-import';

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
    `${preview.scoreable_rows} of ${preview.total_rows} rows can be scored. Only rows ending in an assistant reply can be scored.`,
    `${preview.held_out_eligible_rows} of ${preview.total_rows} rows are eligible for validation or test after excluding unscoreable rows and linked conversations.`,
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

const v1SplitPrefix = 'modelforge.split-attempt.v1:';
const splitPendingPrefix = 'modelforge.pending-split.v2:';
const digest = (value: unknown): value is string => typeof value === 'string' && /^[0-9a-f]{64}$/.test(value);
const attemptId = (value: unknown): value is string => typeof value === 'string' && /^[!-~]{1,128}$/.test(value);

export type SplitAttempt = {
  storageName: string;
  key: string;
  plan: string;
  // The v1 page saved only the digest and key. Recover these without sending a publish request.
  body: PublishSplitRequest | null;
};

function splitPendingName(path: VersionPath) {
  return splitPendingPrefix + JSON.stringify([path.dataset_id, path.version_id]);
}

type SplitStorage = Pick<Storage, 'getItem' | 'setItem' | 'removeItem' | 'length' | 'key'>;

export function pendingSplitAttempt(path: VersionPath, storage?: SplitStorage): SplitAttempt | null {
  try {
    const saved = storage ?? sessionStorage;
    const storageName = splitPendingName(path);
    try {
      const value = JSON.parse(saved.getItem(storageName) ?? 'null');
      if (attemptId(value?.key) && digest(value.body?.plan_sha256) &&
        Number.isInteger(value.body.seed) && value.body.seed >= 0 && value.body.seed <= 2 ** 31 - 1 &&
        typeof value.body.balance_test_kinds === 'boolean') {
        const { plan_sha256, seed, balance_test_kinds } = value.body;
        return { storageName, key: value.key, plan: plan_sha256, body: { plan_sha256, seed, balance_test_kinds } };
      }
    } catch {
      // A broken new record must not hide an intact legacy record.
    }
    for (let index = 0; index < saved.length; index += 1) {
      const name = saved.key(index);
      if (!name?.startsWith(v1SplitPrefix)) continue;
      try {
        const tuple = JSON.parse(name.slice(v1SplitPrefix.length));
        if (!Array.isArray(tuple) || tuple.length !== 3 || tuple[0] !== path.dataset_id ||
          tuple[1] !== path.version_id || !digest(tuple[2])) continue;
        const key = saved.getItem(name);
        if (attemptId(key)) return { storageName: name, key, plan: tuple[2], body: null };
      } catch {
        // Ignore malformed keys without treating them as a save for another version.
      }
    }
  } catch {
    // In-session retries still work when browser storage is unavailable.
  }
  return null;
}

export function rememberSplitAttempt(
  path: VersionPath, body: PublishSplitRequest, storage?: SplitStorage,
): SplitAttempt {
  const attempt = { storageName: splitPendingName(path), key: crypto.randomUUID(), plan: body.plan_sha256, body };
  try {
    (storage ?? sessionStorage).setItem(attempt.storageName, JSON.stringify({ key: attempt.key, body }));
  } catch {
    // In-session retries still work when browser storage is unavailable.
  }
  return attempt;
}

export function forgetSplitAttempt(attempt: SplitAttempt, storage?: SplitStorage) {
  try {
    const saved = storage ?? sessionStorage;
    const current = saved.getItem(attempt.storageName);
    const key = attempt.body ? JSON.parse(current ?? 'null')?.key : current;
    if (key === attempt.key) saved.removeItem(attempt.storageName);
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
