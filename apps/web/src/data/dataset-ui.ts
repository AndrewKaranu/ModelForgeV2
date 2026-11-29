import type { PublishImportRequest } from '../api/generated/dataset-import';

export type VersionPath = { dataset_id: string; version_id: string };

export const dataPath = '#/data';
export const importPath = '#/data/import';
export const formatLabels = { messages_jsonl: 'Messages JSONL', alpaca_jsonl: 'Alpaca JSONL' };
export const controllerUnavailable = 'Could not reach the local controller. Start it or wait for it to reconnect, then retry.';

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

export function errorMessage(error: unknown, fallback: string) {
  return error && typeof error === 'object' && 'message' in error && typeof error.message === 'string'
    ? error.message
    : fallback;
}

export function requestError(result: { error?: unknown; response?: Response }, fallback: string) {
  if (!result.response) return controllerUnavailable;
  const error = result.error;
  return error && typeof error === 'object' && 'code' in error ? errorMessage(error, fallback) : fallback;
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

export function downloadFile(file: Blob, name: string) {
  const href = URL.createObjectURL(file);
  const link = document.createElement('a');
  link.href = href;
  link.download = name;
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(href), 1000);
}
