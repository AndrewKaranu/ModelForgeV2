export type VersionPath = { dataset_id: string; version_id: string };

export const dataPath = '#/data';
export const importPath = '#/data/import';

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

export function downloadFile(file: Blob, name: string) {
  const href = URL.createObjectURL(file);
  const link = document.createElement('a');
  link.href = href;
  link.download = name;
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(href), 1000);
}
