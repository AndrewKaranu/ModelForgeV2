import { getComputeInventory, recheckComputeInventory } from '../api/generated/runs';
import type { ComputeCheck, ComputeInventory } from '../api/generated/runs';
import type { Client } from '../api/generated/runs/client';
import { errorCode, requestError } from '../requests';
import type { Tone } from '../runs/run-ui';

export const settingsPath = '#/settings';
export const computePath = `${settingsPath}/compute`;

export type SettingsRoute = { page: 'compute' } | { page: 'not-found' };

/** Null for pages that aren't settings. Anything unknown under #/settings is "not found". */
export function parseSettingsRoute(hash: string): SettingsRoute | null {
  if (hash === settingsPath || hash === `${settingsPath}/` || hash === computePath) return { page: 'compute' };
  return hash.startsWith(`${settingsPath}/`) ? { page: 'not-found' } : null;
}

/** Where a fact comes from. The page never shows a configured runtime as if it had been shown to work. */
export function evidenceLabel(evidence: ComputeCheck['evidence']) {
  switch (evidence) {
    case 'observed': return 'Checked on this machine just now';
    case 'configured': return 'Configured, not yet shown to work';
    case 'not_checked': return 'Checked when a run starts';
  }
}

export function checkTone(check: ComputeCheck): Tone {
  if (check.status === 'problem') return 'bad';
  // Only something measured earns the good tone.
  return check.status === 'ok' && check.evidence === 'observed' ? 'good' : 'neutral';
}

export function formatBytes(bytes: number | null) {
  return bytes === null ? 'Unknown' : `${(bytes / 2 ** 30).toFixed(1)} GiB`;
}

/** The controller wouldn't probe again yet. It isn't a failure: the last result is still good. */
export class RecheckLimited extends Error {
  constructor(readonly retryAfter: number) {
    super(`Rechecked a moment ago. Try again in ${retryAfter} second${retryAfter === 1 ? '' : 's'}.`);
  }
}

/** A made-up or missing wait still ends, so the button can't stay disabled for ever. */
function waitSeconds(error: unknown) {
  const seconds = error && typeof error === 'object' && 'retry_after_seconds' in error ? Number(error.retry_after_seconds) : NaN;
  return Number.isFinite(seconds) ? Math.min(60, Math.max(1, Math.ceil(seconds))) : 5;
}

export function recheckLabel(busy: boolean, waiting: number) {
  if (busy) return 'Rechecking…';
  return waiting > 0 ? `Recheck in ${waiting}s` : 'Recheck';
}

/**
 * Read the inventory, or probe again. Both go through the controller's local request checks. A recheck is a POST
 * because it starts work, and those checks also refuse a cross-site write that has no Origin.
 */
export async function loadInventory(client: Client, recheck: boolean, signal?: AbortSignal): Promise<ComputeInventory> {
  const result = recheck
    ? await recheckComputeInventory({ client, signal })
    : await getComputeInventory({ client, signal });
  if (recheck && result.response?.status === 429 && errorCode(result) === 'recheck_too_soon') {
    throw new RecheckLimited(waitSeconds(result.error));
  }
  if (!result.data || typeof result.data.training?.state !== 'string' || !Array.isArray(result.data.checks)) {
    throw new Error(requestError(result, 'The compute check could not be loaded.'));
  }
  return result.data;
}
