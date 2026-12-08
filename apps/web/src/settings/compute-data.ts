import { getComputeInstallPlan, getComputeInventory, listSshWorkers, recheckComputeInventory, recheckSshWorker, testComputeGpu } from '../api/generated/runs';
import type { ComputeCheck, ComputeInventory, DownloadEstimate, GpuTestResult, InstallPlan, InstallStep, SshWorkerList } from '../api/generated/runs';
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

/** What the badge says. A configured runtime is "Configured", never "OK", and what only a run can show is "Not verified". */
export function checkBadge(check: ComputeCheck): { label: string; tone: Tone } {
  const tone = checkTone(check);
  if (check.status === 'problem') return { label: 'Problem', tone };
  if (check.evidence === 'configured') return { label: 'Configured', tone };
  if (check.evidence === 'not_checked' || check.status === 'unknown') return { label: 'Not verified', tone };
  return { label: 'OK', tone };
}

export function formatVram(mib: number) {
  return `${(mib / 1024).toFixed(1)} GiB`;
}

export function formatDuration(ms: number) {
  return ms < 1000 ? `${Math.max(0, Math.round(ms))} ms` : `${(ms / 1000).toFixed(1)} s`;
}

/** Only a pass is good news. A busy GPU or a missing runtime means nothing was tried, so it isn't a failure of the GPU. */
export function gpuTestBadge(status: GpuTestResult['status']): { label: string; tone: Tone } {
  switch (status) {
    case 'passed': return { label: 'Passed', tone: 'good' };
    case 'gpu_busy': return { label: 'GPU busy, not run', tone: 'neutral' };
    case 'runtime_missing': return { label: 'No runtime, not run', tone: 'neutral' };
    case 'unsupported_platform': return { label: 'Unsupported, not run', tone: 'neutral' };
    case 'timed_out': return { label: 'Timed out', tone: 'bad' };
    default: return { label: 'Failed', tone: 'bad' };
  }
}

/** A second test was refused because one is already running. */
export class GpuTestRunning extends Error {}

/** Run the small CUDA check. The controller never starts it on its own, only on this user-started request. */
export async function runGpuTest(client: Client, signal?: AbortSignal): Promise<GpuTestResult> {
  const result = await testComputeGpu({ client, signal });
  if (result.response?.status === 409 && errorCode(result) === 'gpu_test_running') {
    throw new GpuTestRunning('A GPU test is already running. Wait for it to finish.');
  }
  if (!result.data || typeof result.data.status !== 'string' || typeof result.data.message !== 'string') {
    throw new Error(requestError(result, 'The GPU test could not be started.'));
  }
  return result.data;
}

/**
 * Read the install preview. It is a GET that only reads: nothing is installed or downloaded, and the page has no way
 * to apply the plan. A reply that doesn't say it is read-only and not applicable is refused instead of shown.
 */
export async function loadInstallPlan(client: Client, signal?: AbortSignal): Promise<InstallPlan> {
  const result = await getComputeInstallPlan({ client, signal });
  const plan = result.data;
  if (!plan || plan.read_only !== true || plan.apply_available !== false || !Array.isArray(plan.steps) || typeof plan.outcome !== 'string') {
    throw new Error(requestError(result, 'The install preview could not be loaded.'));
  }
  return plan;
}

/** A size for people. Small sizes stay in MiB so they don't round to 0.0 GiB. */
export function formatSize(bytes: number) {
  return bytes >= 2 ** 30 ? `${(bytes / 2 ** 30).toFixed(1)} GiB` : `${Math.round(bytes / 2 ** 20)} MiB`;
}

/** "Unknown" stays unknown. An estimate says it is only the lockfile's packages, so it isn't read as a total or a maximum. */
export function formatDownload(download: DownloadEstimate) {
  switch (download.kind) {
    case 'none': return 'None';
    case 'unknown': return 'Unknown';
    case 'lock_estimate': return download.size_bytes === null ? 'Unknown' : `Lockfile package estimate: about ${formatSize(download.size_bytes)}`;
  }
}

/** Already present is good news. A step that needs the user is a problem. The app's own pending work is only neutral. */
export function stepBadge(step: InstallStep): { label: string; tone: Tone } {
  switch (step.state) {
    case 'present': return { label: 'Already present', tone: 'good' };
    case 'missing': return step.owner === 'user' ? { label: 'Needs you', tone: 'bad' } : { label: 'Missing', tone: 'neutral' };
    case 'blocked': return { label: 'Blocked', tone: 'bad' };
    case 'unknown': return { label: 'Not checked', tone: 'neutral' };
  }
}

export function ownerLabel(owner: InstallStep['owner']) {
  return owner === 'app' ? 'App-managed' : 'You do this';
}

export function outcomeBadge(outcome: InstallPlan['outcome']): { label: string; tone: Tone } {
  switch (outcome) {
    case 'environment_unverified': return { label: 'Found, not verified', tone: 'neutral' };
    case 'app_steps_pending': return { label: 'Install pending', tone: 'neutral' };
    case 'user_action_needed': return { label: 'Needs you first', tone: 'bad' };
    case 'unsupported': return { label: 'Unsupported platform', tone: 'neutral' };
  }
}

/** What the page keeps of one saved worker. Nothing else from a reply is read, so an extra field can't reach the page. */
export type SavedWorker = { workerId: string; protocolVersion: number; agentVersion: string; capabilities: string[] };

export type SavedWorkers = {
  state: SshWorkerList['state'];
  workers: SavedWorker[];
  invalidCount: number;
  truncated: boolean;
  notice: string;
};

/**
 * Read the saved SSH workers. It is a GET that connects to nothing and changes nothing. A reply that doesn't say it is
 * read-only, or that has an unknown state or a malformed entry, is refused instead of shown.
 */
export async function loadSavedWorkers(client: Client, signal?: AbortSignal): Promise<SavedWorkers> {
  const result = await listSshWorkers({ client, signal });
  const found = result.data;
  if (!found || found.read_only !== true || !['empty', 'listed', 'unavailable'].includes(found.state)
    || !Array.isArray(found.workers) || !Number.isInteger(found.invalid_count) || found.invalid_count < 0
    || typeof found.truncated !== 'boolean' || typeof found.notice !== 'string'
    || !found.workers.every(worker => worker && typeof worker.worker_id === 'string' && typeof worker.agent_version === 'string'
      && typeof worker.protocol_version === 'number' && Array.isArray(worker.capabilities))) {
    throw new Error(requestError(result, 'The saved workers could not be loaded.'));
  }
  return {
    state: found.state,
    workers: found.workers.map(worker => ({
      workerId: worker.worker_id, protocolVersion: worker.protocol_version, agentVersion: worker.agent_version,
      capabilities: worker.capabilities.map(String),
    })),
    invalidCount: found.invalid_count,
    truncated: found.truncated,
    notice: found.notice,
  };
}

export function capabilityLabel(capability: string) {
  switch (capability) {
    case 'probe': return 'Check an attempt';
    case 'request_stop': return 'Ask an attempt to stop';
    default: return capability;
  }
}

/** The line under the heading for each state. A listed worker is only ever "saved", never "connected" or "ready". */
export function savedWorkersSummary(saved: SavedWorkers) {
  switch (saved.state) {
    case 'unavailable': return 'The saved workers folder could not be read safely, so nothing is listed.';
    case 'empty': return 'No SSH workers are saved on this machine.';
    case 'listed': {
      const count = saved.workers.length;
      return count === 0 ? 'Saved entries were found, but none is a valid worker profile.' : `${count} saved SSH worker${count === 1 ? '' : 's'}.`;
    }
  }
}

const WORKER_ID = /^[A-Za-z0-9_-]{1,128}$/;
const CHECK_STATES = ['verified', 'profile_unavailable', 'verification_failed', 'verification_changed', 'timed_out'];

/**
 * What one "Test connection" click ended as. `success` is only a worker that answered and matches enrollment. `changed`
 * answered but differs. `unavailable` is every way the worker couldn't be verified. `busy` and `too_soon` are refusals
 * before anything was tried, and `failed` is a request that didn't get an answer. The wording is fixed here, so no text
 * from a worker or a reply reaches the page.
 */
export type WorkerCheck =
  | { kind: 'success' | 'changed' | 'unavailable' | 'busy' | 'failed'; message: string }
  | { kind: 'too_soon'; message: string; retryAfter: number };

export const checkingMessage = 'Checking… This connects once with the saved host key. It starts no training and changes no saved profile.';
export const testConnectionNote = 'Test connection connects once with the host key saved at enrollment. It starts no training and does not change the saved profile.';

const CHECK_MESSAGES = {
  success: 'The worker answered, and it matches what was saved at enrollment.',
  changed: 'The worker answered, but its agent version or capabilities differ from what was saved. Nothing was updated.',
  unavailable: 'The worker could not be verified, so it is unavailable. Nothing was changed.',
  busy: 'Another worker check is running. Wait for it to finish, then test again.',
  failed: 'The check could not be run. Nothing was changed. You can test again.',
} as const;

/**
 * Test one saved worker once, only when the user clicks. The request holds the worker's own ID and nothing else, and it is
 * never repeated here: a failure waits for another explicit click. Nothing is thrown for an answer the controller gave.
 */
export async function testSavedWorker(client: Client, workerId: string, signal?: AbortSignal): Promise<WorkerCheck> {
  if (!WORKER_ID.test(workerId)) return { kind: 'failed', message: CHECK_MESSAGES.failed };
  let result;
  try {
    result = await recheckSshWorker({ client, signal, path: { worker_id: workerId } });
  } catch (problem) {
    if (signal?.aborted) throw problem;
    return { kind: 'failed', message: CHECK_MESSAGES.failed };
  }
  const status = result.response?.status;
  const code = errorCode(result);
  if (status === 409 && code === 'ssh_recheck_running') return { kind: 'busy', message: CHECK_MESSAGES.busy };
  if (status === 429 && code === 'ssh_recheck_too_soon') {
    const retryAfter = waitSeconds(result.error);
    return { kind: 'too_soon', retryAfter, message: `Checked a moment ago. Try again in ${retryAfter} second${retryAfter === 1 ? '' : 's'}.` };
  }
  const found = result.data;
  if (!found || status !== 200 || found.worker_id !== workerId || !CHECK_STATES.includes(found.state)) {
    return { kind: 'failed', message: CHECK_MESSAGES.failed };
  }
  if (found.state === 'verified') return { kind: 'success', message: CHECK_MESSAGES.success };
  if (found.state === 'verification_changed') return { kind: 'changed', message: CHECK_MESSAGES.changed };
  return { kind: 'unavailable', message: CHECK_MESSAGES.unavailable };
}

export function workerCheckBadge(kind: WorkerCheck['kind'] | 'checking'): { label: string; tone: Tone } {
  switch (kind) {
    case 'checking': return { label: 'Checking…', tone: 'neutral' };
    case 'success': return { label: 'Matches enrollment', tone: 'good' };
    case 'changed': return { label: 'Changed', tone: 'bad' };
    case 'unavailable': return { label: 'Unavailable', tone: 'bad' };
    case 'busy': case 'too_soon': return { label: 'Not tried', tone: 'neutral' };
    case 'failed': return { label: 'Not checked', tone: 'neutral' };
  }
}
