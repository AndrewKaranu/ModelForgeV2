import type {
  ConfigIssue, JobRun, PreflightReport, RunAttempt, RunCheckpoint, RunEvent, SettingResolution, WorkerIssue,
} from '../api/generated/runs';
import { attemptState } from './run-ui';

// ==================== Settings ====================

const settingNames: Record<string, string> = {
  max_steps: 'Steps', epochs: 'Epochs', learning_rate: 'Learning rate', per_device_batch_size: 'Batch size per device',
  gradient_accumulation_steps: 'Gradient accumulation steps', warmup_steps: 'Warm-up steps', lora_r: 'LoRA rank',
  lora_alpha: 'LoRA alpha', lora_dropout: 'LoRA dropout', quantization: 'Quantization', max_seq_length: 'Maximum sequence length',
  seed: 'Seed', loss_target: 'Loss is computed on', packing: 'Packing', eval_every_steps: 'Evaluate every (steps)',
  save_every_steps: 'Save a checkpoint every (steps)', keep_checkpoints: 'Checkpoints kept', precision: 'Precision',
};

/** Only look up this list's own names. Every object also has others, such as `constructor`. */
const nameIn = (names: Record<string, string>, value: string) => (Object.hasOwn(names, value) ? names[value] : value);

/** A setting this version doesn't know is still shown, by its own name. */
export const settingName = (field: string) => nameIn(settingNames, field);

const sources: Record<SettingResolution['source'], string> = {
  requested: 'Chosen', recipe_default: 'Recipe default', not_applicable: 'Not used', hardware: 'Chosen for the hardware',
};

const valueNames: Record<string, string> = { assistant_only: 'Assistant messages only', none: 'None', '4bit': '4-bit' };

export function settingValue(value: unknown): string {
  if (value === null || value === undefined) return '—';
  if (typeof value === 'boolean') return value ? 'On' : 'Off';
  if (typeof value === 'string') return nameIn(valueNames, value);
  if (typeof value === 'number') return String(value);
  return JSON.stringify(value);
}

export type SettingRow = { field: string; name: string; requested: string; resolved: string | null; source: string };

/**
 * Each setting with what was asked for, what was used and where that came from. Before checks
 * pass, only the request is known, and a setting that wasn't set uses the recipe's default. This
 * never guesses what that default is.
 */
export function settingRows(run: JobRun, attempt: RunAttempt | undefined): SettingRow[] | null {
  const resolved = attempt?.resolved_config;
  if (resolved) {
    return resolved.resolutions.map(({ field, requested, resolved: value, source }) => ({
      field, name: settingName(field),
      // The source says where an unset value came from, which isn't always the recipe.
      requested: requested === null || requested === undefined ? 'Not set' : settingValue(requested),
      resolved: settingValue(value), source: nameIn(sources, source),
    }));
  }
  if (run.request?.kind !== 'sft') return null;
  return Object.entries(run.request.sft.settings ?? {}).map(([field, value]) => ({
    field, name: settingName(field), requested: value === null || value === undefined ? 'Recipe default' : settingValue(value),
    resolved: null, source: value === null || value === undefined ? 'Recipe default' : 'Chosen',
  }));
}

// ==================== Checks ====================

export type CheckStatus =
  | { status: 'passed' | 'failed'; report: PreflightReport }
  | { status: 'unavailable'; passed: boolean }
  | { status: 'pending' }
  | { status: 'skipped' };

/**
 * An attempt's checks: still to finish, never run, finished but not loaded, or finished. A
 * report that hasn't loaded is never shown as passed or failed without saying so.
 */
export function checkStatus(run: JobRun, events: RunEvent[], reports: Partial<Record<string, PreflightReport>>, attemptId: string): CheckStatus {
  const completed = events.find(event => event.attempt_id === attemptId && event.payload.type === 'preflight_completed');
  if (completed?.payload.type === 'preflight_completed') {
    const report = reports[attemptId];
    if (report) return { status: report.passed ? 'passed' : 'failed', report };
    return { status: 'unavailable', passed: completed.payload.passed };
  }
  const state = attemptState(run, events, attemptId);
  return state === 'queued' || state === 'validating' || state === null ? { status: 'pending' } : { status: 'skipped' };
}

const reasons: Record<NonNullable<ConfigIssue['row']>['reason'], string> = {
  tools_unsupported: 'Uses tools, which this recipe doesn’t support',
  system_role_unsupported: 'Has a system message, which this recipe doesn’t support',
  template_error: 'The chat template failed',
  prefix_unstable: 'The chat template changes earlier text',
  span_mismatch: 'Training text doesn’t line up with the messages',
  content_not_rendered: 'The chat template leaves out text',
  too_long: 'Too long',
  no_supervised_tokens: 'Nothing to train on',
};

export const reasonName = (reason: string) => nameIn(reasons, reason);
export const splitName = (split: string) => (split === 'validation' ? 'Validation' : split === 'train' ? 'Training' : split === 'evaluation' ? 'Evaluation' : split);

/** Problems with the worker come first, because nothing can run until they're fixed. */
export function issues(report: PreflightReport): { worker: WorkerIssue[]; rows: ConfigIssue[]; other: ConfigIssue[] } {
  const dataset = report.dataset_issues ?? [];
  return {
    worker: report.worker_issues ?? [],
    rows: dataset.filter(issue => issue.row),
    other: dataset.filter(issue => !issue.row),
  };
}

export const fieldPath = (path: ConfigIssue['field_path']) => (path?.length ? path.join('.') : null);

// ==================== Checkpoints and files ====================

/** Newest first, with the attempts that started from each one. */
export function checkpointRows(checkpoints: RunCheckpoint[], attempts: RunAttempt[]) {
  const numbers = new Map(attempts.map(attempt => [attempt.attempt_id, attempt.number]));
  return [...checkpoints].sort((a, b) => b.created_at.localeCompare(a.created_at) || b.global_step - a.global_step).map(checkpoint => ({
    checkpoint,
    attempt: numbers.get(checkpoint.attempt_id) ?? null,
    startedFrom: attempts.filter(attempt => attempt.start_checkpoint_id === checkpoint.checkpoint_id).map(attempt => attempt.number),
  }));
}

const mib = new Intl.NumberFormat(undefined, { maximumFractionDigits: 0 });
/** GPU memory, as the runtime reports it. */
export const memory = (mebibytes: number) => `${mib.format(mebibytes)} MiB`;

const units = ['bytes', 'KB', 'MB', 'GB', 'TB'];
const size = new Intl.NumberFormat(undefined, { maximumFractionDigits: 1 });

/** Sizes in powers of 1,000, with the exact number of bytes kept for a tooltip or table. */
export function fileSize(bytes: number) {
  let value = bytes;
  let unit = 0;
  while (value >= 1000 && unit < units.length - 1) {
    value /= 1000;
    unit += 1;
  }
  return unit === 0 ? `${bytes} ${bytes === 1 ? 'byte' : 'bytes'}` : `${size.format(value)} ${units[unit]}`;
}
