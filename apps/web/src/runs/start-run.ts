import type {
  ConfigIssue, DatasetVersionRef, ModelRecipe, SftJobRequest, SftSettings, SftSettingsRequest,
} from '../api/generated/runs';
import { connectionLost, errorCode, errorMessage } from '../requests';
import type { FailedRequest } from '../requests';

// ==================== Settings ====================

export type Setting = keyof SftSettingsRequest;
type Kind = 'whole' | 'number' | 'onOff' | 'choice';

/** Settings the form offers, apart from the training length. Each is sent only if it differs from the recipe's default. */
export const advancedSettings: { name: Setting; label: string; kind: Kind; help: string }[] = [
  { name: 'learning_rate', label: 'Learning rate', kind: 'number', help: 'Greater than 0.' },
  { name: 'per_device_batch_size', label: 'Batch size per device', kind: 'whole', help: 'At least 1.' },
  { name: 'gradient_accumulation_steps', label: 'Gradient accumulation steps', kind: 'whole', help: 'At least 1.' },
  { name: 'warmup_steps', label: 'Warm-up steps', kind: 'whole', help: '0 or more.' },
  { name: 'lora_r', label: 'LoRA rank', kind: 'whole', help: 'At least 1.' },
  { name: 'lora_alpha', label: 'LoRA alpha', kind: 'whole', help: 'At least 1.' },
  { name: 'lora_dropout', label: 'LoRA dropout', kind: 'number', help: 'From 0 up to, but not including, 1.' },
  { name: 'max_seq_length', label: 'Maximum sequence length', kind: 'whole', help: 'At least 1.' },
  { name: 'quantization', label: 'Quantization', kind: 'choice', help: '' },
  { name: 'packing', label: 'Packing', kind: 'onOff', help: '' },
  { name: 'eval_every_steps', label: 'Evaluate every (steps)', kind: 'whole', help: 'At least 1.' },
  { name: 'save_every_steps', label: 'Save a checkpoint every (steps)', kind: 'whole', help: 'At least 1.' },
  { name: 'keep_checkpoints', label: 'Checkpoints kept', kind: 'whole', help: 'At least 1.' },
  { name: 'seed', label: 'Seed', kind: 'whole', help: '0 or more.' },
];

/**
 * Whether the form offers a setting for this recipe. Unsupported choices aren't offered, and
 * evaluation needs a validation dataset. The server still checks everything.
 */
export function offered(name: Setting, recipe: ModelRecipe, validation: boolean) {
  switch (name) {
    case 'quantization': return recipe.allowed_quantization.length > 1;
    case 'packing': return recipe.supports_packing;
    case 'eval_every_steps': return validation;
    default: return true;
  }
}

/** The recipe's default, as the form shows it. */
export function defaultText(recipe: ModelRecipe, name: Setting) {
  const value = recipe.defaults[name as keyof SftSettings];
  return value === null || value === undefined ? '' : String(value);
}

export type Length = { unit: 'steps' | 'epochs'; value: string };

export function defaultLength(recipe: ModelRecipe): Length {
  return recipe.defaults.max_steps
    ? { unit: 'steps', value: String(recipe.defaults.max_steps) }
    : { unit: 'epochs', value: String(recipe.defaults.epochs ?? '') };
}

export type StartForm = {
  label: string;
  trainId: string;
  /** Empty for none. */
  validationId: string;
  recipeId: string;
  workerId?: string;
  acknowledged: boolean;
  length: Length;
  /** What the user typed for each advanced setting. A missing setting uses the recipe's default. */
  settings: Partial<Record<Setting, string>>;
};

export const emptyForm: StartForm = {
  label: '', trainId: '', validationId: '', recipeId: '', acknowledged: false, length: { unit: 'steps', value: '' }, settings: {},
};

/** Choosing another recipe resets everything that depends on it, including the acknowledgement. */
export function chooseRecipe(form: StartForm, recipe: ModelRecipe): StartForm {
  return { ...form, recipeId: recipe.recipe_id, acknowledged: false, length: defaultLength(recipe), settings: {} };
}

/** Form field names, for problems and focus. */
export type Field = 'label' | 'train' | 'validation' | 'recipe' | 'length' | Setting;

function parse(kind: Kind, text: string): number | boolean | string | null {
  const value = text.trim();
  if (kind === 'onOff') return value === 'true';
  if (kind === 'choice') return value;
  if (!/^\d+(\.\d+)?([eE][-+]?\d+)?$/.test(value)) return null;
  const number = Number(value);
  // JSON can't send Infinity, and whole numbers past the safe range would be rounded.
  if (!Number.isFinite(number)) return null;
  return kind === 'whole' && !Number.isSafeInteger(number) ? null : number;
}

function check(name: Setting, kind: Kind, value: number | boolean | string | null, recipe: ModelRecipe): string | null {
  if (kind === 'onOff' || kind === 'choice') {
    return kind === 'choice' && !recipe.allowed_quantization.includes(value as SftSettings['quantization'])
      ? 'Choose one of the listed options.' : null;
  }
  if (value === null) return kind === 'whole' ? 'Enter a whole number.' : 'Enter a number.';
  const number = value as number;
  if (name === 'lora_dropout') return number < 1 ? null : 'Enter a value below 1.';
  if (name === 'warmup_steps' || name === 'seed') return null;
  if (number <= 0) return 'Enter a value greater than 0.';
  if (name === 'max_seq_length' && number > recipe.max_seq_length_limit) {
    return `This recipe allows up to ${recipe.max_seq_length_limit}.`;
  }
  return null;
}

export type Built = {
  /** Null when a field has a problem. */
  request: Omit<SftJobRequest, 'sft'> & { sft: Omit<SftJobRequest['sft'], 'train_dataset' | 'validation_dataset'> } | null;
  /** The settings that differ from the recipe's defaults, in the form's order. */
  changed: { name: Setting | 'max_steps' | 'epochs'; label: string; value: string; recipeDefault: string }[];
  problems: Partial<Record<Field, string>>;
};

/**
 * The training request, apart from its dataset references, which come from the server. Only
 * settings that differ from the recipe's defaults are sent, so the saved run shows where each
 * value came from.
 *
 * A run picks whole datasets, so validating on the training dataset is refused here. A form that
 * picks versions can pass `sameDataset: 'allowed'` and check the versions itself.
 */
export function buildRequest(form: StartForm, recipe: ModelRecipe, { sameDataset = 'refused' }: { sameDataset?: 'refused' | 'allowed' } = {}): Built {
  const problems: Built['problems'] = {};
  const settings: SftSettingsRequest = {};
  const changed: Built['changed'] = [];
  if (!form.trainId) problems.train = 'Choose a training dataset.';
  if (form.validationId && form.validationId === form.trainId && sameDataset === 'refused') problems.validation = 'Choose a different dataset, or none.';
  if (recipe.status === 'unverified' && !form.acknowledged) problems.recipe = 'Confirm that you want to use a recipe that hasn’t been verified.';

  const length = parse('whole', form.length.value);
  const fallback = defaultLength(recipe);
  if (length === null || (length as number) <= 0) problems.length = 'Enter a whole number greater than 0.';
  else if (form.length.unit !== fallback.unit || String(length) !== fallback.value) {
    const name = form.length.unit === 'steps' ? 'max_steps' : 'epochs';
    settings[name] = length as number;
    changed.push({
      name, label: form.length.unit === 'steps' ? 'Steps' : 'Epochs', value: String(length),
      recipeDefault: `${fallback.value} ${fallback.unit}`,
    });
  }

  for (const { name, label, kind } of advancedSettings) {
    const text = form.settings[name];
    if (text === undefined || !offered(name, recipe, form.validationId !== '')) continue;
    const value = parse(kind, text);
    const problem = check(name, kind, value, recipe);
    if (problem) {
      problems[name] = problem;
      continue;
    }
    if (String(value) === defaultText(recipe, name)) continue;
    (settings as Record<string, unknown>)[name] = value;
    changed.push({ name, label, value: kind === 'onOff' ? (value ? 'On' : 'Off') : String(value), recipeDefault: defaultText(recipe, name) || 'None' });
  }

  const label = form.label.trim();
  return {
    problems, changed,
    request: Object.keys(problems).length ? null : {
      kind: 'sft',
      ...(form.workerId ? { worker_id: form.workerId } : {}),
      sft: {
        schema_version: 1, method: 'sft_lora', output_label: label || null,
        recipe: { recipe_id: recipe.recipe_id, recipe_version: recipe.recipe_version },
        acknowledge_unverified_recipe: recipe.status === 'unverified' && form.acknowledged,
        settings,
      },
    },
  };
}

/** Add the dataset references the server returned. They're never worked out in the browser. */
export function withDatasets(request: NonNullable<Built['request']>, train: DatasetVersionRef, validation: DatasetVersionRef | null) {
  return { ...request, sft: { ...request.sft, train_dataset: train, validation_dataset: validation } } as SftJobRequest & { kind: 'sft' };
}

/** Where each problem from the server belongs. Anything else goes in the summary. */
export function fieldFor({ field_path: path = [] }: ConfigIssue): Field | null {
  const [first, second] = path;
  if (first === 'settings') {
    if (second === 'max_steps' || second === 'epochs') return 'length';
    return advancedSettings.some(setting => setting.name === second) ? second as Setting : null;
  }
  if (first === 'train_dataset') return 'train';
  if (first === 'validation_dataset') return 'validation';
  if (first === 'recipe' || first === 'acknowledge_unverified_recipe') return 'recipe';
  if (first === 'output_label') return 'label';
  return null;
}

// ==================== Sending ====================

export type PendingRun = { key: string; body: SftJobRequest & { kind: 'sft' } };
/**
 * Keep a possibly accepted submission so it can be sent again with the same key. Bodies
 * contain references only. Different forms use separate keys and a late reply only clears its own entry.
 */
export function savedSubmission<Body>(storageKey: string, matches: (body: unknown) => body is Body) {
  type Pending = { key: string; body: Body };
  function read(): Pending | null {
    try {
      const saved = JSON.parse(sessionStorage.getItem(storageKey) ?? 'null');
      return saved && typeof saved.key === 'string' && saved.key && matches(saved.body) ? saved : null;
    } catch {
      return null;
    }
  }
  function remember(pending: Pending | null): boolean {
    try {
      if (pending) sessionStorage.setItem(storageKey, JSON.stringify(pending));
      else sessionStorage.removeItem(storageKey);
      return true;
    } catch {
      return false;
    }
  }
  function forget(key: string) {
    if (read()?.key === key) remember(null);
  }
  return { read, remember, forget };
}

const trainingSubmission = savedSubmission('modelforge.pending-run.v1', (body): body is PendingRun['body'] => {
  const saved = body as PendingRun['body'] | null | undefined;
  return saved?.kind === 'sft' && typeof saved.sft?.recipe?.recipe_id === 'string'
    && typeof saved.sft?.train_dataset?.version_id === 'string';
});
export const { read: pendingRun, remember: rememberRun, forget: forgetRun } = trainingSubmission;

export type Outcome =
  | { kind: 'started'; runId: string }
  /** No run was created, so the saved request can be cleared. */
  | { kind: 'refused'; message: string; issues: ConfigIssue[]; total: number }
  /** The key was used for another request. */
  | { kind: 'conflict'; message: string }
  /** The run may or may not have been created. Send the same request again to find out. */
  | { kind: 'unknown'; message: string };

const neverCreated = new Set(['config_invalid', 'invalid_request', 'training_unavailable']);

/** What a submit response means. Only codes that the contract says create no run are treated as refusals. */
export function outcome(result: FailedRequest & { data?: { run_id?: unknown } }): Outcome {
  if (result.data && typeof result.data.run_id === 'string' && result.data.run_id) return { kind: 'started', runId: result.data.run_id };
  const code = errorCode(result);
  const message = errorMessage(result.error, '');
  if (!connectionLost(result) && code && neverCreated.has(code)) {
    const error = result.error as { issues?: ConfigIssue[]; total_issues?: number };
    return { kind: 'refused', message, issues: error.issues ?? [], total: error.total_issues ?? error.issues?.length ?? 0 };
  }
  if (!connectionLost(result) && code === 'idempotency_conflict') return { kind: 'conflict', message };
  return {
    kind: 'unknown',
    message: connectionLost(result) || code === 'run_storage_unavailable'
      ? 'The request may not have reached the controller.' : 'The controller’s answer couldn’t be read.',
  };
}

export function newKey() {
  return crypto.randomUUID();
}
