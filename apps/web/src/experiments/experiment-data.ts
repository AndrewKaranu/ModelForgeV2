import type {
  ConfigIssue, DatasetVersionRef, ExperimentInputs, ExperimentStepView, ExperimentView, JobRun, ModelRecipe, RunAttempt,
  RunCheckpoint, RunEvent, SuiteComparison,
} from '../api/generated/runs';
import { connectionLost, errorCode, errorMessage } from '../requests';
import type { FailedRequest } from '../requests';
import { beginning, retryRequest } from '../runs/controls';
import type { RetryStart } from '../runs/controls';
import type { Tone } from '../runs/run-ui';
import { advancedSettings, buildRequest, chooseRecipe, emptyForm, fieldFor, savedSubmission } from '../runs/start-run';
import type { Built, Field, Setting, StartForm } from '../runs/start-run';

// ==================== Routes ====================

export const experimentsPath = '#/experiments';
export const newExperimentPath = '#/experiments/new';
export const revisePath = (revisionId: string) => `${newExperimentPath}?${new URLSearchParams({ revise: revisionId })}`;
export const experimentPath = (revisionId: string) => `${experimentsPath}/${encodeURIComponent(revisionId)}`;

export type ExperimentRoute = { page: 'list' } | { page: 'start'; revise: string | null }
  | { page: 'experiment'; revisionId: string } | { page: 'not-found' };

export function parseExperimentRoute(hash: string): ExperimentRoute | null {
  if (hash === experimentsPath || hash === `${experimentsPath}/`) return { page: 'list' };
  if (hash === newExperimentPath) return { page: 'start', revise: null };
  if (hash.startsWith(`${newExperimentPath}?`)) {
    const revise = new URLSearchParams(hash.slice(newExperimentPath.length + 1)).get('revise');
    return revise ? { page: 'start', revise } : { page: 'not-found' };
  }
  if (!hash.startsWith(`${experimentsPath}/`)) return null;
  const rest = hash.slice(experimentsPath.length + 1).split('/');
  if (rest.length !== 1 || !rest[0] || rest[0] === 'new') return { page: 'not-found' };
  try {
    const revisionId = decodeURIComponent(rest[0]);
    return revisionId === '.' || revisionId === '..' ? { page: 'not-found' } : { page: 'experiment', revisionId };
  } catch {
    return { page: 'not-found' };
  }
}

// ==================== Form ====================

export type Mode = ExperimentInputs['mode'];
export const modes: { mode: Mode; label: string; help: string }[] = [
  { mode: 'automatic', label: 'Automatic', help: 'Evaluate the base model, train, then evaluate the adapter without stopping.' },
  { mode: 'pause_after_baseline', label: 'Pause after the baseline', help: 'Evaluate the base model, then wait for you to approve training.' },
  { mode: 'manual', label: 'Manual', help: 'Wait for your approval before each stage: baseline, training, and tuned evaluation.' },
];
export const modeName = (mode: Mode) => modes.find(item => item.mode === mode)?.label ?? mode;

export const maxSuites = 4;
export type VersionPick = { datasetId: string; versionId: string };
export const emptyPick: VersionPick = { datasetId: '', versionId: '' };

export type ExperimentForm = {
  mode: Mode;
  /** The training settings, as the run form keeps them. `trainId` and `validationId` are dataset IDs. */
  training: StartForm;
  trainVersion: string;
  validationVersion: string;
  suites: VersionPick[];
  tokens: string;
};

export const emptyExperiment: ExperimentForm = {
  mode: 'automatic', training: emptyForm, trainVersion: '', validationVersion: '', suites: [emptyPick], tokens: '256',
};

export type ExperimentField = Field | 'mode' | 'tokens' | 'suites' | `suite-${number}`;

/** Problems with the parts of the form that aren't training settings. The server checks everything again. */
export function checkExperiment(form: ExperimentForm): Partial<Record<ExperimentField, string>> {
  const problems: Partial<Record<ExperimentField, string>> = {};
  const { training } = form;
  if (training.trainId && !form.trainVersion) problems.train = 'Choose a saved version.';
  if (training.validationId && !form.validationVersion) problems.validation = 'Choose a saved version.';
  // An experiment pins versions, so one dataset can supply both, as long as they're different versions.
  else if (training.validationId && training.validationId === training.trainId && form.validationVersion === form.trainVersion) {
    problems.validation = 'Choose a different version, or none.';
  }
  if (!form.suites.length || form.suites.length > maxSuites) problems.suites = `Choose from 1 to ${maxSuites} test suites.`;
  const seen = new Set<string>();
  const trained = new Set([`${training.trainId}/${form.trainVersion}`, `${training.validationId}/${form.validationVersion}`]);
  form.suites.forEach((suite, index) => {
    const id = `${suite.datasetId}/${suite.versionId}`;
    if (!suite.datasetId || !suite.versionId) problems[`suite-${index}`] = 'Choose a saved suite version.';
    else if (trained.has(id)) problems[`suite-${index}`] = 'Choose a version different from the training and validation data.';
    else if (seen.has(id)) problems[`suite-${index}`] = 'This version is already a suite.';
    seen.add(id);
  });
  const tokens = Number(form.tokens.trim());
  if (!/^\d+$/.test(form.tokens.trim()) || tokens < 1 || tokens > 2048) problems.tokens = 'Enter a whole number from 1 to 2048.';
  return problems;
}

/** The training request and every problem with the form. The run form's own checks apply, except that one dataset can supply two versions. */
export function buildExperiment(form: ExperimentForm, recipe: ModelRecipe): Built & { problems: Partial<Record<ExperimentField, string>> } {
  const built = buildRequest(form.training, recipe, { sameDataset: 'allowed' });
  return { ...built, problems: { ...built.problems, ...checkExperiment(form) } };
}

/** Where each problem from the server belongs. Training paths may start with `training`. */
export function experimentFieldFor(issue: ConfigIssue): ExperimentField | null {
  const [first, second, ...rest] = issue.field_path ?? [];
  if (first === 'suites') return typeof second === 'number' ? `suite-${second}` : 'suites';
  if (first === 'max_new_tokens') return 'tokens';
  if (first === 'mode') return 'mode';
  if (first === 'training') return fieldFor({ ...issue, field_path: second === undefined ? [] : [second, ...rest] });
  return fieldFor(issue);
}

/**
 * The form that made a revision, for revising it. Each setting the revision changed is shown as
 * it was sent. Anything the recipe no longer offers still reaches the server, which says so.
 */
export function formFrom(inputs: ExperimentInputs, recipe: ModelRecipe | undefined): ExperimentForm {
  const sft = inputs.training;
  const base = recipe ? chooseRecipe(emptyForm, recipe) : { ...emptyForm, recipeId: sft.recipe.recipe_id };
  const settings: Partial<Record<Setting, string>> = {};
  for (const { name } of advancedSettings) {
    const value = sft.settings?.[name];
    if (value !== undefined && value !== null) settings[name] = String(value);
  }
  const length = sft.settings?.max_steps ? { unit: 'steps' as const, value: String(sft.settings.max_steps) }
    : sft.settings?.epochs ? { unit: 'epochs' as const, value: String(sft.settings.epochs) } : base.length;
  return {
    mode: inputs.mode,
    training: {
      ...base, label: sft.output_label ?? '', trainId: sft.train_dataset.dataset_id,
      validationId: sft.validation_dataset?.dataset_id ?? '', acknowledged: Boolean(sft.acknowledge_unverified_recipe),
      length, settings,
    },
    trainVersion: sft.train_dataset.version_id,
    validationVersion: sft.validation_dataset?.version_id ?? '',
    suites: inputs.suites.map(suite => ({ datasetId: suite.dataset_id, versionId: suite.version_id })),
    tokens: String(inputs.max_new_tokens ?? 256),
  };
}

// ==================== Sending ====================

export type ExperimentRequest = { kind: 'create'; inputs: ExperimentInputs } | { kind: 'revise'; revisionId: string; inputs: ExperimentInputs };
export type PendingExperiment = { key: string; body: ExperimentRequest };

/** A create or revise that may have reached the controller. Bodies contain references and settings only. */
export const experimentSubmission = savedSubmission('modelforge.pending-experiment.v1', (body): body is ExperimentRequest => {
  const saved = body as ExperimentRequest | null | undefined;
  const inputs = saved?.inputs;
  return (saved?.kind === 'create' || (saved?.kind === 'revise' && typeof saved.revisionId === 'string' && saved.revisionId !== ''))
    && typeof inputs?.mode === 'string' && typeof inputs.training?.recipe?.recipe_id === 'string'
    && typeof inputs.training?.train_dataset?.version_id === 'string'
    && Array.isArray(inputs.suites) && inputs.suites.every(suite => typeof suite?.manifest?.sha256 === 'string');
});

export type SendOutcome =
  | { kind: 'created'; revisionId: string }
  /** Nothing was created with this key. */
  | { kind: 'refused'; code: string; message: string; issues: ConfigIssue[]; total: number }
  | { kind: 'conflict'; message: string }
  /** It may or may not have been created. Send the same request again to find out. */
  | { kind: 'unknown'; message: string };

/**
 * Codes that create nothing. The key is checked before anything else, so a repeated create or
 * revise that already succeeded returns its revision instead of one of these.
 */
const neverCreated = new Set([
  'config_invalid', 'invalid_request', 'training_unavailable', 'experiment_not_found', 'experiment_changed',
  'experiment_active', 'revision_superseded', 'experiment_cancelled', 'ledger_outdated',
]);

export function sendOutcome(result: FailedRequest & { data?: { revision_id?: unknown } }): SendOutcome {
  if (result.data && typeof result.data.revision_id === 'string' && result.data.revision_id) {
    return { kind: 'created', revisionId: result.data.revision_id };
  }
  const code = errorCode(result);
  const message = errorMessage(result.error, '');
  if (!connectionLost(result) && code && neverCreated.has(code)) {
    const error = result.error as { issues?: ConfigIssue[]; total_issues?: number };
    return { kind: 'refused', code, message, issues: error.issues ?? [], total: error.total_issues ?? error.issues?.length ?? 0 };
  }
  if (!connectionLost(result) && code === 'idempotency_conflict') return { kind: 'conflict', message };
  return {
    kind: 'unknown',
    message: connectionLost(result) || code === 'experiment_storage_unavailable'
      ? 'The request may not have reached the controller.' : 'The controller’s answer couldn’t be read.',
  };
}

// ==================== Timeline ====================

export type Phase = ExperimentView['phase'];
export type Stage = ExperimentStepView['stage'];
export const stageNames: Record<Stage, string> = { baseline: 'Base model evaluation', training: 'Training', tuned: 'Adapter evaluation' };
const stageApprovals: Record<Stage, string> = {
  baseline: 'Approve baseline evaluation', training: 'Approve training', tuned: 'Approve adapter evaluation',
};
export const approveLabel = (stage: Stage) => stageApprovals[stage];

const phases: Record<Phase, { label: string; tone: Tone }> = {
  baseline: { label: 'Evaluating the base model', tone: 'active' },
  training: { label: 'Training', tone: 'active' },
  tuned: { label: 'Evaluating the adapter', tone: 'active' },
  awaiting_approval: { label: 'Waiting for approval', tone: 'warning' },
  needs_attention: { label: 'Needs attention', tone: 'bad' },
  cancelling: { label: 'Cancelling', tone: 'warning' },
  cancelled: { label: 'Cancelled', tone: 'neutral' },
  compare: { label: 'Ready to compare', tone: 'good' },
  export: { label: 'Ready to export', tone: 'good' },
  complete: { label: 'Complete', tone: 'good' },
};
export const phaseStatus = (phase: Phase) => phases[phase] ?? { label: phase, tone: 'neutral' as Tone };

const stepStates: Record<NonNullable<ExperimentStepView['state']>, { label: string; tone: Tone }> = {
  queued: { label: 'Queued', tone: 'neutral' },
  validating: { label: 'Running checks', tone: 'active' },
  running: { label: 'Running', tone: 'active' },
  finalizing: { label: 'Saving', tone: 'active' },
  succeeded: { label: 'Done', tone: 'good' },
  failed: { label: 'Failed', tone: 'bad' },
  cancelled: { label: 'Cancelled', tone: 'neutral' },
  interrupted: { label: 'Interrupted', tone: 'warning' },
};

export function stepStatus(step: ExperimentStepView): { label: string; tone: Tone } {
  if (step.state) return stepStates[step.state];
  return step.error ? { label: 'Couldn’t be queued', tone: 'warning' } : { label: 'Not started', tone: 'neutral' };
}

export type TimelineStage = { stage: Stage; steps: ExperimentStepView[]; done: number; status: 'complete' | 'current' | 'stopped' | 'pending' };

/** The three stages in order, with how far each has got. Steps are already in stage and suite order. */
export function timeline(view: ExperimentView): TimelineStage[] {
  return (['baseline', 'training', 'tuned'] as const).map(stage => {
    const steps = view.steps.filter(step => step.stage === stage);
    const done = steps.filter(step => step.state === 'succeeded').length;
    const stopped = steps.some(step => step.blocked || step.state === 'failed' || step.state === 'interrupted' || step.state === 'cancelled');
    const started = steps.some(step => step.run_id !== null);
    return {
      stage, steps, done,
      status: steps.length && done === steps.length ? 'complete' : stopped ? 'stopped' : started ? 'current' : 'pending',
    };
  });
}

export const progress = (view: ExperimentView) => ({
  done: view.steps.filter(step => step.state === 'succeeded').length, total: view.steps.length,
});

/** Whether anything is likely to change soon, so the page checks more often. */
export function isActive(view: ExperimentView) {
  return ['baseline', 'training', 'tuned', 'cancelling'].includes(view.phase)
    || view.steps.some(step => step.worker_active || (step.state !== null && !['succeeded', 'failed', 'cancelled', 'interrupted'].includes(step.state)));
}

/** The run whose adapter can be downloaded: training succeeded and no suite is still waiting for a report. */
export function downloadableRun(view: ExperimentView, comparisons: SuiteComparison[] | null): string | null {
  const trained = view.steps.find(step => step.stage === 'training');
  if (trained?.state !== 'succeeded' || !trained.run_id || view.superseded) return null;
  if (!comparisons || comparisons.length !== view.inputs.suites.length || comparisons.some(suite => suite.status === 'pending')) return null;
  return trained.run_id;
}

/** What the user should do next, in one sentence. */
export function nextAction(view: ExperimentView, comparisons: SuiteComparison[] | null): string {
  if (view.superseded) return 'A newer revision replaces this one. Open it to continue. This revision can only be cancelled.';
  const approve = view.actions.find(action => action.kind === 'approve');
  const retries = view.actions.filter(action => action.kind === 'retry');
  const revise = view.actions.some(action => action.kind === 'revise');
  const stuck = view.steps.find(step => step.error && step.state === null);
  switch (view.phase) {
    case 'awaiting_approval':
      return approve?.stage ? `${approveLabel(approve.stage)} to continue.` : 'Waiting for an approval.';
    case 'needs_attention':
      if (retries.length) return `Retry the interrupted ${retries.length === 1 ? 'run' : 'runs'} to continue, or cancel the experiment.`;
      if (revise) return 'A run failed and can’t be retried. Revise the experiment to try again with changed inputs, or cancel it.';
      if (view.revise_waiting) return 'A run failed. Revise becomes available once the experiment’s other runs stop.';
      return 'A run stopped. Open it to see why.';
    case 'cancelling': return 'Cancelling. Runs that are still stopping will end soon.';
    case 'cancelled': return 'This experiment was cancelled. Nothing else will run.';
    case 'compare':
    case 'export':
    case 'complete': {
      if (!comparisons) return 'Loading the comparisons.';
      const ready = comparisons.filter(suite => suite.status === 'comparable').length;
      return ready === comparisons.length
        ? 'Every suite can be compared. Review the results below, then download the adapter if it helps.'
        : `${comparisons.length - ready} of ${comparisons.length} suites can’t be compared. Check the reasons below before relying on the adapter.`;
    }
    default:
      if (stuck) return `A run couldn’t be queued yet: ${stuck.error!.message} The controller tries again automatically.`;
      return 'Nothing to do now. The controller continues even if you close this page.';
  }
}

export const suiteKey = (suite: DatasetVersionRef) => `${suite.dataset_id}/${suite.version_id}`;

// ==================== Controls ====================

const endedStates = new Set(['succeeded', 'failed', 'cancelled']);

/** Cancel is offered while something could still run. Interrupted runs count, because cancelling ends their retries. */
export function canCancel(view: ExperimentView) {
  return !['cancelled', 'cancelling'].includes(view.phase) && !view.cancel_requested
    && view.steps.some(step => step.state === null || !endedStates.has(step.state));
}

/**
 * What a cancel would do, as one string. The confirmation closes when this changes: when the phase
 * changes, when a cancel is already recorded, or when a run starts or ends, because then the text
 * "running and queued runs stop, finished runs are kept" would be about different runs.
 */
export function cancelEffectKey(view: ExperimentView) {
  return [
    view.phase, view.cancel_requested, view.superseded,
    ...view.steps.map(step => (step.state === null ? 'unstarted' : endedStates.has(step.state) ? 'ended' : 'live')),
  ].join(' ');
}

/** Exactly what a retry sends: the run and its last event as they were shown, and where the new attempt starts. */
export type RetryPlan = { runId: string; run: JobRun; event: RunEvent; start: RetryStart; step: number };

/**
 * Where the controller's `latest` would start, named exactly, so that the request can't start
 * anywhere the user didn't see: the current attempt's newest available checkpoint, else the one it
 * started from, else the beginning. Null when the checkpoint it started from was removed, because then
 * the user has to choose one on the run page. `checkpoints` are newest first, as the API lists them.
 */
export function plannedStart(run: JobRun, attempts: RunAttempt[], checkpoints: RunCheckpoint[]): { start: RetryStart; step: number } | null {
  if (run.kind !== 'sft') return { start: retryRequest(beginning), step: 0 };
  const available = checkpoints.filter(checkpoint => checkpoint.available);
  const own = available.find(checkpoint => checkpoint.attempt_id === run.attempt_id);
  if (own) return { start: retryRequest(own.checkpoint_id), step: own.global_step };
  const current = attempts.find(attempt => attempt.attempt_id === run.attempt_id);
  if (!current) return null;
  if (!current.start_checkpoint_id) return { start: retryRequest(beginning), step: 0 };
  const from = available.find(checkpoint => checkpoint.checkpoint_id === current.start_checkpoint_id);
  return from ? { start: retryRequest(from.checkpoint_id), step: from.global_step } : null;
}

/** The run and its last event agree, so together they stand for everything the confirmation shows. */
export function agrees(run: JobRun, event: RunEvent | undefined): event is RunEvent {
  return event !== undefined && event.run_id === run.run_id && event.sequence === run.last_sequence && event.attempt_id === run.attempt_id;
}

/** A plan is only about the run exactly as it was shown. Any new attempt, event or state makes it stale. */
export function retryStale(plan: RetryPlan, run: JobRun) {
  return run.run_id !== plan.run.run_id || run.attempt_id !== plan.run.attempt_id
    || run.last_sequence !== plan.run.last_sequence || run.state !== plan.run.state;
}

export const offersRetry = (view: ExperimentView, runId: string) => (
  !view.superseded && view.actions.some(action => action.kind === 'retry' && action.run_id === runId));

/** What a confirmed retry sends. Only these fields, so the controller can't choose a different start. */
export function retryBody(plan: RetryPlan) {
  return { run_id: plan.runId, expected_attempt_id: plan.run.attempt_id, expected_event: plan.event, ...plan.start };
}
