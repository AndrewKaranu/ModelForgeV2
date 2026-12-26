import { cloneElement, isValidElement, useEffect, useRef, useState } from 'react';
import type { ReactElement, ReactNode } from 'react';
import { getDatasetVersionRef, listDatasets } from '../api/generated/dataset-import';
import type { DatasetListItem } from '../api/generated/dataset-import';
import type { Client as DatasetClient } from '../api/generated/dataset-import/client';
import { getTrainingOptions, submitRun } from '../api/generated/runs';
import type { ConfigIssue, DatasetVersionRef, ModelRecipe, TrainingOptions } from '../api/generated/runs';
import type { Client as RunClient } from '../api/generated/runs/client';
import { versionPath } from '../data/dataset-ui';
import { requestError } from '../requests';
import { computePath } from '../settings/compute-data';
import { runPath, runsPath, startPath } from './run-ui';
import { AddLocalRecipe } from './local-recipe';
import { TokenMaskVisualizer } from './token-mask-visualizer';
import {
  advancedSettings, buildRequest, chooseRecipe, defaultLength, defaultText, emptyForm, fieldFor, forgetRun, newKey, offered,
  outcome, pendingRun, rememberRun, withDatasets,
} from './start-run';
import type { Built, Field, PendingRun, StartForm } from './start-run';

type Loaded = { options: TrainingOptions; datasets: DatasetListItem[] };
type Review = { built: NonNullable<Built['request']>; changed: Built['changed']; train: DatasetVersionRef; validation: DatasetVersionRef | null };
type Message = { tone: 'error' | 'notice'; text: string; issues?: string[] };

async function loadAll(client: DatasetClient, runClient: RunClient, signal: AbortSignal): Promise<Loaded> {
  const options = await getTrainingOptions({ client: runClient, signal });
  if (!options.data || typeof options.data.available !== 'boolean') throw new Error(requestError(options, 'The training options could not be loaded.'));
  const datasets: DatasetListItem[] = [];
  let offset: number | null = 0;
  while (offset !== null) {
    const page: Awaited<ReturnType<typeof listDatasets>> = await listDatasets({ client, signal, query: { offset } });
    if (!page.data || !Array.isArray(page.data.datasets)) throw new Error(requestError(page, 'Datasets could not be loaded.'));
    // A dataset added while paging can move others along, so each one is kept once.
    for (const item of page.data.datasets) if (!datasets.some(known => known.dataset_id === item.dataset_id)) datasets.push(item);
    if (page.data.next_offset !== null && page.data.next_offset <= offset) throw new Error('Datasets could not be loaded.');
    offset = page.data.next_offset;
  }
  return { options: options.data, datasets };
}

export function StartRun({ client, runClient }: { client: DatasetClient; runClient: RunClient }) {
  const [loaded, setLoaded] = useState<Loaded | null>(null);
  const [loadError, setLoadError] = useState('');
  const [reload, setReload] = useState(0);
  const [form, setForm] = useState<StartForm>(emptyForm);
  const [problems, setProblems] = useState<Partial<Record<Field, string>>>({});
  const [review, setReview] = useState<Review | null>(null);
  const [message, setMessage] = useState<Message | null>(null);
  const [busy, setBusy] = useState(false);
  // A request that may have reached the controller. While it's here, a new request can't start.
  const [pending, setPending] = useState<PendingRun | null>(() => pendingRun());
  const [storageWorks, setStorageWorks] = useState(true);
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const sending = useRef(false);
  const summary = useRef<HTMLDivElement>(null);
  // A page that was left must never change the saved request or the address. The same request can be
  // sent again from the new page, and a late reply from the old one must not remove it.
  const active = useRef(true);
  // Every edit changes this, so a review that was loading for an older form is discarded.
  const edits = useRef(0);

  useEffect(() => {
    active.current = true;
    return () => { active.current = false; };
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    setLoadError('');
    loadAll(client, runClient, controller.signal).then(result => {
      if (controller.signal.aborted) return;
      setLoaded(result);
      // With one recipe, there's nothing to choose.
      if (result.options.recipes.length === 1) setForm(current => (current.recipeId ? current : chooseRecipe(current, result.options.recipes[0])));
    }, error => {
      if (!controller.signal.aborted) setLoadError(error instanceof Error && error.message ? error.message : 'The form could not be loaded.');
    });
    return () => controller.abort();
  }, [client, runClient, reload]);

  useEffect(() => {
    if (message) summary.current?.focus();
  }, [message]);

  const recipe = loaded?.options.recipes.find(item => item.recipe_id === form.recipeId);
  // A problem with an advanced setting must be visible, so its section opens.
  const showProblems = (found: Partial<Record<Field, string>>) => {
    setProblems(found);
    if (advancedSettings.some(setting => found[setting.name])) setAdvancedOpen(true);
  };
  const update = (change: Partial<StartForm>) => {
    edits.current += 1;
    setForm(current => ({ ...current, ...change }));
    setReview(null);
  };

  /** Send a request, or the saved one again. The same key and request return the same run, so this can't start two. */
  async function send(request: PendingRun, recovering: boolean) {
    if (sending.current) return;
    sending.current = true;
    setBusy(true);
    setMessage(null);
    try {
      const result = await submitRun({ client: runClient, body: request.body, headers: { 'Idempotency-Key': request.key } });
      const answer = outcome(result);
      // Leaving the page changes the address before React closes it, so check both.
      if (!active.current || window.location.hash !== startPath) return;
      if (answer.kind === 'started') {
        forgetRun(request.key);
        window.location.hash = runPath(answer.runId);
        return;
      }
      if (answer.kind === 'refused') {
        // The contract says these never create a run, so the saved request isn't needed.
        forgetRun(request.key);
        setPending(null);
        setReview(null);
        showIssues(answer.issues, answer.total, recovering
          ? `The earlier request was never confirmed, and no run was started with it. ${answer.message}`
          : answer.message);
        return;
      }
      setMessage(answer.kind === 'conflict' ? {
        tone: 'error',
        text: `${answer.message} No run was started with this request. Dismiss it to start again with a new request.`,
      } : {
        tone: 'notice',
        text: `${answer.message} Send it again to check. It uses the same key, so it can’t start a second run.`,
      });
    } finally {
      sending.current = false;
      setBusy(false);
    }
  }

  function showIssues(issues: ConfigIssue[], total: number, text: string) {
    const placed: Partial<Record<Field, string>> = {};
    const general: string[] = [];
    for (const issue of issues) {
      const field = fieldFor(issue);
      if (field && !placed[field]) placed[field] = issue.message;
      else general.push(issue.message);
    }
    showProblems(placed);
    const shown = issues.length;
    setMessage({
      tone: 'error', text: total > shown ? `${text} ${total} problems were found, and ${shown} are shown.` : text,
      issues: general,
    });
  }

  async function startReview() {
    if (!recipe || !loaded) return;
    if (loaded.options.local_available === false && !form.workerId) {
      setMessage({ tone: 'error', text: 'Choose an SSH worker. This controller has no local training runtime.' });
      return;
    }
    if (form.workerId && recipe.recipe_id.startsWith('local-hf-')) {
      setMessage({ tone: 'error', text: 'This recipe was tested on this machine. Use the local worker or choose a built-in recipe for SSH.' });
      return;
    }
    const built = buildRequest(form, recipe);
    showProblems(built.problems);
    if (!built.request) {
      setMessage({ tone: 'error', text: 'Fix the highlighted fields first.' });
      return;
    }
    setBusy(true);
    setMessage(null);
    const version = edits.current;
    try {
      // The server works out each version's reference, including its checksum.
      const ref = async (datasetId: string) => {
        const item = loaded.datasets.find(dataset => dataset.dataset_id === datasetId);
        if (!item) throw new Error('This dataset is no longer listed. Reload the page.');
        const result = await getDatasetVersionRef({ client, path: { dataset_id: item.dataset_id, version_id: item.latest_version_id } });
        if (!result.data || result.data.version_id !== item.latest_version_id) throw new Error(requestError(result, 'The dataset version could not be loaded.'));
        return result.data;
      };
      const train = await ref(form.trainId);
      const validation = form.validationId ? await ref(form.validationId) : null;
      // The form is locked while this loads, but never show a review of a form that changed.
      if (version === edits.current) setReview({ built: built.request, changed: built.changed, train, validation });
    } catch (error) {
      setMessage({ tone: 'error', text: error instanceof Error ? error.message : 'The dataset version could not be loaded.' });
    } finally {
      setBusy(false);
    }
  }

  async function start() {
    if (!review || pending || sending.current) return;
    const request: PendingRun = { key: newKey(), body: withDatasets(review.built, review.train, review.validation) };
    // Save it before sending, so it can be sent again after a lost response or a reload.
    setStorageWorks(rememberRun(request));
    setPending(request);
    await send(request, false);
  }

  function dismiss() {
    if (pending) forgetRun(pending.key);
    setPending(null);
    setMessage(null);
  }

  const heading = (
    <div className="page-heading">
      <div><h1>Start a run</h1><p>Train a LoRA adapter on a saved dataset version.</p></div>
    </div>
  );
  const back = <a className="back-link" href={runsPath}>← Runs</a>;
  const warnings = loaded?.options.recipe_warnings ?? [];
  const addRecipe = <AddLocalRecipe errors={warnings} refresh={() => setReload(value => value + 1)} />;
  // A saved request can be sent again whatever else the page shows, even if training is no longer available.
  const messages = (
    <div ref={summary} tabIndex={-1} className="start-messages">
      {pending && (
        <section className="notice pending-run" role="status">
          <p>
            <strong>A run request may already have been sent</strong>, using <code>{pending.body.sft.recipe.recipe_id}</code> and
            {' '}training data <code>{pending.body.sft.train_dataset.version_id}</code>. Send it again to check whether it started.
            It uses the same key, so it can’t start a second run.
          </p>
          <div className="pending-actions">
            <button className="button button-primary" disabled={busy} onClick={() => void send(pending, true)}>Send it again</button>
            <button className="button button-secondary" disabled={busy} onClick={dismiss}>Dismiss it</button>
          </div>
          <small>If you dismiss it, check the run list before starting another. The run might have started.</small>
        </section>
      )}
      {!storageWorks && <p className="notice">This browser couldn’t save the request, so it can’t be sent again after a reload.</p>}
      {message && (
        <div className={message.tone === 'error' ? 'error-banner' : 'notice'} role="alert">
          <p>{message.text}</p>
          {message.issues && message.issues.length > 0 && <ul>{message.issues.map((text, index) => <li key={index}>{text}</li>)}</ul>}
        </div>
      )}
    </div>
  );
  if (!loaded) {
    return (
      <>
        {back}{heading}{messages}
        {loadError ? (
          <div className="panel inline-error" role="alert">
            <span>{loadError}</span>
            <button className="button button-secondary" onClick={() => setReload(value => value + 1)}>Retry</button>
          </div>
        ) : <p className="list-status" role="status">Loading…</p>}
      </>
    );
  }
  if (!loaded.options.available) {
    return (
      <>
        {back}{heading}{messages}
        {loaded.options.local_recipe_intake_available ? addRecipe
          : warnings.length > 0 && <details><summary>Recipe warnings</summary><ul>{warnings.map(text => <li key={text}>{text}</li>)}</ul></details>}
        <section className="panel empty-state">
          <h2>Training isn’t available</h2>
          <p>This controller can’t start training. It needs the GPU training runtime, which runs on Linux or in WSL2. Existing runs can still be viewed.</p>
          <p><a href={computePath}>See what this machine can do and what to do next</a></p>
          <a className="button button-secondary" href={runsPath}>View runs</a>
        </section>
      </>
    );
  }

  const datasetName = (id: string) => loaded.datasets.find(item => item.dataset_id === id)?.name ?? id;
  return (
    <>
      {back}{heading}{messages}
      {!review && addRecipe}

      {review ? (
        <section className="panel detail-panel start-review" aria-labelledby="review-heading">
          <h2 id="review-heading">Check the run</h2>
          <p className="detail-note">Starting it queues the run. The checks and training happen after that.</p>
          <dl className="facts">
            <div><dt>Name</dt><dd>{review.built.sft.output_label ?? 'Training run'}</dd></div>
            {review.built.worker_id && <div><dt>Training worker</dt><dd>{review.built.worker_id}</dd></div>}
            <div><dt>Recipe</dt><dd>{recipe?.display_name} <code>{review.built.sft.recipe.recipe_id}</code>, version {review.built.sft.recipe.recipe_version}</dd></div>
            <div><dt>Training data</dt><dd>{datasetName(review.train.dataset_id)} <code>{review.train.version_id}</code></dd></div>
            <div><dt>Validation data</dt><dd>{review.validation ? <>{datasetName(review.validation.dataset_id)} <code>{review.validation.version_id}</code></> : 'None'}</dd></div>
          </dl>
          <h3 className="detail-subheading">Changed settings</h3>
          {review.changed.length ? (
            <ul className="changed-settings">
              {review.changed.map(item => <li key={item.name}>{item.label}: <strong>{item.value}</strong> <span className="muted">(recipe default {item.recipeDefault})</span></li>)}
            </ul>
          ) : <p className="detail-note">None. Every setting uses the recipe’s default.</p>}
          <TokenMaskVisualizer
            runClient={runClient}
            datasetId={review.train.dataset_id}
            versionId={review.train.version_id}
            recipeId={review.built.sft.recipe.recipe_id}
            maxSeqLength={review.built.sft.settings?.max_seq_length ?? recipe?.defaults.max_seq_length ?? 2048}
          />
          <div className="form-actions">
            <button className="button button-primary" disabled={busy || pending !== null} onClick={() => void start()}>{busy ? 'Starting…' : 'Start run'}</button>
            <button className="button button-secondary" disabled={busy} onClick={() => setReview(null)}>Change settings</button>
          </div>
        </section>
      ) : (
        <form className="panel detail-panel start-form" onSubmit={event => { event.preventDefault(); void startReview(); }} noValidate>
          {/* Nothing can change while the review loads, so the review always matches the form. */}
          <fieldset className="start-fields" disabled={busy}>
          <Labelled field="label" label="Name (optional)" problems={problems}>
            <input value={form.label} maxLength={200} onChange={event => update({ label: event.target.value })} />
          </Labelled>
          {!!loaded.options.workers?.length && (
            <label>
              Training worker
              <select value={form.workerId ?? ''} onChange={event => update({ workerId: event.target.value })}>
                {loaded.options.local_available === false
                  ? <option value="" disabled>Choose an SSH worker</option>
                  : <option value="">Local controller</option>}
                {loaded.options.workers.map(worker => <option key={worker.worker_id} value={worker.worker_id}>{worker.worker_id}</option>)}
              </select>
              <small>SSH runs wait for the operator to approve that exact attempt on the worker and controller. They never fall back to this computer.</small>
            </label>
          )}
          <DatasetChoice field="train" label="Training data" loaded={loaded} value={form.trainId} problems={problems}
            onChange={trainId => update({ trainId })} />
          <DatasetChoice field="validation" label="Validation data (optional)" loaded={loaded} value={form.validationId} problems={problems}
            optional onChange={validationId => update({ validationId })} />
          <TrainingControls recipes={loaded.options.recipes} form={form} problems={problems} advancedOpen={advancedOpen}
            onAdvancedToggle={setAdvancedOpen} update={update} choose={chosen => {
              edits.current += 1;
              setForm(current => chooseRecipe(current, chosen));
              setReview(null);
            }} />
          </fieldset>
          <div className="form-actions">
            <button className="button button-primary" type="submit" disabled={busy || !recipe || pending !== null}>{busy ? 'Loading…' : 'Review'}</button>
          </div>
        </form>
      )}
    </>
  );
}

/** The recipe, its training length, and the advanced settings. The start and experiment forms share them. */
export function TrainingControls({ recipes, form, problems, advancedOpen, onAdvancedToggle, update, choose }: {
  recipes: ModelRecipe[]; form: StartForm; problems: Partial<Record<Field, string>>; advancedOpen: boolean;
  onAdvancedToggle: (open: boolean) => void; update: (change: Partial<StartForm>) => void; choose: (recipe: ModelRecipe) => void;
}) {
  const recipe = recipes.find(item => item.recipe_id === form.recipeId);
  return (
    <>
      <Labelled field="recipe" label="Recipe" problems={problems}>
        <select value={form.recipeId} onChange={event => {
          const chosen = recipes.find(item => item.recipe_id === event.target.value);
          if (chosen) choose(chosen);
        }}>
          {!form.recipeId && <option value="">Choose a recipe</option>}
          {recipes.map(item => <option key={item.recipe_id} value={item.recipe_id}>{item.display_name}{item.recipe_id.startsWith("local-hf-") ? " · tested on this machine" : ""}</option>)}
        </select>
      </Labelled>
      {recipe && <RecipeDetails recipe={recipe} />}
      {recipe?.status === 'unverified' && (
        <label className="check-field">
          <input type="checkbox" checked={form.acknowledged} onChange={event => update({ acknowledged: event.target.checked })} />
          I understand this recipe hasn’t been verified, and the run might fail or train poorly.
        </label>
      )}
      {recipe && (
        <>
          <fieldset className="length-field">
            <legend>Training length</legend>
            <div className="length-inputs">
              <Labelled field="length" label="Length" problems={problems} hiddenLabel>
                <input inputMode="numeric" value={form.length.value} onChange={event => update({ length: { ...form.length, value: event.target.value } })} />
              </Labelled>
              <select aria-label="Unit" value={form.length.unit} onChange={event => update({ length: { ...form.length, unit: event.target.value as 'steps' | 'epochs' } })}>
                <option value="steps">steps</option>
                <option value="epochs">epochs</option>
              </select>
            </div>
            <small>Recipe default: {defaultLength(recipe).value} {defaultLength(recipe).unit}</small>
          </fieldset>
          <details className="advanced" open={advancedOpen} onToggle={event => onAdvancedToggle(event.currentTarget.open)}>
            <summary>Advanced settings</summary>
            <p className="detail-note">Leave a setting as it is to use the recipe’s default. Only changed settings are sent.</p>
            <div className="advanced-grid">
              {advancedSettings.filter(setting => offered(setting.name, recipe, form.validationId !== '')).map(setting => (
                <Labelled key={setting.name} field={setting.name} label={setting.label} problems={problems}
                  note={`Recipe default: ${defaultText(recipe, setting.name) || 'none'}. ${setting.help}`}>
                  {setting.kind === 'choice' ? (
                    <select value={form.settings[setting.name] ?? defaultText(recipe, setting.name)}
                      onChange={event => update({ settings: { ...form.settings, [setting.name]: event.target.value } })}>
                      {recipe.allowed_quantization.map(value => <option key={value} value={value}>{value}</option>)}
                    </select>
                  ) : setting.kind === 'onOff' ? (
                    <select value={form.settings[setting.name] ?? defaultText(recipe, setting.name)}
                      onChange={event => update({ settings: { ...form.settings, [setting.name]: event.target.value } })}>
                      <option value="true">On</option>
                      <option value="false">Off</option>
                    </select>
                  ) : (
                    <input inputMode={setting.kind === 'whole' ? 'numeric' : 'decimal'} placeholder={defaultText(recipe, setting.name)}
                      value={form.settings[setting.name] ?? defaultText(recipe, setting.name)}
                      onChange={event => update({ settings: { ...form.settings, [setting.name]: event.target.value } })} />
                  )}
                </Labelled>
              ))}
            </div>
          </details>
        </>
      )}
    </>
  );
}

/** One control with its label, note and problem. The control is connected to all three. */
export function Labelled<Name extends string = Field>({ field, label, problems, note, hiddenLabel, children }: {
  field: Name; label: string; problems: Partial<Record<Name, string>>; note?: ReactNode; hiddenLabel?: boolean;
  children: ReactElement<Record<string, unknown>>;
}) {
  const problem = problems[field];
  const id = `start-${field}`;
  const describedBy = [note && `${id}-note`, problem && `${id}-problem`].filter(Boolean).join(' ') || undefined;
  return (
    <div className={`field${problem ? ' field-invalid' : ''}`} data-field={field}>
      <label htmlFor={id} className={hiddenLabel ? 'visually-hidden' : undefined}>{label}</label>
      {isValidElement(children) && cloneElement(children, { id, 'aria-invalid': problem ? true : undefined, 'aria-describedby': describedBy })}
      {note && <small id={`${id}-note`} className="field-note">{note}</small>}
      {problem && <small id={`${id}-problem`} className="field-problem">{problem}</small>}
    </div>
  );
}

function DatasetChoice({ field, label, loaded, value, problems, optional, onChange }: {
  field: Field; label: string; loaded: Loaded; value: string; problems: Partial<Record<Field, string>>; optional?: boolean;
  onChange: (datasetId: string) => void;
}) {
  const chosen = loaded.datasets.find(item => item.dataset_id === value);
  const note = chosen ? (
    <>
      Latest version <code>{chosen.latest_version_id}</code> ·{' '}
      <a href={versionPath({ dataset_id: chosen.dataset_id, version_id: chosen.latest_version_id })} target="_blank" rel="noreferrer">Open it</a>
    </>
  ) : loaded.datasets.length ? 'The latest version of each dataset is used.' : 'There are no saved datasets yet. Import one first.';
  return (
    <Labelled field={field} label={label} problems={problems} note={note}>
      <select value={value} onChange={event => onChange(event.target.value)}>
        <option value="">{optional ? 'None' : 'Choose a dataset'}</option>
        {loaded.datasets.map(item => <option key={item.dataset_id} value={item.dataset_id}>{item.name}</option>)}
      </select>
    </Labelled>
  );
}

export function RecipeDetails({ recipe }: { recipe: ModelRecipe }) {
  return (
    <dl className="facts recipe-facts">
      <div><dt>Base model</dt><dd><code>{recipe.base_model.repo_id}</code> at <code className="hash">{recipe.base_model.revision}</code></dd></div>
      <div><dt>Status</dt><dd>{recipe.status === 'verified' ? 'Verified' : 'Not verified'}</dd></div>
      <div><dt>Longest sequence</dt><dd>{recipe.max_seq_length_limit.toLocaleString()} tokens</dd></div>
      <div><dt>Supports</dt><dd>{[recipe.supports_tools && 'tool calls', recipe.supports_system_role && 'system messages'].filter(Boolean).join(' and ') || 'Plain conversations only'}</dd></div>
    </dl>
  );
}
