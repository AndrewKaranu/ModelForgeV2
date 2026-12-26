import { useEffect, useRef, useState } from 'react';
import type { DatasetListItem, DatasetManifest } from '../api/generated/dataset-import';
import type { Client as DatasetClient } from '../api/generated/dataset-import/client';
import { createExperiment, getExperiment, getTrainingOptions, reviseExperiment } from '../api/generated/runs';
import type { ConfigIssue, DatasetVersionRef, ExperimentInputs, ExperimentView, TrainingOptions } from '../api/generated/runs';
import type { Client as RunClient } from '../api/generated/runs/client';
import { versionPath } from '../data/dataset-ui';
import { datasetVersions, datasetsForEvaluation, suiteReference } from '../evaluation/evaluation-data';
import { problemFrom, request } from '../runs/run-data';
import { advancedSettings, chooseRecipe, newKey, withDatasets } from '../runs/start-run';
import type { Built, StartForm } from '../runs/start-run';
import { Labelled, TrainingControls } from '../runs/start-run-page';
import { TokenMaskVisualizer } from '../runs/token-mask-visualizer';
import {
  buildExperiment, emptyExperiment, emptyPick, experimentFieldFor, experimentPath, experimentSubmission, experimentsPath,
  formFrom, maxSuites, modeName, modes, sendOutcome,
} from './experiment-data';
import type { ExperimentField, ExperimentForm, PendingExperiment, VersionPick } from './experiment-data';

type Loaded = { options: TrainingOptions; datasets: DatasetListItem[] };
type Versions = Record<string, DatasetManifest[] | 'failed'>;
type Review = { inputs: ExperimentInputs; changed: Built['changed'] };
type Message = { tone: 'error' | 'notice'; text: string; issues?: string[] };
type Problems = Partial<Record<ExperimentField, string>>;

/** `route` is the hash this form was opened at. A reply is acted on only while that exact page is still open. */
export function StartExperiment({ client, runClient, revise, route }: { client: DatasetClient; runClient: RunClient; revise: string | null; route: string }) {
  const [loaded, setLoaded] = useState<Loaded | null>(null);
  const [source, setSource] = useState<ExperimentView | null>(null);
  const [loadError, setLoadError] = useState('');
  const [reload, setReload] = useState(0);
  const [versions, setVersions] = useState<Versions>({});
  const [form, setForm] = useState<ExperimentForm>(emptyExperiment);
  const [problems, setProblems] = useState<Problems>({});
  const [review, setReview] = useState<Review | null>(null);
  const [message, setMessage] = useState<Message | null>(null);
  const [busy, setBusy] = useState(false);
  const [pending, setPending] = useState<PendingExperiment | null>(() => experimentSubmission.read());
  const [storageWorks, setStorageWorks] = useState(true);
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const sending = useRef(false);
  const summary = useRef<HTMLDivElement>(null);
  const reviewHeading = useRef<HTMLHeadingElement>(null);
  const reviewButton = useRef<HTMLButtonElement>(null);
  /** Set when the user leaves the review on purpose, so focus goes back to the Review button. */
  const returning = useRef(false);
  const active = useRef(true);
  const edits = useRef(0);

  useEffect(() => {
    active.current = true;
    return () => { active.current = false; };
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    setLoadError('');
    void Promise.all([
      request(signal, 'The training options could not be loaded.', signal => getTrainingOptions({ client: runClient, signal })),
      datasetsForEvaluation(client, signal),
      revise ? request(signal, 'The experiment to revise could not be loaded.',
        signal => getExperiment({ client: runClient, signal, path: { revision_id: revise } })) : Promise.resolve(null),
    ]).then(([options, datasets, view]) => {
      if (signal.aborted) return;
      setLoaded({ options, datasets });
      setSource(view);
      if (view) {
        setForm(formFrom(view.inputs, options.recipes.find(item => item.recipe_id === view.inputs.training.recipe.recipe_id)));
      } else if (options.recipes.length === 1) {
        setForm(current => (current.training.recipeId ? current : { ...current, training: chooseRecipe(current.training, options.recipes[0]) }));
      }
    }, error => {
      if (!signal.aborted) setLoadError(problemFrom(error, 'The form could not be loaded.').message);
    });
    return () => controller.abort();
  }, [client, runClient, revise, reload]);

  // Each chosen dataset's saved versions, newest first.
  const chosen = [form.training.trainId, form.training.validationId, ...form.suites.map(suite => suite.datasetId)];
  const missing = loaded ? [...new Set(chosen.filter(id => id && versions[id] === undefined))] : [];
  const missingKey = missing.join(',');
  useEffect(() => {
    if (!loaded || !missingKey) return;
    const controller = new AbortController();
    for (const id of missingKey.split(',')) {
      const item = loaded.datasets.find(dataset => dataset.dataset_id === id);
      if (!item) continue;
      datasetVersions(client, item, controller.signal).then(
        saved => { if (!controller.signal.aborted) setVersions(current => ({ ...current, [id]: saved })); },
        () => { if (!controller.signal.aborted) setVersions(current => ({ ...current, [id]: 'failed' })); },
      );
    }
    return () => controller.abort();
  }, [client, loaded, missingKey]);

  useEffect(() => {
    if (message) summary.current?.focus();
  }, [message]);

  // The review replaces the form, so focus moves to it. Leaving it on purpose puts focus back on the Review button.
  useEffect(() => {
    if (review) reviewHeading.current?.focus();
    else if (returning.current) {
      returning.current = false;
      reviewButton.current?.focus();
    }
  }, [review]);

  const recipe = loaded?.options.recipes.find(item => item.recipe_id === form.training.recipeId);
  const showProblems = (found: Problems) => {
    setProblems(found);
    if (advancedSettings.some(setting => found[setting.name])) setAdvancedOpen(true);
  };
  const change = (next: (current: ExperimentForm) => ExperimentForm) => {
    edits.current += 1;
    setForm(next);
    setReview(null);
  };
  const updateTraining = (part: Partial<StartForm>) => change(current => ({ ...current, training: { ...current.training, ...part } }));
  const isCurrent = () => active.current && window.location.hash === route;

  async function send(saved: PendingExperiment, recovering: boolean) {
    if (sending.current) return;
    sending.current = true;
    setBusy(true);
    setMessage(null);
    try {
      const headers = { 'Idempotency-Key': saved.key };
      const signal = AbortSignal.timeout(30000);
      const result = saved.body.kind === 'create'
        ? await createExperiment({ client: runClient, body: saved.body.inputs, headers, signal })
        : await reviseExperiment({ client: runClient, body: saved.body.inputs, headers, signal, path: { revision_id: saved.body.revisionId } });
      const answer = sendOutcome(result);
      if (!isCurrent()) return;
      if (answer.kind === 'created') {
        experimentSubmission.forget(saved.key);
        window.location.hash = experimentPath(answer.revisionId);
        return;
      }
      if (answer.kind === 'refused') {
        experimentSubmission.forget(saved.key);
        setPending(null);
        setReview(null);
        const text = recovering ? `The earlier request was never confirmed, and nothing was created with it. ${answer.message}` : answer.message;
        showIssues(answer.issues, answer.total, text);
        return;
      }
      setMessage(answer.kind === 'conflict'
        ? { tone: 'error', text: `${answer.message} Nothing was created with this request. Dismiss it to start again with a new request.` }
        : { tone: 'notice', text: `${answer.message} Send it again to check. It uses the same key, so it can’t create a second experiment.` });
    } finally {
      sending.current = false;
      setBusy(false);
    }
  }

  function showIssues(issues: ConfigIssue[], total: number, text: string) {
    const placed: Problems = {};
    const general: string[] = [];
    for (const issue of issues) {
      const field = experimentFieldFor(issue);
      if (field && !placed[field]) placed[field] = issue.message;
      else general.push(issue.message);
    }
    showProblems(placed);
    setMessage({ tone: 'error', text: total > issues.length ? `${text} ${total} problems were found, and ${issues.length} are shown.` : text, issues: general });
  }

  async function startReview() {
    if (!recipe || !loaded) return;
    const built = buildExperiment(form, recipe);
    const found: Problems = built.problems;
    showProblems(found);
    if (!built.request || Object.keys(found).length) {
      setMessage({ tone: 'error', text: 'Fix the highlighted fields first.' });
      return;
    }
    setBusy(true);
    setMessage(null);
    const version = edits.current;
    try {
      const signal = AbortSignal.timeout(15000);
      // The server works out each version's reference, including its checksum, and it must match the version shown.
      const ref = (pick: VersionPick): Promise<DatasetVersionRef> => {
        const saved = versions[pick.datasetId];
        const manifest = saved === 'failed' ? undefined : saved?.find(item => item.version_id === pick.versionId);
        if (!manifest) throw new Error('A chosen version is no longer listed. Reload the page.');
        return suiteReference(client, manifest, signal);
      };
      const train = await ref({ datasetId: form.training.trainId, versionId: form.trainVersion });
      const validation = form.training.validationId ? await ref({ datasetId: form.training.validationId, versionId: form.validationVersion }) : null;
      const suites = [];
      for (const suite of form.suites) suites.push(await ref(suite));
      const inputs: ExperimentInputs = {
        schema_version: 1, mode: form.mode, training: withDatasets(built.request, train, validation).sft, suites,
        max_new_tokens: Number(form.tokens.trim()),
      };
      if (version === edits.current) setReview({ inputs, changed: built.changed });
    } catch (error) {
      setMessage({ tone: 'error', text: problemFrom(error, error instanceof Error ? error.message : 'A dataset version could not be loaded.').message });
    } finally {
      setBusy(false);
    }
  }

  async function start() {
    if (!review || pending || sending.current) return;
    const body = revise ? { kind: 'revise' as const, revisionId: revise, inputs: review.inputs } : { kind: 'create' as const, inputs: review.inputs };
    const saved: PendingExperiment = { key: newKey(), body };
    // Saved before sending, and read back to be sure, so a lost reply or a reload can always send it
    // again with the same key. If it can't be saved, nothing is sent: a request that can't be repeated
    // could create an experiment the user never sees.
    const persisted = experimentSubmission.remember(saved) && experimentSubmission.read()?.key === saved.key;
    setStorageWorks(persisted);
    if (!persisted) {
      setMessage({ tone: 'error', text: 'This browser couldn’t save the request, so it wasn’t sent. Allow site storage for this page, or open it in a window that isn’t private, then try again.' });
      return;
    }
    setPending(saved);
    await send(saved, false);
  }

  function dismiss() {
    if (pending) experimentSubmission.forget(pending.key);
    setPending(null);
    setMessage(null);
  }

  const title = revise ? 'Revise an experiment' : 'Start an experiment';
  const heading = (
    <div className="page-heading">
      <div>
        <h1>{title}</h1>
        <p>{revise
          ? 'Change the inputs and start the next revision. The earlier revision keeps its runs.'
          : 'Evaluate the base model on held-out suites, train an adapter, and evaluate it on the same suites.'}</p>
      </div>
    </div>
  );
  const back = <a className="back-link" href={revise ? experimentPath(revise) : experimentsPath}>← {revise ? 'Experiment' : 'Experiments'}</a>;
  const messages = (
    <div ref={summary} tabIndex={-1} className="start-messages">
      {pending && (
        <section className="notice pending-run" role="status">
          <p>
            <strong>{pending.body.kind === 'revise' ? 'A revision request' : 'An experiment request'} may already have been sent</strong>,
            {' '}training on <code>{pending.body.inputs.training.train_dataset.version_id}</code> with {pending.body.inputs.suites.length}
            {' '}{pending.body.inputs.suites.length === 1 ? 'suite' : 'suites'}. Send it again to check whether it was created.
            It uses the same key, so it can’t create a second one.
          </p>
          <div className="pending-actions">
            <button className="button button-primary" disabled={busy} onClick={() => void send(pending, true)}>Send it again</button>
            <button className="button button-secondary" disabled={busy} onClick={dismiss}>Dismiss it</button>
          </div>
          <small>If you dismiss it, check the experiment list before starting another. It might have been created.</small>
        </section>
      )}
      {!storageWorks && <p className="notice">This browser couldn’t save the request. Requests are only sent once they’re saved, so they can be sent again after a reload.</p>}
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
        <section className="panel empty-state">
          <h2>Training isn’t available</h2>
          <p>This controller can’t start an experiment. It needs the GPU training runtime, which runs on Linux or in WSL2. Existing experiments can still be viewed.</p>
          <a className="button button-secondary" href={experimentsPath}>View experiments</a>
        </section>
      </>
    );
  }
  if (source && !source.actions.some(action => action.kind === 'revise')) {
    return (
      <>
        {back}{heading}{messages}
        <section className="panel empty-state">
          <h2>This revision can’t be revised now</h2>
          <p>{source.superseded ? 'A newer revision already replaces it.' : 'Revise is offered only after a run fails and every other run has stopped.'}</p>
          <a className="button button-secondary" href={experimentPath(source.revision_id)}>Open the experiment</a>
        </section>
      </>
    );
  }

  const datasetName = (id: string) => loaded.datasets.find(item => item.dataset_id === id)?.name ?? id;
  const refText = (ref: DatasetVersionRef) => <>{datasetName(ref.dataset_id)} <code>{ref.version_id}</code></>;
  const choice = (field: ExperimentField, label: string, pick: VersionPick, onChange: (pick: VersionPick) => void, optional = false) => (
    <VersionChoice field={field} label={label} datasets={loaded.datasets} versions={versions} pick={pick} problems={problems}
      optional={optional} onChange={onChange} onRetry={id => setVersions(({ [id]: _, ...rest }) => rest)} />
  );

  return (
    <>
      {back}{heading}{messages}
      {source && (
        <p className="notice">Revising revision {source.number}. Its runs are kept, and it can’t be driven after the new revision starts.</p>
      )}
      {review ? (
        <section className="panel detail-panel start-review" aria-labelledby="review-heading">
          <h2 id="review-heading" ref={reviewHeading} tabIndex={-1}>Check the experiment</h2>
          <p className="detail-note">Starting it saves these inputs as a fixed revision. The controller then queues what the mode allows, even if this page is closed.</p>
          <dl className="facts">
            <div><dt>Mode</dt><dd>{modeName(review.inputs.mode)}</dd></div>
            <div><dt>Name</dt><dd>{review.inputs.training.output_label ?? 'Training run'}</dd></div>
            <div><dt>Recipe</dt><dd>{recipe?.display_name} <code>{review.inputs.training.recipe.recipe_id}</code>, version {review.inputs.training.recipe.recipe_version}</dd></div>
            <div><dt>Training data</dt><dd>{refText(review.inputs.training.train_dataset)}</dd></div>
            <div><dt>Validation data</dt><dd>{review.inputs.training.validation_dataset ? refText(review.inputs.training.validation_dataset) : 'None'}</dd></div>
            <div><dt>Test suites</dt><dd><ol className="experiment-suite-list">{review.inputs.suites.map(suite => <li key={suite.version_id}>{refText(suite)}</li>)}</ol></dd></div>
            <div><dt>Reply limit</dt><dd>{review.inputs.max_new_tokens} tokens</dd></div>
          </dl>
          <h3 className="detail-subheading">Changed training settings</h3>
          {review.changed.length ? (
            <ul className="changed-settings">
              {review.changed.map(item => <li key={item.name}>{item.label}: <strong>{item.value}</strong> <span className="muted">(recipe default {item.recipeDefault})</span></li>)}
            </ul>
          ) : <p className="detail-note">None. Every setting uses the recipe’s default.</p>}
          <TokenMaskVisualizer
            runClient={runClient}
            datasetId={review.inputs.training.train_dataset.dataset_id}
            versionId={review.inputs.training.train_dataset.version_id}
            recipeId={review.inputs.training.recipe.recipe_id}
            maxSeqLength={review.inputs.training.settings?.max_seq_length ?? recipe?.defaults.max_seq_length ?? 2048}
          />
          <div className="form-actions">
            <button className="button button-primary" disabled={busy || pending !== null} onClick={() => void start()}>
              {busy ? 'Starting…' : revise ? 'Start revision' : 'Start experiment'}
            </button>
            <button className="button button-secondary" disabled={busy} onClick={() => { returning.current = true; setReview(null); }}>Change inputs</button>
          </div>
        </section>
      ) : (
        <form className="panel detail-panel start-form" onSubmit={event => { event.preventDefault(); void startReview(); }} noValidate>
          <fieldset className="start-fields" disabled={busy}>
            <fieldset className="experiment-modes" aria-describedby={problems.mode ? 'start-mode-problem' : undefined}>
              <legend>Mode</legend>
              {modes.map(item => (
                <label key={item.mode} className="experiment-mode">
                  <input type="radio" name="experiment-mode" value={item.mode} checked={form.mode === item.mode}
                    onChange={() => change(current => ({ ...current, mode: item.mode }))} />
                  <span><strong>{item.label}</strong><small>{item.help}</small></span>
                </label>
              ))}
              {problems.mode && <small id="start-mode-problem" className="field-problem">{problems.mode}</small>}
            </fieldset>
            <Labelled field="label" label="Name (optional)" problems={problems}>
              <input value={form.training.label} maxLength={200} onChange={event => updateTraining({ label: event.target.value })} />
            </Labelled>
            {choice('train', 'Training data', { datasetId: form.training.trainId, versionId: form.trainVersion },
              pick => change(current => ({ ...current, training: { ...current.training, trainId: pick.datasetId }, trainVersion: pick.versionId })))}
            {choice('validation', 'Validation data (optional)', { datasetId: form.training.validationId, versionId: form.validationVersion },
              pick => change(current => ({ ...current, training: { ...current.training, validationId: pick.datasetId }, validationVersion: pick.versionId })), true)}
            <fieldset className="experiment-suites" aria-describedby="start-suites-note">
              <legend>Test suites</legend>
              <small id="start-suites-note" className="field-note">
                From 1 to {maxSuites} held-out versions. Each is evaluated on the base model and again on the adapter.
              </small>
              {problems.suites && <small className="field-problem">{problems.suites}</small>}
              {form.suites.map((suite, index) => (
                <div key={index} className="experiment-suite">
                  {choice(`suite-${index}`, `Suite ${index + 1}`, suite,
                    pick => change(current => ({ ...current, suites: current.suites.map((item, at) => (at === index ? pick : item)) })))}
                  {form.suites.length > 1 && (
                    <button type="button" className="button button-secondary" aria-label={`Remove suite ${index + 1}`}
                      onClick={() => change(current => ({ ...current, suites: current.suites.filter((_, at) => at !== index) }))}>Remove</button>
                  )}
                </div>
              ))}
              {form.suites.length < maxSuites && (
                <button type="button" className="button button-secondary"
                  onClick={() => change(current => ({ ...current, suites: [...current.suites, emptyPick] }))}>Add a suite</button>
              )}
            </fieldset>
            <Labelled field="tokens" label="Reply limit (tokens)" problems={problems} note="From 1 to 2048. The same limit is used for the base model and the adapter.">
              <input inputMode="numeric" value={form.tokens} onChange={event => change(current => ({ ...current, tokens: event.target.value }))} />
            </Labelled>
            <TrainingControls recipes={loaded.options.recipes} form={form.training} problems={problems} advancedOpen={advancedOpen}
              onAdvancedToggle={setAdvancedOpen} update={updateTraining}
              choose={chosenRecipe => change(current => ({ ...current, training: chooseRecipe(current.training, chosenRecipe) }))} />
          </fieldset>
          <div className="form-actions">
            <button ref={reviewButton} className="button button-primary" type="submit" disabled={busy || !recipe || pending !== null}>{busy ? 'Loading…' : 'Review'}</button>
          </div>
        </form>
      )}
    </>
  );
}

/** A dataset and one of its saved versions. Choosing a dataset picks its latest version. */
function VersionChoice({ field, label, datasets, versions, pick, problems, optional, onChange, onRetry }: {
  field: ExperimentField; label: string; datasets: DatasetListItem[]; versions: Versions; pick: VersionPick;
  problems: Problems; optional?: boolean; onChange: (pick: VersionPick) => void; onRetry: (datasetId: string) => void;
}) {
  const id = `start-${field}`;
  const problem = problems[field];
  const saved = pick.datasetId ? versions[pick.datasetId] : undefined;
  const describedBy = [`${id}-note`, problem && `${id}-problem`].filter(Boolean).join(' ');
  return (
    <div className={`field version-choice${problem ? ' field-invalid' : ''}`} data-field={field}>
      <label htmlFor={id}>{label}</label>
      <div className="version-inputs">
        <select id={id} value={pick.datasetId} aria-invalid={problem ? true : undefined} aria-describedby={describedBy}
          onChange={event => {
            const item = datasets.find(dataset => dataset.dataset_id === event.target.value);
            onChange({ datasetId: item?.dataset_id ?? '', versionId: item?.latest_version_id ?? '' });
          }}>
          <option value="">{optional ? 'None' : 'Choose a dataset'}</option>
          {datasets.map(item => <option key={item.dataset_id} value={item.dataset_id}>{item.name}</option>)}
        </select>
        {pick.datasetId && (
          <select aria-label={`${label} version`} value={pick.versionId} disabled={!Array.isArray(saved)}
            onChange={event => onChange({ ...pick, versionId: event.target.value })}>
            {!Array.isArray(saved) && <option value={pick.versionId}>{pick.versionId || 'Loading versions…'}</option>}
            {Array.isArray(saved) && saved.map((version, index) => (
              <option key={version.version_id} value={version.version_id}>
                Version {version.version_number}{index === 0 ? ' (latest)' : ''} · {version.shards.reduce((rows, shard) => rows + shard.row_count, 0)} rows
              </option>
            ))}
          </select>
        )}
      </div>
      <small id={`${id}-note`} className="field-note">
        {saved === 'failed' ? <>Versions couldn’t be loaded. <button type="button" className="text-button" onClick={() => onRetry(pick.datasetId)}>Retry</button></>
          : pick.datasetId && pick.versionId ? <>Version <code>{pick.versionId}</code> · <a href={versionPath({ dataset_id: pick.datasetId, version_id: pick.versionId })} target="_blank" rel="noreferrer">Open it</a></>
          : datasets.length ? 'Choose a saved dataset version.' : 'There are no saved datasets yet. Import one first.'}
      </small>
      {problem && <small id={`${id}-problem`} className="field-problem">{problem}</small>}
    </div>
  );
}
