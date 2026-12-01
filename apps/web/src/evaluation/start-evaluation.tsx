import { useEffect, useRef, useState } from 'react';
import type { DatasetListItem, DatasetManifest } from '../api/generated/dataset-import';
import type { Client as DatasetClient } from '../api/generated/dataset-import/client';
import { getTrainingOptions, submitRun } from '../api/generated/runs';
import type { EvalRequest, JobRun, ModelRecipe } from '../api/generated/runs';
import type { Client as RunClient } from '../api/generated/runs/client';
import { request } from '../runs/run-data';
import { runName, runPath, runsPath } from '../runs/run-ui';
import { newKey, outcome } from '../runs/start-run';
import {
  datasetVersions, datasetsForEvaluation, evaluationSubmission, hasAdapter, savedRuns, suiteReference,
} from './evaluation-data';

type Pending = NonNullable<ReturnType<typeof evaluationSubmission.read>>;
type Choices = { datasets: DatasetListItem[]; recipes: ModelRecipe[]; adapters: JobRun[] };
type Quantization = NonNullable<Extract<EvalRequest['target'], { kind: 'base' }>['quantization']>;

export function StartEvaluation({ client, runClient, adapter, route }: {
  client: DatasetClient; runClient: RunClient; adapter: string | null; route: string;
}) {
  const [choices, setChoices] = useState<Choices | null>(null);
  const [choiceError, setChoiceError] = useState(false);
  const [versionError, setVersionError] = useState(false);
  const [reload, setReload] = useState(0);
  const [datasetId, setDatasetId] = useState('');
  const [versions, setVersions] = useState<DatasetManifest[]>([]);
  const [versionId, setVersionId] = useState('');
  const [kind, setKind] = useState<'base' | 'adapter'>(adapter ? 'adapter' : 'base');
  const [adapterId, setAdapterId] = useState(adapter ?? '');
  const [recipeId, setRecipeId] = useState('');
  const [quantization, setQuantization] = useState<Quantization | ''>('');
  const [tokens, setTokens] = useState('256');
  const [label, setLabel] = useState('');
  const [pending, setPending] = useState(evaluationSubmission.read);
  const [busy, setBusy] = useState(false);
  const [feedback, setFeedback] = useState<{ text: string; issues?: string[] } | null>(null);
  const [storageWorks, setStorageWorks] = useState(true);
  const active = useRef(false);
  const inFlight = useRef(false);
  const notice = useRef<HTMLDivElement>(null);

  useEffect(() => {
    active.current = true;
    return () => { active.current = false; };
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    setChoiceError(false);
    void Promise.all([
      datasetsForEvaluation(client, signal),
      request(signal, 'Base model recipes could not be loaded.', signal => getTrainingOptions({ client: runClient, signal })),
      savedRuns(runClient, signal),
    ]).then(([datasets, options, runs]) => {
      if (signal.aborted) return;
      setChoices({ datasets, recipes: options.recipes, adapters: runs.filter(hasAdapter) });
      if (options.recipes.length === 1) setRecipeId(current => current || options.recipes[0].recipe_id);
    }).catch(() => { if (!signal.aborted) setChoiceError(true); });
    return () => controller.abort();
  }, [client, runClient, reload]);

  const dataset = choices?.datasets.find(item => item.dataset_id === datasetId);
  useEffect(() => {
    if (!dataset) return;
    const controller = new AbortController();
    const { signal } = controller;
    setVersionError(false);
    void datasetVersions(client, dataset, signal).then(saved => {
      if (signal.aborted) return;
      setVersions(saved);
      setVersionId(current => saved.some(version => version.version_id === current) ? current : saved[0]?.version_id ?? '');
    }).catch(() => { if (!signal.aborted) setVersionError(true); });
    return () => controller.abort();
  }, [client, dataset, reload]);

  useEffect(() => { if (feedback) notice.current?.focus(); }, [feedback]);
  const recipe = choices?.recipes.find(item => item.recipe_id === recipeId);
  const version = versions.find(item => item.dataset_id === datasetId && item.version_id === versionId);
  const savedAdapter = choices?.adapters.find(item => item.run_id === adapterId);
  const training = savedAdapter?.request?.kind === 'sft' ? savedAdapter.request.sft : null;
  const reusedSuite = version && [training?.train_dataset, training?.validation_dataset].some(ref =>
    ref?.dataset_id === version.dataset_id && ref?.version_id === version.version_id);
  const isCurrent = () => active.current && window.location.hash === route;

  async function send(saved: Pending, resent = false) {
    const result = outcome(await submitRun({
      client: runClient, body: saved.body, headers: { 'Idempotency-Key': saved.key }, signal: AbortSignal.timeout(15000),
    }));
    if (!isCurrent()) return;
    if (result.kind === 'started') {
      evaluationSubmission.forget(saved.key);
      window.location.hash = runPath(result.runId);
    } else if (result.kind === 'refused') {
      evaluationSubmission.forget(saved.key);
      setPending(null);
      // A refusal means this request never started a run, including the earlier send whose reply was lost.
      const text = resent ? `The earlier request was never confirmed, and no run was started with it. ${result.message}` : result.message;
      setFeedback({ text, issues: result.issues.map(issue => issue.message) });
    } else {
      setFeedback({ text: result.kind === 'conflict'
        ? `${result.message} Dismiss the saved request to start again.`
        : `${result.message} Send the saved request again to check.` });
    }
  }

  async function submit(saved?: Pending) {
    if (inFlight.current) return;
    inFlight.current = true;
    setBusy(true);
    setFeedback(null);
    try {
      if (saved) {
        await send(saved, true);
        return;
      }
      const limit = Number(tokens);
      const target: EvalRequest['target'] | null = kind === 'adapter'
        ? savedAdapter ? { kind, run_id: savedAdapter.run_id } : null
        : recipe ? {
          kind, recipe: { recipe_id: recipe.recipe_id, recipe_version: recipe.recipe_version },
          ...(quantization ? { quantization } : {}),
        } : null;
      if (!version || !target || reusedSuite || !Number.isInteger(limit) || limit < 1 || limit > 2048) {
        setFeedback({ text: 'Choose a saved held-out version, a model, and a reply limit from 1 to 2048 tokens.' });
        return;
      }
      const suite = await suiteReference(client, version, AbortSignal.timeout(15000));
      if (!isCurrent()) return;
      const body: EvalRequest = { kind: 'eval', suite, target, max_new_tokens: limit, output_label: label.trim() || null };
      const next = { key: newKey(), body };
      setPending(next);
      setStorageWorks(evaluationSubmission.remember(next));
      await send(next);
    } catch (error) {
      if (isCurrent()) setFeedback({ text: error instanceof Error ? error.message : 'The evaluation could not be started.' });
    } finally {
      inFlight.current = false;
      if (isCurrent()) setBusy(false);
    }
  }

  return (
    <>
      <a className="back-link" href={runsPath}>← Runs</a>
      <div className="page-heading"><div><h1>Start an evaluation</h1><p>Measure a base model or trained adapter on a saved held-out dataset.</p></div></div>
      <div className="start-messages" ref={notice} tabIndex={-1}>
        {pending && (
          <section className="notice pending-run">
            <p><strong>An evaluation request may already have been sent.</strong> Suite <code>{pending.body.suite.version_id}</code>.
              Sending it again uses the same key and can’t start a second run.</p>
            <div className="pending-actions">
              <button className="button button-primary" disabled={busy} onClick={() => void submit(pending)}>Send it again</button>
              <button className="button button-secondary" disabled={busy} onClick={() => {
                evaluationSubmission.forget(pending.key);
                setPending(null);
                setFeedback(null);
              }}>Dismiss it</button>
            </div>
            <small>If you dismiss it, check the run list first. The evaluation might have started.</small>
          </section>
        )}
        {!storageWorks && <p className="notice">This browser couldn’t keep the request for recovery after a reload.</p>}
        {feedback && <div className="error-banner" role="alert"><p>{feedback.text}</p>
          {!!feedback.issues?.length && <ul>{feedback.issues.map((issue, index) => <li key={index}>{issue}</li>)}</ul>}
        </div>}
      </div>
      {choiceError ? (
        <p className="panel inline-error" role="alert">The evaluation options couldn’t be loaded.
          <button className="button button-secondary" onClick={() => setReload(reload + 1)}>Retry</button>
        </p>
      ) : !choices ? <p className="list-status" role="status">Loading evaluation options…</p> : (
        <form className="panel detail-panel evaluation-form" onSubmit={event => { event.preventDefault(); void submit(); }}>
          <fieldset disabled={busy || pending !== null}>
            <legend>Suite and model</legend>
            <label>Dataset
              <select required value={datasetId} onChange={event => {
                setDatasetId(event.target.value);
                setVersionId('');
                setVersions([]);
              }}>
                <option value="">Choose a dataset</option>
                {choices.datasets.map(item => <option key={item.dataset_id} value={item.dataset_id}>{item.name} · {item.dataset_id.slice(0, 8)}</option>)}
              </select>
            </label>
            {dataset && <label>Saved version
              <select required value={versionId} disabled={!versions.length} onChange={event => setVersionId(event.target.value)}>
                {!versions.length && <option value="">Loading saved versions…</option>}
                {versions.map(item => (
                  <option key={item.version_id} value={item.version_id}>Version {item.version_number} · {item.version_id} · {item.validation.accepted_rows} rows</option>
                ))}
              </select>
            </label>}
            {dataset && versionError && <p role="alert">Saved versions couldn’t be loaded.
              <button type="button" className="text-button" onClick={() => setReload(reload + 1)}>Retry versions</button></p>}
            <label>Model to evaluate
              <select value={kind} onChange={event => setKind(event.target.value === 'adapter' ? 'adapter' : 'base')}>
                <option value="base">Base model</option><option value="adapter">Trained adapter</option>
              </select>
            </label>
            {kind === 'base' ? (
              <>
                <label>Base model recipe
                  <select required value={recipeId} onChange={event => { setRecipeId(event.target.value); setQuantization(''); }}>
                    <option value="">Choose a recipe</option>
                    {choices.recipes.map(item => <option key={item.recipe_id} value={item.recipe_id}>{item.display_name}</option>)}
                  </select>
                </label>
                {!choices.recipes.length && <p className="detail-note">This controller doesn’t list any base model recipes, because training isn’t available on it. Base evaluations use the training runtime’s recipes. You can still evaluate a saved adapter.</p>}
                {recipe && <>
                  <p className="detail-note"><code>{recipe.base_model.repo_id}</code> at <code className="hash">{recipe.base_model.revision}</code></p>
                  {recipe.allowed_quantization.length > 1 && <label>Quantization
                    <select value={quantization} onChange={event => setQuantization(event.target.value as Quantization | '')}>
                      <option value="">Recipe default ({recipe.defaults.quantization})</option>
                      {recipe.allowed_quantization.map(value => <option key={value} value={value}>{value}</option>)}
                    </select>
                  </label>}
                </>}
              </>
            ) : (
              <>
                <label>Training run
                  <select required value={savedAdapter?.run_id ?? ''} onChange={event => setAdapterId(event.target.value)}>
                    <option value="">Choose a saved adapter</option>
                    {choices.adapters.map(item => <option key={item.run_id} value={item.run_id}>{runName(item)} · {item.run_id.slice(0, 8)}</option>)}
                  </select>
                </label>
                {!choices.adapters.length && <p className="detail-note">Complete a training run to get a saved adapter.</p>}
                {adapterId && !savedAdapter && <p className="detail-note">The requested adapter is unavailable.</p>}
                {reusedSuite && <p className="error-banner" role="alert">Choose a version different from this adapter’s training and validation versions.</p>}
              </>
            )}
            <label>Maximum reply tokens <input type="number" min="1" max="2048" step="1" required value={tokens} onChange={event => setTokens(event.target.value)} /></label>
            <label>Run name <input value={label} onChange={event => setLabel(event.target.value)} placeholder="Optional" /></label>
            <button className="button button-primary" disabled={!version || (kind === 'base' ? !recipe : !savedAdapter || !!reusedSuite)}>
              {busy ? 'Submitting…' : 'Start evaluation'}
            </button>
          </fieldset>
        </form>
      )}
    </>
  );
}
