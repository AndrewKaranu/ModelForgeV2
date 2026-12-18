import { getDatasetVersion, getDatasetVersionRef, listDatasetVersionRows, listDatasets } from '../api/generated/dataset-import';
import type { DatasetListItem, DatasetManifest } from '../api/generated/dataset-import';
import type { Client as DatasetClient } from '../api/generated/dataset-import/client';
import { compareEvaluations, getRunArtifact, listRuns } from '../api/generated/runs';
import type { DatasetVersionRef, EvalCaseResult, EvalReport, EvalRequest, JobRun } from '../api/generated/runs';
import type { Client as RunClient } from '../api/generated/runs/client';
import { loadAll, request } from '../runs/run-data';
import { savedSubmission } from '../runs/start-run';

export const evaluatePath = '#/evaluate';
export const evaluationPath = (adapter: string) => `${evaluatePath}?${new URLSearchParams({ adapter })}`;
export const comparePath = (base: string, tuned: string) => `#/evaluations/compare/${encodeURIComponent(base)}/${encodeURIComponent(tuned)}`;

export const blindReviewPath = (base: string, tuned: string) => `#/evaluations/blind/${encodeURIComponent(base)}/${encodeURIComponent(tuned)}`;

export type EvaluationRoute = { page: 'start'; adapter: string | null }
  | { page: 'compare' | 'blind'; base: string; tuned: string } | { page: 'not-found' };

export function parseEvaluationRoute(hash: string): EvaluationRoute | null {
  if (hash === evaluatePath || hash.startsWith(`${evaluatePath}?`)) {
    return { page: 'start', adapter: new URLSearchParams(hash.slice(evaluatePath.length + 1)).get('adapter') };
  }
  if (hash !== '#/evaluations' && !hash.startsWith('#/evaluations/')) return null;
  const parts = hash.split('/');
  if (parts.length !== 5 || (parts[2] !== 'compare' && parts[2] !== 'blind')) return { page: 'not-found' };
  try {
    const [base, tuned] = parts.slice(3).map(decodeURIComponent);
    if ([base, tuned].some(id => !id || id === '.' || id === '..')) return { page: 'not-found' };
    return { page: parts[2], base, tuned };
  } catch {
    return { page: 'not-found' };
  }
}

export const evaluationSubmission = savedSubmission('modelforge.pending-evaluation.v1', (body): body is EvalRequest => {
  const saved = body as EvalRequest | null | undefined;
  return saved?.kind === 'eval' && typeof saved.suite?.dataset_id === 'string'
    && typeof saved.suite?.version_id === 'string' && typeof saved.suite?.manifest?.sha256 === 'string'
    && (saved.target?.kind === 'base' ? typeof saved.target.recipe?.recipe_id === 'string'
      : saved.target?.kind === 'adapter' && typeof saved.target.run_id === 'string');
});

export const kindNames = { overall: 'Overall', json: 'JSON extraction', tool_call: 'Tool calls', text: 'Text answers' };
export const caseStatus = (result: EvalCaseResult) => result.finish === 'error' ? 'failed'
  : result.finish === 'length' ? 'truncated' : result.parse === 'unparsed' ? 'unparsed'
  : result.correct ? 'correct' : 'incorrect';

export async function datasetsForEvaluation(client: DatasetClient, signal: AbortSignal) {
  return loadAll(async offset => {
    const page = await request(signal, 'Datasets could not be loaded.', signal => listDatasets({ client, signal, query: { offset } }));
    return { items: page.datasets, next_offset: page.next_offset };
  }, item => item.dataset_id);
}

export async function datasetVersions(client: DatasetClient, dataset: DatasetListItem, signal: AbortSignal) {
  const found = new Map<string, DatasetManifest>();
  let version: string | null | undefined = dataset.latest_version_id;
  while (version) {
    if (found.has(version)) throw new Error('The dataset version history is inconsistent.');
    const path = { dataset_id: dataset.dataset_id, version_id: version };
    const manifest: DatasetManifest = await request(signal, 'Dataset versions could not be loaded.',
      signal => getDatasetVersion({ client, signal, path }));
    if (manifest.dataset_id !== path.dataset_id || manifest.version_id !== path.version_id) {
      throw new Error('The dataset version history is inconsistent.');
    }
    found.set(version, manifest);
    version = manifest.parent_version_id;
  }
  return [...found.values()];
}

export async function suiteReference(client: DatasetClient, dataset: DatasetVersionRef | DatasetManifest, signal: AbortSignal) {
  const { dataset_id, version_id } = dataset;
  const ref = await request(signal, 'The saved suite version could not be loaded.',
    signal => getDatasetVersionRef({ client, signal, path: { dataset_id, version_id } }));
  if (ref.dataset_id !== dataset_id || ref.version_id !== version_id
    || ('manifest' in dataset && (ref.manifest.sha256 !== dataset.manifest.sha256
      || ref.manifest.size_bytes !== dataset.manifest.size_bytes))) throw new Error('The saved suite version no longer matches.');
  return ref;
}

export async function suiteRows(client: DatasetClient, report: EvalReport, signal: AbortSignal) {
  const { dataset_id, version_id } = await suiteReference(client, report.protocol.suite, signal);
  const rows = await loadAll(async offset => {
    const page = await request(signal, 'The saved suite rows could not be loaded.',
      signal => listDatasetVersionRows({ client, signal, path: { dataset_id, version_id }, query: { offset } }));
    return { items: page.rows, next_offset: page.next_offset };
  }, row => row.row_id);
  const keys = new Set(rows.map(row => row.row_id));
  if (keys.size !== report.results.length || report.results.some(result => !keys.has(result.row_id))) {
    throw new Error('The saved suite rows do not match this report.');
  }
  return new Map(rows.map(row => [row.row_id, row]));
}

export async function savedRuns(client: RunClient, signal: AbortSignal) {
  return loadAll(async offset => {
    const page = await request(signal, 'Saved runs could not be loaded.', signal => listRuns({ client, signal, query: { offset } }));
    return { items: page.runs, next_offset: page.next_offset };
  }, run => run.run_id);
}

export const hasAdapter = (run: JobRun) => run.kind === 'sft' && run.state === 'succeeded' && run.artifact !== null;

export async function loadReport(client: RunClient, id: string, signal: AbortSignal) {
  const report = await request(signal, 'The evaluation report could not be loaded.',
    signal => getRunArtifact({ client, signal, path: { run_id: id } }));
  if (report.kind !== 'eval_report' || report.run_id !== id) throw new Error('The evaluation report does not match this run.');
  return report;
}

export function comparison(client: RunClient, base: string, tuned: string, signal: AbortSignal) {
  return request(signal, 'The comparison could not be loaded.',
    signal => compareEvaluations({ client, signal, query: { base, tuned } }));
}

export async function compatibleBaselines(client: RunClient, tuned: EvalReport, signal: AbortSignal) {
  const suite = tuned.protocol.suite;
  const matches = (await savedRuns(client, signal)).filter(run => {
    const form = run.request;
    return run.kind === 'eval' && run.state === 'succeeded' && run.artifact && form?.kind === 'eval'
      && form.target.kind === 'base' && form.suite.manifest.sha256 === suite.manifest.sha256
      && form.target.recipe.recipe_id === tuned.protocol.recipe.recipe_id
      && form.target.recipe.recipe_version === tuned.protocol.recipe.recipe_version
      && (form.max_new_tokens ?? 256) === tuned.protocol.max_new_tokens;
  });
  const compatible = [];
  for (const run of matches) {
    if ((await comparison(client, run.run_id, tuned.run_id, signal)).comparable) compatible.push(run);
  }
  return compatible;
}
