import { useState } from 'react';
import type { ReactNode } from 'react';
import type { JobRun, ResolvedSftConfig, RunAttempt, RuntimeFingerprint } from '../api/generated/runs';
import type { Client } from '../api/generated/runs/client';
import { evaluationPath } from '../evaluation/evaluation-data';
import { runPath } from './run-ui';
import { versionPath } from '../data/dataset-ui';
import { checkpointRows, checkStatus, fieldPath, fileSize, issues, memory, reasonName, settingRows, splitName } from './details';
import { formatValue } from './loss-chart';
import type { RunSnapshot } from './run-data';
import { Time } from './status';
import { PublicBenchmarks } from '../evaluation/public-benchmarks';
import { AdapterDownload } from './adapter-download';
import { DeploymentExports } from './deployment-exports';

const issuesPage = 50;

function Outdated({ snapshot, part }: { snapshot: RunSnapshot; part: keyof RunSnapshot['outdated'] }) {
  const problem = snapshot.outdated[part];
  return problem ? <p className="notice">{problem.message} This may be out of date.</p> : null;
}

function Facts({ items }: { items: [string, ReactNode][] }) {
  return (
    <dl className="facts">
      {items.map(([name, value]) => <div key={name}><dt>{name}</dt><dd>{value}</dd></div>)}
    </dl>
  );
}

const Hash = ({ value }: { value: string }) => <code className="hash">{value}</code>;

function DatasetLink({ dataset }: { dataset: ResolvedSftConfig['train_dataset'] }) {
  return <a href={versionPath(dataset)}><code>{dataset.version_id}</code></a>;
}

// ==================== Settings and checks ====================

/** `attempt` is undefined until the attempts load. Checks only need the attempt's ID and number. */
export function SettingsTab({ run, snapshot, attemptId, number, attempt }: {
  run: JobRun; snapshot: RunSnapshot; attemptId: string; number: number; attempt: RunAttempt | undefined;
}) {
  if (run.kind === 'cpu_test') {
    return (
      <section className="panel detail-panel" aria-labelledby="settings-heading">
        <h2 id="settings-heading">Settings</h2>
        <p className="detail-note">CPU test runs check the job system. They don’t train a model or run checks.</p>
        {run.request?.kind === 'cpu_test' && <Facts items={[['Steps', run.request.steps]]} />}
      </section>
    );
  }
  return (
    <>
      <Checks run={run} snapshot={snapshot} attemptId={attemptId} number={number} />
      {run.request?.kind === 'eval' ? (
        <section className="panel detail-panel">
          <h2>Requested evaluation settings</h2>
          <Facts items={[
            ['Suite', <DatasetLink dataset={run.request.suite} />],
            ['Target', run.request.target.kind === 'base'
              ? <>{run.request.target.recipe.recipe_id} · Version {run.request.target.recipe.recipe_version}</>
              : <a href={runPath(run.request.target.run_id, 'model')}>Saved adapter · <code>{run.request.target.run_id}</code></a>],
            ['Maximum reply tokens', run.request.max_new_tokens ?? 256],
          ]} />
        </section>
      ) : <Settings run={run} snapshot={snapshot} attempt={attempt} number={number} />}
    </>
  );
}

function Checks({ run, snapshot, attemptId, number }: { run: JobRun; snapshot: RunSnapshot; attemptId: string; number: number }) {
  const [shown, setShown] = useState(issuesPage);
  const check = checkStatus(run, snapshot.events, snapshot.reports, attemptId);
  let body: ReactNode;
  if (check.status === 'pending') body = <p className="detail-note">Checks haven’t finished for this attempt.</p>;
  else if (check.status === 'skipped') body = <p className="detail-note">This attempt ended before its checks finished.</p>;
  else if (check.status === 'unavailable') {
    body = (
      <p className="detail-note">
        The checks {check.passed ? 'passed' : 'found problems'}, but the full report hasn’t loaded.
        {snapshot.outdated.reports ? ` ${snapshot.outdated.reports.message} Trying again.` : ' Loading it…'}
      </p>
    );
  } else {
    const { worker, rows, other } = issues(check.report);
    body = (
      <>
        {snapshot.outdated.reports && <p className="notice">{snapshot.outdated.reports.message} These results may be out of date.</p>}
        <p className="detail-note">
          {check.status === 'passed' ? 'The checks passed.' : run.kind === 'eval' ? 'The checks found problems, so evaluation didn’t start.' : 'The checks found problems, so training didn’t start.'}
          {' '}Finished <Time at={check.report.created_at} />.
        </p>
        {worker.length > 0 && (
          <div className="issue-group">
            <h3>Worker</h3>
            <ul className="issue-list">{worker.map((issue, index) => <li key={index}>{issue.message}</li>)}</ul>
          </div>
        )}
        {other.length > 0 && (
          <div className="issue-group">
            <h3>Settings</h3>
            <ul className="issue-list">
              {other.map((issue, index) => (
                <li key={index}>{issue.message}{fieldPath(issue.field_path) && <> <code>{fieldPath(issue.field_path)}</code></>}</li>
              ))}
            </ul>
          </div>
        )}
        {rows.length > 0 && (
          <div className="issue-group">
            <h3>Dataset rows <small>{rows.length}</small></h3>
            <div className="table-scroll">
              <table>
                <thead><tr><th scope="col">Split</th><th scope="col">Row</th><th scope="col">Reason</th><th scope="col">Details</th></tr></thead>
                <tbody>
                  {rows.slice(0, shown).map((issue, index) => (
                    <tr key={index}>
                      <td>{splitName(issue.row!.split)}</td>
                      <td><code>{issue.row!.row_id}</code></td>
                      <td>{reasonName(issue.row!.reason)}</td>
                      <td>{issue.message}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {rows.length > shown && (
              <button className="button button-secondary load-more" onClick={() => setShown(shown + issuesPage)}>Show more rows</button>
            )}
          </div>
        )}
      </>
    );
  }
  return (
    <section className="panel detail-panel" aria-labelledby="checks-heading">
      <h2 id="checks-heading">Checks <small>Attempt {number}</small></h2>
      {body}
    </section>
  );
}

function Settings({ run, snapshot, attempt, number }: { run: JobRun; snapshot: RunSnapshot; attempt: RunAttempt | undefined; number: number }) {
  const rows = settingRows(run, attempt);
  const config = attempt?.resolved_config;
  return (
    <section className="panel detail-panel" aria-labelledby="settings-heading">
      <h2 id="settings-heading">Settings <small>Attempt {number}</small></h2>
      <Outdated snapshot={snapshot} part="attempts" />
      {rows === null ? (
        <p className="detail-note">This version of ModelForge can’t read this run’s request.</p>
      ) : (
        <>
          {!config && <p className="detail-note">These are the requested settings. The values used appear once the checks pass.</p>}
          <div className="table-scroll">
            <table className="settings-table">
              <thead>
                <tr><th scope="col">Setting</th><th scope="col">Requested</th>{config && <><th scope="col">Used</th><th scope="col">Source</th></>}</tr>
              </thead>
              <tbody>
                {rows.map(row => (
                  <tr key={row.field}>
                    <th scope="row">{row.name}</th>
                    <td>{row.requested}</td>
                    {config && <><td>{row.resolved}</td><td>{row.source}</td></>}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
      {config && <Config config={config} runtime={attempt.runtime} />}
    </section>
  );
}

function Config({ config, runtime }: { config: ResolvedSftConfig; runtime: RuntimeFingerprint | null }) {
  const { recipe } = config;
  return (
    <>
      <h3 className="detail-subheading">Recipe and data</h3>
      <Facts items={[
        ['Recipe', <>{recipe.display_name} <span className="muted">({recipe.recipe_id}, version {recipe.recipe_version}{recipe.status === 'unverified' ? ', not verified' : ''})</span></>],
        ['Base model', <><code>{recipe.base_model.repo_id}</code> at <Hash value={recipe.base_model.revision} /></>],
        ['Precision', config.precision ?? '—'],
        ['Effective batch size', config.effective_batch_size],
        ['Training data', <DatasetLink dataset={config.train_dataset} />],
        ['Validation data', config.validation_dataset ? <DatasetLink dataset={config.validation_dataset} /> : 'None'],
        ['Settings fingerprint', <Hash value={config.config_sha256} />],
      ]} />
      {runtime && <Runtime runtime={runtime} />}
    </>
  );
}

function Runtime({ runtime }: { runtime: RuntimeFingerprint }) {
  const packages = Object.entries(runtime.packages).sort(([a], [b]) => a.localeCompare(b));
  return (
    <>
      <h3 className="detail-subheading">Runtime</h3>
      <Facts items={[
        ['Runtime', <code>{runtime.runtime_id}</code>],
        ['GPU', runtime.gpu_name ? `${runtime.gpu_name}${runtime.gpu_memory_mib ? `, ${memory(runtime.gpu_memory_mib)}` : ''}` : '—'],
        ['Driver', runtime.driver_version ?? '—'],
        ['CUDA', runtime.cuda_version ?? '—'],
      ]} />
      {packages.length > 0 && (
        <details className="packages">
          <summary>Packages ({packages.length})</summary>
          <dl className="facts">{packages.map(([name, version]) => <div key={name}><dt>{name}</dt><dd><code>{version}</code></dd></div>)}</dl>
        </details>
      )}
    </>
  );
}

// ==================== Checkpoints ====================

export function CheckpointsTab({ run, snapshot }: { run: JobRun; snapshot: RunSnapshot }) {
  const rows = checkpointRows(snapshot.checkpoints, snapshot.attempts);
  return (
    <section className="panel detail-panel" aria-labelledby="checkpoints-heading">
      <h2 id="checkpoints-heading">Checkpoints</h2>
      <Outdated snapshot={snapshot} part="checkpoints" />
      {run.kind === 'cpu_test' ? <p className="detail-note">CPU test runs don’t save checkpoints.</p>
        : !rows.length ? <p className="detail-note">{snapshot.outdated.checkpoints ? ''
          : snapshot.checkpointsLoaded ? 'No checkpoints have been saved yet.' : 'Loading checkpoints…'}</p>
        : (
          <>
            <p className="detail-note">Older checkpoints are removed to save space. Their history stays here.</p>
            <ol className="checkpoints">
              {rows.map(({ checkpoint, attempt, startedFrom }) => (
                <li key={checkpoint.checkpoint_id}>
                  <div>
                    <strong>Step {checkpoint.global_step}</strong>
                    <small>{attempt === null ? 'Unknown attempt' : `Attempt ${attempt}`} · Saved <Time at={checkpoint.created_at} /></small>
                    {startedFrom.length > 0 && <small>Attempt {startedFrom.join(', ')} started here</small>}
                  </div>
                  <span className={`run-badge tone-${checkpoint.available ? 'good' : 'neutral'}`}>
                    {checkpoint.available ? 'Available' : 'Files removed'}
                  </span>
                </li>
              ))}
            </ol>
          </>
        )}
    </section>
  );
}

// ==================== Model ====================

export function ModelTab({ client, run, snapshot }: { client: Client; run: JobRun; snapshot: RunSnapshot }) {
  const { artifact } = snapshot;
  const numbers = new Map(snapshot.attempts.map(attempt => [attempt.attempt_id, attempt.number]));
  let body: ReactNode;
  if (!artifact) {
    const waiting = run.artifact ? 'Loading the details…'
      : run.state === 'succeeded' ? 'No result was saved for this run.'
      : ['failed', 'cancelled'].includes(run.state) ? 'This run didn’t produce a model.'
      : run.state === 'interrupted' ? 'This run hasn’t produced a model. It can be retried.'
      : run.kind === 'sft' ? 'The model is saved after training and verification finish.' : 'The result is saved when the test finishes.';
    body = <p className="detail-note">{snapshot.outdated.artifact ? '' : waiting}</p>;
  } else if (artifact.kind === 'cpu_test') {
    body = (
      <>
        <p className="detail-note">This is a CPU test result, not a trained model. It shows that the job system works.</p>
        <Facts items={[
          ['Attempt', numbers.get(artifact.attempt_id) ?? <code>{artifact.attempt_id}</code>],
          ['Steps', artifact.steps],
          ['Result checksum', <Hash value={artifact.result_sha256} />],
        ]} />
      </>
    );
  } else {
    const { metrics, verification, resolved_config: config } = artifact;
    body = (
      <>
        <p className="detail-note">
          A LoRA adapter for <code>{config.recipe.base_model.repo_id}</code>.
        </p>
        <Facts items={[
          ['Attempt', numbers.get(artifact.attempt_id) ?? <code>{artifact.attempt_id}</code>],
          ['Saved', <Time at={artifact.created_at} />],
          ['Base model', <><code>{config.recipe.base_model.repo_id}</code> at <Hash value={config.recipe.base_model.revision} /></>],
          ['Training data', <DatasetLink dataset={config.train_dataset} />],
          ['Validation data', config.validation_dataset ? <DatasetLink dataset={config.validation_dataset} /> : 'None'],
          ['Steps', metrics.global_steps],
          ['Final training loss', formatValue(metrics.final_train_loss)],
          ['Final evaluation loss', metrics.final_eval_loss === null || metrics.final_eval_loss === undefined ? '—' : formatValue(metrics.final_eval_loss)],
          ['Trained tokens', metrics.supervised_tokens.toLocaleString()],
          ['Peak GPU memory', metrics.peak_vram_mib ? memory(metrics.peak_vram_mib) : '—'],
          ['Settings fingerprint', <Hash value={config.config_sha256} />],
          ['Runtime', <code>{artifact.runtime.runtime_id}</code>],
        ]} />
        {run.state === 'succeeded' && (
          <div className="model-actions">
            <a className="button button-primary" href={evaluationPath(run.run_id)}>Evaluate this adapter</a>
            <AdapterDownload key={run.artifact?.sha256} client={client} runId={run.run_id} />
          </div>
        )}
        {run.state === 'succeeded' && run.kind === 'sft' && run.artifact && <PublicBenchmarks key={run.run_id} runId={run.run_id} />}
        {run.state === 'succeeded' && run.artifact && <DeploymentExports key={run.artifact?.sha256} client={client} runId={run.run_id} />}
        <h3 className="detail-subheading">Reload check</h3>
        <p className="detail-note">
          Passed <Time at={verification.verified_at} />. The saved files loaded cleanly and generated text. This shows the
          files work, not how good the model is.
        </p>
        <h3 className="detail-subheading">Files</h3>
        <div className="table-scroll">
          <table>
            <thead><tr><th scope="col">File</th><th scope="col">Size</th><th scope="col">SHA-256</th></tr></thead>
            <tbody>
              {artifact.files.map(file => (
                <tr key={file.path}>
                  <td><code>{file.path}</code></td>
                  <td title={`${file.artifact.size_bytes.toLocaleString()} bytes`}>{fileSize(file.artifact.size_bytes)}</td>
                  <td><Hash value={file.artifact.sha256} /></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </>
    );
  }
  return (
    <section className="panel detail-panel" aria-labelledby="model-heading">
      <h2 id="model-heading">{run.kind === 'sft' ? 'Model' : 'Result'}</h2>
      <Outdated snapshot={snapshot} part="artifact" />
      {body}
    </section>
  );
}
