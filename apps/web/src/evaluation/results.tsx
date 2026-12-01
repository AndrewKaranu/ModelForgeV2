import { useEffect, useState } from 'react';
import type { ConversationRow } from '../api/generated/dataset-import';
import type { Client as DatasetClient } from '../api/generated/dataset-import/client';
import type { EvalCaseResult, EvalCounts, EvalReport, JobRun } from '../api/generated/runs';
import type { Client as RunClient } from '../api/generated/runs/client';
import { Conversation } from '../data/row-preview';
import { versionPath } from '../data/dataset-ui';
import { runName, runPath } from '../runs/run-ui';
import { caseStatus, comparePath, compatibleBaselines, kindNames, loadReport, suiteRows } from './evaluation-data';

const statuses = { correct: 'Correct', incorrect: 'Incorrect', unparsed: 'Unparsed', truncated: 'Truncated', failed: 'Failed' };
const reportKinds = ['json', 'tool_call', 'text'] as const;
const pageSize = 50;
type SuiteRows = Awaited<ReturnType<typeof suiteRows>>;

export function useSuiteRows(client: DatasetClient, report: EvalReport | null) {
  const [loaded, setLoaded] = useState<{ report: EvalReport; rows: SuiteRows } | null>(null);
  const [failed, setFailed] = useState<EvalReport | null>(null);
  const [reload, setReload] = useState(0);

  const loadedReport = loaded?.report;
  useEffect(() => {
    if (!report || loadedReport === report) return;
    const controller = new AbortController();
    const { signal } = controller;
    setFailed(null);
    void suiteRows(client, report, signal).then(rows => {
      if (!signal.aborted) setLoaded({ report, rows });
    }).catch(() => { if (!signal.aborted) setFailed(report); });
    return () => controller.abort();
  }, [client, report, loadedReport, reload]);

  return {
    rows: loaded?.report === report ? loaded?.rows : undefined,
    failed: report !== null && failed === report, retry: () => setReload(current => current + 1),
  };
}

export function CaseStatus({ result }: { result: EvalCaseResult }) {
  const status = caseStatus(result);
  return <span className={`run-badge tone-${status === 'correct' ? 'good' : status === 'failed' ? 'warning' : 'neutral'}`}>{statuses[status]}</span>;
}

export function CaseInput({ row }: { row: ConversationRow }) {
  return (
    <>
      <h4>Prompt messages</h4>
      <Conversation row={{ ...row, messages: row.messages.slice(0, -1) }} />
      <h4>Expected answer</h4>
      <Conversation row={{ ...row, messages: row.messages.slice(-1), tools: [] }} />
    </>
  );
}

export function CaseOutput({ result, heading = 'Model output' }: { result: EvalCaseResult; heading?: string }) {
  return (
    <section className="evaluation-output">
      <h4>{heading} <CaseStatus result={result} /></h4>
      {result.finish === 'error'
        ? <p>Generation failed{result.error_code ? <> (<code>{result.error_code}</code>)</> : ''}.</p>
        : (
          <>
            {result.output ? <pre>{result.output}</pre> : <p>No text was produced.</p>}
            <p className="detail-note">{result.output_tokens} output tokens · {result.prompt_tokens} prompt tokens</p>
            {result.finish === 'length' && <p>The response reached the token limit.</p>}
            {result.parse === 'unparsed' && <p>The scorer couldn’t parse the response into the expected format.</p>}
            {result.parse !== 'unparsed' && result.finish !== 'length' && (
              <p>{result.correct ? 'Matched the expected answer.' : 'Didn’t match the expected answer.'}</p>
            )}
            {!!result.fields?.length && <ul>{result.fields.map(field => (
              <li key={field.field}><code>{field.field}</code> · {field.correct ? 'Matched' : 'Mismatch'}</li>
            ))}</ul>}
          </>
        )}
    </section>
  );
}

function Counts({ report }: { report: EvalReport }) {
  const groups: [string, EvalCounts][] = [
    [kindNames.overall, report.metrics.overall], [kindNames.json, report.metrics.json_cases],
    [kindNames.tool_call, report.metrics.tool_call], [kindNames.text, report.metrics.text],
  ];
  return (
    <div className="table-scroll">
      <table>
        <thead><tr>
          <th scope="col">Case type</th><th scope="col">Correct / total</th><th scope="col">Incorrect</th>
          <th scope="col">Unparsed</th><th scope="col">Truncated</th><th scope="col">Failed</th>
        </tr></thead>
        <tbody>{groups.map(([name, counts]) => (
          <tr key={name}><th scope="row">{name}</th><td>{counts.correct} / {counts.total}</td>
            <td>{counts.incorrect}</td><td>{counts.unparsed}</td><td>{counts.truncated}</td><td>{counts.failed}</td></tr>
        ))}</tbody>
      </table>
    </div>
  );
}

export function ProtocolDetails({ report }: { report: EvalReport }) {
  const { protocol, model, runtime } = report;
  return (
    <details className="packages">
      <summary>Model and evaluation protocol</summary>
      <dl className="facts">
        <div><dt>Target</dt><dd>{model.kind === 'base' ? 'Base model' : <a href={runPath(model.run_id, 'model')}>Saved adapter · <code>{model.run_id}</code></a>}</dd></div>
        <div><dt>Base model</dt><dd><code>{protocol.base_model.repo_id}</code> at <code className="hash">{protocol.base_model.revision}</code></dd></div>
        <div><dt>Suite</dt><dd><a href={versionPath(protocol.suite)}><code>{protocol.suite.version_id}</code></a></dd></div>
        <div><dt>Recipe</dt><dd><code>{protocol.recipe.recipe_id}</code> · Version {protocol.recipe.recipe_version}</dd></div>
        <div><dt>Inference</dt><dd>{protocol.decoding ?? 'greedy'} · Batch {protocol.batch_size ?? 1} · {protocol.quantization === 'none' ? 'Unquantized' : protocol.quantization} · {protocol.precision}</dd></div>
        <div><dt>Token limits</dt><dd>{protocol.max_seq_length} sequence · {protocol.max_new_tokens} reply</dd></div>
        <div><dt>Tokenizer revision</dt><dd><code className="hash">{protocol.tokenizer_revision}</code></dd></div>
        <div><dt>Chat template</dt><dd><code className="hash">{protocol.chat_template_sha256}</code>
          <pre>{JSON.stringify(protocol.chat_template_kwargs, null, 2)}</pre></dd></div>
        <div><dt>Scorer</dt><dd>Version {protocol.scorer_version ?? 1}</dd></div>
        <div><dt>Runtime</dt><dd><code>{runtime.runtime_id}</code>{runtime.gpu_name && ` · ${runtime.gpu_name}`}</dd></div>
        <div><dt>Protocol checksum</dt><dd><code className="hash">{report.protocol_sha256}</code></dd></div>
        {report.overlap !== null && <div><dt>Overlap with training or validation</dt><dd>{report.overlap} cases</dd></div>}
      </dl>
    </details>
  );
}

function BaselinePicker({ client, report }: { client: RunClient; report: EvalReport }) {
  const [runs, setRuns] = useState<JobRun[] | null>(null);
  const [failed, setFailed] = useState(false);
  const [reload, setReload] = useState(0);
  const [base, setBase] = useState('');
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    setFailed(false);
    void compatibleBaselines(client, report, signal).then(list => {
      if (!signal.aborted) setRuns(list);
    }).catch(() => { if (!signal.aborted) setFailed(true); });
    return () => controller.abort();
  }, [client, report, reload]);

  if (failed) return <p role="alert">Baselines couldn’t be loaded. <button className="text-button" onClick={() => setReload(reload + 1)}>Retry baselines</button></p>;
  if (!runs) return <p role="status">Checking saved baseline evaluations…</p>;
  if (!runs.length) return <p className="detail-note">No compatible baseline. Evaluate the base model on this suite with the same settings.</p>;
  return (
    <div className="evaluation-baseline">
      <label>Compatible baseline
        <select value={base} onChange={event => setBase(event.target.value)}>
          <option value="">Choose a baseline</option>
          {runs.map(run => <option key={run.run_id} value={run.run_id}>{runName(run)} · {run.run_id.slice(0, 8)}</option>)}
        </select>
      </label>
      {base && <a className="button button-primary" href={comparePath(base, report.run_id)}>Open comparison</a>}
    </div>
  );
}

function Report({ client, runClient, report }: { client: DatasetClient; runClient: RunClient; report: EvalReport }) {
  const [type, setType] = useState('all');
  const [filter, setFilter] = useState('all');
  const [limit, setLimit] = useState(pageSize);
  const [opened, setOpened] = useState<string | null>(null);
  const [pickBaseline, setPickBaseline] = useState(false);
  // The input rows are loaded only after the user opens a case.
  const input = useSuiteRows(client, opened ? report : null);
  const cases = report.results.filter(row => {
    if (type !== 'all' && row.kind !== type) return false;
    // Each outcome matches the badge on its case, so every case appears under exactly one outcome.
    return filter === 'all' || caseStatus(row) === filter;
  });
  return (
    <>
      <section className="panel detail-panel evaluation-panel">
        <h2>Results</h2>
        <p className="detail-note">These scores describe this suite. In the counts, Incorrect includes unparsed and truncated cases, and failed cases remain in the total. Each case’s badge and the Outcome filter show its specific outcome.</p>
        <Counts report={report} />
        <ProtocolDetails report={report} />
        {report.model.kind === 'adapter' && (
          <div className="evaluation-compare-action">
            {!pickBaseline ? <button className="button button-secondary" onClick={() => setPickBaseline(true)}>Compare with a baseline</button>
              : <BaselinePicker client={runClient} report={report} />}
          </div>
        )}
      </section>
      <section className="panel detail-panel evaluation-panel">
        <h2>Cases</h2>
        <div className="evaluation-filters">
          <label>Case type <select value={type} onChange={event => { setType(event.target.value); setLimit(pageSize); setOpened(null); }}>
            <option value="all">All case types</option>
            {reportKinds.map(kind => <option key={kind} value={kind}>{kindNames[kind]}</option>)}
          </select></label>
          <label>Outcome <select value={filter} onChange={event => { setFilter(event.target.value); setLimit(pageSize); setOpened(null); }}>
            <option value="all">All outcomes</option>
            {Object.entries(statuses).map(([value, name]) => <option key={value} value={value}>{name}</option>)}
          </select></label>
        </div>
        {!cases.length ? <p className="detail-note">No cases match these filters.</p> : (
          <ul className="evaluation-cases">
            {cases.slice(0, limit).map(result => {
              const open = opened === result.row_id;
              const row = input.rows?.get(result.row_id);
              return <li key={result.row_id}>
                <button type="button" className="evaluation-case-toggle" aria-expanded={open}
                  onClick={() => setOpened(open ? null : result.row_id)}>
                  <span>{kindNames[result.kind]} <code>{result.row_id}</code></span><CaseStatus result={result} />
                </button>
                {open && <div className="evaluation-case-detail">
                  {row ? <CaseInput row={row} /> : <CaseInputStatus failed={input.failed} retry={input.retry} />}
                  <CaseOutput result={result} />
                </div>}
              </li>;
            })}
          </ul>
        )}
        {cases.length > limit && <button className="button button-secondary load-more" onClick={() => setLimit(limit + pageSize)}>Show more cases</button>}
      </section>
    </>
  );
}

export function CaseInputStatus({ failed, retry }: { failed: boolean; retry: () => void }) {
  return failed ? <p role="alert">The pinned suite rows couldn’t be loaded. <button className="text-button" onClick={retry}>Retry rows</button></p>
    : <p role="status">Loading the pinned suite rows…</p>;
}

export function ResultsTab({ client, runClient, run }: {
  client: DatasetClient; runClient: RunClient; run: JobRun;
}) {
  if (run.state === 'succeeded' && run.artifact) {
    return <SavedReport key={run.artifact.sha256} client={client} runClient={runClient} runId={run.run_id} attemptId={run.attempt_id} />;
  }
  const waiting = run.state === 'failed' || run.state === 'cancelled' || run.state === 'interrupted'
    ? 'This attempt didn’t save an evaluation report.' : 'The report is saved after all cases have been evaluated.';
  return <section className="panel detail-panel"><h2>Results</h2><p className="detail-note" role="status">{waiting}</p></section>;
}

function SavedReport({ client, runClient, runId, attemptId }: {
  client: DatasetClient; runClient: RunClient; runId: string; attemptId: string;
}) {
  const [report, setReport] = useState<EvalReport | null>(null);
  const [failed, setFailed] = useState(false);
  const [reload, setReload] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    setFailed(false);
    void loadReport(runClient, runId, signal).then(result => {
      if (signal.aborted) return;
      if (result.attempt_id !== attemptId) throw new Error('The report belongs to a different attempt.');
      setReport(result);
    }).catch(() => { if (!signal.aborted) setFailed(true); });
    return () => controller.abort();
  }, [runClient, runId, attemptId, reload]);

  if (report) return <Report client={client} runClient={runClient} report={report} />;
  return <section className="panel detail-panel"><h2>Results</h2>
    {failed ? <p role="alert">The evaluation report couldn’t be loaded.
      {' '}<button className="text-button" onClick={() => setReload(reload + 1)}>Retry report</button></p>
      : <p className="detail-note" role="status">Loading the evaluation report…</p>}
  </section>;
}
