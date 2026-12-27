import { PairedResultsTable } from './paired-results-table';
import { useEffect, useState } from 'react';
import type { Client as DatasetClient } from '../api/generated/dataset-import/client';
import type { ComparableEval, CompareEvaluationsResponse, EvalReport } from '../api/generated/runs';
import type { Client as RunClient } from '../api/generated/runs/client';
import { runPath, runsPath } from '../runs/run-ui';
import { AdvancedMetricsPanel } from './advanced-metrics-panel';
import { blindReviewPath, comparison, kindNames, loadReport } from './evaluation-data';
import { CaseDiff } from './case-diff';
import { CaseInput, CaseInputStatus, CaseOutput, useSuiteRows } from './results';
import { FailureSynthesisPanel } from './failure-synthesis-panel';
import { RubricJudgePanel } from './rubric-judge-panel';

type ComparisonProps = { client: DatasetClient; runClient: RunClient; base: string; tuned: string };

export function ComparisonPage({ client, runClient, base, tuned }: ComparisonProps) {
  const [answer, setAnswer] = useState<CompareEvaluationsResponse | null>(null);
  const [failed, setFailed] = useState(false);
  const [reload, setReload] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    setFailed(false);
    void comparison(runClient, base, tuned, signal).then(value => {
      if (!signal.aborted) setAnswer(value);
    }).catch(() => { if (!signal.aborted) setFailed(true); });
    return () => controller.abort();
  }, [runClient, base, tuned, reload]);

  return (
    <>
      <a className="back-link" href={runsPath}>← Runs</a>
      <div className="page-heading"><div><h1>Compare evaluations</h1><p>See which evaluation cases changed after training.</p></div></div>
      <section className="panel detail-panel evaluation-panel">
        <div className="evaluation-run-links">
          <a href={runPath(base, 'results')}>Base results · <code title={base}>{base.slice(0, 8)}</code></a>
          <a href={runPath(tuned, 'results')}>Tuned results · <code title={tuned}>{tuned.slice(0, 8)}</code></a>
        </div>
        <div role="status" className="visually-hidden">
          {answer?.comparable && !!answer.tuned_overlap &&
            'Training or validation overlap detected. Scores may be inflated.'}
        </div>
        {failed ? <p role="alert">The comparison couldn’t be loaded.
          {' '}<button className="text-button" onClick={() => setReload(reload + 1)}>Retry comparison</button></p>
          : !answer ? <p role="status">Checking compatibility…</p>
          : !answer.comparable ? (
            <div className="notice">
              <h2>These evaluations can’t be compared</h2>
              <ul>{answer.reasons.map(reason => <li key={reason}>{reason}</li>)}</ul>
            </div>
          ) : (
            <>
              <h2>Compatible evaluations</h2>
              <p><a className="button button-secondary" href={blindReviewPath(base, tuned)}>Start blind review</a></p>
              <p className="detail-note">Start blind review before exposing the labeled case outputs below.
                Skip any case where you already know which model wrote an answer.</p>
              <PairedResultsTable comparison={answer} caption="Paired evaluation results" />
            </>
          )}
      </section>
      {answer?.comparable && <AdvancedMetricsPanel runClient={runClient} baseRunId={base} tunedRunId={tuned} />}
      {answer?.comparable && <RubricJudgePanel runClient={runClient} baseRunId={base} tunedRunId={tuned} />}
      {answer?.comparable && (
        <FailureSynthesisPanel runClient={runClient} baseRunId={base} tunedRunId={tuned} changes={answer.rows} />
      )}
      {answer?.comparable && <CaseChanges client={client} runClient={runClient} base={base} tuned={tuned} changes={answer.rows} />}
    </>
  );
}

const pageSize = 50;

function CaseChanges({ client, runClient, base, tuned, changes }: ComparisonProps & { changes: ComparableEval['rows'] }) {
  const [pages, setPages] = useState({ fixed: 0, regressed: 0, not_paired: 0 });
  const [opened, setOpened] = useState<string | null>(null);
  const [reports, setReports] = useState<{ base: EvalReport; tuned: EvalReport } | null>(null);
  const [failed, setFailed] = useState(false);
  const [reload, setReload] = useState(0);
  const shouldLoad = opened !== null && reports === null;
  const input = useSuiteRows(client, opened ? reports?.base ?? null : null);

  useEffect(() => {
    if (!shouldLoad) return;
    const controller = new AbortController();
    const { signal } = controller;
    setFailed(false);
    void Promise.all([loadReport(runClient, base, signal), loadReport(runClient, tuned, signal)]).then(([baseReport, tunedReport]) => {
      if (signal.aborted) return;
      if (baseReport.model.kind !== 'base' || tunedReport.model.kind !== 'adapter'
        || baseReport.protocol_sha256 !== tunedReport.protocol_sha256) throw new Error('Reports changed');
      setReports({ base: baseReport, tuned: tunedReport });
    }).catch(() => { if (!signal.aborted) setFailed(true); });
    return () => controller.abort();
  }, [runClient, base, tuned, shouldLoad, reload]);

  const row = opened ? input.rows?.get(opened) : undefined;
  const baseResult = reports?.base.results.find(result => result.row_id === opened);
  const tunedResult = reports?.tuned.results.find(result => result.row_id === opened);

  return (
    <section className="panel detail-panel evaluation-panel">
      <h2>Changed cases</h2>
      {(['fixed', 'regressed', 'not_paired'] as const).map(change => {
        const group = changes.filter(row => row.change === change);
        if (change === 'not_paired' && !group.length) return null;
        const label = change === 'fixed' ? 'Improved' : change === 'regressed' ? 'Regressed' : 'Not scored by both models';
        const start = pages[change] * pageSize;
        const end = Math.min(group.length, start + pageSize);
        function goTo(page: number) {
          if (page < 0 || page * pageSize >= group.length) return;
          setOpened(null);
          setPages(previous => ({ ...previous, [change]: page }));
        }
        return (
          <section key={change} className="evaluation-changes">
            <h3>{label} ({group.length})</h3>
            {group.length > pageSize && (
              <nav aria-label={`${label} cases`}>
                <button type="button" className="text-button" aria-disabled={!start}
                  onClick={() => goTo(pages[change] - 1)}>Previous</button>
                <span role="status"> {start + 1}–{end} of {group.length} </span>
                <button type="button" className="text-button" aria-disabled={end === group.length}
                  onClick={() => goTo(pages[change] + 1)}>Next</button>
              </nav>
            )}
            {!group.length && <p className="detail-note">No cases in this group.</p>}
            <ul className="evaluation-cases">
              {group.slice(start, end).map(item => (
                <li key={item.row_id}>
                  <button type="button" className="evaluation-case-toggle" aria-expanded={opened === item.row_id}
                    onClick={() => setOpened(opened === item.row_id ? null : item.row_id)}>
                    <span>{kindNames[item.kind]} <code>{item.row_id}</code></span>
                  </button>
                  {opened === item.row_id && (
                    <div className="evaluation-case-detail">
                      {failed ? <p role="alert">The case outputs couldn’t be loaded.
                        {' '}<button className="text-button" onClick={() => setReload(reload + 1)}>Retry outputs</button></p>
                        : !reports ? <p role="status">Loading case outputs…</p>
                        : !baseResult || !tunedResult ? <p role="alert">This case is missing from one of the saved reports.</p>
                        : (
                          <>
                            {row ? <CaseInput row={row} /> : <CaseInputStatus failed={input.failed} retry={input.retry} />}
                            <CaseDiff row={row} baseResult={baseResult} tunedResult={tunedResult} />
                            <div className="evaluation-output-pair">
                              <CaseOutput result={baseResult} heading="Base output" />
                              <CaseOutput result={tunedResult} heading="Tuned output" />
                            </div>
                          </>
                        )}
                    </div>
                  )}
                </li>
              ))}
            </ul>
          </section>
        );
      })}
    </section>
  );
}
