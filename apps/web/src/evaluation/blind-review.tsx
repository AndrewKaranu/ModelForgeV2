import { useEffect, useRef, useState } from 'react';
import type { ConversationRow } from '../api/generated/dataset-import';
import type { Client as DatasetClient } from '../api/generated/dataset-import/client';
import { listBlindVotes, saveBlindVote as persistBlindVote } from '../api/generated/runs';
import type { EvalCaseResult, EvalReport } from '../api/generated/runs';
import type { Client as RunClient } from '../api/generated/runs/client';
import { Conversation } from '../data/row-preview';
import { runPath } from '../runs/run-ui';
import {
  blindPairs, exposeBallot, preference, readBlindVote, submitBlindVote, voteKey,
} from './blind-review-data';
import type { BlindPair, BlindVote, Preference } from './blind-review-data';
import { comparePath, comparison, loadReport } from './evaluation-data';
import { CaseInputStatus, useSuiteRows } from './results';

type Reports = { base: EvalReport; tuned: EvalReport; pairs: BlindPair[] };

export function BlindReview({ client, runClient, base, tuned }: {
  client: DatasetClient; runClient: RunClient; base: string; tuned: string;
}) {
  const [reports, setReports] = useState<Reports | null>(null);
  const [error, setError] = useState('');
  const [retry, setRetry] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    async function open() {
      const match = await comparison(runClient, base, tuned, signal);
      if (!match.comparable) throw new Error('Blind review needs two compatible evaluation reports.');
      const [before, after] = await Promise.all([loadReport(runClient, base, signal), loadReport(runClient, tuned, signal)]);
      return { base: before, tuned: after, pairs: blindPairs(before, after) };
    }
    open().then(found => { if (!signal.aborted) setReports(found); })
      .catch(failure => { if (!signal.aborted) setError(failure instanceof Error ? failure.message : 'The review could not be loaded.'); });
    return () => controller.abort();
  }, [runClient, base, tuned, retry]);

  return (
    <>
      <a className="back-link" href={comparePath(base, tuned)}>← Scored comparison</a>
      <div className="page-heading">
        <div><h1>Blind review</h1><p>Choose the response you prefer before seeing which model produced it.</p></div>
      </div>
      {error ? <p className="panel inline-error" role="alert">{error}
        {' '}<button className="text-button" onClick={() => { setError(''); setRetry(current => current + 1); }}>Retry review</button>
      </p> : !reports ? <p role="status">Loading the saved evaluations…</p>
        : <ReviewCases client={client} runClient={runClient} reports={reports} />}
    </>
  );
}

function ReviewCases({ client, runClient, reports }: { client: DatasetClient; runClient: RunClient; reports: Reports }) {
  const input = useSuiteRows(client, reports.base);
  const [index, setIndex] = useState(0);
  const [votes, setVotes] = useState(() => new Map(reports.pairs.flatMap(pair => {
    const saved = readBlindVote(voteKey(reports.base, reports.tuned, pair));
    return saved ? [[pair.id, saved] as const] : [];
  })));
  useEffect(() => {
    const controller = new AbortController();
    void listBlindVotes({
      client: runClient,
      signal: controller.signal,
      query: { base_run_id: reports.base.run_id, tuned_run_id: reports.tuned.run_id },
    }).then(res => {
      if (controller.signal.aborted || !res.data?.votes?.length) return;
      setVotes(current => {
        const next = new Map(current);
        for (const item of res.data!.votes) {
          if (!next.has(item.row_id)) {
            next.set(item.row_id, { choice: item.choice, aIsBase: item.a_is_base });
          }
        }
        return next;
      });
    }, () => {});
    return () => controller.abort();
  }, [runClient, reports.base.run_id, reports.tuned.run_id]);
  useEffect(() => {
    const keys = new Map(reports.pairs.map(pair => [voteKey(reports.base, reports.tuned, pair), pair.id]));
    function sync(event: StorageEvent) {
      if (!event.key) return;
      const id = keys.get(event.key);
      if (id === undefined) return;
      const saved = readBlindVote(event.key);
      if (saved) setVotes(current => new Map(current).set(id, saved));
    }
    window.addEventListener('storage', sync);
    return () => window.removeEventListener('storage', sync);
  }, [reports]);
  const heading = useRef<HTMLHeadingElement>(null);
  const moved = useRef(false);
  const pair = reports.pairs[index];
  const row = pair ? input.rows?.get(pair.id) : undefined;
  const count = reports.pairs.length;
  const excluded = reports.base.results.length - count;
  const tally = { base: 0, tuned: 0, tie: 0, neither: 0 };
  for (const vote of votes.values()) tally[preference(vote)] += 1;
  useEffect(() => { if (moved.current) heading.current?.focus(); }, [index]);
  async function record(id: string, key: string, choice: BlindVote) {
    const result = await submitBlindVote(key, choice);
    setVotes(current => new Map(current).set(id, result.vote));
    void persistBlindVote({
      client: runClient,
      body: {
        base_run_id: reports.base.run_id,
        tuned_run_id: reports.tuned.run_id,
        protocol_sha256: reports.base.protocol_sha256,
        row_id: id,
        a_is_base: result.vote.aIsBase,
        choice: result.vote.choice,
      },
    }).catch(() => {});
    return result;
  }
  function move(next: number) {
    moved.current = true;
    setIndex(next);
  }

  return (
    <section className="panel detail-panel evaluation-panel" aria-labelledby="blind-case">
      <h2 id="blind-case" tabIndex={-1} ref={heading}>{pair ? `Case ${index + 1} of ${count}` : 'No pairs to review'}</h2>
      <p className="detail-note">These are saved responses, not a live chat. Response order is randomized for each case and stays fixed after first viewing. Votes stay in this browser, separate from automated scores.</p>
      {!!reports.tuned.overlap && <p className="notice" role="note">
        {reports.tuned.overlap} suite {reports.tuned.overlap === 1 ? 'case overlaps' : 'cases overlap'} with training or validation.
        Use these preferences as exploratory feedback, not as evidence of improvement on unseen prompts.
      </p>}
      {excluded > 0 && <p className="detail-note">{excluded} {excluded === 1 ? 'case was' : 'cases were'} skipped because the prompts didn’t match or a reply was missing.</p>}
      {pair && (!row ? <CaseInputStatus failed={input.failed} retry={input.retry} />
        : <Ballot key={pair.id} pair={pair} row={row} registration={voteKey(reports.base, reports.tuned, pair)}
          initialVote={votes.get(pair.id)} record={record} />)}
      {count > 1 && <div className="blind-actions">
        <button className="button button-secondary" disabled={index === 0} onClick={() => move(index - 1)}>Previous case</button>
        <button className="button button-secondary" disabled={index === count - 1} onClick={() => move(index + 1)}>
          {pair && votes.has(pair.id) ? 'Next case' : 'Skip to next case'}
        </button>
      </div>}
      {votes.size > 0 && (
        <details className="blind-tally">
          <summary>Preference totals ({votes.size} of {count} voted)</summary>
          <p>Base: {tally.base} · Tuned: {tally.tuned} · Tie: {tally.tie} · Neither: {tally.neither}</p>
          <p className="detail-note">Preferences on this suite aren’t a pass rate or a statistical comparison.</p>
          <a href={runPath(reports.tuned.run_id, 'results')}>View the tuned evaluation</a>
        </details>
      )}
    </section>
  );
}

function Ballot({ pair, row, registration, initialVote, record }: {
  pair: BlindPair; row: ConversationRow; registration: string; initialVote: BlindVote | undefined;
  record: (id: string, key: string, vote: BlindVote) => ReturnType<typeof submitBlindVote>;
}) {
  const [aIsBase, setAIsBase] = useState<boolean | null>(null);
  // Cross-tab updates refresh the tally, but do not expose the current sides
  // while this tab's reader is still deciding.
  const [vote, setVote] = useState(initialVote);
  const [storageFailed, setStorageFailed] = useState(false);
  const clicked = useRef(false);
  const confirmation = useRef<HTMLParagraphElement>(null);
  const [alreadyVoted, setAlreadyVoted] = useState(false);
  const [saving, setSaving] = useState(false);
  useEffect(() => {
    let active = true;
    void exposeBallot(registration).then(({ ballot, persisted }) => {
      if (!active) return;
      setAIsBase(ballot.aIsBase);
      setStorageFailed(!persisted);
      if (ballot.choice) setVote({ choice: ballot.choice, aIsBase: ballot.aIsBase });
    });
    return () => { active = false; };
  }, [registration]);
  useEffect(() => { if (clicked.current && vote) confirmation.current?.focus(); }, [vote]);
  async function choose(choice: Preference) {
    if (clicked.current || aIsBase === null) return;
    clicked.current = true;
    setSaving(true);
    const result = await record(pair.id, registration, { choice, aIsBase });
    setAlreadyVoted(result.alreadyVoted);
    if (!result.persisted) setStorageFailed(true);
    setVote(result.vote);
    setSaving(false);
  }
  if (aIsBase === null) return <p role="status">Preparing the blind comparison…</p>;
  const a = aIsBase ? pair.base : pair.tuned;
  const b = aIsBase ? pair.tuned : pair.base;
  const voteChoices: { choice: Preference; label: string }[] = [
    { choice: 'a', label: 'Prefer A' }, { choice: 'b', label: 'Prefer B' },
    { choice: 'tie', label: 'Tie' }, { choice: 'neither', label: 'Neither is satisfactory' },
  ];
  return (
    <>
      {storageFailed && <p className="notice" role="status">Browser storage is unavailable. Your vote may be lost if you leave or reload this page.</p>}
      <h3>Prompt messages</h3>
      <Conversation row={{ ...row, messages: row.messages.slice(0, -1) }} />
      <div className="evaluation-output-pair">
        <BlindOutput heading={`Response A${vote ? (aIsBase ? ' (base)' : ' (tuned)') : ''}`} result={a} />
        <BlindOutput heading={`Response B${vote ? (aIsBase ? ' (tuned)' : ' (base)') : ''}`} result={b} />
      </div>
      {vote ? <p className="notice" role="status" tabIndex={-1} ref={confirmation}>
        {alreadyVoted ? 'A vote was already recorded in this browser. Your new choice wasn’t saved.' : 'Vote recorded:'}
        {' '}{voteChoices.find(item => item.choice === (
          vote.aIsBase === aIsBase || vote.choice === 'tie' || vote.choice === 'neither'
            ? vote.choice : vote.choice === 'a' ? 'b' : 'a'
        ))?.label}{alreadyVoted ? ' was the saved choice.' : '.'}
      </p>
        : <fieldset className="blind-vote" disabled={saving}>
          <legend>Which reply better answers the prompt?</legend>
          <div className="blind-actions">
            {voteChoices.map(({ choice, label }) => <button key={choice} className="button button-secondary" onClick={() => void choose(choice)}>{label}</button>)}
          </div>
        </fieldset>}
    </>
  );
}

function BlindOutput({ heading, result }: { heading: string; result: EvalCaseResult }) {
  return <section className="evaluation-output">
    <h4>{heading}</h4>
    <pre>{result.output}</pre>
    {result.finish === 'length' && <p className="detail-note">This reply reached the token limit.</p>}
  </section>;
}
