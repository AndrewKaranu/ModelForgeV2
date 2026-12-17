import { useEffect, useRef, useState } from 'react';
import type { Client } from '../api/generated/runs/client';
import type { JobRun } from '../api/generated/runs';
import { errorMessage } from '../requests';
import { runName, runsPath } from '../runs/run-ui';
import { hasAdapter, savedRuns } from './evaluation-data';

export const playgroundPath = '#/playground';

type Reply = { text: string; finish: 'stop' | 'length' };
type Pair = { base: Reply; tuned: Reply };

function isReply(value: unknown): value is Reply {
  if (!value || typeof value !== 'object') return false;
  const reply = value as Partial<Reply>;
  return typeof reply.text === 'string' && !!reply.text.trim() && (reply.finish === 'stop' || reply.finish === 'length');
}

export function PromptPlayground({ client, route }: { client: Client; route: string }) {
  const [available, setAvailable] = useState<boolean | null>(null);
  const [runs, setRuns] = useState<JobRun[]>([]);
  const [runId, setRunId] = useState(() => new URLSearchParams(route.slice(playgroundPath.length + 1)).get('adapter') ?? '');
  const [prompt, setPrompt] = useState('');
  const [limit, setLimit] = useState('128');
  const [answer, setAnswer] = useState<Pair | null>(null);
  const [error, setError] = useState('');
  const [failed, setFailed] = useState(false);
  const [busy, setBusy] = useState(false);
  const [reload, setReload] = useState(0);
  const running = useRef<AbortController | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    setFailed(false);
    async function load() {
      const response = await fetch('/api/playground/availability', { cache: 'no-store',
        signal: AbortSignal.any([signal, AbortSignal.timeout(10000)]) });
      if (!response.ok) throw new Error();
      const options = await response.json();
      if (typeof options.available !== 'boolean') throw new Error();
      return { available: options.available, adapters: options.available ? (await savedRuns(client, signal)).filter(hasAdapter) : [] };
    }
    load().then(found => {
      if (signal.aborted) return;
      setAvailable(found.available);
      setRuns(found.adapters);
      if (found.adapters.length === 1) setRunId(current => current || found.adapters[0].run_id);
    }).catch(() => { if (!signal.aborted) setFailed(true); });
    return () => controller.abort();
  }, [client, reload]);

  useEffect(() => () => running.current?.abort(), []);
  const selected = runs.some(run => run.run_id === runId);
  const tokens = Number(limit);
  const canCompare = selected && !!prompt.trim() && Number.isInteger(tokens) && tokens >= 1 && tokens <= 512;

  async function compare() {
    if (running.current || !canCompare) return;
    const controller = new AbortController();
    running.current = controller;
    setError('');
    setAnswer(null);
    setBusy(true);
    try {
      const response = await fetch(`/api/playground/${encodeURIComponent(runId)}`, {
        method: 'POST', cache: 'no-store', redirect: 'error',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt, max_new_tokens: tokens }),
        signal: AbortSignal.any([controller.signal, AbortSignal.timeout(195000)]),
      });
      const data = await response.json().catch(() => null);
      if (!response.ok) throw new Error(errorMessage(data, 'Local generation could not finish. Try again.'));
      if (!isReply(data?.base) || !isReply(data?.tuned)) throw new Error('The controller returned an incomplete comparison.');
      if (!controller.signal.aborted) setAnswer(data);
    } catch (failure) {
      if (!controller.signal.aborted) setError(failure instanceof Error && failure.name === 'TimeoutError'
        ? 'The comparison took too long. Wait for the GPU to be free, then try again.'
        : errorMessage(failure, 'Local generation could not finish. Try again.'));
    } finally {
      running.current = null;
      if (!controller.signal.aborted) setBusy(false);
    }
  }

  return (
    <>
      <a className="back-link" href={runsPath}>← Runs</a>
      <div className="page-heading"><div><h1>Compare a prompt</h1>
        <p>Try the same single-turn prompt on a saved adapter and its exact base model.</p></div></div>
      {failed ? <p className="panel inline-error" role="alert">The local prompt comparison options couldn’t be loaded.
        {' '}<button className="text-button" onClick={() => setReload(current => current + 1)}>Retry options</button></p>
        : available === null ? <p role="status">Checking the local runtime…</p>
          : !available ? <p className="panel detail-panel">Prompt comparison needs the local GPU runtime. You can still review saved evaluation reports.</p>
            : !runs.length ? <p className="panel detail-panel">Finish a training run with a published adapter before comparing prompts.</p>
              : <form className="panel detail-panel evaluation-form" onSubmit={event => { event.preventDefault(); void compare(); }}>
                <p className="detail-note">Exploratory only. Both models use the same greedy generation settings. Prompts and replies aren’t saved or sent to a hosted judge.</p>
                <fieldset disabled={busy}>
                  <label>Saved training run
                    <select value={selected ? runId : ''} onChange={event => { setRunId(event.target.value); setAnswer(null); }} required>
                      <option value="">Choose an adapter</option>
                      {runs.map(run => <option key={run.run_id} value={run.run_id}>{runName(run)} · {run.run_id.slice(0, 8)}</option>)}
                    </select>
                  </label>
                  <label>Prompt
                    <textarea autoComplete="off" required rows={5} maxLength={8000} value={prompt} onChange={event => { setPrompt(event.target.value); setAnswer(null); }} />
                  </label>
                  <label>Maximum reply tokens
                    <input required type="number" min="1" max="512" step="1" value={limit}
                      onChange={event => { setLimit(event.target.value); setAnswer(null); }} />
                  </label>
                  <button className="button button-primary" disabled={busy || !canCompare}>Compare replies</button>
                </fieldset>
                {busy && <p role="status">Loading the exact model and generating both replies…</p>}
                {error && <p className="error-banner" role="alert">{error}</p>}
              </form>}
      {answer && <section className="panel detail-panel evaluation-panel prompt-answers" aria-labelledby="prompt-answers-title">
        <h2 id="prompt-answers-title">Replies</h2>
        <div className="evaluation-output-pair">
          <ReplyCard title="Base model" reply={answer.base} />
          <ReplyCard title="Tuned adapter" reply={answer.tuned} />
        </div>
      </section>}
    </>
  );
}

function ReplyCard({ title, reply }: { title: string; reply: Reply }) {
  return <section className="evaluation-output">
    <h4>{title}</h4>
    <pre>{reply.text}</pre>
    {reply.finish === 'length' && <p className="detail-note">This reply reached the token limit.</p>}
  </section>;
}
