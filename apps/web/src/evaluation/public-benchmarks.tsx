import { useEffect, useState } from 'react';

type Scores = { planned: {prompts: number; instructions?: number}; scored: number; failed: number; not_attempted: number; scores: Record<string, number> | null };
type Bench = { id: string; scope: string; tasks: string[]; status: string; message?: string; completed_cases: number;
  changes_count?: number; changes?: {id:string;position:number;base:object;adapter:object}[]; protocol_sha256?: string; summaries?: Record<string, Record<string, Scores>>; delta?: Record<string, Record<string,number> | null> };
type Catalog = { ready: boolean; reason: string | null; jobs: Bench[] };
type Pending = { id: string; key: string };

function readPending(key: string): Pending | null {
  try {
    const raw = sessionStorage.getItem(key);
    if (!raw) return null;
    const value = JSON.parse(raw);
    return typeof value?.id === 'string' && /^[0-9a-f-]{36}$/.test(value.id) &&
      typeof value.key === 'string' ? value : null;
  } catch { return null; }
}

export function PublicBenchmarks({runId}: {runId: string}) {
  const base = '/api/runs/' + encodeURIComponent(runId) + '/benchmarks';
  const pendingKey = 'modelforge.pending-public-benchmark.v1:' + runId;
  const [open,setOpen] = useState(false), [data,setData] = useState<Catalog | null>(null);
  const [task,setTask] = useState('both'), [scope,setScope] = useState('diagnostic');
  const [issue,setIssue] = useState(''), [busy,setBusy] = useState(false), [refresh,bump] = useState(0);
  useEffect(() => {
    if (!open) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function check() {
      try {
        const r = await fetch(base, { cache:'no-store', signal:AbortSignal.any([controller.signal, AbortSignal.timeout(10000)]) });
        if (!r.ok) throw Error();
        const value: Catalog = await r.json();
        if (!controller.signal.aborted) setData(value);
      } catch { if (!controller.signal.aborted) setIssue('Could not read benchmark status. Check the connection.'); }
      if (!controller.signal.aborted) timer = setTimeout(check, 3000);
    }
    void check(); return () => { controller.abort(); clearTimeout(timer); };
  }, [open,base,refresh]);
  async function act(url: string, payload?: object) {
    if (busy) return;
    setBusy(true); setIssue('');
    try {
      const r = await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload ?? {}),
        signal:AbortSignal.timeout(30000)});
      if (!r.ok) { const body = await r.json(); throw Error(body.detail || body.message || 'Benchmark action failed.'); }
      if (url === base) {
        try { sessionStorage.removeItem(pendingKey); } catch { /* Retain safe server idempotency if storage is blocked. */ }
      }
    } catch(e) { setIssue(e instanceof Error ? e.message : 'Request failed. Check benchmark status before retrying.'); }
    finally {setBusy(false); bump(n=>n+1);}
  }
  return <section className="panel"><details onToggle={e=>setOpen(e.currentTarget.open)}>
    <summary>Public benchmarks: compare base and adapter</summary>
    <p>Run the pinned LM Evaluation Harness locally on this machine’s GPU. This is separate from your held-out dataset evaluation. No results are uploaded.</p>
    {issue && <p role="alert">{issue}</p>}
    {data && <>
      {data.reason && <p role="status">{data.reason}</p>}
      {!data.ready && <p>See the <code>Public benchmark setup</code> section of <code>docs/tasks/public-benchmark-canary.md</code> on the training machine. Only the pinned Llama 3.2 1B 4-bit v2 recipe is qualified.</p>}
      <label>Benchmark <select aria-label="Benchmark" value={task} onChange={e=>setTask(e.target.value)}><option value="both">Both benchmarks</option><option value="arc_challenge">ARC-Challenge</option><option value="ifeval">IFEval</option></select></label>
      <label> Scope <select aria-label="Scope" value={scope} onChange={e=>setScope(e.target.value)}><option value="diagnostic">Diagnostic subset (32 prompts per task per leg)</option><option value="full">Full pinned split (ARC: 1,172; IFEval: 541 per leg)</option></select></label>
      {scope==='full' && <p>Both legs run on your GPU. Full splits may take hours and are not leaderboard scores.</p>}
      <button type="button" disabled={!data.ready || busy} onClick={()=>{
        const key=task+scope, pending=readPending(pendingKey);
        if (pending && pending.key !== key) {
          setIssue('Confirm the previous submission first. Reselect its benchmark and scope and retry.');
          return;
        }
        if (!pending && typeof crypto.randomUUID !== 'function') {
          setIssue('Open ModelForge from localhost or trusted HTTPS to start a benchmark.');
          return;
        }
        const id=pending?.id ?? crypto.randomUUID();
        try { sessionStorage.setItem(pendingKey,JSON.stringify({id,key})); }
        catch { setIssue('Allow session storage so ModelForge can safely retry a benchmark submission.'); return; }
        void act(base,{task,scope,request_id:id});
      }}>Start benchmark comparison</button>
      {data.jobs.map(j=><article key={j.id}><h4>{j.tasks.join(' + ')} · {j.scope}</h4>
        <p>{j.status} · {j.completed_cases} cases saved across both legs. {j.message}</p>
        {['running','pausing'].includes(j.status) && <button disabled={busy || j.status==='pausing'} onClick={()=>void act(base+'/'+j.id+'/pause')}>Pause after current case</button>}
        {['paused','interrupted','failed'].includes(j.status) && <button disabled={busy} onClick={()=>void act(base+'/'+j.id+'/resume')}>Resume verified cases</button>}
        {j.summaries && Object.entries(j.summaries).map(([leg,tasks])=><div key={leg}><strong>{leg}</strong>
          {Object.entries(tasks).map(([t,v])=><p key={t}>{t}: {v.scored}/{v.planned.prompts} prompts scored; {v.failed} failed, {v.not_attempted} not attempted.
            {v.planned.instructions!==undefined && ' '+v.planned.instructions+' instructions.'} {v.scores ? Object.entries(v.scores).map(([k,x])=>k+' '+(100*x).toFixed(1)+'%').join('; ') : 'No valid score.'}</p>)}</div>)}
        {j.delta && Object.entries(j.delta).map(([t,v])=><p key={t}>Adapter minus base ({t}): {v ? Object.entries(v).map(([k,x])=>k+' '+(100*x).toFixed(1)+' pp').join('; ') : 'Unavailable: incomplete comparison.'}</p>)}
        {j.changes && <details><summary>Changed cases ({j.changes_count})</summary><p>Showing the first 20 changes in pinned source order. The report contains every case.</p>{j.changes.map(c=><p key={c.id}><strong>{c.id}</strong> (row {c.position}): base <code>{JSON.stringify(c.base)}</code>, adapter <code>{JSON.stringify(c.adapter)}</code>.</p>)}</details>}
        {j.protocol_sha256 && <a href={base+'/'+j.id+'/report'}>Download paired case results and protocol (JSON)</a>}
      </article>)}
    </>}
  </details></section>;
}
