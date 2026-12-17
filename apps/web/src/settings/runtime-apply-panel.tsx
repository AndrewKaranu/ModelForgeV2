import { useEffect, useRef, useState } from 'react';

const path = '/api/compute/runtime-apply';
const digest = /^[a-f0-9]{64}$/;
const id = /^[a-f0-9]{32}$/;

type Proposal = {
  confirmation_id: string; plan_digest: string; bundle_digest: string;
  descriptor_sha256: string; release_name: string; summary: string[];
};
type Status = {
  confirmation_id: string;
  install: 'pending' | 'running' | 'succeeded' | 'failed' | 'cancelled';
  activation: 'not_started' | 'verifying' | 'switching' | 'active' | 'failed' | 'unknown';
  installed: boolean; activated: boolean; gpu_verification: 'not_verified';
};

function isProposal(x: Proposal | null): x is Proposal {
  return !!x && typeof x.confirmation_id === 'string' && id.test(x.confirmation_id)
    && [x.plan_digest, x.bundle_digest, x.descriptor_sha256].every(s => typeof s === 'string' && digest.test(s))
    && typeof x.release_name === 'string' && Array.isArray(x.summary) && x.summary.every(s => typeof s === 'string');
}

async function requestStatus(url: string, confirmation: string, options?: RequestInit): Promise<Status> {
  const response = await fetch(url, { ...options, cache: 'no-store' });
  const data = await response.json().catch(() => null);
  if (!response.ok) throw new Error(typeof data?.message === 'string' ? data.message : 'The runtime operation could not be confirmed.');
  if (data?.confirmation_id !== confirmation || !['pending', 'running', 'succeeded', 'failed', 'cancelled'].includes(data.install)
      || !['not_started', 'verifying', 'switching', 'active', 'failed', 'unknown'].includes(data.activation)
      || data.installed !== (data.install === 'succeeded') || data.activated !== (data.activation === 'active')
      || data.gpu_verification !== 'not_verified') throw new Error('The controller returned an invalid runtime status.');
  return data;
}

/** The read-only plan remains separate. There is no Apply control unless the operator enabled the API. */
export function RuntimeApplyPanel() {
  const [proposal, setProposal] = useState<Proposal | null>(null);
  const [status, setStatus] = useState<Status | null>(null);
  const [reviewed, setReviewed] = useState(false);
  const [activationReviewed, setActivationReviewed] = useState(false);
  const [started, setStarted] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const action = useRef<AbortController | null>(null);

  useEffect(() => {
    const abort = new AbortController();
    void fetch(path, { signal: abort.signal, cache: 'no-store' }).then(async response => {
      if (!response.ok) return; // Absent or refused means disabled; don't show an actionable button.
      const value = await response.json();
      if (!abort.signal.aborted && isProposal(value)) setProposal(value);
    }).catch(() => {});
    return () => { abort.abort(); action.current?.abort(); };
  }, []);

  const confirmation = proposal?.confirmation_id;
  const shouldPoll = started && (status?.install === 'running' || status?.install === 'pending');
  useEffect(() => {
    if (!shouldPoll || !confirmation) return;
    const abort = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      try {
        const next = await requestStatus(`${path}/${confirmation}`, confirmation!, { signal: abort.signal });
        if (abort.signal.aborted) return;
        setStatus(next);
        setError('');
        if (next.install !== 'running' && next.install !== 'pending') return;
      } catch (e) {
        if (abort.signal.aborted) return;
        setError(e instanceof Error ? e.message : 'Runtime status is unavailable.');
      }
      timer = setTimeout(poll, 2000);
    }
    timer = setTimeout(poll, 1000);
    return () => { abort.abort(); clearTimeout(timer); };
  }, [confirmation, shouldPoll]);

  async function act(operation: 'install' | 'activate' | 'status') {
    if (!proposal || action.current) return;
    const { confirmation_id, plan_digest, bundle_digest, descriptor_sha256 } = proposal;
    const abort = new AbortController();
    action.current = abort;
    setBusy(true);
    setError('');
    if (operation === 'install') setStarted(true);
    try {
      const options: RequestInit = { signal: abort.signal };
      if (operation !== 'status') Object.assign(options, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ confirmation_id, plan_digest, bundle_digest, descriptor_sha256, confirmed: true, operation }),
      });
      const next = await requestStatus(`${path}/${operation === 'status' ? confirmation_id : operation}`, confirmation_id, options);
      if (!abort.signal.aborted) setStatus(next);
    } catch (e) {
      if (!abort.signal.aborted) setError(e instanceof Error ? e.message : 'The runtime operation could not be confirmed.');
    } finally {
      action.current = null;
      if (!abort.signal.aborted) setBusy(false);
    }
  }

  if (!proposal) return null;
  const canActivate = status?.install === 'succeeded' && status.activation === 'not_started';
  return (
    <section className="panel compute-plan" aria-labelledby="runtime-apply">
      <h2 id="runtime-apply">Apply locked runtime (preview)</h2>
      <p>Operator-configured release: <strong>{proposal.release_name}</strong></p>
      <ul>{proposal.summary.map((line, i) => <li key={i}>{line}</li>)}</ul>
      {!started && <>
        <label className="check-field"><input type="checkbox" checked={reviewed} onChange={event => setReviewed(event.target.checked)} /> I agree to install this locked runtime.</label>
        <button type="button" className="button button-primary" disabled={!reviewed || busy} onClick={() => void act('install')}>Apply install</button>
      </>}
      {started && !status && <button type="button" className="button button-secondary" disabled={busy} onClick={() => void act('status')}>Check install status</button>}
      {status && <dl className="facts" aria-live="polite">
        <div><dt>Install</dt><dd>{status.install}</dd></div>
        <div><dt>Activation</dt><dd>{status.activation.replaceAll('_', ' ')}</dd></div>
        <div><dt>GPU verification</dt><dd>Not verified</dd></div>
      </dl>}
      {canActivate && <>
        <label className="check-field"><input type="checkbox" checked={activationReviewed} onChange={event => setActivationReviewed(event.target.checked)} /> I agree to activate this runtime for the next controller restart.</label>
        <button type="button" className="button button-primary" disabled={!activationReviewed || busy} onClick={() => void act('activate')}>Activate runtime</button>
      </>}
      {status?.activated && <p>Restart the controller to use the activated runtime.</p>}
      {error && <p role="alert">{error}</p>}
    </section>
  );
}
