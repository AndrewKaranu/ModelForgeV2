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
  activation_reason: string | null;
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
  return readStatus(data, confirmation);
}

function readStatus(data: Status | null, confirmation: string): Status {
  if (!data || data.confirmation_id !== confirmation || !['pending', 'running', 'succeeded', 'failed', 'cancelled'].includes(data.install)
      || !['not_started', 'verifying', 'switching', 'active', 'failed', 'unknown'].includes(data.activation)
      || data.installed !== (data.install === 'succeeded') || data.activated !== (data.activation === 'active')
      || !(data.activation_reason === null || typeof data.activation_reason === 'string')
      || data.gpu_verification !== 'not_verified') throw new Error('The controller returned an invalid runtime status.');
  return data;
}

function moving(value: Status | null) {
  return value?.install === 'running' || value?.install === 'pending'
    || value?.activation === 'verifying' || value?.activation === 'switching';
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
  const [recovering, setRecovering] = useState(false);
  const [recoveryError, setRecoveryError] = useState('');
  const [recheck, setRecheck] = useState(0);
  const action = useRef<AbortController | null>(null);

  useEffect(() => {
    const abort = new AbortController();
    const options = { signal: abort.signal, cache: 'no-store' as const };
    setRecovering(true);
    setRecoveryError('');
    async function restore() {
      try {
        const saved = await fetch(path + '/recovery', options);
        if (saved.status === 404 || abort.signal.aborted) return; // Apply is disabled on this controller.
        const prior = await saved.json().catch(() => undefined);
        if (!saved.ok) {
          if (prior?.code === 'apply_unavailable') return;
          throw new Error(typeof prior?.message === 'string' ? prior.message : 'Could not recover the saved install.');
        }
        if (prior !== null) {
          if (!isProposal(prior?.proposal)) throw new Error('The controller returned an invalid saved install.');
          const recovered = readStatus(prior.status, prior.proposal.confirmation_id);
          if (abort.signal.aborted) return;
          setProposal(prior.proposal);
          setStatus(recovered);
          setStarted(true);
          return;
        }
        const offered = await fetch(path, options);
        const value = await offered.json().catch(() => undefined);
        if (abort.signal.aborted) return;
        if (offered.status === 404 || value?.code === 'apply_unavailable') return;
        if (!offered.ok || !isProposal(value)) throw new Error('The runtime install plan could not be loaded.');
        setProposal(value);
      } catch (e) {
        if (!abort.signal.aborted) setRecoveryError(e instanceof Error ? e.message : 'Could not recover the saved install.');
      } finally {
        if (!abort.signal.aborted) setRecovering(false);
      }
    }
    void restore();
    return () => abort.abort();
  }, [recheck]);
  useEffect(() => () => action.current?.abort(), []);

  const confirmation = proposal?.confirmation_id;
  const shouldPoll = !busy && started && moving(status);
  useEffect(() => {
    if (!shouldPoll || !confirmation) return;
    const abort = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      try {
        const next = await requestStatus(`${path}/${confirmation}`, confirmation!, { signal: abort.signal });
        if (abort.signal.aborted) return;
        setStatus(next);
        if (next.install !== 'pending') setError('');
        if (!moving(next)) return;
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

  async function reviewNewInstall() {
    if (action.current) return;
    const abort = new AbortController();
    action.current = abort;
    setBusy(true);
    setError('');
    try {
      const response = await fetch(path, { signal: abort.signal, cache: 'no-store' });
      const next = await response.json().catch(() => null);
      if (!response.ok || !isProposal(next)) throw new Error('A new install plan could not be loaded.');
      if (abort.signal.aborted) return;
      setProposal(next);
      setStatus(null);
      setStarted(false);
      setReviewed(false);
      setActivationReviewed(false);
    } catch (e) {
      if (!abort.signal.aborted) setError(e instanceof Error ? e.message : 'A new install plan could not be loaded.');
    } finally {
      action.current = null;
      if (!abort.signal.aborted) setBusy(false);
    }
  }

  if (!proposal) return recoveryError ? (
    <section className="panel compute-plan" aria-labelledby="runtime-apply">
      <h2 id="runtime-apply">Apply locked runtime (preview)</h2>
      <p role="alert">{recoveryError}</p>
      <button type="button" className="button button-secondary" disabled={recovering} onClick={() => setRecheck(n => n + 1)}>Recheck install recovery</button>
    </section>
  ) : null;
  const canActivate = status?.install === 'succeeded' && status.activation === 'not_started';
  const canReviewAgain = ((status?.install === 'failed' || status?.install === 'cancelled') && status.activation === 'not_started')
    || (status?.activation === 'failed' && status.activation_reason === 'post_switch_rolled_back');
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
      {status?.install === 'pending' && <>
        <p>Your install approval was saved. Retry to continue the same install.</p>
        <button type="button" className="button button-primary" disabled={busy} onClick={() => void act('install')}>Retry install</button>
      </>}
      {canReviewAgain && <button type="button" className="button button-secondary" disabled={busy} onClick={() => void reviewNewInstall()}>Review a new install</button>}
      {status?.activation === 'unknown' && <>
        <p>{status.activation_reason === 'rollback_failed'
          ? 'The previous runtime could not be restored. Ask the operator to check the saved activation before restarting.'
          : 'The active runtime could not be confirmed. Recheck status before restarting the controller.'}</p>
        <button type="button" className="button button-secondary" disabled={busy} onClick={() => void act('status')}>Recheck runtime status</button>
      </>}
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
