import { useCallback, useEffect, useRef, useState } from 'react';
import type { ComputeCheck, ComputeInventory } from '../api/generated/runs';
import type { Client } from '../api/generated/runs/client';
import { Badge, Time } from '../runs/status';
import { RecheckLimited, checkTone, evidenceLabel, formatBytes, loadInventory, recheckLabel } from './compute-data';

const statusLabels: Record<ComputeCheck['status'], string> = { ok: 'OK', problem: 'Problem', unknown: 'Not checked' };

/** Settings → Compute & Storage. It only reads. Commands are shown for the user to run, never run by the app. */
export function ComputePage({ client }: { client: Client }) {
  const [inventory, setInventory] = useState<ComputeInventory | null>(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [rechecked, setRechecked] = useState(false);
  // Seconds until the controller accepts another recheck. It only counts down after the controller said so.
  const [waiting, setWaiting] = useState(0);
  // Only the latest request may change the page, so a slow older answer can't replace a newer one.
  const latest = useRef<AbortController | null>(null);

  useEffect(() => {
    if (waiting <= 0) return;
    const timer = setTimeout(() => setWaiting(seconds => Math.max(0, seconds - 1)), 1000);
    return () => clearTimeout(timer);
  }, [waiting]);

  const load = useCallback(async (recheck: boolean) => {
    latest.current?.abort();
    const controller = new AbortController();
    latest.current = controller;
    setBusy(true);
    setError('');
    try {
      const found = await loadInventory(client, recheck, controller.signal);
      if (controller.signal.aborted) return;
      setInventory(found);
      setRechecked(recheck);
      setWaiting(0);
    } catch (problem) {
      // Too soon isn't an error. What's shown is still the latest result, so say so and wait.
      if (problem instanceof RecheckLimited) {
        if (!controller.signal.aborted) setWaiting(problem.retryAfter);
      } else if (!controller.signal.aborted) setError(problem instanceof Error && problem.message ? problem.message : 'The compute check could not be loaded.');
    } finally {
      if (!controller.signal.aborted) setBusy(false);
    }
  }, [client]);

  useEffect(() => {
    void load(false);
    return () => latest.current?.abort();
  }, [load]);

  return (
    <>
      <div className="page-heading">
        <div>
          <h1>Compute &amp; Storage</h1>
          <p>What this machine can do for training. This page only looks. It never installs or changes anything.</p>
        </div>
        <button className="button button-primary" disabled={busy || waiting > 0} onClick={() => void load(true)}>{recheckLabel(busy && !!inventory, waiting)}</button>
      </div>
      {error && (
        <div className="panel inline-error" role="alert">
          <span>{error}{inventory ? ' Showing the last result.' : ''}</span>
          <button className="button button-secondary" disabled={busy} onClick={() => void load(false)}>Retry</button>
        </div>
      )}
      {!inventory && !error && <p className="list-status" role="status">Checking this machine…</p>}
      {inventory && (
        <div className="compute" aria-busy={busy}>
          <p role="status" className="compute-checked">
            {rechecked ? 'Rechecked' : 'Last checked'} <Time at={inventory.checked_at} />. Host: {inventory.host.os} {inventory.host.architecture}.
            {waiting > 0 && <> This is the newest result. Another recheck is possible in {waiting} second{waiting === 1 ? '' : 's'}.</>}
          </p>
          <section className="panel compute-summary" aria-labelledby="compute-summary">
            <h2 id="compute-summary">Summary</h2>
            <dl className="facts">
              <div><dt>CPU test runs</dt><dd data-testid="cpu"><Badge label={inventory.cpu.available ? 'Available' : 'Unavailable'} tone={inventory.cpu.available ? 'good' : 'bad'} /> {inventory.cpu.detail}</dd></div>
              <div><dt>Training</dt><dd data-testid="training" data-state={inventory.training.state}>{inventory.training.headline}</dd></div>
            </dl>
          </section>
          <section className="panel compute-next" aria-labelledby="compute-next" data-testid="next-action" data-code={inventory.next_action.code}>
            <h2 id="compute-next">Next step</h2>
            <p>{inventory.next_action.message}</p>
            {inventory.next_action.command && (
              <>
                <pre className="compute-command"><code>{inventory.next_action.command}</code></pre>
                <small className="muted">Run this yourself in a terminal at the ModelForge folder. The app doesn’t run it.</small>
              </>
            )}
            {inventory.next_action.code === 'start_run' && <p><a className="button button-secondary" href="#/runs/new">Start a run</a></p>}
          </section>
          <section className="panel compute-checks" aria-labelledby="compute-checks">
            <h2 id="compute-checks">Training checks</h2>
            <ul className="compute-list">
              {inventory.checks.map(check => (
                <li key={check.id} data-check={check.id} data-status={check.status} data-evidence={check.evidence}>
                  <div className="compute-row"><strong>{check.label}</strong><Badge label={statusLabels[check.status]} tone={checkTone(check)} /></div>
                  <p>{check.detail}</p>
                  <small className="muted">{evidenceLabel(check.evidence)}</small>
                </li>
              ))}
            </ul>
          </section>
          <section className="panel compute-storage" aria-labelledby="compute-storage" data-status={inventory.storage.status}>
            <h2 id="compute-storage">Storage</h2>
            <p>{inventory.storage.detail}</p>
            <dl className="facts">
              <div><dt>Free</dt><dd>{formatBytes(inventory.storage.free_bytes)}</dd></div>
              <div><dt>Needed to store data</dt><dd>{formatBytes(inventory.storage.required_bytes)}</dd></div>
              <div><dt>Recommended for training</dt><dd>{formatBytes(inventory.storage.recommended_training_bytes)}</dd></div>
            </dl>
          </section>
        </div>
      )}
    </>
  );
}
