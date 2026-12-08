import { useCallback, useEffect, useRef, useState } from 'react';
import type { ComputeInventory, GpuTestResult, InstallPlan } from '../api/generated/runs';
import type { Client } from '../api/generated/runs/client';
import { Badge, Time } from '../runs/status';
import {
  RecheckLimited, checkBadge, evidenceLabel, formatBytes, formatDownload, formatDuration, formatVram, gpuTestBadge, loadInstallPlan,
  loadInventory, outcomeBadge, ownerLabel, recheckLabel, runGpuTest, stepBadge,
} from './compute-data';

/** The install preview. It only shows what a later, reviewed step could do. There is deliberately no button that applies it. */
function InstallPlanPanel({ plan, error }: { plan: InstallPlan | null; error: string }) {
  if (!plan) return error ? <section className="panel inline-error" role="alert" data-testid="install-plan-error">{error}</section> : null;
  const badge = outcomeBadge(plan.outcome);
  const mine = plan.steps.filter(step => step.owner === 'user');
  const app = plan.steps.filter(step => step.owner === 'app');
  const list = (title: string, steps: InstallPlan['steps']) => (
    <>
      <h3>{title}</h3>
      <ul className="compute-list">
        {steps.map(step => {
          const stepState = stepBadge(step);
          return (
            <li key={step.id} data-step={step.id} data-state={step.state} data-owner={step.owner}>
              <div className="compute-row"><strong>{step.title}</strong><Badge label={stepState.label} tone={stepState.tone} /></div>
              <p>{step.detail}</p>
              <small className="muted">{ownerLabel(step.owner)}. </small>
              {step.location && <small className="muted">Where: <code>{step.location}</code>. </small>}
              {step.owner === 'app' && <small className="muted" data-testid="step-download">Download: {formatDownload(step.download)}. </small>}
              {step.requires.length > 0 && <small className="muted">Needs: {step.requires.join(', ')}.</small>}
              {step.command && <pre className="compute-command"><code>{step.command}</code></pre>}
            </li>
          );
        })}
      </ul>
    </>
  );
  return (
    <section className="panel compute-plan" aria-labelledby="compute-plan" data-testid="install-plan" data-outcome={plan.outcome}>
      <div className="compute-row"><h2 id="compute-plan">Install plan (preview)</h2><Badge label={badge.label} tone={badge.tone} /></div>
      <p data-testid="plan-readonly"><strong>Read-only.</strong> {plan.notice}</p>
      <p data-testid="plan-headline">{plan.headline}</p>
      <dl className="facts">
        <div><dt>Likely download</dt><dd data-testid="plan-download">{formatDownload(plan.download)}</dd></div>
        <div><dt>The app would write</dt><dd data-testid="plan-writes">{plan.scope.writes.map(path => <code key={path}>{path}</code>)}</dd></div>
      </dl>
      <small className="muted">{plan.download.detail}</small>
      {list('Steps you do on your own', mine)}
      {list('Steps the app would manage', app)}
      <h3>Scope</h3>
      <ul className="compute-scope" data-testid="plan-scope">
        {plan.scope.shared_by_uv.map(item => <li key={item}>Shared, owned by uv: {item}</li>)}
        {plan.scope.untouched.map(item => <li key={item}>Not touched: {item}</li>)}
      </ul>
      {plan.manual_command && (
        <>
          <pre className="compute-command"><code>{plan.manual_command}</code></pre>
          <small className="muted">Run this yourself in a terminal at the ModelForge folder. The app doesn’t run it, and there is no Apply button in this version.</small>
        </>
      )}
    </section>
  );
}

/** Settings → Compute & Storage. It only reads. Commands are shown for the user to run, never run by the app. */
export function ComputePage({ client }: { client: Client }) {
  const [inventory, setInventory] = useState<ComputeInventory | null>(null);
  const [plan, setPlan] = useState<InstallPlan | null>(null);
  const [planError, setPlanError] = useState('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [rechecked, setRechecked] = useState(false);
  // Seconds until the controller accepts another recheck. It only counts down after the controller said so.
  const [waiting, setWaiting] = useState(0);
  // Only the latest request may change the page, so a slow older answer can't replace a newer one.
  const latest = useRef<AbortController | null>(null);
  // A GPU test starts only from a click, and only one runs at a time.
  const [testing, setTesting] = useState(false);
  const [testError, setTestError] = useState('');
  const testRun = useRef<AbortController | null>(null);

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
      // The preview is separate: if it fails, the inventory above is still good. It reads and installs nothing.
      // An older plan describes an older machine state, so it is cleared first and never shown beside a newer check
      // or after a failed refresh.
      setPlan(null);
      setPlanError('');
      try {
        const preview = await loadInstallPlan(client, controller.signal);
        if (controller.signal.aborted) return;
        setPlan(preview);
      } catch (problem) {
        if (!controller.signal.aborted) setPlanError(problem instanceof Error && problem.message ? problem.message : 'The install preview could not be loaded.');
      }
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
    return () => {
      latest.current?.abort();
      testRun.current?.abort();
    };
  }, [load]);

  const testGpu = useCallback(async () => {
    if (testRun.current) return;
    const controller = new AbortController();
    testRun.current = controller;
    setTesting(true);
    setTestError('');
    try {
      const result: GpuTestResult = await runGpuTest(client, controller.signal);
      if (!controller.signal.aborted) setInventory(current => (current ? { ...current, gpu_test: result } : current));
    } catch (problem) {
      if (!controller.signal.aborted) setTestError(problem instanceof Error && problem.message ? problem.message : 'The GPU test could not be started.');
    } finally {
      if (testRun.current === controller) testRun.current = null;
      if (!controller.signal.aborted) setTesting(false);
    }
  }, [client]);

  const runtimeReady = inventory?.checks.some(check => check.id === 'runtime' && check.status === 'ok') ?? false;

  return (
    <>
      <div className="page-heading">
        <div>
          <h1>Compute &amp; Storage</h1>
          <p>What this machine can do for training. This page only looks. It never installs or changes anything.</p>
        </div>
        <button className="button button-primary" disabled={busy || testing || waiting > 0} onClick={() => void load(true)}>{recheckLabel(busy && !!inventory, waiting)}</button>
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
          <InstallPlanPanel plan={plan} error={planError} />
          <section className="panel compute-checks" aria-labelledby="compute-checks">
            <h2 id="compute-checks">Training checks</h2>
            <ul className="compute-list">
              {inventory.checks.map(check => {
                const badge = checkBadge(check);
                return (
                  <li key={check.id} data-check={check.id} data-status={check.status} data-evidence={check.evidence}>
                    <div className="compute-row"><strong>{check.label}</strong><Badge label={badge.label} tone={badge.tone} /></div>
                    <p>{check.detail}</p>
                    <small className="muted">{evidenceLabel(check.evidence)}</small>
                  </li>
                );
              })}
            </ul>
          </section>
          <section className="panel compute-gpu" aria-labelledby="compute-gpu" data-testid="gpu" data-detection={inventory.gpu_detection.status}>
            <h2 id="compute-gpu">GPU</h2>
            <p>{inventory.gpu_detection.detail}</p>
            {inventory.gpus.length > 0 && (
              <ul className="compute-list" data-testid="gpu-list">
                {inventory.gpus.map((gpu, index) => (
                  <li key={index}><div className="compute-row"><strong>{gpu.name}</strong><span>{formatVram(gpu.memory_mib)} VRAM</span></div></li>
                ))}
              </ul>
            )}
            <p>
              <button className="button button-secondary" disabled={testing || !runtimeReady} onClick={() => void testGpu()}>
                {testing ? 'Testing GPU…' : 'Test GPU'}
              </button>
              {!runtimeReady && <small className="muted"> Needs a configured training runtime.</small>}
            </p>
            <small className="muted">Runs one tiny CUDA computation in the configured runtime. It downloads no model and trains nothing. It won’t start while a run holds the GPU.</small>
            {testing && <p role="status">Testing the GPU. The first test can take up to a minute.</p>}
            {testError && <p role="alert" className="inline-error">{testError}</p>}
            {inventory.gpu_test ? (
              <div className="compute-test" data-testid="gpu-test" data-status={inventory.gpu_test.status}>
                <div className="compute-row">
                  <strong>Last GPU test</strong>
                  <Badge label={gpuTestBadge(inventory.gpu_test.status).label} tone={gpuTestBadge(inventory.gpu_test.status).tone} />
                </div>
                <p>{inventory.gpu_test.message}</p>
                <small className="muted">
                  {inventory.gpu_test.device_name ? `${inventory.gpu_test.device_name}. ` : ''}
                  Ran <Time at={inventory.gpu_test.tested_at} /> and took {formatDuration(inventory.gpu_test.duration_ms)}. {inventory.gpu_test.scope}
                </small>
              </div>
            ) : (
              <p className="muted" data-testid="gpu-test-none">No GPU test for this runtime and GPU in this session.</p>
            )}
          </section>
          <section className="panel compute-storage"aria-labelledby="compute-storage" data-status={inventory.storage.status}>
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
