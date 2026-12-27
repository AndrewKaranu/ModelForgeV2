import { useCallback, useEffect, useRef, useState } from 'react';
import type { ComputeInventory, GpuTestResult, InstallPlan } from '../api/generated/runs';
import type { Client } from '../api/generated/runs/client';
import { Badge, Time } from '../runs/status';
import { AgentsPanel } from './agents-panel';
import { EnginesPanel } from './engines-panel';
import { SshEnrollmentForm } from './ssh-enrollment-form';
import { RuntimeApplyPanel } from './runtime-apply-panel';
import type { SavedWorkers, WorkerCheck } from './compute-data';
import {
  RecheckLimited, checkingMessage, testConnectionNote, testSavedWorker, workerCheckBadge, capabilityLabel, checkBadge, evidenceLabel, formatBytes, formatDownload, formatDuration, formatVram, gpuTestBadge,
  loadInstallPlan, loadInventory, loadSavedWorkers, outcomeBadge, ownerLabel, recheckLabel, runGpuTest, savedWorkersSummary, stepBadge,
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
          <small className="muted">Run this yourself in a terminal at the ModelForge folder. The app doesn’t run this command.</small>
        </>
      )}
    </section>
  );
}

/** Loading the panels reads local state. Connecting requires a click to test or an explicit enrollment confirmation. */
function SavedWorkersPanel({ client }: { client: Client }) {
  const [saved, setSaved] = useState<SavedWorkers | null>(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);
  const latest = useRef<AbortController | null>(null);
  const [checks, setChecks] = useState<Record<string, WorkerCheck | 'checking'>>({});
  const testing = useRef<AbortController | null>(null);
  const anyChecking = Object.values(checks).includes('checking');

  // One check at a time, like the controller. The click is the only trigger, and a result is never retried by the page.
  const test = useCallback(async (workerId: string) => {
    if (testing.current) return;
    const controller = new AbortController();
    testing.current = controller;
    setChecks(old => ({ ...old, [workerId]: 'checking' }));
    try {
      const outcome = await testSavedWorker(client, workerId, controller.signal);
      if (!controller.signal.aborted) setChecks(old => ({ ...old, [workerId]: outcome }));
    } catch {
      // Only an abort on leaving the page gets here, and nothing is left to show.
    } finally {
      if (testing.current === controller) testing.current = null;
    }
  }, [client]);

  useEffect(() => () => testing.current?.abort(), []);

  const load = useCallback(async () => {
    latest.current?.abort();
    const controller = new AbortController();
    latest.current = controller;
    setLoading(true);
    setError('');
    try {
      const found = await loadSavedWorkers(client, controller.signal);
      if (!controller.signal.aborted) setSaved(found);
    } catch (problem) {
      // An older list is dropped, so it isn't left beside a failure as if it were current.
      if (!controller.signal.aborted) {
        setSaved(null);
        setError(problem instanceof Error && problem.message ? problem.message : 'The saved workers could not be loaded.');
      }
    } finally {
      if (!controller.signal.aborted) setLoading(false);
    }
  }, [client]);

  useEffect(() => {
    void load();
    return () => latest.current?.abort();
  }, [load]);

  return (
    <section className="panel compute-workers" aria-labelledby="compute-workers" data-testid="saved-workers" data-state={saved ? saved.state : error ? 'error' : 'loading'} aria-busy={loading}>
      <h2 id="compute-workers">Saved SSH workers</h2>
      <p>A successful connection check confirms the saved worker’s identity, not GPU readiness or permission to start a run. Once the operator enables the worker for training, select it in Start Run and approve that specific attempt.</p>
      {loading && !saved && !error && <p role="status">Reading saved workers…</p>}
      {error && (
        <p role="alert" className="inline-error" data-testid="saved-workers-error">
          {error} <button className="button button-secondary" disabled={loading} onClick={() => void load()}>Retry</button>
        </p>
      )}
      {saved && (
        <>
          <p data-testid="saved-workers-summary">{savedWorkersSummary(saved)}</p>
          {saved.workers.length > 0 && (
            <>
              <small className="muted" data-testid="saved-workers-test-note">{testConnectionNote}</small>
              <ul className="compute-list" data-testid="saved-workers-list">
                {saved.workers.map(worker => {
                  const check = checks[worker.workerId];
                  const kind = check === undefined ? 'none' : check === 'checking' ? 'checking' : check.kind;
                  const checked = kind === 'none' ? null : workerCheckBadge(kind);
                  return (
                    <li key={worker.workerId} data-worker={worker.workerId} data-check={kind}>
                      <div className="compute-row">
                        <strong>{worker.workerId}</strong>
                        {checked ? <Badge label={checked.label} tone={checked.tone} /> : <Badge label="Saved, not connected" tone="neutral" />}
                      </div>
                      <small className="muted">Protocol {worker.protocolVersion}, agent {worker.agentVersion}. </small>
                      <small className="muted">Offered when enrolled: {worker.capabilities.length ? worker.capabilities.map(capabilityLabel).join(', ') : 'nothing'}.</small>
                      <div className="compute-row">
                        <button
                          className="button button-secondary" data-testid="test-connection" disabled={anyChecking}
                          aria-label={`${kind === 'none' || kind === 'checking' ? 'Test connection' : 'Test again'} for ${worker.workerId}`}
                          onClick={() => void test(worker.workerId)}
                        >
                          {kind === 'checking' ? 'Checking…' : kind === 'none' ? 'Test connection' : 'Test again'}
                        </button>
                        {check !== undefined && (
                          <span role="status" data-testid="test-result" className={kind === 'changed' || kind === 'unavailable' ? 'inline-error' : 'muted'}>
                            {check === 'checking' ? checkingMessage : check.message}
                          </span>
                        )}
                      </div>
                    </li>
                  );
                })}
              </ul>
            </>
          )}
          {saved.invalidCount > 0 && (
            <p className="muted" data-testid="saved-workers-invalid">
              {saved.invalidCount} saved entr{saved.invalidCount === 1 ? 'y is' : 'ies are'} not a valid worker profile and {saved.invalidCount === 1 ? 'is' : 'are'} ignored.
            </p>
          )}
          {saved.truncated && (
            <p className="muted" role="note" data-testid="saved-workers-truncated">The folder has more entries than are read, so this list may be incomplete.</p>
          )}
          <small className="muted" data-testid="saved-workers-notice">{saved.notice}</small>
        </>
      )}
      <SshEnrollmentForm client={client} refreshSaved={load} />
    </section>
  );
}

/** Settings → Compute & Storage. */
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
          <p>Check training readiness and manage SSH worker connections.</p>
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
          <RuntimeApplyPanel />
          <SavedWorkersPanel client={client} />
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
      <EnginesPanel client={client} />
      <AgentsPanel client={client} />
    </>
  );
}
