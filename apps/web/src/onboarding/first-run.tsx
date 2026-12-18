import { useEffect, useRef, useState } from 'react';
import { importPath } from '../data/dataset-ui';
import { evaluatePath } from '../evaluation/evaluation-data';
import { runsPath, startPath } from '../runs/run-ui';
import { computePath } from '../settings/compute-data';

export const firstRunPath = '#/first-run';

const startCommand = 'uv run --locked modelforge start';
declare const __MODELFORGE_DOCS_REVISION__: string | null;
const docsRevision = __MODELFORGE_DOCS_REVISION__;
const docs = `https://github.com/AndrewKaranu/ModelForgeV2/blob/${docsRevision ?? 'main'}/docs`;
const example = '{"messages":[{"role":"user","content":"When does the library open?"},{"role":"assistant","content":"It opens at nine."}]}';

function DocsLink({ file, label }: { file: 'development.md' | 'ssh-workers.md'; label: string }) {
  return <a href={`${docs}/${file}`} target="_blank" rel="noopener noreferrer">
    {label} ({docsRevision ? 'GitHub, opens in a new tab' : 'latest online version on GitHub, opens in a new tab'})
  </a>;
}

export function FirstRun({ controller }: { controller: 'checking' | 'connected' | 'unavailable' }) {
  const heading = useRef<HTMLHeadingElement>(null);
  const [setupChoice, setSetupChoice] = useState<boolean | null>(null);
  const setupOpen = setupChoice ?? (controller === 'unavailable');
  useEffect(() => { heading.current?.focus({ preventScroll: true }); }, []);

  return (
    <>
      <div className="page-heading">
        <div>
          <h1 ref={heading} tabIndex={-1}>First run</h1>
          <p>Set up compute, save a dataset, train an adapter, and check what it learned.</p>
        </div>
      </div>
      <section className="panel detail-panel" aria-label="First-run steps">
        {controller === 'unavailable' && (
          <p className="notice">The local controller isn’t responding. Keep the terminal running, wait for
            <strong> ModelForge is ready</strong>, and open the address it prints.</p>
        )}
        <p>ModelForge runs locally and doesn’t require an account. Keep the browser pointed at the local
          controller; its loopback checks aren’t a sign-in system.</p>
        <details open={setupOpen}>
          <summary onClick={event => {
            // Native summary activation also covers keyboard and assistive technology. Only an
            // activation, not a programmatic open from the health status, records a choice.
            event.preventDefault();
            setSetupChoice(!setupOpen);
          }}>Start the local controller</summary>
          <p>From the repository root, after installing uv and the Node.js version in <code>.node-version</code>:</p>
          <pre className="compute-command"><code>{`uv python install
uv sync --locked
npm --prefix apps/web ci
npm --prefix apps/web run build
uv run --locked modelforge check
${startCommand}`}</code></pre>
          <p>Open <code>http://127.0.0.1:8000</code> when ModelForge says it’s ready, or use the printed address if you changed the port.
            {' '}<DocsLink file="development.md" label="Read the full setup guide" />.</p>
        </details>

        <h2 className="detail-subheading">1. Check compute</h2>
        <p>You can import and review data without a training runtime. Local training needs Linux x86-64
          (or WSL2), an NVIDIA GPU and the locked training runtime. A connected controller, a detected GPU
          and a passed CUDA test are different from a successful training run.</p>
        <p>Using another machine? Saving or testing an SSH worker verifies the connection and identity only.
          Don’t assume it can launch training. <DocsLink file="ssh-workers.md" label="Read the SSH worker guide" />.</p>
        <p><a className="button button-secondary" href={computePath}>Open Compute &amp; Storage</a></p>

        <h2 className="detail-subheading">2. Save a dataset</h2>
        <p>Import a UTF-8 Messages or Alpaca JSONL file. Review the accepted and rejected rows, then save a version.
          Set aside separate examples if you want to measure results on data the model didn’t train on.</p>
        <details>
          <summary>See a Messages JSONL example</summary>
          <pre className="compute-command"><code>{example}</code></pre>
          <p>Put one conversation on each line. This example shows the format, not enough data for a useful model.</p>
        </details>
        <p><a className="button button-secondary" href={importPath}>Open dataset import</a></p>

        <h2 className="detail-subheading">3. Train an adapter</h2>
        <p>Once compute is configured, choose the saved training data and a recipe. Start with a short run,
          review the settings before queuing, and watch the run’s checks for any missing requirements.</p>
        <p><a className="button button-secondary" href={startPath}>Open Start a run</a></p>

        <h2 className="detail-subheading">4. Evaluate and export</h2>
        <p>When training succeeds, open the run’s <strong>Model</strong> tab to download its adapter ZIP.
          To measure improvement, evaluate the base model and the adapter on the same held-out version and
          with matching settings, then open their comparison from the adapter’s evaluation results.</p>
        <div className="recovery-actions">
          <a className="button button-secondary" href={runsPath}>Open Runs</a>
          <a className="button button-secondary" href={evaluatePath}>Open evaluation setup</a>
        </div>
      </section>
    </>
  );
}
