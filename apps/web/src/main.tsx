import { StrictMode, useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { createClient } from './api/generated/dataset-import/client';
import { createClient as createRunClient } from './api/generated/runs/client';
import { AgentStudioDrawer } from './agents/agent-studio-drawer';
import { Datasets, SavedVersion } from './data/datasets';
import { dataPath, importPath, parseVersionPath } from './data/dataset-ui';
import { ImportDataset } from './data/import-dataset';
import { BlindReview } from './evaluation/blind-review';
import { ComparisonPage } from './evaluation/comparison-page';
import { PromptPlayground, playgroundPath } from './evaluation/prompt-playground';
import { evaluatePath, parseEvaluationRoute } from './evaluation/evaluation-data';
import { experimentsPath, newExperimentPath, parseExperimentRoute } from './experiments/experiment-data';
import { ExperimentPage } from './experiments/experiment-page';
import { ExperimentNotFound, Experiments } from './experiments/experiments';
import { StartExperiment } from './experiments/start-experiment';
import { StartEvaluation } from './evaluation/start-evaluation';
import { ModelsPage, modelsPath } from './models/models-page';
import { FirstRun, firstRunPath } from './onboarding/first-run';
import { ComputePage } from './settings/compute-page';
import { computePath, parseSettingsRoute } from './settings/compute-data';
import { RunPage } from './runs/run-page';
import { parseRunRoute, runsPath, startPath } from './runs/run-ui';
import { StartRun } from './runs/start-run-page';
import { RunNotFound, Runs } from './runs/runs';
import { StudioHome, studioPath } from './studio/studio-home';
import './styles.css';
import './runs/runs.css';
import './evaluation/evaluation.css';
import './experiments/experiments.css';
import './settings/settings.css';
import './styles/studio.css';

const statusMessages = {
  checking: 'Checking local controller…',
  connected: 'Local controller connected',
  unavailable: 'Local controller offline',
};

const client = createClient({ baseUrl: window.location.origin, cache: 'no-store' });
const runClient = createRunClient({ baseUrl: window.location.origin, cache: 'no-store' });

function App() {
  const [status, setStatus] = useState<keyof typeof statusMessages>('checking');
  const [route, setRoute] = useState(window.location.hash || studioPath);
  const [agentOpen, setAgentOpen] = useState(false);

  useEffect(() => {
    const navigate = () => setRoute(window.location.hash || studioPath);
    window.addEventListener('hashchange', navigate);
    return () => window.removeEventListener('hashchange', navigate);
  }, []);

  const studio = route === studioPath || route === '#/';
  const models = route === modelsPath;
  const playground = route === playgroundPath || route.startsWith(`${playgroundPath}?`);
  const runRoute = parseRunRoute(route);
  const evaluationRoute = parseEvaluationRoute(route);
  const experimentRoute = parseExperimentRoute(route);
  const settingsRoute = parseSettingsRoute(route);
  // Changing a run's tab keeps the page where it is. Opening another page or run starts at the top.
  const page = runRoute?.page === 'run' ? `run:${runRoute.runId}` : route;
  useEffect(() => {
    window.scrollTo(0, 0);
  }, [page]);

  useEffect(() => {
    const controller = new AbortController();
    let nextCheck: number | undefined;

    async function checkHealth() {
      try {
        const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(5000)]);
        const response = await fetch('/api/health', { signal, cache: 'no-store' });
        if (!response.ok || (await response.json()).status !== 'ok') {
          throw new Error('Unexpected health response');
        }
        if (!controller.signal.aborted) setStatus('connected');
      } catch {
        if (!controller.signal.aborted) {
          setStatus('unavailable');
        }
      } finally {
        if (!controller.signal.aborted) nextCheck = window.setTimeout(checkHealth, 3000);
      }
    }

    void checkHealth();
    return () => {
      controller.abort();
      window.clearTimeout(nextCheck);
    };
  }, []);

  const version = parseVersionPath(route);
  const importing = route === importPath;
  const firstRun = route === firstRunPath;
  const inDatasets = importing || Boolean(version) || route === dataPath || route === `${dataPath}/`;
  const inExperiments = Boolean(experimentRoute) || Boolean(runRoute);
  const inModels = models || playground || Boolean(evaluationRoute);
  return (
    <div className="workbench">
      <header className="topbar">
        <a className="brand" href={studioPath}><span className="brand-mark" aria-hidden="true">M</span>ModelForge</a>
        <span className="topbar-separator" aria-hidden="true" />
        <span className="topbar-section">Studio</span>
        <button
          type="button"
          className="agent-drawer-toggle"
          aria-expanded={agentOpen}
          data-testid="agent-studio-toggle"
          onClick={() => setAgentOpen(open => !open)}
        >
          Agent Studio
        </button>
        <span role="status" className={`controller controller-${status}`}><i aria-hidden="true" />{statusMessages[status]}</span>
      </header>
      <div className="workspace">
        <aside className="sidebar">
          <nav aria-label="Workbench">
            <a href={studioPath} aria-current={studio || firstRun ? 'page' : undefined}>Studio</a>
            <a href={experimentsPath} aria-current={inExperiments ? 'page' : undefined}><span className="nav-runs" aria-hidden="true" />Experiments</a>
            <a href={dataPath} aria-current={inDatasets ? 'page' : undefined}><span className="nav-datasets" aria-hidden="true" />Datasets</a>
            <a href={modelsPath} aria-current={inModels ? 'page' : undefined}><span className="nav-add" aria-hidden="true">◆</span>Models</a>
            <a href={computePath} aria-current={settingsRoute ? 'page' : undefined}><span className="nav-datasets" aria-hidden="true" />Compute &amp; Agents</a>
          </nav>
        </aside>
        <main id="main-content" className="workspace-content">
          {studio ? <StudioHome client={client} runClient={runClient} controller={status} />
            : models ? <ModelsPage client={runClient} />
            : firstRun ? <FirstRun controller={status} />
            : runRoute?.page === 'run' ? <RunPage key={runRoute.runId} client={runClient} datasetClient={client} runId={runRoute.runId} tab={runRoute.tab} />
            : runRoute?.page === 'list' ? <Runs client={runClient} />
            : runRoute?.page === 'start' ? <StartRun client={client} runClient={runClient} />
            : runRoute ? <RunNotFound message="This page doesn’t exist." />
            : evaluationRoute?.page === 'start' ? <StartEvaluation key={route} client={client} runClient={runClient} adapter={evaluationRoute.adapter} route={route} />
            : playground ? <PromptPlayground key={route} client={runClient} route={route} />
            : evaluationRoute?.page === 'blind' ? <BlindReview key={route} client={client} runClient={runClient} base={evaluationRoute.base} tuned={evaluationRoute.tuned} />
            : evaluationRoute?.page === 'compare' ? <ComparisonPage key={route} client={client} runClient={runClient} base={evaluationRoute.base} tuned={evaluationRoute.tuned} />
            : evaluationRoute ? <RunNotFound message="This evaluation page doesn’t exist." />
            : experimentRoute?.page === 'list' ? <Experiments client={runClient} />
            : experimentRoute?.page === 'start' ? <StartExperiment key={route} client={client} runClient={runClient} revise={experimentRoute.revise} route={route} />
            : experimentRoute?.page === 'experiment' ? <ExperimentPage key={route} client={client} runClient={runClient} revisionId={experimentRoute.revisionId} />
            : experimentRoute ? <ExperimentNotFound />
            : settingsRoute?.page === 'compute' ? <ComputePage client={runClient} />
            : settingsRoute ? <RunNotFound message="This settings page doesn’t exist." />
            : importing ? <ImportDataset client={client} />
            : version ? <SavedVersion key={route} client={client} path={version} />
            : <Datasets client={client} />}
        </main>
      </div>
      <AgentStudioDrawer
        runClient={runClient}
        open={agentOpen}
        onClose={() => setAgentOpen(false)}
        datasetId={version?.dataset_id}
        versionId={version?.version_id}
        experimentRevisionId={experimentRoute?.page === 'experiment' ? experimentRoute.revisionId : undefined}
      />
    </div>
  );
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
