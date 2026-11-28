import { StrictMode, useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { Datasets, SavedVersion } from './data/datasets';
import { dataPath, importPath, parseVersionPath } from './data/dataset-ui';
import { createFixtureClient } from './data/fixture-client';
import { ImportDataset } from './data/import-dataset';
import './styles.css';

const statusMessages = {
  checking: 'Checking local controller…',
  connected: 'Local controller connected',
  unavailable: 'Local controller offline',
};

function App() {
  const [status, setStatus] = useState<keyof typeof statusMessages>('checking');
  const [route, setRoute] = useState(window.location.hash || dataPath);
  const [client] = useState(() => createFixtureClient(
    window.localStorage, new URLSearchParams(window.location.search).get('fixture') === 'save-failure',
  ));

  useEffect(() => {
    const navigate = () => setRoute(window.location.hash || dataPath);
    window.addEventListener('hashchange', navigate);
    return () => window.removeEventListener('hashchange', navigate);
  }, []);

  useEffect(() => window.scrollTo(0, 0), [route]);

  useEffect(() => {
    const controller = new AbortController();

    async function checkHealth() {
      try {
        const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(5000)]);
        const response = await fetch('/api/health', { signal });
        if (!response.ok || (await response.json()).status !== 'ok') {
          throw new Error('Unexpected health response');
        }
        setStatus('connected');
      } catch {
        if (!controller.signal.aborted) {
          setStatus('unavailable');
        }
      }
    }

    void checkHealth();
    return () => controller.abort();
  }, []);

  const version = parseVersionPath(route);
  const importing = route === importPath;
  return (
    <div className="workbench">
      <header className="topbar">
        <a className="brand" href={dataPath}><span className="brand-mark" aria-hidden="true">M</span>ModelForge</a>
        <span className="topbar-separator" aria-hidden="true" />
        <span className="topbar-section">Data workbench</span>
        <span role="status" className={`controller controller-${status}`}><i aria-hidden="true" />{statusMessages[status]}</span>
      </header>
      <div className="workspace">
        <aside className="sidebar">
          <nav aria-label="Data workbench">
            <a href={dataPath} aria-current={!importing ? 'page' : undefined}><span className="nav-datasets" aria-hidden="true" />Datasets</a>
            <a href={importPath} aria-current={importing ? 'page' : undefined}><span className="nav-add" aria-hidden="true">+</span>Import dataset</a>
          </nav>
        </aside>
        <main id="main-content" className="workspace-content">
          <div className="fixture-notice"><span><i aria-hidden="true" /> Fixture mode</span><p>Sample data only. Saves stay in this browser.</p></div>
          {importing ? <ImportDataset client={client} />
            : version ? <SavedVersion key={route} client={client} path={version} />
            : <Datasets client={client} />}
        </main>
      </div>
    </div>
  );
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
