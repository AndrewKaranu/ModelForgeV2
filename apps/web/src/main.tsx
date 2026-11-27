import { StrictMode, useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import './styles.css';

const statusMessages = {
  checking: 'Connecting to the local controller…',
  connected: 'Local controller connected',
  unavailable: 'Local controller unavailable. Start the API and reload this page.',
};

function App() {
  const [status, setStatus] = useState<keyof typeof statusMessages>('checking');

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

  return (
    <main>
      <h1>ModelForge</h1>
      <p role="status">{statusMessages[status]}</p>
    </main>
  );
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
