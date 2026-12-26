import { useCallback, useEffect, useState } from 'react';
import {
  deleteAgentSecret,
  discoverAgentBackends,
  setAgentSecret,
} from '../api/generated/runs';
import type { AgentDiscoveryResponse, ProviderSecretStatus } from '../api/generated/runs';
import type { Client } from '../api/generated/runs/client';
import { problemFrom, request } from '../runs/run-data';
import { Badge } from '../runs/status';

function backendTone(status: string): 'good' | 'warning' | 'neutral' {
  if (status === 'available') return 'good';
  if (status === 'mcp_recommended' || status === 'requires_key') return 'warning';
  return 'neutral';
}

export function AgentsPanel({ client }: { client: Client }) {
  const [discovery, setDiscovery] = useState<AgentDiscoveryResponse | null>(null);
  const [provider, setProvider] = useState<ProviderSecretStatus['provider']>('openrouter');
  const [apiKey, setApiKey] = useState('');
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState('');
  const [error, setError] = useState('');

  const load = useCallback(async () => {
    try {
      const data = await request(
        AbortSignal.timeout(10000),
        'Could not load agent backends.',
        signal => discoverAgentBackends({ client, signal }),
      );
      setDiscovery(data);
    } catch (err) {
      setError(problemFrom(err, 'Could not load agent backends.').message);
    }
  }, [client]);

  useEffect(() => {
    void load();
  }, [load]);

  async function saveKey() {
    if (!apiKey.trim() || busy) return;
    setBusy(true);
    setError('');
    setNotice('');
    try {
      await request(
        AbortSignal.timeout(10000),
        'Could not save API key.',
        signal => setAgentSecret({ client, signal, body: { provider, api_key: apiKey.trim() } }),
      );
      setApiKey('');
      setNotice(`Saved ${provider} API key locally with 0600 permissions.`);
      await load();
    } catch (err) {
      setError(problemFrom(err, 'Could not save API key.').message);
    } finally {
      setBusy(false);
    }
  }

  async function removeKey(target: ProviderSecretStatus['provider']) {
    if (busy) return;
    setBusy(true);
    setError('');
    setNotice('');
    try {
      await request(
        AbortSignal.timeout(10000),
        'Could not remove API key.',
        signal => deleteAgentSecret({ client, signal, path: { provider: target } }),
      );
      setNotice(`Removed local ${target} API key.`);
      await load();
    } catch (err) {
      setError(problemFrom(err, 'Could not remove API key.').message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="panel" aria-labelledby="agents-settings-heading" data-testid="agents-settings-panel" style={{ marginTop: 18 }}>
      <div className="section-heading">
        <div>
          <h2 id="agents-settings-heading">Subscription-First Agents &amp; MCP</h2>
          <p>{discovery?.compliance_notice ?? 'Connect Claude Code, Codex CLI, Gemini CLI, or Cursor via `modelforge mcp`, or use embedded `codex app-server`, ACP, or explicit API keys.'}</p>
        </div>
      </div>

      {discovery && (
        <>
          <h3 style={{ marginTop: 16 }}>Detected Local &amp; API Backends</h3>
          <ul className="compute-list" data-testid="agent-backends-list">
            {discovery.backends.map(b => (
              <li key={b.backend_id}>
                <div className="compute-row">
                  <strong>{b.display_name}</strong>
                  <Badge label={b.status.replace(/_/g, ' ')} tone={backendTone(b.status)} />
                </div>
                <p>{b.policy_note}</p>
                {b.binary_path && <small className="muted">Detected binary: <code>{b.binary_path}</code></small>}
              </li>
            ))}
          </ul>

          <h3 style={{ marginTop: 18 }}>One-Click MCP Connect (Claude Code · Codex · Gemini · Cursor)</h3>
          <div className="mcp-guide-grid" data-testid="mcp-guides">
            {discovery.mcp_guides.map(guide => (
              <article key={guide.client} className="mcp-guide-card">
                <div className="compute-row">
                  <strong>{guide.display_name}</strong>
                  <Badge label={guide.installed ? 'CLI detected' : 'Not on PATH'} tone={guide.installed ? 'good' : 'neutral'} />
                </div>
                <pre className="compute-command"><code>{guide.cli_command}</code></pre>
                <details className="audit-drawer">
                  <summary><span>Config snippet ({guide.config_path_hint})</span></summary>
                  <div className="audit-drawer-body">
                    <pre className="compute-command"><code>{guide.config_snippet}</code></pre>
                  </div>
                </details>
                <small className="muted">{guide.notes}</small>
              </article>
            ))}
          </div>

          <h3 style={{ marginTop: 18 }}>Optional Provider API Keys (Local 0600 Store)</h3>
          <div className="doctor-controls" style={{ marginTop: 8 }}>
            <label>
              Provider
              <select value={provider} onChange={event => setProvider(event.target.value as ProviderSecretStatus['provider'])}>
                <option value="openrouter">OpenRouter (OPENROUTER_API_KEY)</option>
                <option value="anthropic">Anthropic API (ANTHROPIC_API_KEY)</option>
                <option value="openai">OpenAI API (OPENAI_API_KEY)</option>
                <option value="openai_compatible">Local OpenAI-Compatible</option>
              </select>
            </label>
            <label>
              API key
              <input
                type="password"
                placeholder="sk-..."
                value={apiKey}
                onChange={event => setApiKey(event.target.value)}
              />
            </label>
            <button type="button" className="button button-secondary" disabled={busy || apiKey.trim().length < 6} onClick={() => void saveKey()}>
              Save Key
            </button>
          </div>

          {notice && <p className="detail-note" role="status" style={{ marginTop: 8 }}>{notice}</p>}
          {error && <p className="error-banner" role="alert" style={{ marginTop: 8 }}>{error}</p>}

          <ul className="compute-list" style={{ marginTop: 10 }}>
            {discovery.secrets.map(s => (
              <li key={s.provider}>
                <div className="compute-row">
                  <span><strong>{s.provider}</strong> (<code>{s.env_var}</code>)</span>
                  <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
                    <Badge
                      label={s.configured ? `${s.source} (${s.hint ?? 'set'})` : 'Not configured'}
                      tone={s.configured ? 'good' : 'neutral'}
                    />
                    {s.source === 'local_store' && (
                      <button type="button" className="button button-secondary" disabled={busy} onClick={() => void removeKey(s.provider)}>
                        Remove
                      </button>
                    )}
                  </div>
                </div>
              </li>
            ))}
          </ul>
        </>
      )}
    </section>
  );
}
