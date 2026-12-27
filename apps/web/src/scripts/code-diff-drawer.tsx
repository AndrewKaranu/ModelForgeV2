import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  approveSandboxedScript,
  createSandboxedScript,
  executeSandboxedScript,
  listSandboxedScripts,
  promoteSandboxedScript,
  smokeTestSandboxedScript,
  updateSandboxedScript,
} from '../api/generated/runs';
import type { SandboxCapabilities, ScriptJobRecord } from '../api/generated/runs';
import type { Client as RunClient } from '../api/generated/runs/client';
import { problemFrom, request } from '../runs/run-data';
import { Badge, Time } from '../runs/status';

type JobType = ScriptJobRecord['job_type'];

function buildLineDiff(original: string, edited: string): { kind: 'same' | 'add' | 'del'; text: string }[] {
  const a = original.split('\n');
  const b = edited.split('\n');
  const out: { kind: 'same' | 'add' | 'del'; text: string }[] = [];
  const max = Math.max(a.length, b.length);
  for (let i = 0; i < max; i += 1) {
    const left = a[i];
    const right = b[i];
    if (left === right) {
      if (left !== undefined) out.push({ kind: 'same', text: `  ${left}` });
    } else {
      if (left !== undefined) out.push({ kind: 'del', text: `- ${left}` });
      if (right !== undefined) out.push({ kind: 'add', text: `+ ${right}` });
    }
  }
  return out;
}

export function CodeDiffDrawer({ runClient }: { runClient: RunClient }) {
  const [capabilities, setCapabilities] = useState<SandboxCapabilities | null>(null);
  const [scripts, setScripts] = useState<ScriptJobRecord[]>([]);
  const [templates, setTemplates] = useState<Record<string, string>>({});
  const [selected, setSelected] = useState<ScriptJobRecord | null>(null);
  const [title, setTitle] = useState('');
  const [jobType, setJobType] = useState<JobType>('scripted_train');
  const [draft, setDraft] = useState('');
  const [showDiff, setShowDiff] = useState(false);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState('');
  const [error, setError] = useState('');

  const load = useCallback(async (keepId?: string) => {
    try {
      const data = await request(
        AbortSignal.timeout(10000),
        'Could not load sandboxed scripts.',
        signal => listSandboxedScripts({ client: runClient, signal }),
      );
      setCapabilities(data.capabilities);
      setScripts(data.scripts);
      setTemplates(data.templates);
      const targetId = keepId ?? selected?.script_id ?? data.scripts[0]?.script_id;
      const found = targetId ? data.scripts.find(s => s.script_id === targetId) ?? null : null;
      if (found) {
        setSelected(found);
        setDraft(found.source_code);
      }
    } catch {
      // Non-fatal while controller is offline
    }
  }, [runClient, selected?.script_id]);

  useEffect(() => {
    void load();
  }, [load]);

  const diffLines = useMemo(() => {
    if (!selected) return [];
    const base = templates[selected.job_type] ?? '';
    return buildLineDiff(base, draft);
  }, [selected, templates, draft]);

  async function createNew() {
    if (busy) return;
    setBusy(true);
    setError('');
    setNotice('');
    try {
      const created = await request(
        AbortSignal.timeout(15000),
        'Could not create sandboxed script.',
        signal => createSandboxedScript({
          client: runClient,
          signal,
          body: {
            title: title.trim() || `Custom ${jobType}`,
            job_type: jobType,
            engine_id: jobType === 'ml_baseline' ? 'tabular_ml' : 'pytorch_sandbox',
          },
        }),
      );
      setTitle('');
      setSelected(created);
      setDraft(created.source_code);
      setNotice(`Created immutable script artifact ${created.script_id} (${created.sha256.slice(0, 8)}).`);
      await load(created.script_id);
    } catch (err) {
      setError(problemFrom(err, 'Could not create sandboxed script.').message);
    } finally {
      setBusy(false);
    }
  }

  async function saveDraft(approveAfter = false) {
    if (!selected || busy) return;
    setBusy(true);
    setError('');
    setNotice('');
    try {
      const updated = await request(
        AbortSignal.timeout(15000),
        'Could not update script source.',
        signal => updateSandboxedScript({
          client: runClient,
          signal,
          path: { script_id: selected.script_id },
          body: { source_code: draft, approve: approveAfter ? true : null },
        }),
      );
      setSelected(updated);
      setDraft(updated.source_code);
      setNotice(`Saved revision ${updated.sha256.slice(0, 10)}${updated.approved_by_user ? ' (approved)' : ''}.`);
      await load(updated.script_id);
    } catch (err) {
      setError(problemFrom(err, 'Could not update script source.').message);
    } finally {
      setBusy(false);
    }
  }

  async function approveScript() {
    if (!selected || busy) return;
    setBusy(true);
    setError('');
    setNotice('');
    try {
      const updated = await request(
        AbortSignal.timeout(15000),
        'Could not approve script.',
        signal => approveSandboxedScript({
          client: runClient,
          signal,
          path: { script_id: selected.script_id },
          body: { approved: true },
        }),
      );
      setSelected(updated);
      setNotice(`Approved script ${updated.script_id} (${updated.sha256.slice(0, 8)}).`);
      await load(updated.script_id);
    } catch (err) {
      setError(problemFrom(err, 'Could not approve script.').message);
    } finally {
      setBusy(false);
    }
  }

  async function runSmoke() {
    if (!selected || busy) return;
    setBusy(true);
    setError('');
    setNotice('');
    try {
      const res = await request(
        AbortSignal.timeout(130000),
        'Smoke test failed.',
        signal => smokeTestSandboxedScript({
          client: runClient,
          signal,
          path: { script_id: selected.script_id },
        }),
      );
      setSelected(res.script);
      setNotice(res.script.smoke_test_summary ?? 'Smoke test completed.');
      await load(res.script.script_id);
    } catch (err) {
      setError(problemFrom(err, 'Smoke test failed.').message);
    } finally {
      setBusy(false);
    }
  }

  async function runExecute() {
    if (!selected || busy) return;
    setBusy(true);
    setError('');
    setNotice('');
    try {
      const res = await request(
        AbortSignal.timeout(300000),
        'Sandboxed execution failed.',
        signal => executeSandboxedScript({
          client: runClient,
          signal,
          path: { script_id: selected.script_id },
          body: { allow_gpu: selected.job_type === 'scripted_train' },
        }),
      );
      setSelected(res.script);
      setNotice(res.script.last_run_summary ?? 'Execution completed.');
      await load(res.script.script_id);
    } catch (err) {
      setError(problemFrom(err, 'Sandboxed execution failed.').message);
    } finally {
      setBusy(false);
    }
  }

  async function promote() {
    if (!selected || busy) return;
    setBusy(true);
    setError('');
    setNotice('');
    try {
      const updated = await request(
        AbortSignal.timeout(15000),
        'Could not promote script to recipe.',
        signal => promoteSandboxedScript({
          client: runClient,
          signal,
          path: { script_id: selected.script_id },
          body: { display_name: selected.title },
        }),
      );
      setSelected(updated);
      setNotice(`Promoted to reusable local recipe ${updated.promoted_recipe_id}.`);
      await load(updated.script_id);
    } catch (err) {
      setError(problemFrom(err, 'Could not promote script to recipe.').message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="panel detail-panel" aria-labelledby="sandbox-scripts-heading" data-testid="code-diff-drawer" style={{ marginTop: 18 }}>
      <div className="section-heading">
        <div>
          <h2 id="sandbox-scripts-heading">Sandboxed Script Studio (Linux Bubblewrap + modelforge_sdk)</h2>
          <p>
            Author or review agent-generated Python scripts for data transforms, custom evaluators, ML baselines, and custom PyTorch training.
          </p>
        </div>
        {capabilities && (
          <Badge
            label={capabilities.available ? `bwrap ready (${capabilities.bwrap_version ?? 'Linux'})` : `Sandbox unavailable (${capabilities.platform})`}
            tone={capabilities.available ? 'good' : 'warning'}
          />
        )}
      </div>

      {capabilities && !capabilities.available && (
        <p className="detail-note" style={{ marginTop: 8 }}>{capabilities.detail}</p>
      )}

      <div className="doctor-controls" style={{ marginTop: 12 }}>
        <label>
          Job type
          <select value={jobType} onChange={event => setJobType(event.target.value as JobType)}>
            <option value="scripted_train">Custom PyTorch Training (2-step smoke gate)</option>
            <option value="dataset_transform">Dataset Transform (immutable child version)</option>
            <option value="custom_eval">Custom Evaluator (zero train visibility)</option>
            <option value="ml_baseline">Classical ML Baseline (CPU sandbox)</option>
          </select>
        </label>
        <label>
          Script title
          <input
            placeholder="e.g. Qwen custom loss loop"
            value={title}
            onChange={event => setTitle(event.target.value)}
          />
        </label>
        <button type="button" className="button button-primary" disabled={busy} onClick={() => void createNew()}>
          New Sandboxed Script
        </button>
      </div>

      {scripts.length > 0 && (
        <label style={{ display: 'flex', flexDirection: 'column', gap: 4, marginTop: 12, fontSize: '0.86rem' }}>
          Saved script artifacts
          <select
            value={selected?.script_id ?? ''}
            onChange={event => {
              const found = scripts.find(s => s.script_id === event.target.value) ?? null;
              setSelected(found);
              if (found) setDraft(found.source_code);
            }}
          >
            {scripts.map(s => (
              <option key={s.script_id} value={s.script_id}>
                {s.title} · {s.job_type} ({s.sha256.slice(0, 8)})
              </option>
            ))}
          </select>
        </label>
      )}

      {notice && <p className="detail-note" role="status" style={{ marginTop: 10 }}>{notice}</p>}
      {error && <p className="error-banner" role="alert" style={{ marginTop: 10 }}>{error}</p>}

      {selected && (
        <div style={{ marginTop: 14 }} data-testid="selected-script-card">
          <div className="verdict-header">
            <h3>
              {selected.title} · <code>{selected.sha256.slice(0, 10)}</code>
            </h3>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              <Badge label={selected.approved_by_user ? 'Approved' : 'Needs approval'} tone={selected.approved_by_user ? 'good' : 'warning'} />
              <Badge
                label={`Smoke test: ${selected.smoke_test_status ?? 'not_run'}`}
                tone={selected.smoke_test_status === 'passed' ? 'good' : selected.smoke_test_status === 'failed' ? 'bad' : 'neutral'}
              />
              {selected.promoted_recipe_id && <Badge label={`Recipe: ${selected.promoted_recipe_id}`} tone="good" />}
            </div>
          </div>

          <p className="detail-note" style={{ marginTop: 4 }}>
            Updated <Time at={selected.updated_at} /> · Engine <code>{selected.engine_id}</code>
          </p>

          <div className="agent-citations" style={{ marginTop: 8 }}>
            {(selected.sandbox_permissions ?? []).map(perm => (
              <span key={perm} className="agent-role-pill">{perm}</span>
            ))}
          </div>

          <div className="agent-actions-row" style={{ marginTop: 10 }}>
            <button type="button" className="button button-secondary" onClick={() => setShowDiff(v => !v)}>
              {showDiff ? 'Edit Python Source' : 'View Unified Diff'}
            </button>
            <button type="button" className="button button-secondary" disabled={busy} onClick={() => void saveDraft(false)}>
              Save Revision
            </button>
            <button type="button" className="button button-secondary" disabled={busy} onClick={() => void approveScript()}>
              Approve Script
            </button>
            <button type="button" className="button button-secondary" disabled={busy} onClick={() => void runSmoke()}>
              Run Smoke Test
            </button>
            <button
              type="button"
              className="button button-primary"
              disabled={busy || !selected.approved_by_user || (selected.job_type === 'scripted_train' && selected.smoke_test_status !== 'passed')}
              onClick={() => void runExecute()}
            >
              Approve &amp; Execute
            </button>
            {selected.job_type === 'scripted_train' && (
              <button
                type="button"
                className="button button-secondary"
                disabled={busy || selected.last_run_status !== 'succeeded'}
                onClick={() => void promote()}
              >
                Save as Recipe
              </button>
            )}
          </div>

          {showDiff ? (
            <pre className="agent-code-block" style={{ marginTop: 10 }} data-testid="script-unified-diff">
              <code>{diffLines.map(l => l.text).join('\n')}</code>
            </pre>
          ) : (
            <textarea
              aria-label="Sandboxed Python script source"
              rows={12}
              style={{ width: '100%', marginTop: 10, fontFamily: 'monospace', fontSize: '0.82rem', padding: 10, borderRadius: 8, border: '1px solid var(--line)' }}
              value={draft}
              onChange={event => setDraft(event.target.value)}
            />
          )}

          {selected.smoke_test_summary && (
            <p className="detail-note" style={{ marginTop: 8 }}><strong>Smoke test:</strong> {selected.smoke_test_summary}</p>
          )}
          {selected.last_run_summary && (
            <p className="detail-note" style={{ marginTop: 4 }}><strong>Last execution:</strong> {selected.last_run_summary}</p>
          )}
        </div>
      )}
    </section>
  );
}
