import { useCallback, useEffect, useState } from 'react';
import {
  createAgentSession,
  discoverAgentBackends,
  getAgentSession,
  listAgentSessions,
  resolveAgentPermission,
  runAgentTurn,
} from '../api/generated/runs';
import type {
  AgentBackendInfo,
  AgentPermissionRequest,
  AgentSession,
  AuditVerdict,
} from '../api/generated/runs';
import type { Client as RunClient } from '../api/generated/runs/client';
import { problemFrom, request } from '../runs/run-data';
import { Badge, Time } from '../runs/status';
import './agent-studio.css';

const roleLabels: Record<AgentSession['active_role'], string> = {
  researcher: 'Researcher',
  coder: 'Coder',
  auditor: 'Independent Auditor',
};

function verdictTone(status: string): 'good' | 'warning' | 'bad' | 'neutral' {
  if (status === 'pass') return 'good';
  if (status === 'veto') return 'bad';
  if (status === 'warn') return 'warning';
  return 'neutral';
}

function PermissionCard({
  permission,
  busy,
  onResolve,
}: {
  permission: AgentPermissionRequest;
  busy: boolean;
  onResolve: (permissionId: string, decision: 'approve' | 'edit' | 'reject', editedCode?: string) => Promise<void>;
}) {
  const [editing, setEditing] = useState(false);
  const [draftCode, setDraftCode] = useState(permission.script?.source_code ?? '');

  const isPending = permission.status === 'pending';
  const cardClass = isPending
    ? 'agent-permission-card'
    : permission.status === 'rejected'
      ? 'agent-permission-card rejected'
      : 'agent-permission-card resolved';

  return (
    <article className={cardClass} data-testid={`permission-card-${permission.kind}`} data-status={permission.status}>
      <div className="agent-turn-meta">
        <strong>{permission.title}</strong>
        <Badge
          label={permission.status === 'pending' ? 'Approval needed' : permission.status}
          tone={permission.status === 'rejected' ? 'bad' : isPending ? 'warning' : 'good'}
        />
      </div>
      <p style={{ margin: 0, fontSize: '0.88rem' }}>{permission.summary}</p>

      {permission.proposal && (
        <dl className="facts" style={{ margin: 0, fontSize: '0.82rem' }}>
          <div><dt>Method</dt><dd><code>{permission.proposal.method}</code></dd></div>
          <div><dt>Engine</dt><dd><code>{permission.proposal.recommended_engine}</code></dd></div>
          <div><dt>Metric</dt><dd><code>{permission.proposal.primary_metric}</code></dd></div>
          <div><dt>Splits</dt><dd>{permission.proposal.split_plan}</dd></div>
        </dl>
      )}

      {permission.script && (
        <>
          <div className="agent-citations">
            {(permission.script.sandbox_permissions ?? []).map(item => (
              <span key={item} className="agent-role-pill">{item}</span>
            ))}
          </div>
          {editing ? (
            <textarea
              rows={8}
              style={{ width: '100%', fontFamily: 'monospace', fontSize: '0.78rem', padding: 8, borderRadius: 6 }}
              value={draftCode}
              onChange={event => setDraftCode(event.target.value)}
            />
          ) : (
            <pre className="agent-code-block"><code>{permission.script.source_code}</code></pre>
          )}
        </>
      )}

      {isPending && (
        <div className="agent-actions-row">
          <button
            type="button"
            className="button button-primary"
            disabled={busy}
            onClick={() => void onResolve(permission.permission_id, editing ? 'edit' : 'approve', editing ? draftCode : undefined)}
          >
            {editing ? 'Save Edit & Approve' : 'Approve'}
          </button>
          {permission.script && !editing && (
            <button
              type="button"
              className="button button-secondary"
              disabled={busy}
              onClick={() => setEditing(true)}
            >
              Edit Script
            </button>
          )}
          <button
            type="button"
            className="button button-secondary"
            disabled={busy}
            onClick={() => void onResolve(permission.permission_id, 'reject')}
          >
            Reject
          </button>
        </div>
      )}
    </article>
  );
}

function VerdictCard({ verdict }: { verdict: AuditVerdict }) {
  return (
    <article
      className={`agent-verdict-card ${verdict.status}`}
      data-testid="auditor-verdict"
      data-status={verdict.status}
    >
      <div className="agent-turn-meta">
        <strong>Independent Auditor Verdict</strong>
        <Badge
          label={verdict.status === 'veto' ? 'VETO · Promotion Blocked' : verdict.status.toUpperCase()}
          tone={verdictTone(verdict.status)}
        />
      </div>
      <p style={{ margin: 0, fontSize: '0.88rem' }}>{verdict.summary}</p>
      <small className="muted">
        Zero-shared-history session · Recommendation: <code>{verdict.recommendation}</code> · Repair {verdict.repair_iteration}/{verdict.max_repair_iterations}
      </small>
      {(verdict.issues ?? []).length > 0 && (
        <ul style={{ margin: 0, paddingLeft: 18, fontSize: '0.84rem' }}>
          {(verdict.issues ?? []).map((issue, idx) => <li key={idx}>{issue}</li>)}
        </ul>
      )}
      {(verdict.grounded_claims ?? []).length > 0 && (
        <ul style={{ margin: 0, paddingLeft: 18, fontSize: '0.82rem' }}>
          {(verdict.grounded_claims ?? []).map((c, idx) => (
            <li key={idx}>
              [{c.verified ? 'Verified' : 'Ungrounded'}] {c.claim} <code>({c.receipt_source})</code>
            </li>
          ))}
        </ul>
      )}
    </article>
  );
}

export function AgentStudioDrawer({
  runClient,
  open,
  onClose,
  datasetId,
  versionId,
  experimentRevisionId,
}: {
  runClient: RunClient;
  open: boolean;
  onClose: () => void;
  datasetId?: string;
  versionId?: string;
  experimentRevisionId?: string;
}) {
  const [backends, setBackends] = useState<AgentBackendInfo[]>([]);
  const [sessions, setSessions] = useState<AgentSession[]>([]);
  const [active, setActive] = useState<AgentSession | null>(null);
  const [backendId, setBackendId] = useState<AgentBackendInfo['backend_id']>('local_deterministic');
  const [goal, setGoal] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  const refresh = useCallback(async (selectedId?: string) => {
    try {
      const [disc, list] = await Promise.all([
        request(AbortSignal.timeout(10000), 'Agent backends could not be loaded.', signal => discoverAgentBackends({ client: runClient, signal })),
        request(AbortSignal.timeout(10000), 'Agent sessions could not be loaded.', signal => listAgentSessions({ client: runClient, signal })),
      ]);
      setBackends(disc.backends);
      setSessions(list.sessions);
      const targetId = selectedId ?? active?.session_id ?? list.sessions[0]?.session_id;
      if (targetId) {
        const found = list.sessions.find(s => s.session_id === targetId) ?? null;
        setActive(found);
      }
    } catch {
      // Non-fatal while offline
    }
  }, [runClient, active?.session_id]);

  useEffect(() => {
    if (open) void refresh();
  }, [open, refresh]);

  if (!open) return null;

  async function startSession() {
    if (busy || !goal.trim()) return;
    setBusy(true);
    setError('');
    try {
      const created = await request(
        AbortSignal.timeout(15000),
        'Could not create Agent Studio session.',
        signal => createAgentSession({
          client: runClient,
          signal,
          body: {
            goal: goal.trim(),
            backend_id: backendId,
            dataset_id: datasetId ?? null,
            version_id: versionId ?? null,
            experiment_revision_id: experimentRevisionId ?? null,
          },
        }),
      );
      setGoal('');
      setActive(created);
      await refresh(created.session_id);
      // Immediately run Researcher proposal turn for smooth UX
      await runRoleTurn(created.session_id, 'researcher');
    } catch (err) {
      setError(problemFrom(err, 'Could not start Agent Studio session.').message);
    } finally {
      setBusy(false);
    }
  }

  async function runRoleTurn(sessionId: string, role: 'researcher' | 'coder' | 'auditor') {
    setBusy(true);
    setError('');
    try {
      await request(
        AbortSignal.timeout(60000),
        `Could not run ${role} turn.`,
        signal => runAgentTurn({
          client: runClient,
          signal,
          path: { session_id: sessionId },
          body: {
            role,
            experiment_revision_id: experimentRevisionId ?? active?.experiment_revision_id ?? null,
          },
        }),
      );
      const updated = await request(
        AbortSignal.timeout(10000),
        'Could not reload session.',
        signal => getAgentSession({ client: runClient, signal, path: { session_id: sessionId } }),
      );
      setActive(updated);
      setSessions(prev => [updated, ...prev.filter(s => s.session_id !== updated.session_id)]);
    } catch (err) {
      setError(problemFrom(err, `Could not run ${role} turn.`).message);
    } finally {
      setBusy(false);
    }
  }

  async function handlePermission(permissionId: string, decision: 'approve' | 'edit' | 'reject', editedCode?: string) {
    if (!active || busy) return;
    setBusy(true);
    setError('');
    try {
      await request(
        AbortSignal.timeout(15000),
        'Could not resolve permission request.',
        signal => resolveAgentPermission({
          client: runClient,
          signal,
          path: { session_id: active.session_id, permission_id: permissionId },
          body: {
            decision,
            edited_source_code: editedCode ?? null,
          },
        }),
      );
      const updated = await request(
        AbortSignal.timeout(10000),
        'Could not reload session.',
        signal => getAgentSession({ client: runClient, signal, path: { session_id: active.session_id } }),
      );
      setActive(updated);
      setSessions(prev => [updated, ...prev.filter(s => s.session_id !== updated.session_id)]);
    } catch (err) {
      setError(problemFrom(err, 'Could not resolve permission request.').message);
    } finally {
      setBusy(false);
    }
  }

  const hasApprovedProposal = Boolean(
    (active?.permissions ?? []).some(p => p.kind === 'proposal_approval' && (p.status === 'approved' || p.status === 'edited')),
  );

  return (
    <aside className="agent-drawer" aria-label="Agent Studio" data-testid="agent-studio-drawer">
      <div className="agent-drawer-header">
        <div>
          <h2>Agent Studio</h2>
          <small className="muted">Role-isolated Researcher → Coder → Independent Auditor</small>
        </div>
        <button type="button" className="button button-secondary" onClick={onClose}>Close</button>
      </div>

      <div className="agent-drawer-body">
        <div className="agent-role-bar" aria-label="Role stages">
          {(['researcher', 'coder', 'auditor'] as const).map(r => (
            <span key={r} className={`agent-role-pill${active?.active_role === r ? ' active' : ''}`}>
              {roleLabels[r]}
            </span>
          ))}
        </div>

        <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: '0.84rem' }}>
          Agent backend
          <select
            value={backendId}
            onChange={event => setBackendId(event.target.value as AgentBackendInfo['backend_id'])}
          >
            {(backends.length > 0 ? backends : [{ backend_id: 'local_deterministic', display_name: 'Local Deterministic Orchestrator (Offline)', status: 'available' } as AgentBackendInfo]).map(b => (
              <option key={b.backend_id} value={b.backend_id}>
                {b.display_name} ({b.status})
              </option>
            ))}
          </select>
        </label>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
          <label htmlFor="agent-goal-input" style={{ fontSize: '0.84rem', fontWeight: 600 }}>New ML goal</label>
          <textarea
            id="agent-goal-input"
            rows={2}
            placeholder="e.g. Fine-tune a ticket classifier on Support tickets and verify Macro-F1..."
            value={goal}
            onChange={event => setGoal(event.target.value)}
            style={{ width: '100%', padding: 8, borderRadius: 6, border: '1px solid var(--line)', fontFamily: 'inherit' }}
          />
          <button
            type="button"
            className="button button-primary"
            disabled={busy || !goal.trim()}
            onClick={() => void startSession()}
          >
            {busy ? 'Working…' : 'Start Researcher Session'}
          </button>
        </div>

        {sessions.length > 1 && (
          <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: '0.84rem' }}>
            Saved sessions
            <select
              value={active?.session_id ?? ''}
              onChange={event => setActive(sessions.find(s => s.session_id === event.target.value) ?? null)}
            >
              {sessions.map(s => (
                <option key={s.session_id} value={s.session_id}>{s.title} ({s.active_role})</option>
              ))}
            </select>
          </label>
        )}

        {error && <p className="error-banner" role="alert">{error}</p>}

        {active && (
          <>
            <div className="agent-actions-row">
              <button
                type="button"
                className="button button-secondary"
                disabled={busy}
                onClick={() => void runRoleTurn(active.session_id, 'researcher')}
              >
                Run Researcher
              </button>
              <button
                type="button"
                className="button button-secondary"
                disabled={busy || !hasApprovedProposal}
                onClick={() => void runRoleTurn(active.session_id, 'coder')}
              >
                Draft Coder Script
              </button>
              <button
                type="button"
                className="button button-secondary"
                disabled={busy}
                onClick={() => void runRoleTurn(active.session_id, 'auditor')}
              >
                Run Independent Auditor
              </button>
            </div>

            {(active.permissions ?? []).map(perm => (
              <PermissionCard
                key={perm.permission_id}
                permission={perm}
                busy={busy}
                onResolve={handlePermission}
              />
            ))}

            {(active.verdicts ?? []).map(v => <VerdictCard key={v.verdict_id} verdict={v} />)}

            {(active.turns ?? []).map(turn => (
              <article key={turn.turn_id} className="agent-turn-card" data-testid={`agent-turn-${turn.role}`}>
                <div className="agent-turn-meta">
                  <strong>{roleLabels[turn.role]} · <code>{turn.model}</code></strong>
                  <small className="muted"><Time at={turn.created_at} /></small>
                </div>
                {turn.isolated_history && (
                  <small className="muted">Zero-shared-history isolated verification turn</small>
                )}
                <p style={{ margin: 0, fontSize: '0.88rem', whiteSpace: 'pre-wrap' }}>{turn.response_text}</p>
                {(turn.citations ?? []).length > 0 && (
                  <div className="agent-citations">
                    {(turn.citations ?? []).map(c => (
                      <a key={`${c.kind}-${c.ref_id}`} className="agent-citation-chip" href={c.href}>
                        {c.label}
                      </a>
                    ))}
                  </div>
                )}
              </article>
            ))}
          </>
        )}
      </div>
    </aside>
  );
}
