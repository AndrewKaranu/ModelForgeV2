import type { ExperimentAudit } from '../api/generated/runs';
import { Badge } from '../runs/status';

type PromotionVerdict = ExperimentAudit['verdict'];
type AuditStatus = ExperimentAudit['checks'][number]['status'];

const verdictBadge: Record<PromotionVerdict, { label: string; tone: 'good' | 'warning' | 'bad' | 'neutral' }> = {
  promote_adapter: { label: 'Promote adapter', tone: 'good' },
  retain_baseline: { label: 'Retain base model', tone: 'warning' },
  inconclusive: { label: 'Inconclusive', tone: 'warning' },
  blocked: { label: 'Blocked', tone: 'bad' },
  pending: { label: 'In progress', tone: 'neutral' },
};

const checkBadge: Record<AuditStatus, { label: string; tone: 'good' | 'warning' | 'bad' | 'neutral' }> = {
  pass: { label: 'PASS', tone: 'good' },
  warn: { label: 'WARN', tone: 'warning' },
  veto: { label: 'VETO', tone: 'bad' },
  pending: { label: 'PENDING', tone: 'neutral' },
};

export function AuditScorecard({ audit }: { audit: ExperimentAudit }) {
  const badge = verdictBadge[audit.verdict];
  const pct = audit.net_delta_rate !== null ? `${audit.net_delta_rate >= 0 ? '+' : ''}${(audit.net_delta_rate * 100).toFixed(1)}%` : null;

  return (
    <section
      className={`verdict-banner verdict-${audit.verdict}`}
      aria-labelledby="audit-verdict-heading"
      data-testid="audit-scorecard"
      data-verdict={audit.verdict}
    >
      <div className="verdict-header">
        <div>
          <h2 id="audit-verdict-heading">{audit.headline}</h2>
          <p>{audit.summary}</p>
        </div>
        <Badge {...badge} />
      </div>

      {audit.total_paired_cases > 0 && (
        <div className="verdict-metrics">
          <span className="verdict-chip">
            Paired: {audit.total_base_correct} → {audit.total_tuned_correct} / {audit.total_paired_cases}
            {pct ? ` (${pct})` : ''}
          </span>
          <span className="verdict-chip">+{audit.improved_cases} improved</span>
          <span className="verdict-chip">-{audit.regressed_cases} regressed</span>
          <span className="verdict-chip">{audit.overlap_cases} overlap</span>
        </div>
      )}

      <ul className="audit-checks-grid" aria-label="Audit checks">
        {audit.checks.map(check => (
          <li key={check.id} className="audit-check-card" data-check={check.id} data-status={check.status}>
            <div className="audit-check-head">
              <span>{check.title}</span>
              <Badge {...checkBadge[check.status]} />
            </div>
            <p>{check.summary}</p>
            {check.detail && <p className="muted">{check.detail}</p>}
          </li>
        ))}
      </ul>
    </section>
  );
}
