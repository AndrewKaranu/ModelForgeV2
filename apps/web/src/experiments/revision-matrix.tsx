import type { ExperimentAudit, ExperimentRevisionsComparison } from '../api/generated/runs';
import { Badge, Time } from '../runs/status';
import { experimentPath, phaseStatus } from './experiment-data';

type PromotionVerdict = ExperimentAudit['verdict'];

const verdictLabel: Record<PromotionVerdict, { label: string; tone: 'good' | 'warning' | 'bad' | 'neutral' }> = {
  promote_adapter: { label: 'Promote', tone: 'good' },
  retain_baseline: { label: 'Retain base', tone: 'warning' },
  inconclusive: { label: 'Inconclusive', tone: 'warning' },
  blocked: { label: 'Blocked', tone: 'bad' },
  pending: { label: 'Pending', tone: 'neutral' },
};

export function RevisionMatrix({ comparison }: { comparison: ExperimentRevisionsComparison }) {
  if (comparison.revisions.length < 2) return null;

  return (
    <section className="panel detail-panel revision-matrix" aria-labelledby="revision-matrix-heading" data-testid="revision-matrix">
      <div className="section-heading">
        <div>
          <h2 id="revision-matrix-heading">Revision comparison matrix</h2>
          <p>Compare dataset versions, training edits, verdicts, and GPU metrics across revisions.</p>
        </div>
      </div>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th scope="col">Revision</th>
              <th scope="col">Status &amp; Verdict</th>
              <th scope="col">Changed from previous</th>
              <th scope="col">Held-out score</th>
              <th scope="col">Train loss</th>
              <th scope="col">Peak VRAM</th>
            </tr>
          </thead>
          <tbody>
            {comparison.revisions.map(item => {
              const current = item.revision_id === comparison.current_revision_id;
              const delta = item.net_delta_correct != null
                ? `${item.net_delta_correct >= 0 ? '+' : ''}${item.net_delta_correct}`
                : '—';
              const rate = item.net_delta_rate != null
                ? ` (${item.net_delta_rate >= 0 ? '+' : ''}${(item.net_delta_rate * 100).toFixed(1)}%)`
                : '';
              const paired = item.total_paired_cases ?? 0;
              return (
                <tr key={item.revision_id} aria-current={current ? 'true' : undefined}>
                  <th scope="row">
                    {current ? (
                      <strong>Rev {item.number} (viewing)</strong>
                    ) : (
                      <a href={experimentPath(item.revision_id)}>Rev {item.number}</a>
                    )}
                    <div><small className="muted"><Time at={item.created_at} /></small></div>
                  </th>
                  <td>
                    <div className="verdict-metrics">
                      <Badge {...phaseStatus(item.phase)} />
                      <Badge {...verdictLabel[item.verdict]} />
                    </div>
                  </td>
                  <td>
                    {item.changed_from_previous?.length ? (
                      <ul className="revision-changes-list">
                        {item.changed_from_previous.map(change => (
                          <li key={change.field} className="revision-change-chip">
                            {change.field}: {change.previous} → {change.current}
                          </li>
                        ))}
                      </ul>
                    ) : (
                      <span className="muted">{item.number === 1 ? 'Initial baseline revision' : 'No input changes'}</span>
                    )}
                  </td>
                  <td>
                    {paired > 0 ? (
                      <>
                        <strong>{item.total_base_correct ?? 0} → {item.total_tuned_correct ?? 0}</strong> / {paired}
                        <div><small className="muted">Δ {delta}{rate}</small></div>
                      </>
                    ) : '—'}
                  </td>
                  <td>{item.final_train_loss != null ? item.final_train_loss.toFixed(4) : '—'}</td>
                  <td>{item.peak_vram_mib != null ? `${(item.peak_vram_mib / 1024).toFixed(1)} GiB` : '—'}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}
