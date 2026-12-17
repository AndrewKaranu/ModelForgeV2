import type { ComparableEval } from '../api/generated/runs';
import { kindNames } from './evaluation-data';

export function PairedResultsTable({ comparison, caption }: { comparison: ComparableEval; caption: string }) {
  const { counts, tuned_overlap: overlap } = comparison;
  return (
    <>
      {typeof overlap === 'number' && overlap > 0 ? (
        <aside className="notice evaluation-overlap" role="note" aria-label="Training or validation overlap">
          <p><strong>Exact training or validation overlap detected</strong></p>
          <p>{overlap} suite {overlap === 1 ? 'case exactly matches' : 'cases exactly match'} a turn in the tuned model’s
            training or validation data. The scores below are unchanged and may be inflated.
            Don’t treat this comparison as evidence of performance on unseen data.</p>
          <p>This check counts exact matches only and can miss other contamination.</p>
        </aside>
      ) : <p className="detail-note">{overlap === 0
        ? 'No exact training or validation matches were recorded. This does not rule out other contamination.'
        : 'Exact training or validation overlap was not reported. The suite may still contain familiar cases.'}</p>}
      <p className="detail-note">Changes count only cases scored by both models. Failed cases are shown separately.</p>
      <div className="table-scroll">
        <table>
          <caption className="visually-hidden">{caption}</caption>
          <thead><tr><th scope="col">Case type</th><th scope="col">Base correct / paired</th>
            <th scope="col">Tuned correct / paired</th><th scope="col">Paired change</th>
            <th scope="col">Paired / attempted</th><th scope="col">Failures (base / tuned)</th></tr></thead>
          <tbody>{counts.map(count => (
            <tr key={count.kind}><th scope="row">{kindNames[count.kind]}</th>
              <td>{count.paired_total ? `${count.paired_base_correct} / ${count.paired_total}` : '—'}</td>
              <td>{count.paired_total ? `${count.paired_tuned_correct} / ${count.paired_total}` : '—'}</td>
              <td>{count.paired_total ? (count.paired_delta_correct > 0 ? `+${count.paired_delta_correct}` : count.paired_delta_correct) : '—'}</td>
              <td>{count.paired_total} / {count.base.total}</td>
              <td>{count.base.failed} / {count.tuned.failed}</td>
            </tr>
          ))}</tbody>
        </table>
      </div>
    </>
  );
}
