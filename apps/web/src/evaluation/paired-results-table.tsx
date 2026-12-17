import type { ComparableEval } from '../api/generated/runs';
import { kindNames } from './evaluation-data';

export function PairedResultsTable({ counts, caption }: { counts: ComparableEval['counts']; caption: string }) {
  return (
    <>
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
