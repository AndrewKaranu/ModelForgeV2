import { useEffect, useState } from 'react';
import type {
  ConversationRow,
  ImportRowsPage,
  RejectedRow,
  ValidationSummary,
} from '../api/generated/dataset-import';

const roles = { user: 'User', assistant: 'Assistant', system: 'System', tool: 'Tool result' };

export function RowCounts({ counts, saved = false }: { counts: ValidationSummary; saved?: boolean }) {
  return (
    <dl className="row-counts" aria-label="Validation counts">
      <div><dt>Total rows</dt><dd>{counts.total_rows}</dd></div>
      <div className="count-valid"><dt>{saved ? 'Rows saved' : 'Valid rows'}</dt><dd>{counts.accepted_rows}</dd></div>
      <div className="count-invalid"><dt>{saved ? 'Excluded at import' : 'Invalid rows'}</dt><dd>{counts.rejected_rows}</dd></div>
    </dl>
  );
}

export function Conversation({ row }: { row: ConversationRow }) {
  return (
    <>
      <ol className="conversation" aria-label="Messages in source order">
        {row.messages.map((message, index) => (
          <li className={`message message-${message.role}`} key={index}>
            <div className="message-meta">
              <span>{roles[message.role]}</span>
              {message.role === 'tool' && <code>{message.tool_call_id}</code>}
            </div>
            {message.content != null && <p>{message.content}</p>}
            {message.role === 'assistant' && message.tool_calls?.map(call => (
              <div className="tool-call" key={call.id}>
                <span className="tool-label">Tool call</span>
                <strong>{call.name}</strong>
                <code>{call.id}</code>
                <pre>{JSON.stringify(call.arguments, null, 2)}</pre>
              </div>
            ))}
          </li>
        ))}
      </ol>
      {!!row.tools?.length && (
        <details className="tool-definitions">
          <summary>Tool definitions ({row.tools.length})</summary>
          {row.tools.map(tool => (
            <div key={tool.name}>
              <strong>{tool.name}</strong>
              {tool.description && <p>{tool.description}</p>}
              <pre>{JSON.stringify(tool.parameters, null, 2)}</pre>
            </div>
          ))}
        </details>
      )}
    </>
  );
}

function IssueDetails({ row }: { row: RejectedRow }) {
  return (
    <>
      <ul className="issues">
        {row.issues.map((issue, index) => (
          <li key={index}>
            <p>{issue.message}</p>
            {issue.field_path?.length ? (
              <code>{issue.field_path.map((part, i) => typeof part === 'number' ? `[${part}]` : `${i ? '.' : ''}${part}`).join('')}</code>
            ) : null}
          </li>
        ))}
      </ul>
      {row.raw_text != null && (
        <details className="tool-definitions">
          <summary>Original row</summary>
          <pre>{row.raw_text}</pre>
        </details>
      )}
    </>
  );
}

export function Rows({ rows }: { rows: ImportRowsPage['rows'] }) {
  if (!rows.length) return <p className="rows-empty">No rows in this view.</p>;
  return (
    <div className="rows">
      {rows.map(item => {
        const line = item.row.source.line_number;
        const accepted = item.status === 'accepted';
        const text = accepted
          ? item.row.messages.find(message => message.role === 'user')?.content ?? 'Conversation'
          : item.row.issues[0]?.message ?? 'Invalid row';
        return (
          <details className="row" key={`${item.row.source.source_id}-${line}-${item.status}`}>
            <summary>
              <span className="row-line"><span className="chevron" aria-hidden="true" />Line {line}</span>
              <span className={`row-badge ${accepted ? 'badge-valid' : 'badge-invalid'}`}>{accepted ? 'Valid' : 'Invalid'}</span>
              <span className="row-snippet">{text}</span>
            </summary>
            <div className="row-detail">
              {accepted ? <Conversation row={item.row} /> : <IssueDetails row={item.row} />}
            </div>
          </details>
        );
      })}
    </div>
  );
}

export function PagedRows({ load }: { load: (offset: number, signal: AbortSignal) => Promise<ImportRowsPage> }) {
  const [page, setPage] = useState<ImportRowsPage | null>(null);
  const [request, setRequest] = useState({ offset: 0, attempt: 0 });
  const [busy, setBusy] = useState(true);
  const [failed, setFailed] = useState('');

  useEffect(() => {
    const controller = new AbortController();
    setBusy(true);
    setFailed('');
    void load(request.offset, controller.signal).then(result => {
      if (controller.signal.aborted) return;
      setPage(previous => ({
        ...result,
        rows: request.offset ? [...(previous?.rows ?? []), ...result.rows] : result.rows,
      }));
    }).catch(error => {
      if (!controller.signal.aborted) setFailed(error instanceof Error ? error.message : 'Rows could not be loaded.');
    }).finally(() => {
      if (!controller.signal.aborted) setBusy(false);
    });
    return () => controller.abort();
  }, [load, request]);

  return (
    <>
      {page && <Rows rows={page.rows} />}
      {busy && <p className="list-status" role="status">Loading rows…</p>}
      {failed
        ? (
          <div className="inline-error" role="alert">
            <span>{failed}</span>
            <button className="button button-secondary" onClick={() => setRequest(current => ({ ...current, attempt: current.attempt + 1 }))}>
              Retry rows
            </button>
          </div>
        )
        : page?.next_offset != null && !busy && (
          <button className="button button-secondary load-more" onClick={() => setRequest({ offset: page.next_offset!, attempt: 0 })}>
            Load more rows
          </button>
        )}
    </>
  );
}
