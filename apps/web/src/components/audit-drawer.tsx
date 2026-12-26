import type { ReactNode } from 'react';

/** Progressive disclosure drawer for hashes, protocol metadata, and technical provenance. */
export function AuditDrawer({
  title = 'Audit & provenance',
  summary,
  defaultOpen = false,
  children,
}: {
  title?: string;
  summary?: string;
  defaultOpen?: boolean;
  children: ReactNode;
}) {
  return (
    <details className="audit-drawer" open={defaultOpen}>
      <summary>
        <span>{title}</span>
        {summary && <small>{summary}</small>}
      </summary>
      <div className="audit-drawer-body">{children}</div>
    </details>
  );
}
