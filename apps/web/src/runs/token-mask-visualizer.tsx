import { useEffect, useState } from 'react';
import { previewTokenMasks } from '../api/generated/runs';
import type { TokenMaskPreview } from '../api/generated/runs';
import type { Client as RunClient } from '../api/generated/runs/client';
import { problemFrom, request } from './run-data';

export function TokenMaskVisualizer({
  runClient,
  datasetId,
  versionId,
  recipeId,
  maxSeqLength = 2048,
}: {
  runClient: RunClient;
  datasetId: string;
  versionId: string;
  recipeId?: string;
  maxSeqLength?: number;
}) {
  const [open, setOpen] = useState(false);
  const [preview, setPreview] = useState<TokenMaskPreview | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    if (!open || !datasetId || !versionId) return;
    const controller = new AbortController();
    setLoading(true);
    setError('');
    void request(
      controller.signal,
      'Supervised token preview could not be loaded.',
      signal => previewTokenMasks({
        client: runClient,
        signal,
        body: {
          dataset_id: datasetId,
          version_id: versionId,
          recipe_id: recipeId || null,
          max_seq_length: Math.max(64, Math.min(131072, maxSeqLength || 2048)),
          limit: 3,
        },
      }),
    ).then(
      data => { if (!controller.signal.aborted) setPreview(data); },
      err => { if (!controller.signal.aborted) setError(problemFrom(err, 'Token preview failed.').message); },
    ).finally(() => {
      if (!controller.signal.aborted) setLoading(false);
    });
    return () => controller.abort();
  }, [open, runClient, datasetId, versionId, recipeId, maxSeqLength]);

  return (
    <section className="token-mask-panel" aria-labelledby="token-mask-heading" data-testid="token-mask-visualizer">
      <div className="section-heading">
        <div>
          <h3 id="token-mask-heading">Supervised token mask preview</h3>
          <p>Inspect which tokens receive training loss (<code>assistant_only</code>) vs. masked context and truncation.</p>
        </div>
        <button
          type="button"
          className="button button-secondary"
          aria-expanded={open}
          onClick={() => setOpen(current => !current)}
        >
          {open ? 'Hide token mask' : 'Inspect supervised tokens'}
        </button>
      </div>

      {open && (
        <>
          <div className="token-legend">
            <span><i className="token-swatch swatch-supervised" aria-hidden="true" />Supervised (receives loss)</span>
            <span><i className="token-swatch swatch-masked" aria-hidden="true" />Masked (prompt / template / tool output)</span>
            <span><i className="token-swatch swatch-truncated" aria-hidden="true" />Truncated (past {maxSeqLength.toLocaleString()} tokens)</span>
          </div>

          {error && <p className="error-banner" role="alert">{error}</p>}
          {loading && !preview && <p className="list-status" role="status">Rendering token spans…</p>}

          {preview && (
            <>
              <dl className="doctor-kpis">
                <div className="doctor-kpi">
                  <dt>Supervised share</dt>
                  <dd>{Math.round(preview.supervised_ratio * 100)}%</dd>
                  <small>{preview.supervised_tokens.toLocaleString()} / {preview.total_tokens.toLocaleString()} tokens</small>
                </div>
                <div className="doctor-kpi">
                  <dt>Truncated tokens</dt>
                  <dd>{preview.truncated_tokens.toLocaleString()}</dd>
                  <small>{preview.truncated_supervised_tokens.toLocaleString()} supervised tokens lost</small>
                </div>
                <div className="doctor-kpi">
                  <dt>Preview mode</dt>
                  <dd>{preview.tokenizer_mode === 'template_approx' ? 'Template approx' : 'Exact tokenizer'}</dd>
                  <small>First {preview.sample_count} training rows</small>
                </div>
              </dl>

              {preview.warnings.length > 0 && (
                <ul className="doctor-warnings">
                  {preview.warnings.map(message => (
                    <li key={message} className="doctor-warning severity-warn">
                      <strong>Masking check</strong>
                      <span>{message}</span>
                    </li>
                  ))}
                </ul>
              )}

              {preview.rows.map(row => (
                <div key={row.row_id}>
                  <p className="detail-note">
                    Row <code>{row.row_id}</code> · {row.supervised_tokens} supervised · {row.masked_tokens} masked
                    {row.truncated_tokens > 0 ? ` · ${row.truncated_tokens} truncated` : ''}
                  </p>
                  <div className="token-stream" aria-label={`Token spans for ${row.row_id}`}>
                    {row.spans.map(span => {
                      const cls = span.truncated
                        ? 'tok tok-truncated'
                        : span.supervised
                          ? 'tok tok-supervised'
                          : span.role === 'template'
                            ? 'tok tok-template'
                            : 'tok tok-masked';
                      return (
                        <span key={span.index} className={cls} title={`#${span.index} · ${span.role} · ${span.truncated ? 'truncated' : span.supervised ? 'supervised' : 'masked'}`}>
                          {span.text}
                        </span>
                      );
                    })}
                  </div>
                </div>
              ))}
            </>
          )}
        </>
      )}
    </section>
  );
}
