import { useEffect, useState } from 'react';
import { getDatasetVersionProfile } from '../api/generated/dataset-import';
import type { DatasetManifest, DatasetProfile } from '../api/generated/dataset-import';
import type { Client } from '../api/generated/dataset-import/client';
import { errorMessage, requestError } from '../requests';

const contextLimits = [512, 1024, 2048, 4096, 8192];
const kindLabels: Record<string, string> = {
  json: 'Structured JSON',
  tool_call: 'Tool calls',
  text: 'Text',
  not_scoreable: 'Not scoreable',
};

export function DataDoctor({ client, version }: { client: Client; version: DatasetManifest }) {
  const [limit, setLimit] = useState(2048);
  const [profile, setProfile] = useState<DatasetProfile | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError('');
    void getDatasetVersionProfile({
      client,
      signal: controller.signal,
      path: { dataset_id: version.dataset_id, version_id: version.version_id },
      query: { context_limit: limit },
    }).then(result => {
      if (controller.signal.aborted) return;
      if (result.data) setProfile(result.data);
      else setError(requestError(result, 'Data Doctor could not profile this version.'));
    }, err => {
      if (!controller.signal.aborted) setError(errorMessage(err, 'Data Doctor could not profile this version.'));
    }).finally(() => {
      if (!controller.signal.aborted) setLoading(false);
    });
    return () => controller.abort();
  }, [client, version.dataset_id, version.version_id, limit]);

  const maxBucket = Math.max(1, ...(profile?.token_stats.histogram.map(b => b.rows) ?? [1]));

  return (
    <section className="panel doctor-panel" aria-labelledby="data-doctor-heading" data-testid="data-doctor">
      <div className="section-heading">
        <div>
          <h2 id="data-doctor-heading">Data Doctor</h2>
          <p>Deterministic token-length, truncation, duplicate, and label-balance diagnostics.</p>
        </div>
        <div className="doctor-controls">
          <label>
            Context limit
            <select value={limit} onChange={event => setLimit(Number(event.target.value))}>
              {contextLimits.map(value => (
                <option key={value} value={value}>{value.toLocaleString()} tokens</option>
              ))}
            </select>
          </label>
        </div>
      </div>

      {error && <p className="error-banner" role="alert">{error}</p>}
      {loading && !profile && <p className="list-status" role="status">Profiling dataset…</p>}

      {profile && (
        <>
          <dl className="doctor-kpis">
            <div className="doctor-kpi">
              <dt>Scoreable rows</dt>
              <dd>{profile.scoreable_rows.toLocaleString()} / {profile.total_rows.toLocaleString()}</dd>
              <small>{profile.turn_stats.multi_turn_rows} multi-turn · {profile.turn_stats.tool_rows} with tools</small>
            </div>
            <div className="doctor-kpi">
              <dt>Median / P95 length</dt>
              <dd>{profile.token_stats.p50_tokens.toLocaleString()} / {profile.token_stats.p95_tokens.toLocaleString()}</dd>
              <small>
                Max {profile.token_stats.max_tokens.toLocaleString()} tokens ({profile.token_stats.estimation_method === 'char_estimate' ? 'approx estimate' : 'exact tokenizer'})
              </small>
            </div>
            <div className="doctor-kpi">
              <dt>Over {limit.toLocaleString()} ctx</dt>
              <dd>{profile.token_stats.rows_over_limit.toLocaleString()}</dd>
              <small>
                {profile.token_stats.rows_over_limit > 0
                  ? `~${profile.token_stats.estimated_truncated_tokens.toLocaleString()} tokens may truncate`
                  : 'No truncation detected at this limit'}
              </small>
            </div>
            <div className="doctor-kpi">
              <dt>Duplicates &amp; shared turns</dt>
              <dd>{profile.duplicates.rows + profile.shared_turns.rows}</dd>
              <small>{profile.duplicates.groups} dup groups · {profile.shared_turns.groups} shared cohorts</small>
            </div>
          </dl>

          {profile.warnings.length > 0 && (
            <ul className="doctor-warnings" aria-label="Dataset diagnostics warnings">
              {profile.warnings.map(warning => (
                <li key={warning.code} className={`doctor-warning severity-${warning.severity}`}>
                  <strong>{warning.title}</strong>
                  <span>{warning.detail}</span>
                </li>
              ))}
            </ul>
          )}

          <div className="doctor-charts">
            <div className="doctor-chart-box">
              <h3>Conversation token distribution</h3>
              <div className="doctor-bars">
                {profile.token_stats.histogram.map(bucket => {
                  const pct = Math.round((bucket.rows / maxBucket) * 100);
                  const over = bucket.min_tokens >= limit;
                  return (
                    <div key={bucket.label} className="doctor-bar-row">
                      <span className="doctor-bar-label" title={`${bucket.label} tokens`}>{bucket.label}</span>
                      <div className="doctor-bar-track">
                        <div className={`doctor-bar-fill${over ? ' over-limit' : ''}`} style={{ width: `${pct}%` }} />
                      </div>
                      <span className="doctor-bar-count">{bucket.rows}</span>
                    </div>
                  );
                })}
              </div>
            </div>

            <div className="doctor-chart-box">
              <h3>{profile.label_distribution ? 'Class / label balance' : 'Task & row kinds'}</h3>
              <div className="doctor-bars">
                {profile.label_distribution ? (
                  profile.label_distribution.labels.map(item => (
                    <div key={item.label} className="doctor-bar-row">
                      <span className="doctor-bar-label" title={item.label}>{item.label}</span>
                      <div className="doctor-bar-track">
                        <div className="doctor-bar-fill" style={{ width: `${Math.round(item.share * 100)}%` }} />
                      </div>
                      <span className="doctor-bar-count">{Math.round(item.share * 100)}%</span>
                    </div>
                  ))
                ) : (
                  profile.kinds.map(item => {
                    const share = profile.total_rows ? Math.round((item.rows / profile.total_rows) * 100) : 0;
                    return (
                      <div key={item.kind} className="doctor-bar-row">
                        <span className="doctor-bar-label">{kindLabels[item.kind] ?? item.kind}</span>
                        <div className="doctor-bar-track">
                          <div className="doctor-bar-fill" style={{ width: `${share}%` }} />
                        </div>
                        <span className="doctor-bar-count">{item.rows}</span>
                      </div>
                    );
                  })
                )}
              </div>
            </div>
          </div>
        </>
      )}
    </section>
  );
}
