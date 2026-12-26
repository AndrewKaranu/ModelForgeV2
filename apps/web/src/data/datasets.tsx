import { useCallback, useEffect, useState } from 'react';
import {
  downloadDatasetVersionRejections,
  getDatasetVersion,
  listDatasets,
  listDatasetVersionRows,
} from '../api/generated/dataset-import';
import type { DatasetListItem, DatasetManifest } from '../api/generated/dataset-import';
import type { Client } from '../api/generated/dataset-import/client';
import { errorMessage, requestError } from '../requests';
import { AuditDrawer } from '../components/audit-drawer';
import { describeMapping } from './column-mapping';
import { DataDoctor } from './data-doctor';
import { dataPath, downloadFile, formatLabels, importPath, versionPath } from './dataset-ui';
import type { VersionPath } from './dataset-ui';
import { PagedRows, RowCounts } from './row-preview';
import { RemoteSourceDetails } from './remote-source-details';
import { SplitLineage, SplitPanel } from './split-panel';

export function Datasets({ client }: { client: Client }) {
  const [datasets, setDatasets] = useState<DatasetListItem[] | null>(null);
  const [error, setError] = useState('');
  const [retry, setRetry] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    setError('');
    async function load() {
      const items: DatasetListItem[] = [];
      let offset: number | null = 0;
      while (offset !== null) {
        const result: Awaited<ReturnType<typeof listDatasets>> = await listDatasets({
          client, signal: controller.signal, query: { offset },
        });
        if (!result.data) throw new Error(requestError(result, 'Datasets could not be loaded.'));
        items.push(...result.data.datasets);
        offset = result.data.next_offset;
      }
      if (!controller.signal.aborted) setDatasets(items);
    }
    void load().catch(error => {
      if (!controller.signal.aborted) setError(errorMessage(error, 'Datasets could not be loaded.'));
    });
    return () => controller.abort();
  }, [client, retry]);

  return (
    <>
      <div className="page-heading">
        <div><h1>Datasets</h1><p>Review source data and reopen saved dataset versions.</p></div>
        {Boolean(datasets?.length) && <a className="button button-primary" href={importPath}>+ Import dataset</a>}
      </div>
      {error ? (
        <div className="panel inline-error" role="alert">
          <span>{error}</span>
          <button className="button button-secondary" onClick={() => setRetry(value => value + 1)}>Retry</button>
        </div>
      ) : datasets === null ? (
        <p className="list-status" role="status">Loading datasets…</p>
      ) : datasets.length ? (
        <ul className="panel dataset-list" aria-label="Saved datasets">
          {datasets.map(dataset => (
            <li key={dataset.dataset_id}>
              <a href={versionPath({ dataset_id: dataset.dataset_id, version_id: dataset.latest_version_id })}>
                <span className="file-icon" aria-hidden="true">{'{ }'}</span>
                <span className="dataset-identity">
                  <strong>{dataset.name}</strong>
                  <small>Version <code>{dataset.latest_version_id}</code></small>
                </span>
                <span className="dataset-link">Open latest version <span aria-hidden="true">→</span></span>
              </a>
            </li>
          ))}
        </ul>
      ) : (
        <section className="panel empty-state">
          <div className="empty-icon" aria-hidden="true"><i /><i /><i /></div>
          <h2>No datasets yet</h2>
          <p>Choose a local file or fetch from Hugging Face, then review the conversations before saving.</p>
          <a className="button button-primary" href={importPath}>+ Import dataset</a>
        </section>
      )}
    </>
  );
}

export function SavedVersion({ client, path }: { client: Client; path: VersionPath }) {
  const { dataset_id, version_id } = path;
  const [version, setVersion] = useState<DatasetManifest | null>(null);
  const [error, setError] = useState('');
  const [reportError, setReportError] = useState('');
  const [retry, setRetry] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    setError('');
    void getDatasetVersion({ client, signal: controller.signal, path: { dataset_id, version_id } }).then(result => {
      if (controller.signal.aborted) return;
      if (result.data) setVersion(result.data);
      else setError(requestError(result, 'This version could not be opened.'));
    });
    return () => controller.abort();
  }, [client, dataset_id, version_id, retry]);

  const load = useCallback(async (offset: number, signal: AbortSignal) => {
    const result = await listDatasetVersionRows({ client, signal, path: { dataset_id, version_id }, query: { offset } });
    if (!result.data) throw new Error(requestError(result, 'The saved rows could not be loaded.'));
    return {
      rows: result.data.rows.map(row => ({ status: 'accepted' as const, row })),
      next_offset: result.data.next_offset,
    };
  }, [client, dataset_id, version_id]);

  async function download() {
    setReportError('');
    const result = await downloadDatasetVersionRejections({ client, path: { dataset_id, version_id } });
    if (result.data) downloadFile(result.data, 'rejected-rows.jsonl');
    else setReportError(requestError(result, 'The report could not be downloaded.'));
  }

  return (
    <>
      <a className="back-link" href={dataPath}>← Datasets</a>
      {version ? (
        <>
          <div className="page-heading">
            <div><h1>{version.name}</h1><p>Saved dataset version</p></div>
            <span className="version-tag">Version {version.version_number}</span>
          </div>
          <RowCounts counts={version.validation} saved />
          <DataDoctor client={client} version={version} />
          <div className="review-layout" style={{ marginTop: 17 }}>
            <section className="panel preview-panel" aria-labelledby="saved-rows-heading">
              <div className="section-heading">
                <div><h2 id="saved-rows-heading">Saved rows</h2><p>Accepted conversations in source order</p></div>
                {version.rejection_report && (
                  <button className="button button-secondary" onClick={() => void download()}>Download errors</button>
                )}
              </div>
              {reportError && <p className="error-banner" role="alert">{reportError}</p>}
              <PagedRows load={load} />
            </section>
            <section className="panel details-panel" aria-labelledby="version-details-heading">
              <h2 id="version-details-heading">Version details</h2>
              <dl>
                {version.sources.map(source => (
                  <div key={source.source_id}><dt>{formatLabels[source.format]}</dt><dd>{source.filename}{source.mapping && <p>{describeMapping(source.mapping)}</p>}{source.provenance && <RemoteSourceDetails source={source.provenance} />}</dd></div>
                ))}
                {version.derivation && <SplitLineage derivation={version.derivation} />}
              </dl>
              <AuditDrawer title="Audit & provenance" summary={version.version_id.slice(0, 10)}>
                <dl>
                  <div><dt>Dataset ID</dt><dd><code>{version.dataset_id}</code></dd></div>
                  <div><dt>Version ID</dt><dd><code>{version.version_id}</code></dd></div>
                  <div><dt>Schema</dt><dd>Version {version.schema_version}</dd></div>
                </dl>
              </AuditDrawer>
            </section>
          </div>
          {!version.derivation && <SplitPanel key={versionPath(version)} client={client} version={version} />}
        </>
      ) : (
        <>
          <div className="page-heading"><div><h1>Dataset version</h1><p><code>{version_id}</code></p></div></div>
          {error ? (
            <div className="panel inline-error" role="alert">
              <span>{error}</span>
              <button className="button button-secondary" onClick={() => setRetry(value => value + 1)}>Retry version</button>
            </div>
          ) : <p className="list-status" role="status">Opening version…</p>}
        </>
      )}
    </>
  );
}
