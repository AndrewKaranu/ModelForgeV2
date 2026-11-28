import { useCallback, useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import {
  downloadImportRejections,
  getDatasetImport,
  listImportRows,
  publishDatasetImport,
  startDatasetImport,
} from '../api/generated/dataset-import';
import type { BodyStartDatasetImport, ImportReady, ListImportRowsData } from '../api/generated/dataset-import';
import type { Client } from '../api/generated/dataset-import/client';
import { dataPath, downloadFile, errorMessage, versionPath } from './dataset-ui';
import { formatLabels, sampleFiles } from './fixture-client';
import { PagedRows, RowCounts } from './row-preview';

type FormatHint = NonNullable<BodyStartDatasetImport['format_hint']>;
type RowFilter = NonNullable<NonNullable<ListImportRowsData['query']>['status']>;

const filters: { value: RowFilter; label: string }[] = [
  { value: 'all', label: 'All rows' }, { value: 'accepted', label: 'Valid' }, { value: 'rejected', label: 'Invalid' },
];

export function ImportDataset({ client }: { client: Client }) {
  const validation = useRef<AbortController | null>(null);
  const publishing = useRef<AbortController | null>(null);
  const attempt = useRef<{ signature: string; key: string } | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [format, setFormat] = useState<FormatHint>('auto');
  const [name, setName] = useState('');
  const [review, setReview] = useState<ImportReady | null>(null);
  const [validating, setValidating] = useState(false);
  const [fileError, setFileError] = useState('');
  const [saveError, setSaveError] = useState('');
  const [conflictingSave, setConflictingSave] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [excluded, setExcluded] = useState(false);

  useEffect(() => () => {
    validation.current?.abort();
    publishing.current?.abort();
  }, []);

  function resetReview() {
    validation.current?.abort();
    attempt.current = null;
    setReview(null);
    setValidating(false);
    setExcluded(false);
    setFileError('');
    setSaveError('');
    setConflictingSave(null);
  }

  function choose(next: File) {
    resetReview();
    setFile(next);
    setFormat('auto');
    setName(next.name.replace(/\.jsonl$/i, '').slice(0, 200));
  }

  async function validate() {
    if (!file) return;
    resetReview();
    setValidating(true);
    const controller = new AbortController();
    validation.current = controller;
    const { signal } = controller;
    try {
      const start = await startDatasetImport({ client, signal, body: { file, format_hint: format } });
      if (!start.data) throw new Error(errorMessage(start.error, 'This file could not be opened.'));
      const path = { import_id: start.data.import_id };
      while (!signal.aborted) {
        await new Promise<void>(resolve => window.setTimeout(resolve, 240));
        signal.throwIfAborted();
        const status = await getDatasetImport({ client, signal, path });
        if (!status.data) throw new Error(errorMessage(status.error, 'Validation could not be completed.'));
        if (status.data.state === 'failed') throw new Error(status.data.error.message);
        if (status.data.state === 'ready') {
          if (!signal.aborted) setReview(status.data);
          return;
        }
      }
    } catch (error) {
      if (!signal.aborted) setFileError(errorMessage(error, 'Validation could not be completed.'));
    } finally {
      if (!signal.aborted) setValidating(false);
    }
  }

  async function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (publishing.current || !review || !review.validation.accepted_rows || !name.trim()) return;
    if (review.validation.rejected_rows && !excluded) return;
    const body = { name: name.trim(), allow_excluded_rows: excluded };
    const signature = JSON.stringify(body);
    if (signature === conflictingSave) return;
    if (attempt.current?.signature !== signature) attempt.current = { signature, key: crypto.randomUUID() };
    const controller = new AbortController();
    publishing.current = controller;
    setSaving(true);
    setSaveError('');
    try {
      const result = await publishDatasetImport({
        client, path: { import_id: review.import_id }, signal: controller.signal, body,
        headers: { 'Idempotency-Key': attempt.current.key },
      });
      if (controller.signal.aborted) return;
      if (result.data) {
        window.location.hash = versionPath(result.data);
      } else if (result.error?.code === 'import_already_published') {
        window.location.hash = versionPath(result.error);
      } else {
        if (result.error?.code === 'idempotency_conflict') setConflictingSave(signature);
        setSaveError(errorMessage(result.error, 'The save could not be completed. Retry with the same settings.'));
      }
    } catch (error) {
      if (!controller.signal.aborted) setSaveError(errorMessage(error, 'The save could not be completed.'));
    } finally {
      publishing.current = null;
      if (!controller.signal.aborted) setSaving(false);
    }
  }

  const counts = review?.validation;
  const invalid = counts?.rejected_rows ?? 0;
  const saveBlocked = conflictingSave === JSON.stringify({ name: name.trim(), allow_excluded_rows: excluded });

  return (
    <>
      <a className="back-link" href={dataPath}>← Datasets</a>
      <div className="page-heading">
        <div><h1>Import dataset</h1><p>Preview conversations and review invalid rows before saving a version.</p></div>
      </div>

      <section className="panel source-panel" aria-labelledby="source-heading">
        <div className="section-heading">
          <div><h2 id="source-heading">Source file</h2><p>Load a built-in sample or choose a matching sample file.</p></div>
          <label className="button button-secondary file-picker">
            Choose sample file
            <input type="file" accept=".jsonl,.ndjson" disabled={saving} onChange={event => {
              const selected = event.currentTarget.files?.[0];
              if (selected) choose(selected);
              event.currentTarget.value = '';
            }} />
          </label>
        </div>
        <div className="sample-grid">
          {sampleFiles.map(sample => (
            <button key={sample.id} type="button" className="sample" disabled={saving}
              onClick={() => choose(new File([sample.content], sample.name, { type: 'application/x-ndjson' }))}>
              <span className="file-icon" aria-hidden="true">{'{ }'}</span>
              <span><strong>{sample.label}</strong><small>{sample.description}</small></span>
              <span className="sample-action" aria-hidden="true">↗</span>
            </button>
          ))}
        </div>
        {file && (
          <div className="source-controls">
            <div className="selected-file"><strong>Selected file</strong><span>{file.name}</span></div>
            <label className="field">Input format
              <select value={format} disabled={saving} onChange={event => {
                resetReview();
                setFormat(event.target.value as FormatHint);
              }}>
                <option value="auto">Auto-detect</option>
                <option value="messages_jsonl">Messages JSONL</option>
                <option value="alpaca_jsonl">Alpaca JSONL</option>
              </select>
            </label>
            <button className="button button-primary" disabled={validating || saving} onClick={() => void validate()}>
              {validating ? 'Validating…' : 'Validate file'}
            </button>
          </div>
        )}
        {validating && <p className="list-status" role="status">Checking the sample. Counts will appear when validation finishes.</p>}
        {fileError && <p className="error-banner" role="alert">{fileError}</p>}
      </section>

      {review && counts && (
        <>
          <RowCounts counts={counts} />
          <div className="review-layout">
            <ImportRows key={review.import_id} client={client} review={review} />
            <form className="panel save-panel" onSubmit={event => void save(event)}>
              <h2>Save version</h2>
              <label className="field">Dataset name
                <input value={name} required maxLength={200} disabled={saving} onChange={event => {
                  setName(event.target.value);
                  setSaveError('');
                }} />
              </label>
              {invalid > 0 && counts.accepted_rows > 0 && (
                <label className="exclusion">
                  <input type="checkbox" checked={excluded} disabled={saving} onChange={event => {
                    setExcluded(event.target.checked);
                    setSaveError('');
                  }} />
                  <span>Exclude {invalid} invalid {invalid === 1 ? 'row' : 'rows'}</span>
                </label>
              )}
              {!counts.accepted_rows && <p className="support-text">At least one valid row is required to save.</p>}
              <button className="button button-primary" disabled={!name.trim() || !counts.accepted_rows || (invalid > 0 && !excluded) || saving || saveBlocked}>
                {saving ? 'Saving…' : saveError ? 'Retry save' : invalid
                  ? `Save ${counts.accepted_rows} valid ${counts.accepted_rows === 1 ? 'row' : 'rows'}`
                  : 'Save dataset'}
              </button>
              {saveError && <p className="error-banner" role="alert">{saveError}</p>}
              {saveBlocked && <p className="support-text">Change the dataset name to start a new save attempt.</p>}
            </form>
          </div>
        </>
      )}
    </>
  );
}

function ImportRows({ client, review }: { client: Client; review: ImportReady }) {
  const [filter, setFilter] = useState<RowFilter>('all');
  const [reportError, setReportError] = useState('');
  const load = useCallback(async (offset: number, signal: AbortSignal) => {
    const result = await listImportRows({
      client, signal, path: { import_id: review.import_id }, query: { status: filter, offset },
    });
    if (!result.data) throw new Error(errorMessage(result.error, 'The preview rows could not be loaded.'));
    return result.data;
  }, [client, filter, review.import_id]);

  async function download() {
    setReportError('');
    const result = await downloadImportRejections({ client, path: { import_id: review.import_id } });
    if (result.data) downloadFile(result.data, 'rejected-rows.jsonl');
    else setReportError(errorMessage(result.error, 'The report could not be downloaded.'));
  }

  return (
    <section className="panel preview-panel" aria-labelledby="preview-heading">
      <div className="section-heading">
        <div><h2 id="preview-heading">Row preview</h2><p>{formatLabels[review.source.format]} · Source line order</p></div>
        {review.validation.rejected_rows > 0 && (
          <button className="button button-secondary" onClick={() => void download()}>Download errors</button>
        )}
      </div>
      {review.source.format === 'alpaca_jsonl' && (
        <div className="mapping">
          <span><code>instruction</code> + <code>input</code> → User</span>
          <span><code>output</code> → Assistant</span>
        </div>
      )}
      <div className="segmented" aria-label="Filter preview rows">
        {filters.map(({ value, label }) => (
          <button type="button" key={value} aria-pressed={filter === value} onClick={() => setFilter(value)}>{label}</button>
        ))}
      </div>
      {reportError && <p className="error-banner" role="alert">{reportError}</p>}
      <PagedRows key={filter} load={load} />
    </section>
  );
}
