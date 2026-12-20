import { useCallback, useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import {
  downloadImportRejections,
  getDatasetImport,
  inspectDatasetFile,
  listImportRows,
  publishDatasetImport,
  startDatasetImport,
  validateRemoteDatasetSource,
} from '../api/generated/dataset-import';
import type { BodyStartDatasetImport, ColumnMapping, ImportReady, ListImportRowsData, PreparedRemoteSource, SourceInspection } from '../api/generated/dataset-import';
import type { Client } from '../api/generated/dataset-import/client';
import { errorMessage, requestError } from '../requests';
import { dataPath, downloadFile, formatLabels, pendingPublish, rememberPublish, versionPath } from './dataset-ui';
import type { PublishAttempt } from './dataset-ui';
import { ColumnPicker, describeMapping, mappingError, suggestColumns } from './column-mapping';
import { PagedRows, RowCounts } from './row-preview';
import { HuggingFaceSource } from './hugging-face-source';
import { KaggleSource } from './kaggle-import-controls';
import { RemoteSourceDetails } from './remote-source-details';

type FormatHint = NonNullable<BodyStartDatasetImport['format_hint']>;
type RowFilter = NonNullable<NonNullable<ListImportRowsData['query']>['status']>;

const filters: { value: RowFilter; label: string }[] = [
  { value: 'all', label: 'All rows' }, { value: 'accepted', label: 'Valid' }, { value: 'rejected', label: 'Invalid' },
];

export function ImportDataset({ client }: { client: Client }) {
  const validation = useRef<AbortController | null>(null);
  const publishing = useRef<AbortController | null>(null);
  const attempt = useRef<PublishAttempt | null>(null);
  const [recovery, setRecovery] = useState(pendingPublish);
  const [input, setInput] = useState<'file' | 'hugging_face' | 'kaggle' | 'host'>('file');
  const [hostId, setHostId] = useState('');
  const [file, setFile] = useState<File | null>(null);
  const [remote, setRemote] = useState<PreparedRemoteSource | null>(null);
  const [format, setFormat] = useState<FormatHint | 'mapped'>('auto');
  const [inspection, setInspection] = useState<SourceInspection | null>(null);
  const [mapping, setMapping] = useState<ColumnMapping | null>(null);
  const [inspecting, setInspecting] = useState(false);
  const [name, setName] = useState('');
  const [review, setReview] = useState<ImportReady | null>(null);
  const [pendingImportId, setPendingImportId] = useState<string | null>(null);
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
    const saved = pendingPublish();
    const interrupted = saved?.key === attempt.current?.key ? saved : null;
    if (interrupted) setRecovery(interrupted);
    attempt.current = null;
    setReview(null);
    setPendingImportId(null);
    setValidating(false);
    setExcluded(false);
    setFileError('');
    setSaveError('');
    setConflictingSave(null);
    return interrupted;
  }

  function applyInspection(next: SourceInspection) {
    const { columns, container } = next;
    setInspection(next);
    setMapping(suggestColumns(next));
    // Keep existing JSONL validation, including rejection of mixed message/Alpaca files.
    const native = container === 'jsonl' && (columns.includes('messages') ||
      (columns.includes('instruction') && columns.includes('output') && !columns.includes('context') && !columns.includes('system')));
    setFormat(native ? 'auto' : 'mapped');
  }

  function resetSource() {
    resetReview();
    setFile(null);
    setRemote(null);
    setFormat('auto');
    setName('');
    setInspection(null);
    setMapping(null);
    setInspecting(false);
  }

  function usePreparedSource(next: PreparedRemoteSource) {
    setRemote(next);
    setName(next.provenance.dataset_id.split('/').at(-1)?.slice(0, 200) || next.filename);
    applyInspection(next.inspection);
  }

  async function choose(next: File) {
    resetSource();
    setFile(next);
    setFormat('auto');
    setName(next.name.replace(/\.(jsonl|ndjson|json|csv|tsv)$/i, '').slice(0, 200));
    setInspection(null);
    setMapping(null);
    setInspecting(true);
    const controller = new AbortController();
    validation.current = controller;
    try {
      const result = await inspectDatasetFile({ client, signal: controller.signal, body: { file: next } });
      if (controller.signal.aborted) return;
      if (!result.data) throw new Error(requestError(result, 'Could not inspect the source columns.'));
      applyInspection(result.data);
    } catch (error) {
      if (!controller.signal.aborted) setFileError(errorMessage(error, 'Could not inspect the source columns.'));
    } finally {
      if (!controller.signal.aborted) setInspecting(false);
    }
  }

  async function validate(hostReview?: string) {
    if (!hostReview && ((!file && !remote) || !inspection || inspecting || (format === 'mapped' && (!mapping || mappingError(mapping))))) return;
    const resumeId = hostReview ?? pendingImportId;
    if (resumeId) setFileError('');
    else if (resetReview()) return;
    setValidating(true);
    const controller = new AbortController();
    validation.current = controller;
    const { signal } = controller;
    try {
      let importId = resumeId;
      if (!importId) {
        const start = remote ? await validateRemoteDatasetSource({
          client, signal, path: { source_id: remote.source_id },
          body: format === 'mapped' ? { mapping } : { format_hint: format },
        }) : file ? await startDatasetImport({
          client, signal, body: format === 'mapped' ? { file, mapping: JSON.stringify(mapping) } : { file, format_hint: format },
        }) : null;
        if (!start?.data) throw new Error(start
          ? requestError(start, 'This source could not be opened for validation.')
          : 'Choose a source first.');
        signal.throwIfAborted();
        importId = start.data.import_id;
        setPendingImportId(importId);
      }
      const path = { import_id: importId };
      while (!signal.aborted) {
        await new Promise<void>(resolve => window.setTimeout(resolve, 400));
        signal.throwIfAborted();
        const status = await getDatasetImport({ client, signal: AbortSignal.any([signal, AbortSignal.timeout(10000)]), path });
        signal.throwIfAborted();
        if (!status.data) {
          if (status.error?.code === 'import_expired' || status.error?.code === 'import_not_found') setPendingImportId(null);
          throw new Error(requestError(status, 'Validation status could not be loaded.'));
        }
        if (status.data.state === 'failed') {
          setPendingImportId(null);
          throw new Error(status.data.error.message);
        }
        if (status.data.state === 'ready') {
          setPendingImportId(null);
          setReview(status.data);
          if (hostReview) setName(status.data.source.filename.replace(/\.(ndjson|jsonl)$/i, '').slice(0, 200));
          return;
        }
      }
    } catch (error) {
      if (!signal.aborted) setFileError(errorMessage(error, 'Validation could not be completed.'));
    } finally {
      if (!signal.aborted) setValidating(false);
    }
  }

  function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (publishing.current || !review || !review.validation.accepted_rows || !name.trim()) return;
    if (review.validation.rejected_rows && !excluded) return;
    const body = { name: name.trim(), allow_excluded_rows: excluded };
    if (JSON.stringify(body) === conflictingSave) return;
    if (attempt.current?.body.name !== body.name || attempt.current.body.allow_excluded_rows !== body.allow_excluded_rows) {
      attempt.current = { importId: review.import_id, key: crypto.randomUUID(), body };
    }
    void publish(attempt.current);
  }

  async function publish(current: PublishAttempt) {
    if (publishing.current) return;
    const controller = new AbortController();
    const timeout = AbortSignal.timeout(30000);
    publishing.current = controller;
    rememberPublish(current);
    setSaving(true);
    setSaveError('');
    try {
      const result = await publishDatasetImport({
        client, path: { import_id: current.importId }, signal: AbortSignal.any([controller.signal, timeout]),
        body: current.body, headers: { 'Idempotency-Key': current.key },
      });
      if (controller.signal.aborted) return;
      if (result.data) {
        rememberPublish(null);
        window.location.hash = versionPath(result.data);
      } else if (result.error?.code === 'import_already_published') {
        rememberPublish(null);
        window.location.hash = versionPath(result.error);
      } else {
        if (result.error?.code === 'import_expired' || result.error?.code === 'import_not_found') {
          rememberPublish(null);
          resetReview();
          setRecovery(null);
          setFileError(remote
            ? 'This review is no longer available. Fetch the hosted source again.'
            : file ? 'This review is no longer available. Select Validate file to review it again.'
              : 'This review is no longer available. Choose a source and validate it again.');
          return;
        }
        if (result.error?.code === 'idempotency_conflict') setConflictingSave(JSON.stringify(current.body));
        if (result.error?.code && result.response && result.response.status < 500) rememberPublish(null);
        setSaveError(timeout.aborted
          ? 'Save confirmation timed out. Retry to recover the result.'
          : requestError(result, 'The save could not be completed. Retry with the same settings.'));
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
  const heading = (
    <>
      <a className="back-link" href={dataPath}>← Datasets</a>
      <div className="page-heading">
        <div><h1>Import dataset</h1><p>Preview conversations and review invalid rows before saving a version.</p></div>
      </div>
    </>
  );

  if (recovery) {
    return (
      <>
        {heading}
        <section className="panel source-panel" aria-labelledby="recovery-heading">
          <div className="section-heading">
            <div><h2 id="recovery-heading">Recover interrupted save</h2><p>Check the outcome of the last save for {recovery.body.name}.</p></div>
          </div>
          <div className="recovery-actions">
            {!conflictingSave && (
              <button className="button button-primary" disabled={saving} onClick={() => void publish(recovery)}>
                {saving ? 'Recovering…' : 'Recover save'}
              </button>
            )}
            <button className={`button ${conflictingSave ? 'button-primary' : 'button-secondary'}`} disabled={saving} onClick={() => {
              rememberPublish(null);
              setRecovery(null);
              setSaveError('');
              setConflictingSave(null);
            }}>Start new import</button>
          </div>
          {saveError && <p className="error-banner" role="alert">{saveError}</p>}
        </section>
      </>
    );
  }

  return (
    <>
      {heading}

      <section className="panel source-panel" aria-labelledby="source-heading">
        <div className="section-heading">
          <div><h2 id="source-heading">{{ file: 'Source file', hugging_face: 'Hugging Face', kaggle: 'Kaggle', host: 'On the training machine' }[input]}</h2>
            {input === 'file' && <p>UTF-8 CSV, TSV or JSONL up to 64 MiB, or a JSON array up to 8 MiB.</p>}
          </div>
          <label className="field">Source type
            <select value={input} disabled={saving} onChange={event => {
              resetSource();
              setInput(event.target.value as typeof input);
            }}>
              <option value="file">Local file</option>
              <option value="host">On the training machine (large JSONL)</option>
              <option value="hugging_face">Hugging Face</option>
              <option value="kaggle">Kaggle</option>
            </select>
          </label>
          {input === 'file' && <label className="button button-secondary file-picker">
            Choose file
            <input type="file" disabled={saving} onChange={event => {
              const selected = event.currentTarget.files?.[0];
              if (selected) void choose(selected);
              event.currentTarget.value = '';
            }} />
          </label>}
        </div>
        {input === 'host' && <div>
          <p>For a JSONL already on the machine running ModelForge, stage it there once. No browser upload is needed.</p>
          <p><code>modelforge dataset stage /path/to/data.jsonl</code></p>
          <p>Use the app’s <code>--data-dir</code> if customized. For mapped columns, add <code>--prompt problem --response solution</code>.</p>
          <label className="field">Review ID<input value={hostId} disabled={saving || validating}
            onChange={event => { resetReview(); setHostId(event.target.value.trim()); }} /></label>
          <button className="button button-primary" disabled={saving || validating || !/^[0-9a-f]{32}$/.test(hostId)}
            onClick={() => void validate(hostId)}>Open staged review</button>
        </div>}
        {input === 'hugging_face' && <HuggingFaceSource client={client} disabled={saving} onFetch={resetSource} onPrepared={usePreparedSource} />}
        {input === 'kaggle' && <KaggleSource client={client} disabled={saving} onFetch={resetSource} onPrepared={usePreparedSource} />}
        {(file || remote) && (
          <div className="source-controls">
            <div className="selected-file"><strong>{remote ? 'Fetched source' : 'Selected file'}</strong>
              <span>{file?.name ?? remote?.filename}</span>
              {remote && <RemoteSourceDetails source={remote.provenance} />}
            </div>
            {(!inspection || inspection.container === 'jsonl') ? <label className="field">Input format
              <select value={format} disabled={saving || inspecting || !inspection} onChange={event => {
                resetReview();
                setFormat(event.target.value as FormatHint | 'mapped');
              }}>
                {inspection && <option value="mapped">Map columns</option>}
                  <option value="auto">Auto-detect JSONL</option>
                  <option value="messages_jsonl">Messages JSONL</option>
                  <option value="alpaca_jsonl">Alpaca JSONL</option>
              </select>
            </label> : <span className="support-text">Review the mapping below.</span>}
            <button className="button button-primary" disabled={!inspection || inspecting || validating || saving || (format === 'mapped' && (!mapping || !!mappingError(mapping)))} onClick={() => void validate()}>
              {validating ? 'Validating…' : pendingImportId ? 'Retry status' : remote ? 'Validate source' : 'Validate file'}
            </button>
          </div>
        )}
        {inspecting && <p className="list-status" role="status">Checking the file format and columns…</p>}
        {format === 'mapped' && inspection && mapping && (
          <ColumnPicker plan={mapping} columns={inspection.columns} disabled={saving} onChange={next => {
            resetReview();
            setMapping(next);
          }} />
        )}
        {validating && <p className="list-status" role="status">Checking rows. Counts will appear when validation finishes.</p>}
        {fileError && <p className="error-banner" role="alert">{fileError}</p>}
        {file && !inspection && !inspecting && fileError && (
          <button className="button button-secondary" disabled={saving} onClick={() => void choose(file)}>Retry inspection</button>
        )}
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
    if (!result.data) throw new Error(requestError(result, 'The preview rows could not be loaded.'));
    return result.data;
  }, [client, filter, review.import_id]);

  async function download() {
    setReportError('');
    const result = await downloadImportRejections({ client, path: { import_id: review.import_id } });
    if (result.data) downloadFile(result.data, 'rejected-rows.jsonl');
    else setReportError(requestError(result, 'The report could not be downloaded.'));
  }

  return (
    <section className="panel preview-panel" aria-labelledby="preview-heading">
      <div className="section-heading">
        <div><h2 id="preview-heading">Row preview</h2><p>{formatLabels[review.source.format]} · Source line order</p></div>
        {review.validation.rejected_rows > 0 && (
          <button className="button button-secondary" onClick={() => void download()}>Download errors</button>
        )}
      </div>
      {review.source.provenance && <RemoteSourceDetails source={review.source.provenance} />}
      {review.source.mapping && <div className="mapping">{describeMapping(review.source.mapping)}</div>}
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
