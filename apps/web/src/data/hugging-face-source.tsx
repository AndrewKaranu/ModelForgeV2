import { useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { getHuggingFaceDataset, prepareHuggingFaceImport } from '../api/generated/dataset-import';
import type { HuggingFaceDataset, PreparedRemoteSource } from '../api/generated/dataset-import';
import type { Client } from '../api/generated/dataset-import/client';
import { errorMessage, requestError } from '../requests';

const datasetIdPattern = /^[A-Za-z0-9_][A-Za-z0-9_.-]{0,95}(\/[A-Za-z0-9_][A-Za-z0-9_.-]{0,95})?$/;
const revisionPattern = /^[A-Za-z0-9_][A-Za-z0-9_.-]{0,95}$/;
const controlCharacter = /\p{Cc}/u;
const manualFileOption = '';

export function HuggingFaceSource({ client, disabled, onFetch, onPrepared }: {
  client: Client;
  disabled: boolean;
  onFetch: () => void;
  onPrepared: (source: PreparedRemoteSource) => void;
}) {
  const active = useRef<AbortController | null>(null);
  const [datasetId, setDatasetId] = useState('');
  const [revision, setRevision] = useState('');
  const [info, setInfo] = useState<HuggingFaceDataset | null>(null);
  const [mode, setMode] = useState<'sample' | 'file'>('sample');
  const [config, setConfig] = useState('default');
  const [split, setSplit] = useState('train');
  const [offset, setOffset] = useState('0');
  const [length, setLength] = useState('20');
  const [path, setPath] = useState('');
  const [enteredPath, setEnteredPath] = useState('');
  const [busy, setBusy] = useState<'lookup' | 'download' | null>(null);
  const [error, setError] = useState('');

  useEffect(() => () => active.current?.abort(), []);

  async function run(action: 'lookup' | 'download', fetch: (signal: AbortSignal) => Promise<void>) {
    if (active.current) return;
    const controller = new AbortController();
    active.current = controller;
    setError('');
    setBusy(action);
    try {
      await fetch(controller.signal);
    } catch (err) {
      if (!controller.signal.aborted) setError(errorMessage(err, 'Could not read the Hugging Face source.'));
    } finally {
      active.current = null;
      if (!controller.signal.aborted) setBusy(null);
    }
  }

  function lookup(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const id = datasetId.trim();
    const requestedRevision = revision.trim() || 'main';
    if (!datasetIdPattern.test(id)) {
      setError('Enter a Hugging Face dataset ID such as owner/dataset, not a URL.');
      return;
    }
    if (!revisionPattern.test(requestedRevision)) {
      setError('Enter a supported revision such as main, a tag, or a commit hash. Use letters, numbers, dots, hyphens or underscores.');
      return;
    }
    void run('lookup', async signal => {
      setInfo(null);
      const result = await getHuggingFaceDataset({
        client, signal, body: { dataset_id: id, revision: requestedRevision },
      });
      if (signal.aborted) return;
      if (!result.data) throw new Error(requestError(result, 'Could not find the Hugging Face dataset.'));
      setPath(result.data.files[0] ?? manualFileOption);
      setEnteredPath('');
      setInfo(result.data);
    });
  }

  function fetchSource(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!info || active.current) return;
    const wantedConfig = config.trim();
    const wantedSplit = split.trim();
    if (mode === 'sample' && (!wantedConfig || controlCharacter.test(wantedConfig))) {
      setError('Enter a Dataset Viewer configuration, such as default.');
      return;
    }
    if (mode === 'sample' && (!wantedSplit || controlCharacter.test(wantedSplit))) {
      setError('Enter a Dataset Viewer split, such as train.');
      return;
    }
    const filePath = info.files_truncated && path === manualFileOption ? enteredPath : path;
    if (mode === 'file' && (!filePath || filePath.includes('\\') || controlCharacter.test(filePath)
      || filePath.split('/').some(part => !part || part === '.' || part === '..')
      || !/\.(?:csv|tsv|json|jsonl|ndjson)$/i.test(filePath))) {
      setError('Enter an exact repository-relative CSV, TSV, JSON, JSONL or NDJSON file path.');
      return;
    }
    const target = { dataset_id: info.dataset_id, revision: info.revision };
    onFetch();
    void run('download', async signal => {
      const result = await prepareHuggingFaceImport({
        client, signal, body: mode === 'sample'
          ? { ...target, mode, config: wantedConfig, split: wantedSplit, offset: Number(offset), length: Number(length) }
          : { ...target, mode, file_path: filePath },
      });
      if (signal.aborted) return;
      if (!result.data) throw new Error(requestError(result, 'Could not fetch this Hugging Face data.'));
      onPrepared(result.data);
    });
  }

  return (
    <div className="hosted-source">
      <p className="support-text">Import from a public, ungated dataset. No Hugging Face account or token is used.</p>
      <form onSubmit={lookup}>
        <fieldset className="hosted-fields" disabled={disabled || !!busy}>
          <label className="field">Dataset ID
            <input required maxLength={193} placeholder="namespace/dataset" value={datasetId} onChange={event => {
              setDatasetId(event.target.value); setInfo(null); setError('');
            }} />
          </label>
          <label className="field">Revision (optional)
            <input maxLength={96} placeholder="main, tag or commit" value={revision} onChange={event => {
              setRevision(event.target.value); setInfo(null); setError('');
            }} />
          </label>
          <button className="button button-secondary">{busy === 'lookup' ? 'Looking up…' : 'Find dataset'}</button>
        </fieldset>
      </form>
      {info && (
        <form onSubmit={fetchSource}>
          <p className="support-text">Found {info.dataset_id} at <code>{info.revision}</code>. Review its <a href={
            `https://huggingface.co/datasets/${info.dataset_id.split('/').map(encodeURIComponent).join('/')}`
          } target="_blank" rel="noreferrer">dataset card, license and split names</a> before importing.</p>
          <fieldset className="hosted-fields" disabled={disabled || !!busy}>
            <label className="field">Import selection
              <select value={mode} onChange={event => setMode(event.target.value as typeof mode)}>
                <option value="sample">Dataset Viewer sample</option>
                <option value="file">Original file</option>
              </select>
            </label>
            {mode === 'sample' ? <>
              <label className="field">Configuration
                <input required maxLength={128} value={config} onChange={event => setConfig(event.target.value)} />
              </label>
              <label className="field">Split
                <input required maxLength={128} value={split} onChange={event => setSplit(event.target.value)} />
              </label>
              <label className="field">Starting row (zero-based)
                <input type="number" required min={0} max={1000000000} step={1} value={offset} onChange={event => setOffset(event.target.value)} />
              </label>
              <label className="field">Rows to fetch
                <input type="number" required min={1} max={100} step={1} value={length} onChange={event => setLength(event.target.value)} />
              </label>
            </> : <>
              <label className="field">Original file
                <select value={path} onChange={event => setPath(event.target.value)}>
                  {!info.files.length && !info.files_truncated && <option value="">No supported original files</option>}
                  {info.files.map(file => <option key={file} value={file}>{file}</option>)}
                  {info.files_truncated && <option value={manualFileOption}>Enter another file path</option>}
                </select>
              </label>
              {info.files_truncated && path === manualFileOption && <label className="field">Exact repository file path
                <input required maxLength={512} placeholder="data/train.jsonl" value={enteredPath}
                  onChange={event => setEnteredPath(event.target.value)} />
              </label>}
            </>}
            <button className="button button-primary" disabled={mode === 'file' && (
              !path && (!info.files_truncated || !enteredPath.trim())
            )}>
              {busy === 'download' ? 'Fetching…' : 'Fetch for review'}
            </button>
          </fieldset>
          <p className="support-text">
            {mode === 'sample'
              ? 'Fetches up to 100 rows, not the whole split. The viewer must match the selected commit.'
              : 'Original JSONL/NDJSON up to 512 MiB (1 MiB per line), CSV/TSV up to 16 MiB, or JSON arrays up to 8 MiB. Parquet files require a viewer sample.'}
            {mode === 'file' && info.files_truncated && ' Showing the first 200 supported paths. You can also enter an exact path from this commit.'}
          </p>
        </form>
      )}
      {!!busy && <p className="list-status" role="status">{busy === 'lookup' ? 'Looking up the public dataset…' : 'Fetching the selected data from Hugging Face…'}</p>}
      {error && <p className="error-banner" role="alert">{error}</p>}
    </div>
  );
}
