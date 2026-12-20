import { useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { prepareKaggleDatasetSource } from '../api/generated/dataset-import';
import type { PreparedRemoteSource } from '../api/generated/dataset-import';
import type { Client } from '../api/generated/dataset-import/client';
import { errorMessage, requestError } from '../requests';

export function KaggleSource({ client, disabled, onFetch, onPrepared }: {
  client: Client;
  disabled: boolean;
  onFetch: () => void;
  onPrepared: (source: PreparedRemoteSource) => void;
}) {
  const active = useRef<AbortController | null>(null);
  const [dataset, setDataset] = useState('');
  const [version, setVersion] = useState('');
  const [path, setPath] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const validVersion = /^[1-9][0-9]{0,9}$/.test(version) && Number(version) <= 2147483647;
  const ready = dataset.trim().length > 0 && validVersion && path.trim().length > 0;
  useEffect(() => () => active.current?.abort(), []);

  async function prepare(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!ready || disabled || active.current) return;
    onFetch();
    const controller = new AbortController();
    active.current = controller;
    setBusy(true);
    setError('');
    try {
      const result = await prepareKaggleDatasetSource({
        client, signal: controller.signal,
        body: { dataset_id: dataset.trim(), version: Number(version), file_path: path.trim() },
      });
      if (!controller.signal.aborted) {
        if (!result.data) throw new Error(requestError(result, 'Could not fetch this Kaggle file.'));
        onPrepared(result.data);
      }
    } catch (err) {
      if (!controller.signal.aborted) setError(errorMessage(err, 'Could not fetch this Kaggle file.'));
    } finally {
      active.current = null;
      if (!controller.signal.aborted) setBusy(false);
    }
  }

  return (
    <div className="hosted-source">
      <p className="support-text">Choose one public file: JSONL/NDJSON up to 512 MiB (1 MiB per line), CSV/TSV up to 16 MiB, or JSON arrays up to 8 MiB. Use the exact filename and version shown on Kaggle.</p>
      <form onSubmit={event => void prepare(event)}>
        <fieldset className="hosted-fields" disabled={disabled || busy}>
          <label className="field">Kaggle dataset URL or ID
            <input value={dataset} maxLength={256} placeholder="owner/dataset" onChange={event => setDataset(event.target.value)} />
          </label>
          <label className="field">Dataset version
            <input value={version} inputMode="numeric" maxLength={10} placeholder="1" onChange={event => setVersion(event.target.value)} />
          </label>
          <label className="field">Exact file path
            <input value={path} maxLength={512} placeholder="data.csv" onChange={event => setPath(event.target.value)} />
          </label>
          <button className="button button-primary" disabled={!ready}>{busy ? 'Fetching…' : 'Inspect Kaggle file'}</button>
        </fieldset>
      </form>
      {error && <p className="error-banner" role="alert">{error}</p>}
    </div>
  );
}
