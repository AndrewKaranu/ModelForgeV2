import { useEffect, useRef, useState } from 'react';
import { checkRunExportReadiness } from '../api/generated/runs';
import type { Client } from '../api/generated/runs/client';
import { requestError } from '../requests';

const failed = 'The adapter could not be downloaded. Try again.';

export async function prepareAdapterDownload(client: Client, runId: string, signal: AbortSignal) {
  const path = { run_id: runId };
  const result = await checkRunExportReadiness({ client, signal, path });
  signal.throwIfAborted();
  if (!result.response?.ok) throw new Error(requestError(result, failed));
  if (result.response.status !== 204) throw new Error(failed);
  return client.buildUrl({ url: '/api/runs/{run_id}/export', path });
}

export function AdapterDownload({ client, runId }: { client: Client; runId: string }) {
  const active = useRef<AbortController | null>(null);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState('');
  useEffect(() => () => active.current?.abort(), []);

  async function download() {
    if (active.current) return;
    const controller = new AbortController();
    active.current = controller;
    setBusy(true);
    setProblem('');
    try {
      const link = document.createElement('a');
      link.href = await prepareAdapterDownload(client, runId, controller.signal);
      link.download = '';
      link.click();
    } catch (error) {
      if (!controller.signal.aborted) setProblem(error instanceof Error ? error.message : failed);
    } finally {
      active.current = null;
      if (!controller.signal.aborted) setBusy(false);
    }
  }

  return (
    <>
      <button className="button button-secondary" type="button" aria-disabled={busy} onClick={download}>
        {busy ? 'Checking adapter files…' : 'Download adapter ZIP'}
      </button>
      {problem && <p className="notice" role="alert">{problem}</p>}
    </>
  );
}
