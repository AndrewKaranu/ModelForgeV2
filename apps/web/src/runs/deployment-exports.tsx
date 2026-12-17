import { useEffect, useRef, useState } from 'react';
import type { Client } from '../api/generated/runs/client';
import { requestError } from '../requests';

const targets = ['merged', 'gguf', 'ollama'] as const;
type Target = typeof targets[number];
type Status = { state: 'idle' | 'running' | 'ready' | 'failed'; message?: string | null; download?: boolean; ollama_model?: string | null };
type Statuses = Record<Target, Status>;
const url = '/api/runs/{run_id}/deployment-exports';
const fallback = 'The deployment export could not be checked. Try again.';
const options: Record<Target, { title: string; help: string; action: string; busy: string; download?: string }> = {
  merged: { title: 'Merged Safetensors', help: 'Standalone Transformers weights and tokenizer, built on the CPU from a supported dense base.',
    action: 'Build Safetensors ZIP', busy: 'Merging the model…', download: 'Download Safetensors ZIP' },
  gguf: { title: 'GGUF (Q4_K_M)', help: 'Smaller, quantized model for llama.cpp and compatible local runners.',
    action: 'Build GGUF', busy: 'Building the GGUF…', download: 'Download GGUF' },
  ollama: { title: 'Ollama', help: 'Build or reuse the GGUF and add it to Ollama running on this controller’s machine. Nothing is uploaded to the cloud.',
    action: 'Import into local Ollama', busy: 'Preparing and importing into Ollama…' },
};

function isStatus(value: unknown): value is Status {
  if (!value || typeof value !== 'object' || !('state' in value)) return false;
  return ['idle', 'running', 'ready', 'failed'].includes(String(value.state))
    && (!('message' in value) || value.message === null || typeof value.message === 'string')
    && (!('download' in value) || typeof value.download === 'boolean')
    && (!('ollama_model' in value) || value.ollama_model === null
      || (typeof value.ollama_model === 'string' && /^modelforge-v2-[a-f0-9]{24}$/.test(value.ollama_model)));
}

function readStatuses(value: unknown): Statuses | null {
  if (!value || typeof value !== 'object' || !('merged' in value) || !('gguf' in value) || !('ollama' in value)) return null;
  const { merged, gguf, ollama } = value;
  return isStatus(merged) && isStatus(gguf) && isStatus(ollama) ? { merged, gguf, ollama } : null;
}

export function DeploymentExports({ client, runId }: { client: Client; runId: string }) {
  const [values, setValues] = useState<Statuses | null>(null);
  const [refresh, setRefresh] = useState(0);
  const [working, setWorking] = useState<Target | null>(null);
  const [problem, setProblem] = useState('');
  const [copyStatus, setCopyStatus] = useState('');
  const pending = useRef<AbortController | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    let next: ReturnType<typeof setTimeout> | undefined;
    async function check() {
      try {
        const result = await client.get<Statuses>({
          url, path: { run_id: runId }, signal: controller.signal,
        });
        if (controller.signal.aborted) return;
        if (!result.response?.ok) throw new Error(requestError(result, fallback));
        const data = readStatuses(result.data);
        if (!data) throw new Error(fallback);
        setValues(data);
        if (targets.some(target => data[target].state === 'running')) next = setTimeout(check, 1500);
      } catch (error) {
        if (controller.signal.aborted) return;
        setProblem(error instanceof Error ? error.message : fallback);
      }
    }
    void check();
    return () => {
      controller.abort();
      if (next) clearTimeout(next);
    };
  }, [client, runId, refresh]);
  useEffect(() => () => pending.current?.abort(), []);

  async function start(target: Target) {
    if (pending.current) return;
    const controller = new AbortController();
    pending.current = controller;
    setWorking(target);
    setProblem('');
    try {
      const result = await client.post<Status>({
        url, path: { run_id: runId }, body: { target }, bodySerializer: value => JSON.stringify(value),
        headers: { 'Content-Type': 'application/json' }, signal: controller.signal,
      });
      if (controller.signal.aborted) return;
      if (!result.response?.ok) throw new Error(requestError(result, fallback));
      if (!isStatus(result.data)) throw new Error(fallback);
      const data = result.data;
      setValues(previous => previous && ({ ...previous, [target]: data }));
    } catch (error) {
      if (!controller.signal.aborted) setProblem(error instanceof Error ? error.message : fallback);
    } finally {
      pending.current = null;
      if (!controller.signal.aborted) {
        setWorking(null);
        setRefresh(value => value + 1);
      }
    }
  }

  async function copyCommand(model: string) {
    try {
      await navigator.clipboard.writeText(`ollama run ${model}`);
      setCopyStatus('Copied.');
    } catch {
      setCopyStatus('Select the command above to copy it.');
    }
  }

  return (
    <section aria-label="Deployment exports">
      <h3 className="detail-subheading">Deployment exports</h3>
      <p className="detail-note">Exports are built locally and may take several minutes. You can leave this page while the controller runs.</p>
      {problem && (
        <p className="notice" role="alert">
          {problem}{' '}
          <button type="button" className="button button-secondary" onClick={() => { setProblem(''); setRefresh(value => value + 1); }}>
            Recheck exports
          </button>
        </p>
      )}
      {values && targets.map(target => {
        const state = values[target];
        const option = options[target];
        const modelName = state.ollama_model;
        const busy = working === target || state.state === 'running';
        const blocked = state.state === 'idle' && !!state.message;
        return (
          <div key={target}>
            <h4>{option.title}</h4>
            <p className="detail-note">{option.help}</p>
            {state.message && <p role={state.state === 'failed' ? 'alert' : undefined}>{state.message}</p>}
            {state.state === 'ready' ? state.download && option.download ? (
              <a className="button button-secondary" download href={client.buildUrl({
                url: `${url}/{target}`, path: { run_id: runId, target },
              })}>{option.download}</a>
            ) : modelName && (
              <div>
                <p>Registration checked in Ollama. Run <code>ollama run {modelName}</code> to try it.</p>
                <button type="button" className="button button-secondary" onClick={() => void copyCommand(modelName)}>
                  Copy Ollama command
                </button>{' '}
                <button type="button" className="button button-secondary" onClick={() => setRefresh(value => value + 1)}>
                  Recheck Ollama
                </button>
                {copyStatus && <p role="status">{copyStatus}</p>}
              </div>
            ) : (
              <button type="button" className="button button-secondary" onClick={() => void start(target)}
                disabled={!!working || blocked || targets.some(name => values[name].state === 'running')}>
                {busy ? option.busy : option.action}
              </button>
            )}
          </div>
        );
      })}
    </section>
  );
}
