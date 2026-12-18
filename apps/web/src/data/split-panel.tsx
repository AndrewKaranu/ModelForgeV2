import { useEffect, useRef, useState } from 'react';
import { previewDatasetSplits, publishDatasetSplits, recoverDatasetSplits } from '../api/generated/dataset-import';
import type { DatasetManifest, SplitDerivation, SplitPreview, SplitPublication } from '../api/generated/dataset-import';
import type { Client } from '../api/generated/dataset-import/client';
import { errorCode, errorMessage, requestError } from '../requests';
import { forgetSplitAttempt, kindLabels, pendingSplitAttempt, rememberSplitAttempt, splitLabels, splitNotes, versionPath, type SplitAttempt } from './dataset-ui';

const kinds = ['json', 'tool_call', 'text', 'not_scoreable'] as const;

export function SplitPanel({ client, version }: { client: Client; version: DatasetManifest }) {
  const path = { dataset_id: version.dataset_id, version_id: version.version_id };
  const request = useRef<AbortController | null>(null);
  const [pending, setPending] = useState(() => pendingSplitAttempt(path));
  const [mayForget, setMayForget] = useState(false);
  const [seed, setSeed] = useState('0');
  const [balance, setBalance] = useState(false);
  const [preview, setPreview] = useState<SplitPreview | null>(null);
  const [published, setPublished] = useState<SplitPublication | null>(null);
  const [busy, setBusy] = useState<'preview' | 'save' | null>(null);
  const [error, setError] = useState('');

  useEffect(() => () => request.current?.abort(), []);

  const seedValue = /^\d{1,10}$/.test(seed) && Number(seed) <= 2 ** 31 - 1 ? Number(seed) : null;

  function change(update: () => void) {
    request.current?.abort();
    setBusy(null);
    setPreview(null);
    setError('');
    update();
  }

  async function run<T>(kind: 'preview' | 'save', send: (signal: AbortSignal) => Promise<T>) {
    request.current?.abort();
    const controller = new AbortController();
    request.current = controller;
    setBusy(kind);
    setError('');
    try {
      const result = await send(AbortSignal.any([controller.signal, AbortSignal.timeout(30000)]));
      return controller.signal.aborted ? null : result;
    } catch (failure) {
      if (!controller.signal.aborted) setError(errorMessage(failure, 'The request could not be completed.'));
      return null;
    } finally {
      if (request.current === controller) {
        request.current = null;
        setBusy(null);
      }
    }
  }

  async function showPreview() {
    if (seedValue === null) return;
    const result = await run('preview', signal => previewDatasetSplits({
      client, signal, path, body: { seed: seedValue, balance_test_kinds: balance },
    }));
    if (!result) return;
    if (result.data) setPreview(result.data);
    else setError(requestError(result, 'The splits could not be previewed.'));
  }

  async function submit(attempt: SplitAttempt) {
    setMayForget(false);
    const body = attempt.body;
    const headers = { 'Idempotency-Key': attempt.key };
    const result = await run('save', signal => body
      ? publishDatasetSplits({ client, signal, path, body, headers })
      : recoverDatasetSplits({ client, signal, path: { ...path, plan_sha256: attempt.plan }, headers }));
    if (!result) return;
    if (result.data) {
      forgetSplitAttempt(attempt);
      setPending(null);
      setPublished(result.data);
      return;
    }
    const code = errorCode(result);
    if (code === 'split_publication_not_found' || code === 'split_plan_changed' ||
      code === 'split_not_possible' || code === 'idempotency_conflict') {
      setPreview(null);
      setMayForget(true);
    }
    setError(requestError(result, 'Could not check the previous save. Try again to recover its result.'));
  }

  function save() {
    if (pending || request.current || !preview?.plan_sha256) return;
    const attempt = rememberSplitAttempt(path, {
      seed: preview.seed, balance_test_kinds: preview.balance_test_kinds, plan_sha256: preview.plan_sha256,
    });
    setPending(attempt);
    void submit(attempt);
  }

  function dismiss(attempt: SplitAttempt) {
    forgetSplitAttempt(attempt);
    setPending(pendingSplitAttempt(path));
    setPreview(null);
    setError('');
    setMayForget(false);
  }

  if (published) {
    return (
      <section className="panel split-panel" aria-labelledby="split-heading">
        <h2 id="split-heading">Splits saved</h2>
        <p className="support-text">Each split is a new dataset with one version. This version is unchanged.</p>
        <ul className="split-links">
          {(['train', 'validation', 'test'] as const).map(role => (
            <li key={role}><a href={versionPath(published[role])}>Open {splitLabels[role].toLowerCase()} split →</a></li>
          ))}
        </ul>
      </section>
    );
  }

  return (
    <section className="panel split-panel" aria-labelledby="split-heading">
      <div className="section-heading">
        <div><h2 id="split-heading">Train, validation, and test splits</h2><p>Preview an 80/10/10 split before saving it as three new datasets.</p></div>
      </div>
      {pending ? (
        <div className="split-controls">
          <p role="status">{busy === 'save'
            ? pending.body ? 'Saving the requested plan…' : 'Checking whether the previous split was saved…'
            : pending.body
              ? `A previous save for seed ${pending.body.seed} did not return a result. Retry the original plan without changing it.`
              : 'A previous split save did not return a result. Check for the already saved versions before making a new plan.'}</p>
          <button className="button button-secondary" disabled={busy !== null}
            onClick={() => { if (!request.current) void submit(pending); }}>
            {busy === 'save' ? pending.body ? 'Saving…' : 'Checking previous save…'
              : pending.body ? 'Retry original save' : 'Check previous save'}
          </button>
          {mayForget && <button className="button button-secondary" disabled={busy !== null}
            onClick={() => dismiss(pending)}>Dismiss this attempt</button>}
        </div>
      ) : <div className="split-controls">
        <label className="field">Seed
          <input inputMode="numeric" value={seed} onChange={event => change(() => setSeed(event.target.value))} aria-invalid={seedValue === null} />
        </label>
        <label className="exclusion">
          <input type="checkbox" checked={balance} onChange={event => change(() => setBalance(event.target.checked))} />
          Balance test kinds
        </label>
        <button className="button button-secondary" disabled={busy !== null || seedValue === null} onClick={() => void showPreview()}>
          {busy === 'preview' ? 'Previewing…' : 'Preview splits'}
        </button>
      </div>}
      {!pending && seedValue === null && <p className="error-banner" role="alert">Enter a whole number from 0 to 2147483647.</p>}
      {!pending && preview && <PreviewDetails preview={preview} />}
      {error && <p className="error-banner" role="alert">{error}</p>}
      {!pending && preview?.plan_sha256 && (
        <div className="recovery-actions">
          <button className="button button-primary" disabled={busy !== null} onClick={() => void save()}>
            {busy === 'save' ? 'Saving…' : 'Save 3 splits'}
          </button>
        </div>
      )}
    </section>
  );
}

function PreviewDetails({ preview }: { preview: SplitPreview }) {
  return (
    <>
      <table className="split-table">
        <caption className="support-text">Planned rows for seed {preview.seed}</caption>
        <thead>
          <tr><th scope="col">Split</th><th scope="col">Rows</th><th scope="col">Target</th>{kinds.map(kind => <th scope="col" key={kind}>{kindLabels[kind]}</th>)}</tr>
        </thead>
        <tbody>
          {preview.splits.map(split => {
            const counts = Object.fromEntries(split.kinds.map(item => [item.kind, item.rows]));
            return (
              <tr key={split.role}>
                <th scope="row">{splitLabels[split.role]}</th><td>{split.rows}</td><td>{split.target_rows}</td>
                {kinds.map(kind => <td key={kind}>{counts[kind] ?? 0}</td>)}
              </tr>
            );
          })}
        </tbody>
      </table>
      <ul className="split-notes">{splitNotes(preview).map(note => <li key={note}>{note}</li>)}</ul>
      {preview.failures.length > 0 && (
        <div className="error-banner" role="alert">
          <strong>These splits can’t be saved.</strong>
          <ul>{preview.failures.map(failure => <li key={`${failure.code}:${failure.role}`}>{failure.message}</li>)}</ul>
        </div>
      )}
    </>
  );
}

export function SplitLineage({ derivation }: { derivation: SplitDerivation }) {
  return (
    <>
      <div><dt>Split</dt><dd>{splitLabels[derivation.role]}</dd></div>
      <div><dt>Split from</dt><dd><a href={versionPath(derivation.parent)}>Parent version</a></dd></div>
      <div><dt>Seed</dt><dd>{derivation.seed}{derivation.balance_test_kinds ? ', test kinds balanced' : ''}</dd></div>
      {derivation.members.filter(member => member.role !== derivation.role).map(member => (
        <div key={member.role}><dt>{splitLabels[member.role]} split</dt><dd><a href={versionPath(member)}>Open</a></dd></div>
      ))}
    </>
  );
}
