import { useCallback, useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { enrollSshWorker, getSshEnrollmentOptions } from '../api/generated/runs';
import type { SshEnrollmentOptions, SshEnrollmentRefusal } from '../api/generated/runs';
import type { Client } from '../api/generated/runs/client';

const fingerprintPattern = /^SHA256:[A-Za-z0-9+/]{43}$/;
const workerIdPattern = /^[A-Za-z0-9_-]{1,128}$/;
const refusalMessages: Record<SshEnrollmentRefusal['code'], string> = {
  invalid_request: 'Choose a configured worker and confirm its SSH fingerprint.',
  enrollment_unavailable: 'Enrollment could not run. Check the controller configuration.',
  enrollment_busy: 'An enrollment is in progress. Wait for it to finish.',
  enrollment_too_soon: 'Wait a few seconds before trying again.',
  confirmation_expired: 'This confirmation expired. Confirm the fingerprint again.',
  fingerprint_mismatch: 'The fingerprint doesn’t match the configured host key. No connection was made.',
  profile_exists: 'A profile already exists for this worker ID.',
  verification_failed: 'The SSH worker could not be verified. Check its configuration and host key.',
  timed_out: 'The SSH worker didn’t answer in time.',
};
const unknownResult = 'The enrollment result could not be read. Check the saved workers before trying again.';

export function SshEnrollmentForm({ client, refreshSaved }: { client: Client; refreshSaved: () => Promise<void> }) {
  const [options, setOptions] = useState<SshEnrollmentOptions>();
  const [optionsFailed, setOptionsFailed] = useState(false);
  const [workerId, setWorkerId] = useState('');
  const [fingerprint, setFingerprint] = useState('');
  const [confirmed, setConfirmed] = useState(false);
  const [busy, setBusy] = useState(false);
  const [feedback, setFeedback] = useState<{ message: string; success: boolean }>();
  const lifetime = useRef<AbortController | null>(null);
  const submitting = useRef(false);

  const loadOptions = useCallback(async (signal: AbortSignal) => {
    try {
      const { data } = await getSshEnrollmentOptions({ client, signal, redirect: 'error' });
      if (!signal.aborted) {
        const valid = data && (data.state === 'disabled' || data.state === 'unavailable' || (
          data.state === 'available' && typeof data.confirmation_token === 'string'
          && /^[0-9a-f]{32}$/.test(data.confirmation_token) && Array.isArray(data.worker_ids)
          && data.worker_ids.every(id => typeof id === 'string' && workerIdPattern.test(id))
        ));
        setOptions(valid ? data : undefined);
        setOptionsFailed(!valid);
      }
    } catch {
      if (!signal.aborted) setOptionsFailed(true);
    }
  }, [client]);

  useEffect(() => {
    const controller = new AbortController();
    lifetime.current = controller;
    void loadOptions(controller.signal);
    return () => controller.abort();
  }, [loadOptions]);

  const available = options?.state === 'available';
  const token = available ? options.confirmation_token : null;
  const canSubmit = available && !!token && options.worker_ids.includes(workerId) && fingerprintPattern.test(fingerprint) && confirmed;

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const signal = lifetime.current?.signal;
    if (!signal || !token || !canSubmit || submitting.current) return;
    submitting.current = true;
    setBusy(true);
    setFeedback(undefined);
    setConfirmed(false);
    let message = unknownResult;
    let success = false;
    try {
      const { data, error, response } = await enrollSshWorker({ client, signal, redirect: 'error', body: {
        worker_id: workerId, fingerprint, confirmed: true, confirmation_token: token,
      } });
      if (response?.status === 201 && data?.code === 'enrolled') {
        message = 'SSH worker verified and saved.';
        success = true;
      } else if (error?.code && Object.hasOwn(refusalMessages, error.code)) {
        message = refusalMessages[error.code];
      }
    } catch {
      // A lost reply can follow publication. Refresh the list without repeating the enrollment.
    }
    try {
      if (!signal.aborted) {
        if (success) setFingerprint('');
        setFeedback({ message, success });
        await Promise.allSettled([loadOptions(signal), refreshSaved()]);
      }
    } finally {
      submitting.current = false;
      if (!signal.aborted) setBusy(false);
    }
  }

  return (
    <div className="compute-enrollment">
      <h3>Enroll an SSH worker</h3>
      {optionsFailed && <p role="alert" className="inline-error">Could not load SSH enrollment options. Reload this page to try again.</p>}
      {options?.state === 'disabled' && <p>Configure eligible workers on the controller to enable browser enrollment.</p>}
      {options?.state === 'unavailable' && <p role="alert">Check the controller’s SSH enrollment configuration.</p>}
      {available && (
        <form onSubmit={submit} aria-busy={busy}>
          <fieldset disabled={busy || optionsFailed}>
            <label className="field">Worker ID
              <select required value={workerId} onChange={event => { setWorkerId(event.target.value); setConfirmed(false); }}>
                <option value="">Choose a configured worker</option>
                {options.worker_ids.map(id => <option key={id} value={id}>{id}</option>)}
              </select>
            </label>
            <label className="field">SSH host fingerprint
              <input required value={fingerprint} onChange={event => { setFingerprint(event.target.value.trim()); setConfirmed(false); }}
                placeholder="SHA256:…" maxLength={50} autoComplete="off" spellCheck={false} aria-describedby="ssh-fingerprint-help" />
            </label>
            <small id="ssh-fingerprint-help" className="muted">Get the SHA256 host key fingerprint from the worker operator or a trusted console.</small>
            <label className="compute-enrollment-confirm">
              <input type="checkbox" checked={confirmed} required onChange={event => setConfirmed(event.target.checked)} />
              I independently verified this fingerprint for the selected worker.
            </label>
            <small className="muted">ModelForge will make one read-only SSH connection and save the worker if verification succeeds.</small>
            <button className="button button-secondary" type="submit" disabled={!canSubmit}>
              {busy ? 'Verifying…' : 'Verify and enroll'}
            </button>
          </fieldset>
        </form>
      )}
      {feedback && <p role={feedback.success ? 'status' : 'alert'}>{feedback.message}</p>}
    </div>
  );
}
