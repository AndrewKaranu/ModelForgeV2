export type Polling = { stop: () => void; wake: () => void };
export type Wait = (milliseconds: number, signal: AbortSignal) => Promise<void>;

/** Wait for this long, or until the signal is aborted. It never rejects. */
export const pause: Wait = (milliseconds, signal) => new Promise(resolve => {
  if (signal.aborted) return resolve();
  const done = () => {
    clearTimeout(timer);
    signal.removeEventListener('abort', done);
    resolve();
  };
  const timer = setTimeout(done, milliseconds);
  signal.addEventListener('abort', done);
});

/**
 * Refresh until stopped, with a wait between refreshes. Refreshes never overlap.
 *
 * `wake` ends the current wait. If a refresh is already running, another one starts right after it.
 */
export function startPolling(
  refresh: (signal: AbortSignal) => Promise<void>, delay: () => number, wait: Wait = pause,
): Polling {
  const stopped = new AbortController();
  let sleeping: AbortController | null = null;
  let woken = false;

  async function poll() {
    while (!stopped.signal.aborted) {
      woken = false;
      await refresh(stopped.signal);
      if (woken || stopped.signal.aborted) continue;
      sleeping = new AbortController();
      await wait(delay(), AbortSignal.any([stopped.signal, sleeping.signal]));
      sleeping = null;
    }
  }

  void poll();
  return {
    stop: () => stopped.abort(),
    wake: () => {
      woken = true;
      sleeping?.abort();
    },
  };
}

/** Refresh as soon as the page is visible again or the browser is back online. */
export function wakeOnReturn({ wake }: Polling) {
  const visible = () => {
    if (document.visibilityState === 'visible') wake();
  };
  document.addEventListener('visibilitychange', visible);
  window.addEventListener('online', wake);
  return () => {
    document.removeEventListener('visibilitychange', visible);
    window.removeEventListener('online', wake);
  };
}
