import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { flushSync } from 'react-dom';
import type { JobRun, RunAttempt } from '../api/generated/runs';
import type { Client } from '../api/generated/runs/client';
import { wakeOnReturn } from '../polling';
import { canProduceOutput } from './controls';
import { emptyOutput, watchOutput } from './output';
import type { Output } from './output';
import { Time } from './status';

/** How close to the end still counts as being at the end, in pixels. */
const endMargin = 24;

/**
 * One attempt's raw training output. Nothing loads until the user opens it, and hiding it or
 * leaving the tab removes it. Use the attempt as this component's key, so each one starts hidden.
 */
export function OutputTab({ client, run, attemptId, attempt, number }: {
  client: Client; run: JobRun; attemptId: string; attempt: RunAttempt | undefined; number: number;
}) {
  const [shown, setShown] = useState(false);
  useEffect(() => {
    // Browsers can keep the whole page when the user leaves, and show it again when they go back.
    // Remove the output and stop loading before that happens, not in a later update.
    const hide = () => flushSync(() => setShown(false));
    window.addEventListener('pagehide', hide);
    return () => window.removeEventListener('pagehide', hide);
  }, []);
  const evaluation = run.kind === 'eval';
  return (
    <section className="panel detail-panel" aria-labelledby="output-heading">
      <h2 id="output-heading">{evaluation ? 'Worker output' : 'Training output'} <small>Attempt {number}</small></h2>
      {run.kind === 'cpu_test' ? <p className="detail-note">CPU test runs don’t have training output.</p> : (
        <>
          <p className="notice">
            {evaluation
              ? 'This is the evaluation worker’s private log. It records error types and code locations, and can include local file paths. Check it before you share it or take a screenshot.'
              : 'This is the raw output from the training worker. It can include text from your datasets and local file paths. Check it before you share it or take a screenshot.'}
          </p>
          <div className="output-actions">
            <button className="button button-secondary" aria-expanded={shown} onClick={() => setShown(!shown)}>
              {`${shown ? 'Hide' : 'Show'} ${evaluation ? 'worker' : 'training'} output`}
            </button>
          </div>
          {shown && (
            <OutputView
              client={client} runId={run.run_id} attemptId={attemptId} number={number}
              expected={canProduceOutput(run, attemptId, attempt)}
            />
          )}
        </>
      )}
    </section>
  );
}

function OutputView({ client, runId, attemptId, number, expected }: {
  client: Client; runId: string; attemptId: string; number: number; expected: boolean;
}) {
  const [output, setOutput] = useState(emptyOutput);
  const latestExpected = useRef(expected);
  latestExpected.current = expected;
  useEffect(() => {
    const polling = watchOutput(client, runId, attemptId, () => latestExpected.current, setOutput);
    const stopListening = wakeOnReturn(polling);
    return () => {
      stopListening();
      polling.stop();
    };
  }, [client, runId, attemptId]);

  // Follow new output, unless the user has scrolled up to read something.
  const box = useRef<HTMLPreElement>(null);
  const atEnd = useRef(true);
  useLayoutEffect(() => {
    if (box.current && atEnd.current) box.current.scrollTop = box.current.scrollHeight;
  }, [output.text]);

  return (
    <>
      {output.problem && (
        <p className="notice">
          {output.problem.message}
          {output.loadedAt !== null && <> Showing output loaded <Time at={output.loadedAt} />.</>} Trying again automatically.
        </p>
      )}
      <OutputStatus output={output} waiting={expected} />
      {output.text && (
        <pre
          ref={box} className="output-text" tabIndex={0} role="region" aria-label={`Training output from attempt ${number}`}
          onScroll={({ currentTarget: { scrollHeight, scrollTop, clientHeight } }) => {
            atEnd.current = scrollHeight - scrollTop - clientHeight < endMargin;
          }}
        >{output.text}</pre>
      )}
    </>
  );
}

/** `waiting` means that the attempt could still produce its first output. */
export function OutputStatus({ output, waiting }: { output: Output; waiting: boolean }) {
  let message: string | null = null;
  if (output.missing) {
    message = waiting ? 'This attempt has no output yet. Checking again automatically.'
      : 'This attempt doesn’t have any training output.';
  } else if (output.complete) {
    message = output.text ? 'This attempt’s output is complete.' : 'This attempt finished without any output.';
  } else if (output.loadedAt === null) {
    message = output.problem ? null : 'Loading output…';
  } else if (!output.problem) {
    message = output.text ? 'New output appears here automatically.' : 'No output yet. Checking again automatically.';
  }
  return (
    <>
      <p className="detail-note" role="status">{message}</p>
      {output.trimmed && <p className="detail-note">Only the most recent output is shown. Earlier output isn’t shown here.</p>}
    </>
  );
}
