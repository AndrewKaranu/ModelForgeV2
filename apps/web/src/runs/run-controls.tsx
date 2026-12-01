import { useEffect, useId, useLayoutEffect, useRef, useState } from 'react';
import type { KeyboardEvent, MouseEvent, ReactNode, RefObject } from 'react';
import type { JobRun } from '../api/generated/runs';
import { beginning, cancelEffect, canCancel, canRetry, retryRequest, startOptions } from './controls';
import type { Confirmable, RetryStart, StartOption } from './controls';
import type { RunAction, RunSnapshot } from './run-data';
import { Time } from './status';

type Kind = RunAction['kind'];

const progressText: Record<Kind, string> = { cancel: 'Cancelling the run…', retry: 'Starting a new attempt…' };

/**
 * What's open. A replaced history, or a cancel that would now do something else, needs a new
 * decision. Each panel can send only one request.
 */
type Opened = { kind: Kind; attemptId: string; history: number; effect: string; sent: boolean };

/** Holding a key down repeats it, which would press whichever button has focus again and again. */
function ignoreHeldKey(event: KeyboardEvent) {
  if (event.repeat && (event.key === 'Enter' || event.key === ' ')) event.preventDefault();
}

/** Cancel or retry the run. Both need a second step, and neither is ever sent automatically. */
export function RunControls({ run, snapshot, heading, onCancel, onRetry }: {
  run: JobRun; snapshot: RunSnapshot; heading: RefObject<HTMLHeadingElement | null>;
  onCancel: (shown: Confirmable) => void; onRetry: (shown: Confirmable, start: RetryStart) => void;
}) {
  const [opened, setOpened] = useState<Opened | null>(null);
  const openers = useRef<Partial<Record<Kind, HTMLButtonElement | null>>>({});
  const { action } = snapshot;
  const busy = action !== null && action.status !== 'finished';
  // While new activity loads, this can be a little older than the run. It still has to mean the same thing.
  const shown = snapshot.confirmable;
  const ready = shown !== null && shown.run.attempt_id === run.attempt_id && shown.run.state === run.state;
  const allowed = { cancel: canCancel(run), retry: canRetry(run) };
  // It closes if the run moves on, such as after a change in another tab. Its text never changes
  // while it's open, so a click can't confirm something that it didn't say when the click started.
  // It also closes once its request finishes, so trying again always needs a new decision.
  const open = opened && opened.attemptId === run.attempt_id && opened.history === snapshot.history
    && allowed[opened.kind] && (opened.sent ? busy : opened.kind === 'retry' || opened.effect === cancelEffect(run))
    ? opened.kind : null;

  const previous = useRef<Kind | null>(null);
  useEffect(() => {
    const closed = previous.current;
    previous.current = open;
    // Closing removes the focused button. Don't move focus if it's already somewhere else.
    if (closed && !open && document.activeElement === document.body) {
      (openers.current[closed] ?? heading.current)?.focus({ preventScroll: true });
    }
  }, [open, heading]);

  if (!allowed.cancel && !allowed.retry && !action) return null;
  const toggle = (kind: Kind) => {
    if (open === kind) setOpened(null);
    // Otherwise, a panel opened now could be confirmed before its user sees what the first request did.
    // The run and its activity must also agree, because that's what the user confirms.
    else if (!busy && ready) setOpened({ kind, attemptId: run.attempt_id, history: snapshot.history, effect: cancelEffect(run), sent: false });
  };
  const send = (request: (shown: Confirmable) => void) => {
    if (!opened || opened.sent || !shown || !ready) return;
    setOpened({ ...opened, sent: true });
    request(shown);
  };
  const blocked = snapshot.problem ? 'You can continue once the page has loaded the run again.'
    : ready ? null : 'You can continue once the run’s activity has loaded.';
  const close = () => setOpened(null);
  const opener = (kind: Kind, label: string, style: string) => allowed[kind] && (
    <Opener
      onButton={button => { openers.current[kind] = button; }} heading={heading}
      className={`button ${style}`} expanded={open === kind} disabled={busy || !ready} onClick={() => toggle(kind)}
    >{label}</Opener>
  );
  return (
    <section className="run-controls" aria-label="Run controls" onKeyDown={ignoreHeldKey}>
      <div className="run-controls-buttons">
        {opener('retry', 'Retry run', 'button-primary')}
        {opener('cancel', 'Cancel run', 'button-secondary')}
      </div>
      {open === 'cancel' && (
        <CancelPanel effect={opened!.effect} busy={busy} blocked={blocked} onConfirm={() => send(onCancel)} onClose={close} />
      )}
      {open === 'retry' && (
        <RetryPanel
          run={run} snapshot={snapshot} busy={busy} blocked={blocked} onClose={close}
          onConfirm={start => send(shown => onRetry(shown, start))}
        />
      )}
      {/* These are next to the button that was pressed, so they're visible on a small screen. */}
      <p className="control-progress" role="status">{
        busy ? action.message ?? progressText[action.kind]
          : ready || !(allowed.cancel || allowed.retry) ? ''
          : 'You can cancel or retry this run once its activity has loaded.'
      }</p>
      {busy && action.warning && <p className="notice">{action.warning}</p>}
      {action?.status === 'finished' && (
        <p className={action.uncertain ? 'notice' : 'error-banner'} role="alert">{action.message}</p>
      )}
    </section>
  );
}

/** A button that opens a panel. If it's removed while it has focus, move the focus to the run's name. */
function Opener({ onButton, heading, className, expanded, disabled, onClick, children }: {
  onButton: (button: HTMLButtonElement | null) => void; heading: RefObject<HTMLHeadingElement | null>;
  className: string; expanded: boolean; disabled: boolean; onClick: () => void; children: ReactNode;
}) {
  const button = useRef<HTMLButtonElement>(null);
  useLayoutEffect(() => {
    const current = button.current;
    onButton(current);
    // React runs this before it removes the button, so the button still has focus.
    return () => {
      onButton(null);
      if (current && document.activeElement === current) heading.current?.focus({ preventScroll: true });
    };
    // Only when it's added or removed.
  }, []);
  return (
    <button ref={button} className={className} aria-expanded={expanded} aria-disabled={disabled} onClick={onClick}>{children}</button>
  );
}

/** What a confirm button would have done when a press started. Null means nothing. */
type Press = { offer: string | null };

/**
 * Remember each key and pointer that's pressing a button. They're separate, so one that ends never
 * affects another that's still held. A press that never becomes a click must not affect a later one.
 */
function usePresses(button: RefObject<HTMLButtonElement | null>) {
  // Keys are listed by their code, which doesn't change if Shift or Alt is also held.
  const keys = useRef(new Map<string, Press>());
  const pointers = useRef(new Map<number, Press>());
  useEffect(() => {
    // Releasing Space clicks straight after this event, so wait until that's done. By then, the same
    // key could have started another press. This also hears the release if focus has moved.
    const keyUp = ({ code }: globalThis.KeyboardEvent) => {
      const press = keys.current.get(code);
      setTimeout(() => { if (keys.current.get(code) === press) keys.current.delete(code); });
    };
    // Neither of these clicks the button.
    const cancelled = ({ pointerId }: PointerEvent) => { pointers.current.delete(pointerId); };
    const pointerUp = (event: PointerEvent) => {
      if (!button.current?.contains(event.target as Node)) cancelled(event);
    };
    window.addEventListener('keyup', keyUp, true);
    window.addEventListener('pointercancel', cancelled, true);
    window.addEventListener('pointerup', pointerUp, true);
    return () => {
      window.removeEventListener('keyup', keyUp, true);
      window.removeEventListener('pointercancel', cancelled, true);
      window.removeEventListener('pointerup', pointerUp, true);
    };
  }, [button]);

  return {
    keyDown: (code: string, offer: string | null) => { keys.current.set(code, { offer }); },
    pointerDown: (id: number, offer: string | null) => {
      // Keep the latest one last.
      pointers.current.delete(id);
      pointers.current.set(id, { offer });
    },
    /** Whether a click can confirm this. A screen reader click usually has no press. */
    allows: ({ detail, nativeEvent }: MouseEvent, offer: string) => {
      const { pointerId, pointerType } = nativeEvent as Partial<PointerEvent>;
      if (!detail && !pointerType) {
        // This doesn't say which key it came from, so it must match every key that's held.
        return [...keys.current.values()].every(press => press.offer === offer);
      }
      // Some browsers don't say which pointer clicked, so use the latest one.
      const id = pointerId !== undefined && pointers.current.has(pointerId) ? pointerId : [...pointers.current.keys()].at(-1);
      if (id === undefined) return true;
      const press = pointers.current.get(id);
      pointers.current.delete(id);
      return press?.offer === offer;
    },
  };
}

/**
 * A step that needs confirming. `choice` identifies exactly what it would do, because different
 * choices can have the same button text. `blocked` says why it can't be confirmed yet.
 */
function Panel({ title, confirm, choice, style, busy, blocked, keep, onConfirm, onClose, children }: {
  title: string; confirm: string; choice: string; style: string; busy: boolean; blocked: string | null; keep: string;
  onConfirm: () => void; onClose: () => void; children: ReactNode;
}) {
  const id = useId();
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => heading.current?.focus(), []);
  // What this button would do now. Null means nothing.
  const offer = busy || blocked !== null ? null : choice;
  const button = useRef<HTMLButtonElement>(null);
  const presses = usePresses(button);
  const click = (event: MouseEvent) => {
    // It can change during a press, which must not confirm something new. Always check the press,
    // so that a click on an unavailable button also ends it.
    if (presses.allows(event, offer ?? '') && offer !== null) onConfirm();
  };
  return (
    <section
      className="panel control-panel" aria-labelledby={id}
      onKeyDown={event => { if (event.key === 'Escape') onClose(); }}
    >
      <h2 id={id} ref={heading} tabIndex={-1}>{title}</h2>
      {children}
      {blocked && <p className="notice" id={`${id}-blocked`}>{blocked}</p>}
      <div className="run-controls-buttons">
        {/* A disabled button would lose keyboard focus, so this one stays focusable and does nothing. */}
        <button
          ref={button} className={`button ${style}`} aria-disabled={busy || blocked !== null}
          aria-describedby={blocked ? `${id}-blocked` : undefined}
          onPointerDown={event => presses.pointerDown(event.pointerId, offer)}
          onKeyDown={event => { if (!event.repeat && (event.key === 'Enter' || event.key === ' ')) presses.keyDown(event.code, offer); }}
          onClick={click}
        >{confirm}</button>
        {/* Once it's sent, closing the panel doesn't stop it. */}
        <button className="button button-secondary" onClick={onClose}>{busy ? 'Close' : keep}</button>
      </div>
    </section>
  );
}

function CancelPanel({ effect, busy, blocked, onConfirm, onClose }: {
  effect: string; busy: boolean; blocked: string | null; onConfirm: () => void; onClose: () => void;
}) {
  return (
    <Panel
      title="Cancel this run?" confirm="Yes, cancel run" choice={effect} keep="Keep run" style="button-danger"
      busy={busy} blocked={blocked} onConfirm={onConfirm} onClose={onClose}
    >
      <p>{effect} This can’t be undone. A cancelled run can’t be resumed, but its history stays.</p>
    </Panel>
  );
}

export function RetryPanel({ run, snapshot, busy, blocked: notReady, onConfirm, onClose }: {
  run: JobRun; snapshot: RunSnapshot; busy: boolean; blocked: string | null;
  onConfirm: (start: RetryStart) => void; onClose: () => void;
}) {
  const name = useId();
  const { attempts, checkpoints, events, detailsReady } = snapshot;
  const { options, suggested, reason } = startOptions(run, attempts, checkpoints, events);
  // Undefined until the suggestion is known. After that, only the user changes it, so the starting
  // point can't change just before they confirm it.
  const [chosen, setChosen] = useState<string | null | undefined>(undefined);
  if (chosen === undefined && detailsReady) setChosen(suggested);
  const start = options.find(option => option.id === chosen);
  const removed = detailsReady && typeof chosen === 'string' && !start;

  const blocked = notReady
    ?? (!detailsReady ? 'Loading the latest attempts and checkpoints…'
      : removed ? 'The checkpoint you chose is no longer available. Choose where to start.'
      : !start ? `${reason ? `${reason} ` : ''}Choose where to start.`
      : null);
  const attempt = `Start attempt ${run.attempt_number + 1}`;
  return (
    <Panel
      title="Retry this run" choice={start?.id ?? ''} keep="Close" style="button-primary" busy={busy} blocked={blocked} onClose={onClose}
      confirm={!start ? attempt : start.id === beginning ? `${attempt} from the beginning` : `${attempt} from step ${start.step}`}
      onConfirm={() => { if (start) onConfirm(retryRequest(start.id)); }}
    >
      <p>This starts a new attempt in the same run, with the same request. Earlier attempts stay in its history.</p>
      {run.worker_active && <p>The previous worker is still stopping. The new attempt waits until it has stopped.</p>}
      {run.kind === 'cpu_test' ? <p>CPU test runs always start from the beginning.</p>
        : run.kind === 'eval' ? <p>Evaluation restarts from the first case.</p> : chosen !== undefined && (
        <>
          <fieldset className="start-options" disabled={busy}>
            <legend>Start from</legend>
            {options.map(option => (
              <label key={option.id}>
                <input
                  type="radio" name={name} value={option.id} checked={option.id === chosen}
                  onChange={() => setChosen(option.id)}
                />
                <StartDetails option={option} suggested={option.id === suggested} />
              </label>
            ))}
          </fieldset>
          {options.length > 1 && (
            <p>
              A run keeps only its most recently saved checkpoints. As the new attempt saves more, older ones are
              removed, even if they’re from later steps.
            </p>
          )}
        </>
      )}
    </Panel>
  );
}

function StartDetails({ option, suggested }: { option: StartOption; suggested: boolean }) {
  if (option.id === beginning) {
    return (
      <span>
        <strong>The beginning{suggested && ' (suggested)'}</strong>
        <small>Trains every step again</small>
      </span>
    );
  }
  return (
    <span>
      <strong>Step {option.step}{suggested && ' (suggested)'}</strong>
      <small>
        {option.attempt === null ? 'Unknown attempt' : `Attempt ${option.attempt}`}
        {option.savedAt && <> · Saved <Time at={option.savedAt} /></>}
      </small>
      {option.refusedBy !== null && (
        <small className="start-refused">Attempt {option.refusedBy} couldn’t start from this checkpoint</small>
      )}
    </span>
  );
}
