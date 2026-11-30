import type { Problem } from './run-data';
import type { Tone } from './run-ui';

const formatter = new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'medium' });

/** An exact local time. It doesn't depend on this computer's clock matching the controller's. */
export function Time({ at }: { at: string | number }) {
  const date = new Date(at);
  return Number.isNaN(date.getTime()) ? <>an unknown time</> : <time dateTime={date.toISOString()}>{formatter.format(date)}</time>;
}

export function Badge({ label, tone }: { label: string; tone: Tone }) {
  return <span className={`run-badge tone-${tone}`}>{label}</span>;
}

/** Old information stays on the page, but always with the time it was loaded. */
export function OutdatedNotice({ problem, loadedAt }: { problem: Problem; loadedAt: number }) {
  return (
    <p className="notice" data-testid="outdated">
      {problem.offline ? 'Can’t reach the controller.' : problem.message}
      {' '}Showing information from <Time at={loadedAt} />. Trying again automatically.
    </p>
  );
}

export function LoadProblem({ problem, onRetry }: { problem: Problem; onRetry: () => void }) {
  return (
    <div className="panel inline-error" role="alert">
      <span>{problem.message}</span>
      <button className="button button-secondary" onClick={onRetry}>Retry</button>
    </div>
  );
}
