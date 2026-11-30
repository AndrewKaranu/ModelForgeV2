import { useEffect, useId, useMemo, useRef, useState } from 'react';
import type { KeyboardEvent, PointerEvent } from 'react';
import { lines, thin } from './metrics';
import type { MetricPath, Point, Series } from './metrics';

const height = 240;
const margin = { top: 14, right: 18, bottom: 32, left: 56 };
const mostPoints = 400;
const tablePage = 100;

const significant = new Intl.NumberFormat(undefined, { maximumSignificantDigits: 4 });
const scientific = new Intl.NumberFormat(undefined, { notation: 'scientific', maximumSignificantDigits: 3 });

/** Losses can fall by several orders of magnitude, so very small values use scientific notation. */
export function formatValue(value: number) {
  return value !== 0 && Math.abs(value) < 0.001 ? scientific.format(value) : significant.format(value);
}

/** Round tick values from zero: 1, 2 or 5 times a power of ten. The last one is at or above `top`. */
export function linearTicks(top: number, count = 4) {
  if (!(top > 0)) return [0, 1];
  const rough = top / count;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 5, 10].map(factor => factor * power).find(candidate => candidate >= rough) ?? rough;
  const ticks = [0];
  // Multiplying avoids adding up rounding errors, such as 0.30000000000000004.
  for (let index = 1; ticks[ticks.length - 1] < top; index += 1) ticks.push(Number((index * step).toPrecision(12)));
  return ticks;
}

/**
 * The lowest and highest values, and the lowest above zero. This uses a loop, because passing a
 * long run's values to Math.min at once exceeds the browser's limit on arguments.
 */
export function extent(values: Iterable<number | null>) {
  let count = 0;
  let low = Infinity;
  let high = -Infinity;
  let lowPositive = Infinity;
  for (const value of values) {
    if (value === null) continue;
    count += 1;
    if (value < low) low = value;
    if (value > high) high = value;
    if (value > 0 && value < lowPositive) lowPositive = value;
  }
  return { count, low, high, lowPositive };
}

function useWidth() {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(640);
  useEffect(() => {
    const element = ref.current;
    if (!element) return;
    const observer = new ResizeObserver(([entry]) => setWidth(Math.max(240, Math.floor(entry.contentRect.width))));
    observer.observe(element);
    return () => observer.disconnect();
  }, []);
  return [ref, width] as const;
}

function summary(points: Point[], key: 'loss' | 'evalLoss', name: string) {
  const values = points.filter(point => point[key] !== null);
  if (!values.length) return null;
  const first = values[0];
  const last = values[values.length - 1];
  const lowest = values.reduce((low, point) => ((point[key] as number) < (low[key] as number) ? point : low));
  if (values.length === 1) return `${name} was ${formatValue(first[key] as number)} at step ${first.step}.`;
  return `${name} went from ${formatValue(first[key] as number)} at step ${first.step} to ${formatValue(last[key] as number)} `
    + `at step ${last.step}. The lowest was ${formatValue(lowest[key] as number)} at step ${lowest.step}.`;
}

/**
 * Training and evaluation loss along the path that led to an attempt. Lines never join across
 * missing steps. Long runs draw fewer points, but the summary, readout and table use exact values.
 */
export function LossChart({ path, numbers }: { path: MetricPath; numbers: Map<string, number> }) {
  const { points } = path;
  const [ref, width] = useWidth();
  // Null until the user chooses a scale. Until then, it follows the data as more of it loads.
  const [log, setLog] = useState<boolean | null>(null);
  const [chosen, setChosen] = useState<number | null>(null);
  const [rows, setRows] = useState(tablePage);
  const titleId = useId();
  const summaryId = useId();

  const drawn = useMemo(() => {
    const thinned = (key: 'loss' | 'evalLoss') => lines(points, key).map(series => thin(series, mostPoints));
    return { loss: thinned('loss'), evalLoss: thinned('evalLoss') };
  }, [points]);
  const range = useMemo(() => extent(function* measurements() {
    for (const point of points) {
      yield point.loss;
      yield point.evalLoss;
    }
  }()), [points]);
  // A logarithmic scale can't show zero, so it isn't offered when any loss is zero. Losses often
  // fall by several orders of magnitude, which a linear scale flattens near zero, so a wide range
  // starts on a log scale.
  const canLog = range.count > 0 && range.low > 0;
  const wide = canLog && range.high / range.low > 100;
  const useLog = (log ?? wide) && canLog;

  if (!range.count) return null;
  const firstStep = points[0].step;
  const lastStep = points[points.length - 1].step;
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;
  const x = (step: number) => margin.left + (lastStep === firstStep ? plotWidth / 2 : ((step - firstStep) / (lastStep - firstStep)) * plotWidth);

  let y: (value: number) => number;
  let ticks: number[];
  if (useLog) {
    const low = Math.floor(Math.log10(range.low));
    const high = Math.max(low + 1, Math.ceil(Math.log10(range.high)));
    ticks = Array.from({ length: high - low + 1 }, (_, index) => 10 ** (low + index));
    if (ticks.length > 7) ticks = ticks.filter((_, index) => index % Math.ceil(ticks.length / 6) === 0 || index === ticks.length - 1);
    y = value => margin.top + plotHeight - ((Math.log10(value) - low) / (high - low)) * plotHeight;
  } else {
    ticks = linearTicks(range.high);
    const top = ticks[ticks.length - 1] || 1;
    y = value => margin.top + plotHeight - (value / top) * plotHeight;
  }
  const stepTicks = linearTicks(lastStep, 5).filter(step => step >= firstStep && step <= lastStep);
  const pathFor = (series: Series) => series.points
    .map((point, index) => `${index ? 'L' : 'M'}${x(point.step).toFixed(1)},${y(point.value).toFixed(1)}`).join('');

  const index = chosen === null ? null : Math.min(chosen, points.length - 1);
  const current = index === null ? null : points[index];
  const nearest = (clientX: number, box: DOMRect) => {
    const step = firstStep + ((clientX - box.left - margin.left) / plotWidth) * (lastStep - firstStep);
    let best = 0;
    points.forEach((point, at) => { if (Math.abs(point.step - step) < Math.abs(points[best].step - step)) best = at; });
    return best;
  };
  const onPointer = (event: PointerEvent<SVGSVGElement>) => setChosen(nearest(event.clientX, event.currentTarget.getBoundingClientRect()));
  const onKey = (event: KeyboardEvent<SVGSVGElement>) => {
    const at = index ?? points.length - 1;
    const jump = Math.max(1, Math.round(points.length / 10));
    const next = {
      ArrowLeft: at - 1, ArrowRight: at + 1, PageDown: at - jump, PageUp: at + jump, Home: 0, End: points.length - 1,
    }[event.key];
    if (next === undefined) return;
    event.preventDefault();
    setChosen(Math.max(0, Math.min(points.length - 1, next)));
  };

  const description = [summary(points, 'loss', 'Training loss'), summary(points, 'evalLoss', 'Evaluation loss')].filter(Boolean).join(' ');
  const hasEval = drawn.evalLoss.length > 0;
  return (
    <section className="loss-chart" aria-labelledby={titleId}>
      <div className="chart-heading">
        <h3 id={titleId}>Loss by step</h3>
        <div className="chart-legend" aria-hidden="true">
          <span><i className="key key-loss" />Training</span>
          {hasEval && <span><i className="key key-eval" />Evaluation</span>}
        </div>
        {canLog && (
          <label className="chart-toggle">
            <input type="checkbox" checked={useLog} onChange={event => setLog(event.target.checked)} /> Log scale
          </label>
        )}
      </div>
      <p id={summaryId} className="chart-summary">{description}</p>
      <div ref={ref} className="chart-frame">
        <svg
          width={width} height={height} role="img" tabIndex={0} aria-labelledby={titleId} aria-describedby={summaryId}
          onPointerMove={onPointer} onPointerLeave={() => setChosen(null)} onKeyDown={onKey} onBlur={() => setChosen(null)}
        >
          <title>{`Loss by step${useLog ? ', on a log scale' : ''}. Use the arrow keys to read each step.`}</title>
          {ticks.map(tick => (
            <g key={tick} className="chart-grid">
              <line x1={margin.left} x2={width - margin.right} y1={y(tick)} y2={y(tick)} />
              <text x={margin.left - 8} y={y(tick)} dy="0.32em" textAnchor="end">{formatValue(tick)}</text>
            </g>
          ))}
          {stepTicks.map(step => (
            <text key={step} className="chart-axis" x={x(step)} y={height - 10} textAnchor="middle">{step}</text>
          ))}
          {path.segments.slice(1).map(segment => (
            <g key={segment.attemptId} className="chart-resume">
              <line x1={x(segment.after)} x2={x(segment.after)} y1={margin.top} y2={margin.top + plotHeight} />
              <text x={x(segment.after) + 4} y={margin.top + 10}>Attempt {numbers.get(segment.attemptId)}</text>
            </g>
          ))}
          {drawn.loss.map((series, at) => <path key={at} className="chart-line line-loss" d={pathFor(series)} />)}
          {/* A line with one point has nothing to stroke, so it gets a marker instead. */}
          {drawn.loss.filter(series => series.points.length === 1).map(({ points: [point] }) => (
            <circle key={point.step} className="chart-dot dot-loss" cx={x(point.step)} cy={y(point.value)} r={4} />
          ))}
          {drawn.evalLoss.map((series, at) => <path key={at} className="chart-line line-eval" d={pathFor(series)} />)}
          {drawn.evalLoss.flatMap(series => series.points).map(point => (
            <circle key={point.step} className="chart-dot dot-eval" cx={x(point.step)} cy={y(point.value)} r={4} />
          ))}
          {current && (
            <g className="chart-cursor">
              <line x1={x(current.step)} x2={x(current.step)} y1={margin.top} y2={margin.top + plotHeight} />
              {current.loss !== null && <circle className="chart-dot dot-loss" cx={x(current.step)} cy={y(current.loss)} r={4} />}
              {current.evalLoss !== null && <circle className="chart-dot dot-eval" cx={x(current.step)} cy={y(current.evalLoss)} r={5} />}
            </g>
          )}
        </svg>
      </div>
      <p className="chart-readout" aria-live="polite">
        {current ? (
          <>
            <strong>Step {current.step}</strong> · Attempt {numbers.get(current.attemptId)}
            {current.loss !== null && <> · Training <strong>{formatValue(current.loss)}</strong></>}
            {current.evalLoss !== null && <> · Evaluation <strong>{formatValue(current.evalLoss)}</strong></>}
          </>
        ) : 'Point at the chart, or focus it and use the arrow keys, to read each step.'}
      </p>
      <details className="chart-table">
        <summary>Show values</summary>
        <div className="table-scroll">
          <table>
            <thead><tr><th scope="col">Step</th><th scope="col">Attempt</th><th scope="col">Training loss</th><th scope="col">Evaluation loss</th><th scope="col">Learning rate</th></tr></thead>
            <tbody>
              {points.slice(0, rows).map(point => (
                <tr key={`${point.attemptId}-${point.step}`}>
                  <td>{point.step}</td>
                  <td>{numbers.get(point.attemptId)}</td>
                  <td>{point.loss === null ? '—' : formatValue(point.loss)}</td>
                  <td>{point.evalLoss === null ? '—' : formatValue(point.evalLoss)}</td>
                  <td>{point.learningRate === null ? '—' : formatValue(point.learningRate)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {points.length > rows && (
          <button className="button button-secondary load-more" onClick={() => setRows(rows + tablePage)}>Show more steps</button>
        )}
      </details>
    </section>
  );
}
