import type { RunAttempt, RunEvent } from '../api/generated/runs';

/** The measurements recorded for one step of one attempt. Training and evaluation values can arrive in separate events. */
export type Point = {
  attemptId: string;
  step: number;
  epoch: number;
  loss: number | null;
  evalLoss: number | null;
  learningRate: number | null;
  gradNorm: number | null;
  peakVramMib: number | null;
};

/** The part of one attempt that led to the chosen attempt: its steps after `after`, up to and including `upTo`. */
export type Segment = { attemptId: string; after: number; upTo: number | null };

export type MetricPath = {
  points: Point[];
  segments: Segment[];
  /** Why only the chosen attempt is shown. Null when the whole path is known. */
  problem: string | null;
};

type Metric = Extract<RunEvent['payload'], { type: 'metric' }>;

const fields = [
  ['loss', 'loss'], ['evalLoss', 'eval_loss'], ['learningRate', 'learning_rate'], ['gradNorm', 'grad_norm'],
  ['peakVramMib', 'peak_vram_mib'],
] as const;

/** Combine every metric event of each attempt by step. A later value replaces an earlier one, but a missing value never does. */
function pointsByAttempt(events: RunEvent[]) {
  const attempts = new Map<string, Map<number, Point>>();
  for (const { attempt_id, payload } of events) {
    if (payload.type !== 'metric') continue;
    const steps = attempts.get(attempt_id) ?? new Map<number, Point>();
    attempts.set(attempt_id, steps);
    const point: Point = steps.get(payload.step) ?? {
      attemptId: attempt_id, step: payload.step, epoch: payload.epoch,
      loss: null, evalLoss: null, learningRate: null, gradNorm: null, peakVramMib: null,
    };
    point.epoch = payload.epoch;
    for (const [name, key] of fields) {
      const value = (payload as Metric)[key];
      if (value !== null && value !== undefined) point[name] = value;
    }
    steps.set(payload.step, point);
  }
  return attempts;
}

const inSegment = (attempts: Map<string, Map<number, Point>>, { attemptId, after, upTo }: Segment) => (
  [...(attempts.get(attemptId)?.values() ?? [])]
    .filter(point => point.step > after && (upTo === null || point.step <= upTo))
    .sort((a, b) => a.step - b.step));

/**
 * The measurements that led to an attempt. An attempt that resumed from a checkpoint continues the
 * attempt that saved it, but only up to that checkpoint's step. Later steps of that attempt, and
 * attempts that started from elsewhere, aren't part of this path. This never uses the highest step
 * or attempt number to choose.
 */
export function metricPath(events: RunEvent[], attempts: RunAttempt[], attemptId: string): MetricPath {
  const points = pointsByAttempt(events);
  const checkpoints = new Map<string, { attemptId: string; step: number }>();
  const pinned = new Map<string, number>();
  for (const { attempt_id, payload } of events) {
    if (payload.type === 'checkpoint_saved') checkpoints.set(payload.checkpoint_id, { attemptId: attempt_id, step: payload.global_step });
    if (payload.type === 'attempt_pinned') pinned.set(attempt_id, payload.start_step ?? 0);
  }

  const segments: Segment[] = [];
  let current = attemptId;
  let upTo: number | null = null;
  let problem: string | null = null;
  for (;;) {
    const attempt = attempts.find(item => item.attempt_id === current);
    if (!attempt) {
      problem = 'The attempts haven’t loaded, so earlier steps can’t be shown yet.';
      break;
    }
    const start = attempt.start_checkpoint_id;
    const checkpoint = start === null ? null : checkpoints.get(start);
    if (checkpoint === undefined) {
      problem = `The checkpoint that attempt ${attempt.number} started from isn’t in this run’s history, so earlier steps aren’t shown.`;
      break;
    }
    const after = checkpoint?.step ?? 0;
    // Each earlier attempt must start before the step that the next one continues from. Steps
    // always go down, so this always ends, and starting points that form a loop are refused here.
    if ((pinned.has(current) && pinned.get(current) !== after) || (upTo !== null && upTo <= after)) {
      problem = `Attempt ${attempt.number}’s starting step doesn’t match its checkpoint, so earlier steps aren’t shown.`;
      break;
    }
    segments.unshift({ attemptId: current, after, upTo });
    if (!checkpoint) break;
    current = checkpoint.attemptId;
    upTo = checkpoint.step;
  }

  if (problem) {
    // Show only the chosen attempt, from where it says it started.
    const only = { attemptId, after: pinned.get(attemptId) ?? 0, upTo: null };
    return { points: inSegment(points, only), segments: [only], problem };
  }
  return { points: segments.flatMap(segment => inSegment(points, segment)), segments, problem };
}

/** The latest value of each measurement on the path. */
export function latest(points: Point[]) {
  const last = <Key extends keyof Point>(key: Key) => {
    for (let index = points.length - 1; index >= 0; index -= 1) {
      if (points[index][key] !== null) return { value: points[index][key] as NonNullable<Point[Key]>, step: points[index].step };
    }
    return null;
  };
  return {
    step: points.at(-1)?.step ?? null, epoch: last('epoch'), loss: last('loss'), evalLoss: last('evalLoss'),
    learningRate: last('learningRate'), gradNorm: last('gradNorm'), peakVramMib: last('peakVramMib'),
  };
}

export type Series = { points: { step: number; value: number }[] };

/** One line, split wherever steps are missing, so that a line never joins across a gap. */
export function lines(points: Point[], key: 'loss' | 'evalLoss'): Series[] {
  const values = points.flatMap(point => (point[key] === null ? [] : [{ step: point.step, value: point[key] as number }]));
  const gaps = values.slice(1).map((point, index) => point.step - values[index].step).sort((a, b) => a - b);
  // Evaluation runs every few steps, so the usual gap is whatever is most common.
  const usual = gaps.length ? gaps[Math.floor(gaps.length / 2)] : 1;
  const result: Series[] = [];
  values.forEach((point, index) => {
    if (index === 0 || point.step - values[index - 1].step > usual * 1.5) result.push({ points: [] });
    result[result.length - 1].points.push(point);
  });
  return result;
}

/**
 * Fewer points to draw, for long runs. Each bucket keeps its lowest and highest values, and the
 * first and last points are always kept. The exact values stay available for the summary and table.
 */
export function thin(series: Series, most: number): Series {
  const { points } = series;
  if (points.length <= most) return series;
  const buckets = Math.max(1, Math.floor((most - 2) / 2));
  const size = (points.length - 2) / buckets;
  const kept = new Set([0, points.length - 1]);
  for (let bucket = 0; bucket < buckets; bucket += 1) {
    const start = 1 + Math.floor(bucket * size);
    const end = Math.min(points.length - 1, 1 + Math.floor((bucket + 1) * size));
    let low = start;
    let high = start;
    for (let index = start; index < end; index += 1) {
      if (points[index].value < points[low].value) low = index;
      if (points[index].value > points[high].value) high = index;
    }
    if (start < end) {
      kept.add(low);
      kept.add(high);
    }
  }
  return { points: [...kept].sort((a, b) => a - b).map(index => points[index]) };
}
