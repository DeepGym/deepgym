/**
 * Where an episode's time went: the measured time of each action, and the rest, which the trace
 * does not measure. A step records when its action began and how long the action, its observation
 * and its step verifier took. Nothing records the model's request before an action, the reset or
 * the final verifier's start, so that time is never given a name of its own here.
 */

import type { Trace } from './types';

export interface StepTiming {
  /** The step's 1-based index. */
  index: number;
  /** When the action began, in ms from the episode start. */
  start: number;
  /** Measured: the action, its observation and its step verifier. */
  duration: number;
  /** Ms before this action that nothing measured: since the previous action ended, or since the start. */
  gap: number;
}

export interface TraceTiming {
  steps: StepTiming[];
  /** From the episode start to its end, or to the last action's end while it runs. */
  total: number;
  /** Time measured inside actions. */
  measured: number;
  /** The rest of `total`: every gap, the time before the first action and after the last. */
  unmeasured: number;
  /** Time before the first action. */
  first: number;
  /** From the last action's end to the episode's end; null while it runs. */
  after: number | null;
}

/**
 * A stamp in ms since the epoch, with the whole of its fraction. A `Date` alone drops what is past
 * the millisecond, and an action's time is measured finer than that.
 */
function epochMs(iso: string): number {
  const fraction = /\.\d+/.exec(iso)?.[0] ?? '';
  return new Date(iso.replace(fraction, '')).getTime() + Number(fraction) * 1000;
}

/** Share of `total` as a CSS percentage; a zero-length total draws nothing. */
export const share = (part: number, total: number): string => `${total > 0 ? (part / total) * 100 : 0}%`;

const HOUR = 3_600_000;
/** The round steps an axis is marked in, in ms: 1, 2 and 5 of each size up to a second, then clock sizes. */
const TICK_STEPS = [
  1,
  2,
  5,
  10,
  20,
  50,
  100,
  200,
  500,
  1000,
  2000,
  5000,
  10_000,
  15_000,
  30_000,
  60_000,
  120_000,
  300_000,
  600_000,
  900_000,
  1_800_000,
  HOUR,
];

/** The most marks an axis gets after its 0: what fits a narrow pane with every second one named. */
const MOST_TICKS = 4;

/**
 * Round marks along an axis of `total` ms, from 0 up, in the smallest round step that keeps to
 * the most an axis gets. Past the listed steps the step is a whole number of hours.
 */
export function axisTicks(total: number): number[] {
  const step =
    TICK_STEPS.find((size) => total < size * (MOST_TICKS + 1)) ??
    (Math.floor(total / (MOST_TICKS + 1) / HOUR) + 1) * HOUR;
  return Array.from({ length: Math.floor(total / step) + 1 }, (_, nth) => nth * step);
}

/** A round time as a mark on an axis: "0", "500ms", "2s", "1.5s", "3m", "2h". */
export function tickLabel(ms: number): string {
  if (ms === 0) return '0';
  if (ms < 1000) return `${ms}ms`;
  if (ms < 60_000) return `${ms / 1000}s`;
  return ms % HOUR === 0 ? `${ms / HOUR}h` : `${ms / 60_000}m`;
}

/**
 * The trace's timing from its step timestamps (when each action began) and durations. Gaps are
 * clamped at 0, so clock jitter between the agent and the sandbox never shows negative time.
 *
 * An action cannot end after its episode did. A record that says so (a single-turn job stamps its
 * one step when grading ends, not when the step began) is read as ending with the episode, so the
 * total stays the recorded one. Only actions that together outlast the episode stretch it.
 */
export function traceTiming(trace: Trace): TraceTiming {
  const origin = epochMs(trace.provenance.started_at);
  const recorded = trace.finished_at === null ? null : epochMs(trace.finished_at) - origin;
  let end = 0;
  const steps = trace.steps.map((step) => {
    const began = epochMs(step.timestamp) - origin;
    const start = Math.max(end, recorded === null ? began : Math.min(began, recorded - step.duration_ms));
    const timing = { index: step.index, start, duration: step.duration_ms, gap: start - end };
    end = start + step.duration_ms;
    return timing;
  });
  const finished = recorded === null ? null : Math.max(end, recorded);
  const total = finished ?? end;
  const measured = steps.reduce((sum, step) => sum + step.duration, 0);
  return {
    steps,
    total,
    measured,
    unmeasured: total - measured,
    first: steps[0]?.start ?? 0,
    after: finished === null ? null : finished - end,
  };
}

/**
 * The slack given where stamps meet measured times. A stamp may be written, or held by a `Date`, to
 * the millisecond only, and the clock that stamps is not the timer that measures.
 */
export const STAMP_SLACK_MS = 1;

/**
 * A time a verifier reported of itself, in ms, or null where it reported none: a result built
 * without running anything carries 0, which is not a time it took.
 */
export const reportedMs = (ms: number): number | null => (ms > 0 ? ms : null);

/**
 * How long the final verifier ran after the last action, as it reported; null when the trace has
 * no such time. Only a verdict comes with a verifier time: without one the result's time is a
 * placeholder. It ran after the last action only where the time recorded there can hold it, give
 * or take `STAMP_SLACK_MS`: a single-turn job counts grading inside its one action, so that time is the
 * action's and is not said twice.
 */
export function finalScoringMs(trace: Trace, timing: TraceTiming): number | null {
  const ran = trace.has_verdict && trace.result ? reportedMs(trace.result.execution_time_ms) : null;
  return ran !== null && timing.after !== null && timing.after + STAMP_SLACK_MS >= ran ? ran : null;
}
