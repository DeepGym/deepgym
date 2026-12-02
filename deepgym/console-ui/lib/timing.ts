/** Where an episode's time went: the agent deciding between actions, and the environment acting. */

import type { Trace } from './types';

export interface StepTiming {
  /** The step's 1-based index. */
  index: number;
  /** When the agent's turn before this action began, in ms from the episode start: the previous action's end, or 0. */
  agentStart: number;
  /** When the action began, in ms from the episode start. */
  start: number;
  /** How long the action took in the environment, step verifier included. */
  duration: number;
}

export interface TraceTiming {
  steps: StepTiming[];
  /** From the episode start to its end, or to the last action's end while it runs. */
  total: number;
  /** Time before the first action: the reset and the agent's first decision. */
  first: number;
  /** Agent time between actions. */
  agent: number;
  /** Time spent in actions. */
  environment: number;
  /** From the last action's end to the episode's end (final scoring); null while it runs. */
  after: number | null;
  /** Position in `steps` of the longest action; -1 without steps. */
  slowest: number;
}

const ms = (iso: string): number => new Date(iso).getTime();

/**
 * The trace's timing from its step timestamps (when each action began) and durations. Gaps are
 * clamped at 0, so clock jitter between the agent and the sandbox never shows negative time.
 */
export function traceTiming(trace: Trace): TraceTiming {
  const origin = ms(trace.provenance.started_at);
  let end = 0;
  const steps = trace.steps.map((step) => {
    const start = Math.max(end, ms(step.timestamp) - origin);
    const timing = { index: step.index, agentStart: end, start, duration: step.duration_ms };
    end = start + step.duration_ms;
    return timing;
  });
  const finished = trace.finished_at === null ? null : Math.max(end, ms(trace.finished_at) - origin);
  const first = steps[0]?.start ?? 0;
  const environment = steps.reduce((sum, step) => sum + step.duration, 0);
  return {
    steps,
    total: finished ?? end,
    first,
    agent: steps.reduce((sum, step) => sum + step.start - step.agentStart, 0) - first,
    environment,
    after: finished === null ? null : finished - end,
    slowest: steps.reduce(
      (best, step, at) => (step.duration > (steps[best]?.duration ?? -1) ? at : best),
      -1,
    ),
  };
}
