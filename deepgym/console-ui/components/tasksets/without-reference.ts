/**
 * A task set's environments with the reference solution's own runs kept apart. The reference is
 * the gym's answer, not an attempt at the task: one passing reference run beside one wrong answer
 * is no 50% pass rate. The server totals every solver together, so the split is made here from the
 * leaderboard, whose rows are per solver.
 */

import type { AttemptTotals, Leaderboard, TaskStats } from '@/lib/types';
import { scoreTenth } from '@/lib/verdict';

/** The counts a row shows of some attempts. */
export type Counts = Pick<AttemptTotals, 'attempts' | 'judged' | 'passed' | 'no_verdict' | 'mean_score'>;

/** One environment of a task set as the Tasks table shows it. */
export interface TaskResults {
  environment: string;
  /** The attempts of models and pasted solutions. */
  totals: Counts;
  /** The reference solution's runs here; null when it never ran. */
  reference: Counts | null;
  /** Judged attempts per score tenth, 0.0-0.1 ... 0.9-1.0. */
  score_bins: number[];
  /** True when `score_bins` still counts the reference's runs: their scores cannot be told from its totals. */
  bins_hold_reference: boolean;
  /** When the latest run started, the reference's included. */
  last_attempt_at: string | null;
}

const NONE: Counts = { attempts: 0, judged: 0, passed: 0, no_verdict: 0, mean_score: null };

/** Two solvers' totals on one environment as one. The mean weighs each by its judged attempts. */
function add(a: Counts, b: Counts): Counts {
  const judged = a.judged + b.judged;
  const scored = (a.mean_score ?? 0) * a.judged + (b.mean_score ?? 0) * b.judged;
  return {
    attempts: a.attempts + b.attempts,
    judged,
    passed: a.passed + b.passed,
    no_verdict: a.no_verdict + b.no_verdict,
    mean_score: judged ? scored / judged : null,
  };
}

/**
 * The score tenth all the reference's judged runs are in, when its totals settle it: it was judged
 * once, or its mean is 0 or 1, which only runs that all scored that average to. Null otherwise.
 */
function referenceBin({ judged, mean_score }: Counts): number | null {
  if (mean_score === null || !(judged === 1 || mean_score === 0 || mean_score === 1)) return null;
  return scoreTenth(mean_score);
}

/** Each environment's totals over every solver but the reference, with the reference's runs apart. */
export function withoutReference(tasks: TaskStats[], board: Leaderboard): TaskResults[] {
  return tasks.map((task) => {
    const solvers = board.rows.flatMap((row) => {
      const totals = row.environments.find((item) => item.environment === task.environment)?.totals;
      return totals?.attempts ? [{ kind: row.solver.kind, totals }] : [];
    });
    const reference = solvers.find((solver) => solver.kind === 'reference')?.totals ?? null;
    const bin = reference && referenceBin(reference);
    return {
      environment: task.environment,
      totals: solvers
        .filter((solver) => solver.kind !== 'reference')
        .map((solver) => solver.totals)
        .reduce(add, NONE),
      reference,
      score_bins:
        reference && typeof bin === 'number'
          ? task.score_bins.with(bin, Math.max(task.score_bins[bin] - reference.judged, 0))
          : task.score_bins,
      bins_hold_reference: Boolean(reference?.judged) && bin === null,
      last_attempt_at: task.last_attempt_at,
    };
  });
}
