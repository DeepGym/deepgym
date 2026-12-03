/**
 * A task set's environments with the models' attempts apart from the solutions run directly: the
 * reference, which is the gym's own answer, and pasted solutions, which may be meant to fail. One
 * passing reference run beside two wrong pasted answers is no 0% pass rate. The server totals every
 * solver together, so the split is made here from the leaderboard, whose rows are per solver.
 */

import type { AttemptTotals, Leaderboard, Solver, TaskStats } from '@/lib/types';
import { scoreTenth } from '@/lib/verdict';

/** The counts a row shows of some attempts. */
export type Counts = Pick<AttemptTotals, 'attempts' | 'judged' | 'passed' | 'no_verdict' | 'mean_score'>;

/** One environment of a task set as the Tasks table shows it. */
export interface TaskResults {
  environment: string;
  /** The attempts of models. */
  totals: Counts;
  /** The reference solution's runs here; null when it never ran. */
  reference: Counts | null;
  /** The pasted solutions' runs here; null when none ran. */
  pasted: Counts | null;
  /** Judged attempts per score tenth, 0.0-0.1 ... 0.9-1.0. */
  score_bins: number[];
  /** True when `score_bins` still counts a solution's runs: their scores cannot be told from its totals. */
  bins_hold_solutions: boolean;
  /** When the latest run started, the solutions' included. */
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
 * The score tenth all of a solution's judged runs are in, when its totals settle it: it was judged
 * once, or its mean is 0 or 1, which only runs that all scored that average to. Null otherwise.
 */
function settledBin({ judged, mean_score }: Counts): number | null {
  if (mean_score === null || !(judged === 1 || mean_score === 0 || mean_score === 1)) return null;
  return scoreTenth(mean_score);
}

/** Each environment's model attempts, with the reference's and the pasted solutions' runs apart. */
export function withoutSolutions(tasks: TaskStats[], board: Leaderboard): TaskResults[] {
  return tasks.map((task) => {
    const ofKind = (kind: Solver['kind']) =>
      board.rows.flatMap((row) => {
        const totals = row.environments.find((item) => item.environment === task.environment)?.totals;
        return row.solver.kind === kind && totals?.attempts ? [totals] : [];
      });
    // The server puts the reference's runs in one row, and every pasted solution's in another.
    const [reference = null] = ofKind('reference');
    const [pasted = null] = ofKind('pasted');
    let score_bins = task.score_bins;
    let held = false;
    for (const solution of [reference, pasted]) {
      if (!solution?.judged) continue;
      const bin = settledBin(solution);
      if (bin === null) held = true;
      else score_bins = score_bins.with(bin, Math.max(score_bins[bin] - solution.judged, 0));
    }
    return {
      environment: task.environment,
      totals: ofKind('model').reduce(add, NONE),
      reference,
      pasted,
      score_bins,
      bins_hold_solutions: held,
      last_attempt_at: task.last_attempt_at,
    };
  });
}
