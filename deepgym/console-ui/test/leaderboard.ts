/**
 * A small leaderboard for the tests of the leaderboard's table and its headline: three solvers
 * over two environments. Its totals are written by hand, so a test can build a row of its own;
 * the board in `tasksets.ts` is counted from its attempts.
 */

import type { AttemptTotals, Leaderboard, LeaderboardRow, Solver } from '@/lib/types';

/** The totals of no attempts at all, but for what `overrides` say. */
export const totals = (overrides: Partial<AttemptTotals> = {}): AttemptTotals => ({
  attempts: 0,
  judged: 0,
  passed: 0,
  mean_score: null,
  mean_steps: null,
  pass_at: [1, 3, 5, 10].map((k) => ({ k, value: null, environments: 0 })),
  no_verdict: 0,
  no_verdict_rate: null,
  ...overrides,
});

export const solver = (kind: Solver['kind'], model: string | null = null): Solver => ({
  kind,
  agent: kind === 'model' ? 'react' : null,
  model,
  id: JSON.stringify([kind, kind === 'model' ? 'react' : null, model]),
});

/** A solver's row: its totals over the set, then on each of the two environments. */
export const row = (
  who: Solver,
  all: AttemptTotals,
  coin: AttemptTotals,
  web = totals(),
): LeaderboardRow => ({
  solver: who,
  totals: all,
  environments_covered: [coin, web].filter((env) => env.attempts).length,
  environments: [
    { environment: 'coin_change', totals: coin },
    { environment: 'cyber/web_path_traversal_toy', totals: web },
  ],
});

/** model-a: 4 attempts, one without a verdict; pass@3 only from coin_change; its traces recorded their cost. */
export const modelA = row(
  solver('model', 'model-a'),
  totals({
    attempts: 4,
    judged: 3,
    passed: 2,
    mean_score: 2 / 3,
    mean_steps: 1.25,
    mean_cost_usd: 0.0398,
    pass_at: [
      { k: 1, value: 2 / 3, environments: 2 },
      { k: 3, value: 1, environments: 1 },
      { k: 5, value: null, environments: 0 },
      { k: 10, value: null, environments: 0 },
    ],
    no_verdict: 1,
    no_verdict_rate: 0.25,
  }),
  totals({ attempts: 3, judged: 3, passed: 2, mean_score: 2 / 3 }),
  totals({ attempts: 1, no_verdict: 1, no_verdict_rate: 1 }),
);
export const reference = row(
  solver('reference'),
  totals({ attempts: 1, judged: 1, passed: 1, mean_score: 1, no_verdict_rate: 0 }),
  totals({ attempts: 1, judged: 1, passed: 1, mean_score: 1 }),
);
/** One attempt, never judged: what the server sends is a null mean and null pass@k. */
export const pasted = row(
  solver('pasted'),
  totals({ attempts: 1, no_verdict: 1, no_verdict_rate: 1 }),
  totals({ attempts: 1, no_verdict: 1, no_verdict_rate: 1 }),
);
export const board: Leaderboard = { rows: [reference, modelA, pasted], unreadable_traces: 0 };
