import { expect, test } from 'bun:test';
import type { AttemptTotals, Leaderboard, Solver, TaskStats } from '@/lib/types';
import { LEADERBOARD, TASKS } from '@/test/tasksets';
import { withoutReference } from './without-reference';

/** Totals of attempts with these scores (null: no verdict), as the server tallies them. A 1 is a pass. */
function totals(scores: (number | null)[]): AttemptTotals {
  const judged = scores.filter((score) => score !== null);
  return {
    attempts: scores.length,
    judged: judged.length,
    passed: judged.filter((score) => score === 1).length,
    mean_score: judged.length ? judged.reduce((sum, score) => sum + score, 0) / judged.length : null,
    mean_steps: null,
    pass_at: [],
    no_verdict: scores.length - judged.length,
    no_verdict_rate: scores.length ? (scores.length - judged.length) / scores.length : null,
  };
}

/** One environment, `echo`, as the two routes answer for the scores of each kind of solver on it. */
function echo(scores: Record<string, (number | null)[]>): [TaskStats[], Leaderboard] {
  const all = Object.values(scores).flat();
  const score_bins = Array.from({ length: 10 }, () => 0);
  for (const score of all) if (score !== null) score_bins[Math.min(Math.floor(score * 10), 9)] += 1;
  const task: TaskStats = {
    environment: 'echo',
    totals: totals(all),
    score_bins,
    last_attempt_at: '2026-12-01T10:00:00Z',
    pass_rate: null,
  };
  const rows = Object.entries(scores).map(([kind, mine]) => ({
    solver: { kind: kind as Solver['kind'], agent: null, model: null, id: kind },
    totals: totals(mine),
    environments_covered: 1,
    environments: [{ environment: 'echo', totals: totals(mine) }],
  }));
  return [[task], { rows, unreadable_traces: 0 }];
}

test('a reference run beside one wrong pasted answer is one failed attempt, with the reference apart', () => {
  const [row] = withoutReference(...echo({ reference: [1], pasted: [0] }));

  // Not two attempts at a mean of 0.50 with half of them passing.
  expect(row.totals).toEqual({ attempts: 1, judged: 1, passed: 0, no_verdict: 0, mean_score: 0 });
  expect(row.reference).toMatchObject({ attempts: 1, judged: 1, passed: 1 });
  // The reference's run leaves the distribution too: one attempt, at 0.
  expect(row.score_bins).toEqual([1, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
  expect(row.bins_hold_reference).toBe(false);
});

test('every solver but the reference is totalled, the mean weighed by judged attempts', () => {
  const [row] = withoutReference(...echo({ reference: [1, 1], model: [1, 0.5, null], pasted: [0] }));

  expect(row.totals).toEqual({ attempts: 4, judged: 3, passed: 1, no_verdict: 1, mean_score: 0.5 });
  // Both reference runs scored 1, the only way to a mean of 1: both leave the last tenth.
  expect(row.score_bins).toEqual([1, 0, 0, 0, 0, 1, 0, 0, 0, 1]);
  expect(row.bins_hold_reference).toBe(false);
});

test('a reference that never ran, or that nothing judged, takes nothing out', () => {
  const [unrun] = withoutReference(...echo({ model: [1, 0.2] }));
  expect(unrun.reference).toBeNull();
  expect(unrun.totals).toMatchObject({ attempts: 2, judged: 2, passed: 1 });
  expect(unrun.score_bins).toEqual([0, 0, 1, 0, 0, 0, 0, 0, 0, 1]);

  const [unjudged] = withoutReference(...echo({ reference: [null], model: [1] }));
  expect(unjudged.reference).toMatchObject({ attempts: 1, judged: 0, no_verdict: 1 });
  expect(unjudged.score_bins).toEqual([0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
  expect(unjudged.bins_hold_reference).toBe(false);

  const [untouched] = withoutReference(...echo({}));
  expect(untouched.totals).toEqual({ attempts: 0, judged: 0, passed: 0, no_verdict: 0, mean_score: null });
});

test('reference runs whose scores the totals do not settle stay in the distribution, and it says so', () => {
  // Two runs at a mean of 0.5 may be 0.5 twice, or a 0 and a 1.
  const [row] = withoutReference(...echo({ reference: [0, 1], model: [1] }));

  expect(row.totals).toMatchObject({ attempts: 1, judged: 1, passed: 1 });
  expect(row.score_bins).toEqual([1, 0, 0, 0, 0, 0, 0, 0, 0, 2]);
  expect(row.bins_hold_reference).toBe(true);
});

test('the made-up task set keeps its four reference runs out of every environment', () => {
  const rows = withoutReference(TASKS.environments, LEADERBOARD);

  expect(rows.map((row) => [row.environment, row.totals.attempts, row.reference?.attempts ?? 0])).toEqual([
    ['coin_change', 5, 1],
    ['two_sum', 5, 1],
    ['merge_intervals', 6, 1],
    ['file_manager', 1, 1],
    ['api_request', 2, 0],
    ['valid_parentheses', 0, 0],
  ]);
  // Every attempt is in one place or the other.
  for (const [index, row] of rows.entries()) {
    expect(row.totals.attempts + (row.reference?.attempts ?? 0)).toBe(
      TASKS.environments[index].totals.attempts,
    );
  }
});
