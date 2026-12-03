import { expect, test } from 'bun:test';
import type { AttemptTotals, Leaderboard, Solver, TaskStats } from '@/lib/types';
import { LEADERBOARD, TASKS } from '@/test/tasksets';
import { withoutSolutions } from './without-solutions';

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

test('a reference run and a wrong pasted answer are no model attempts: both stand apart', () => {
  const [row] = withoutSolutions(...echo({ reference: [1], pasted: [0] }));

  // Not one failed attempt at 0, nor two at a mean of 0.50 with half of them passing.
  expect(row.totals).toEqual({ attempts: 0, judged: 0, passed: 0, no_verdict: 0, mean_score: null });
  expect(row.reference).toMatchObject({ attempts: 1, judged: 1, passed: 1 });
  expect(row.pasted).toMatchObject({ attempts: 1, judged: 1, passed: 0 });
  // Both runs leave the distribution too.
  expect(row.score_bins).toEqual([0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
  expect(row.bins_hold_solutions).toBe(false);
});

test('only models are totalled, the mean over the judged attempts', () => {
  const [row] = withoutSolutions(...echo({ reference: [1, 1], model: [1, 0.5, null], pasted: [0] }));

  expect(row.totals).toEqual({ attempts: 3, judged: 2, passed: 1, no_verdict: 1, mean_score: 0.75 });
  // Both reference runs scored 1, the only way to a mean of 1: both leave the last tenth. The
  // pasted run leaves the first.
  expect(row.score_bins).toEqual([0, 0, 0, 0, 0, 1, 0, 0, 0, 1]);
  expect(row.bins_hold_solutions).toBe(false);
});

test('a solution that never ran, or that nothing judged, takes nothing out', () => {
  const [unrun] = withoutSolutions(...echo({ model: [1, 0.2] }));
  expect(unrun.reference).toBeNull();
  expect(unrun.pasted).toBeNull();
  expect(unrun.totals).toMatchObject({ attempts: 2, judged: 2, passed: 1 });
  expect(unrun.score_bins).toEqual([0, 0, 1, 0, 0, 0, 0, 0, 0, 1]);

  const [unjudged] = withoutSolutions(...echo({ reference: [null], pasted: [null], model: [1] }));
  expect(unjudged.reference).toMatchObject({ attempts: 1, judged: 0, no_verdict: 1 });
  expect(unjudged.pasted).toMatchObject({ attempts: 1, judged: 0, no_verdict: 1 });
  expect(unjudged.score_bins).toEqual([0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
  expect(unjudged.bins_hold_solutions).toBe(false);

  const [untouched] = withoutSolutions(...echo({}));
  expect(untouched.totals).toEqual({ attempts: 0, judged: 0, passed: 0, no_verdict: 0, mean_score: null });
});

test('solution runs whose scores the totals do not settle stay in the distribution, and it says so', () => {
  // Two runs at a mean of 0.5 may be 0.5 twice, or a 0 and a 1.
  const [row] = withoutSolutions(...echo({ reference: [0, 1], model: [1] }));

  expect(row.totals).toMatchObject({ attempts: 1, judged: 1, passed: 1 });
  expect(row.score_bins).toEqual([1, 0, 0, 0, 0, 0, 0, 0, 0, 2]);
  expect(row.bins_hold_solutions).toBe(true);

  // The reference's one run leaves; the two pasted runs at a mean of 0.3 stay.
  const [pasted] = withoutSolutions(...echo({ reference: [1], pasted: [0.2, 0.4], model: [1] }));
  expect(pasted.score_bins).toEqual([0, 0, 1, 0, 1, 0, 0, 0, 0, 1]);
  expect(pasted.bins_hold_solutions).toBe(true);
});

test('the made-up task set keeps its reference and pasted runs out of every environment', () => {
  const rows = withoutSolutions(TASKS.environments, LEADERBOARD);

  const count = (counts: { attempts: number } | null) => counts?.attempts ?? 0;
  expect(
    rows.map((row) => [row.environment, row.totals.attempts, count(row.reference), count(row.pasted)]),
  ).toEqual([
    ['coin_change', 5, 1, 0],
    ['two_sum', 4, 1, 1],
    ['merge_intervals', 5, 1, 1],
    ['file_manager', 1, 1, 0],
    ['api_request', 2, 0, 0],
    ['valid_parentheses', 0, 0, 0],
  ]);
  // Every attempt is in one place of the three.
  for (const [index, row] of rows.entries()) {
    expect(row.totals.attempts + count(row.reference) + count(row.pasted)).toBe(
      TASKS.environments[index].totals.attempts,
    );
  }
});
