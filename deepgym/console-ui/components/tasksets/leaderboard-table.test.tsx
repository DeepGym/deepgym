import { afterEach, expect, test } from 'bun:test';
import { act } from 'react';
import type { AttemptTotals, Leaderboard, LeaderboardRow, Solver } from '@/lib/types';
import { cleanup, render, settle } from '@/test/dom';
import { LeaderboardKpis } from './leaderboard-kpis';
import { LeaderboardTable } from './leaderboard-table';

afterEach(cleanup);

const totals = (overrides: Partial<AttemptTotals> = {}): AttemptTotals => ({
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

const solver = (kind: Solver['kind'], model: string | null = null): Solver => ({
  kind,
  agent: kind === 'model' ? 'react' : null,
  model,
  id: JSON.stringify([kind, kind === 'model' ? 'react' : null, model]),
});

const row = (who: Solver, all: AttemptTotals, coin: AttemptTotals, web = totals()): LeaderboardRow => ({
  solver: who,
  totals: all,
  environments_covered: [coin, web].filter((env) => env.attempts).length,
  environments: [
    { environment: 'coin_change', totals: coin },
    { environment: 'cyber/web_path_traversal_toy', totals: web },
  ],
});

/** model-a: 4 attempts, one without a verdict; pass@3 only from coin_change. */
const modelA = row(
  solver('model', 'model-a'),
  totals({
    attempts: 4,
    judged: 3,
    passed: 2,
    mean_score: 2 / 3,
    mean_steps: 1.25,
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
const reference = row(
  solver('reference'),
  totals({ attempts: 1, judged: 1, passed: 1, mean_score: 1, no_verdict_rate: 0 }),
  totals({ attempts: 1, judged: 1, passed: 1, mean_score: 1 }),
);
const pasted = row(
  solver('pasted'),
  totals({ attempts: 1, no_verdict: 1, no_verdict_rate: 1 }),
  totals({ attempts: 1, no_verdict: 1, no_verdict_rate: 1 }),
);
const board: Leaderboard = { rows: [reference, modelA, pasted], unreadable_traces: 0 };

const rows = () => [...document.querySelectorAll('tbody [role="row"]')].map((item) => item.textContent ?? '');

test('ranks solvers with their metrics, console runs labelled as solutions, never as models', async () => {
  await render(<LeaderboardTable board={board} />);

  const [first, second, third] = rows();
  expect(rows()).toHaveLength(3);
  expect(first).toContain('Reference solution');
  expect(first).toContain('1.00');
  expect(second).toContain('model-a');
  expect(second).toContain('react');
  expect(second).toContain('0.67');
  expect(second).toContain('67%'); // pass@1
  expect(second).toContain('100%1/2 env'); // pass@3 averages one of two judged environments
  expect(second).toContain('1.3'); // mean steps
  expect(second).toContain('2/2'); // environments covered
  expect(second).toContain('25% (1)'); // no verdict
  expect(third).toContain('Pasted solution');
  expect(third).toContain('100% (1)');
});

test('every metric header explains itself', async () => {
  await render(<LeaderboardTable board={board} />);

  const tips = [...document.querySelectorAll('button[aria-label^="About "]')].map((item) =>
    item.getAttribute('aria-label'),
  );
  expect(tips).toEqual([
    'About Mean score',
    'About pass@1',
    'About pass@3',
    'About pass@5',
    'About pass@10',
    'About Steps',
    'About Attempts',
    'About Envs',
    'About No verdict',
  ]);
});

test('a row expands to its per-environment results, and collapses again', async () => {
  await render(<LeaderboardTable board={board} />);
  const modelRow = document.querySelector(`[role="row"][data-key='${modelA.solver.id}']`);
  if (!(modelRow instanceof HTMLElement)) throw new Error('no model row');

  await act(async () => modelRow.click());
  await settle();
  expect(rows()).toHaveLength(5);
  expect(rows()[2]).toContain('coin_change');
  expect(rows()[3]).toContain('cyber/web_path_traversal_toy');
  expect(rows()[3]).toContain('100% (1)');

  await act(async () => modelRow.click());
  await settle();
  expect(rows()).toHaveLength(3);
});

test('says when nothing has attempted the set yet', async () => {
  await render(<LeaderboardTable board={{ rows: [], unreadable_traces: 0 }} />);

  expect(document.body.textContent).toContain('No attempts yet');
});

test('the headline picks the best model, not the reference, and counts every attempt', async () => {
  await render(<LeaderboardKpis board={board} />);

  const text = document.body.textContent ?? '';
  expect(text).toContain('Best mean score0.67model-a');
  expect(text).toContain('Best pass@167%model-a');
  expect(text).toContain('Best pass@10-needs 10 judged attempts');
  expect(text).toContain('Attempts64 traced, 2 console runs');
  expect(text).toContain('No verdict233% of attempts');
});
