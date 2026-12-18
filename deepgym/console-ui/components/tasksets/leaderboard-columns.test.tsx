import { afterEach, expect, test } from 'bun:test';
import { act } from 'react';
import { cleanup, columnTip, columnHeaders as heads, render, settle } from '@/test/dom';
import { board, pasted, reference, row, solver, totals } from '@/test/leaderboard';
import { LeaderboardTable } from './leaderboard-table';

afterEach(cleanup);

test('the columns are the model, pass@k, mean score, steps, cost, then attempts', async () => {
  await render(<LeaderboardTable board={board} />);

  // No solver has five judged attempts on an environment: pass@5 and pass@10 would be all dashes.
  expect(heads()).toEqual(['Model', 'pass@1', 'pass@3', 'Mean score', 'Steps', 'Cost', 'Attempts']);
});

test('pass@k has a column for every k a solver has enough judged attempts for', async () => {
  const ten = totals({
    attempts: 10,
    judged: 10,
    passed: 5,
    mean_score: 0.5,
    pass_at: [1, 3, 5, 10].map((k) => ({ k, value: 0.5, environments: 1 })),
  });
  await render(
    <LeaderboardTable board={{ rows: [row(solver('model', 'model-a'), ten, ten)], unreadable_traces: 0 }} />,
  );

  expect(heads()).toEqual(['Model', 'pass@1', 'pass@3', 'pass@5', 'pass@10', 'Mean score', 'Attempts']);
});

test('steps and cost are left out while no attempt recorded one, so neither is a column of dashes', async () => {
  // Direct runs only: they take no steps and record no cost.
  await render(<LeaderboardTable board={{ rows: [reference, pasted], unreadable_traces: 0 }} />);

  expect(heads()).toEqual(['Model', 'pass@1', 'Mean score', 'Attempts']);
});

test('every metric header explains itself', async () => {
  await render(<LeaderboardTable board={board} />);

  // The shared info tip beside each metric's label, reachable by keyboard; the model's head has none.
  const tips = [...document.querySelectorAll('[role="columnheader"] button')].map((item) =>
    item.getAttribute('aria-label'),
  );
  expect(tips).toEqual([
    'About pass@1',
    'About pass@3',
    'About Mean score',
    'About Steps',
    'About Cost',
    'About Attempts',
  ]);
  // The mean's tip says what it averages over, and no more.
  expect(await columnTip('Mean score')).toBe('Mean verifier score over judged attempts.');
});

test('a keyboard sorts a metric column from its head, where focus lands on the tip', async () => {
  await render(<LeaderboardTable board={board} />);

  // The table moves keyboard focus in a head to the control inside it, so Enter on the tip is the
  // one way a keyboard sorts the column: the tip must not keep the key to itself. The keys go to
  // the tip without a focus first, which the test DOM cannot do inside this table.
  const tip = document.querySelector('button[aria-label="About Mean score"]');
  if (!(tip instanceof HTMLElement)) throw new Error('no tip');
  await act(async () => {
    for (const type of ['keydown', 'keyup']) {
      tip.dispatchEvent(new KeyboardEvent(type, { key: 'Enter', bubbles: true, cancelable: true }));
    }
  });
  await settle();

  const meanHead = [...document.querySelectorAll('[role="columnheader"]')][3];
  expect(meanHead.getAttribute('aria-sort')).toBe('ascending');
});
