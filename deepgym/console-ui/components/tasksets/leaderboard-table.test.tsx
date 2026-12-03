import { afterEach, expect, test } from 'bun:test';
import { act } from 'react';
import type { Leaderboard } from '@/lib/types';
import {
  bodyRows,
  cellTexts,
  cleanup,
  click,
  columnHeaders as heads,
  render,
  rowCells,
  settle,
  ZERO_OR_FAIL,
} from '@/test/dom';
import { board, modelA, pasted, reference, row, solver, totals } from '@/test/leaderboard';
import { LeaderboardTable } from './leaderboard-table';

afterEach(cleanup);

/** What each row of the table says, as one string. */
const rows = () => bodyRows().map((item) => item.textContent ?? '');
const cells = (index: number) => cellTexts(bodyRows()[index]);

/** The cell of row `index` under the column headed `head`. */
const cellAt = (index: number, head: string) => rowCells(bodyRows()[index])[heads().indexOf(head)];

test('ranks solvers with their metrics, direct runs labelled as solutions, never as models', async () => {
  await render(<LeaderboardTable board={board} />);

  const [first, second, third] = rows();
  expect(rows()).toHaveLength(3);
  expect(first).toContain('Reference solutiondirect runs');
  expect(first).toContain('1.00');
  expect(second).toContain('model-a');
  expect(second).toContain('react');
  expect(second).toContain('0.67');
  expect(second).toContain('67%'); // pass@1
  expect(second).toContain('100%over 1 of 2'); // pass@3 averages one of two judged environments
  expect(second).toContain('1.3'); // mean steps
  // Four attempts on both environments of the set, so the count stands alone; the reference ran on
  // one of the two, and says so.
  expect(cellAt(1, 'Attempts').textContent).toBe('4');
  expect(cellAt(0, 'Attempts').textContent).toBe('11 of 2 environments');
  expect(second).toContain('1 (25%)'); // no verdict: the count, then its share of the runs
  expect(third).toContain('Pasted solution');
  expect(third).toContain('1 (100%)');
});

test('models with no name recorded are told apart by their agents, each on a line of its own', async () => {
  const agents = ['qa-control-reference', 'qa-control-empty-answer', 'qa-control-shortcut'];
  const judged = totals({ attempts: 1, judged: 1, passed: 1, mean_score: 1 });
  const unnamed = (agent: string) =>
    row({ kind: 'model', agent, model: null, id: JSON.stringify(['model', agent, null]) }, judged, judged);
  await render(<LeaderboardTable board={{ rows: agents.map(unnamed), unreadable_traces: 0 }} />);

  for (const agent of agents) {
    const line = document.querySelector(`[title="${agent}"]`);
    expect(line?.textContent).toBe(agent);
    // Under the model, in a column: no line of a fixed height for the agent to wrap out of.
    const lines = line?.parentElement;
    expect(lines?.firstElementChild?.textContent).toBe('model not recorded');
    expect(lines?.className.split(' ')).toContain('flex-col');
    expect(lines?.className).not.toMatch(/overflow-hidden|flex-wrap/);
  }
});

test('the name lines of a leaderboard are set to wrap in a narrow table, at their separators first', async () => {
  const model = 'demo-model-4.1';
  const agents = ['react-shell-with-file-tools', 'react-shell-with-browser-tools'];
  const judged = totals({ attempts: 1, judged: 1, passed: 1, mean_score: 1 });
  const sameModel = (agent: string) =>
    row({ kind: 'model', agent, model, id: JSON.stringify(['model', agent, model]) }, judged, judged, judged);
  await render(<LeaderboardTable board={{ rows: agents.map(sameModel), unreadable_traces: 0 }} />);
  await click(bodyRows()[0]);

  // A phone has no hover to read the tooltip of a cut line, and these two rows are cut alike. This
  // reads the classes and the break places only, since a test has no layout: that a narrow table
  // then shows each line whole, and one with room cuts it, is for the screenshots at 390 and 1280.
  // The table that wraps is under 40rem wide and no narrower than 20rem, where a line has no room.
  const wrapping = '@min-[20rem]:@max-[40rem]:';
  for (const name of [model, ...agents, 'coin_change', 'cyber/web_path_traversal_toy']) {
    const line = document.querySelector(`[title="${name}"]`);
    expect(line?.textContent).toBe(name);
    expect(line?.className.split(' ')).toEqual(
      expect.arrayContaining(['truncate', `${wrapping}whitespace-normal`, `${wrapping}wrap-anywhere`]),
    );
  }
  // A break place after each `-`, `_` and `/` but the last, and none at a dot: 4.1 stays whole.
  const breaks = (name: string) =>
    document.querySelector(`[title="${name}"]`)?.querySelectorAll('wbr').length;
  expect(breaks(model)).toBe(2);
  expect(breaks('react-shell-with-file-tools')).toBe(4);
  expect(breaks('cyber/web_path_traversal_toy')).toBe(4);
  // A break place is there in that table only: anywhere else it would wrap a line that is cut.
  for (const place of document.querySelectorAll('wbr')) {
    expect(place.className.split(' ').toSorted()).toEqual([`${wrapping}inline`, 'hidden']);
  }
});

test('a solver with nothing judged shows a dash for every rate and mean, and its unjudged attempts as a count apart', async () => {
  await render(<LeaderboardTable board={board} />);

  expect(cells(2)).toEqual([
    // A pasted solution is not in the race, so it takes no rank.
    'Show per-environment results.Pasted solutiondirect runs',
    // pass@1 and pass@3
    '-',
    '-',
    // mean score, then steps and cost: a direct run records neither
    '-',
    '-not recorded',
    '-not recorded',
    // One attempt, on one of the two environments.
    '11 of 2 environments',
    '1 (100%)',
  ]);
  // Nothing was judged, so nothing reads as a zero rate, a zero score, a zero cost or a failure.
  expect(rows()[2]).not.toMatch(ZERO_OR_FAIL);
});

test('a cost shows only when the server recorded one; a missing cost reads not recorded, never $0.00', async () => {
  await render(<LeaderboardTable board={board} />);

  expect(cellAt(1, 'Cost').textContent).toBe('$0.04');
  expect(cellAt(0, 'Cost').textContent).toBe('-not recorded');
  expect(document.body.textContent).not.toContain('$0.00');
});

test('only a model takes a rank; models with the same mean score share one, and one with nothing judged has none', async () => {
  const model = (name: string, mean: number | null) => {
    const judged = totals({ attempts: 1, judged: mean === null ? 0 : 1, mean_score: mean });
    return row(solver('model', name), judged, judged);
  };
  const tied: Leaderboard = {
    rows: [
      reference,
      model('model-a', 0.9),
      // Below model-a's mean, and the same as the board prints it: 0.90.
      model('model-b', 0.896),
      model('model-c', 0.4),
      pasted,
      model('model-d', null),
    ],
    unreadable_traces: 0,
  };
  await render(<LeaderboardTable board={tied} />);

  // The rank is what a row says first, after the words for a screen reader.
  const ranks = rows().map((text) => text.replace('Show per-environment results.', '').match(/^\d*/)?.[0]);
  // Two models read the same mean and tie for first, so the next one is third.
  expect(ranks).toEqual(['', '1', '1', '3', '', '']);
});

test('a narrow leaderboard keeps the mean that orders its rows under each name, and none where nothing was judged', async () => {
  await render(<LeaderboardTable board={board} />);

  /** The line a narrow table shows under the name, hidden while the mean has its own column. */
  const narrow = (index: number) => cellAt(index, 'Model').querySelector('[class~="@max-[40rem]:block"]');
  expect(narrow(0)?.textContent).toBe('mean 1.00');
  expect(narrow(1)?.textContent).toBe('mean 0.67');
  expect(narrow(1)?.className.split(' ')).toContain('hidden');
  // Nothing judged the pasted solution: it has no mean, never "mean 0.00".
  expect(narrow(2)).toBeNull();
});

test('a step count shows only when the server recorded one; a missing one reads not recorded, never 0', async () => {
  await render(<LeaderboardTable board={board} />);

  expect(cellAt(1, 'Steps').textContent).toBe('1.3');
  expect(cellAt(0, 'Steps').textContent).toBe('-not recorded');
});

test('attempts without a verdict are counted in gray, never in yellow or red', async () => {
  await render(<LeaderboardTable board={board} />);

  const count = (index: number) => cellAt(index, 'No verdict').firstElementChild;
  // model-a has one, the reference has none.
  expect(count(1)?.className).toBe('text-verdict-none');
  expect(count(0)?.className).toBe('text-text-tertiary');
  expect(document.querySelector('tbody')?.innerHTML).not.toMatch(/yellow|amber|status-/);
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
  expect(rows()[3]).toContain('1 (100%)');

  await act(async () => modelRow.click());
  await settle();
  expect(rows()).toHaveLength(3);
});

test('says when nothing has attempted the set yet, and shows loading before the board arrives', async () => {
  const { rerender } = await render(<LeaderboardTable board={undefined} />);
  expect(document.querySelector('[role="status"]')?.getAttribute('aria-label')).toBe('Loading leaderboard');
  expect(document.body.textContent).not.toContain('No attempts yet');

  await rerender(<LeaderboardTable board={{ rows: [], unreadable_traces: 0 }} />);
  expect(document.body.textContent).toContain('No attempts yet');
  expect(document.querySelector('[role="status"]')).toBeNull();
});
