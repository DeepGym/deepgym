import { afterEach, expect, test } from 'bun:test';
import {
  wideCellTexts as cells,
  cleanup,
  columnHeaders,
  render,
  bodyRows as rows,
  ZERO_OR_FAIL,
} from '@/test/dom';
import { LEADERBOARD, TASKS } from '@/test/tasksets';
import { TasksTable } from './tasks-table';
import { type TaskResults, withoutSolutions } from './without-solutions';

afterEach(cleanup);

/** The made-up task set's environments, as the page hands them to the table. */
const TASK_ROWS = withoutSolutions(TASKS.environments, LEADERBOARD);

test('each environment shows its attempts, and rates and means over the judged ones only', async () => {
  await render(<TasksTable tasks={TASK_ROWS} />);

  expect(columnHeaders()).toEqual([
    'Environment',
    'Model attempts',
    'No verdict',
    'Mean score',
    'Pass rate',
    'Scores',
    'Solutions',
    'Last run',
    'Open',
  ]);
  // The pass rate carries its counts, passed of judged, of the models' attempts. The reference's and
  // the pasted solution's runs are in none of them: they have a column of their own. The two cells
  // after it are how long ago the last run was, and the links.
  expect(rows().map((row) => cells(row).slice(0, 7))).toEqual([
    ['coin_change', '5', '0', '0.92', '80%4 of 5', '', 'reference 1 of 1 passed'],
    ['two_sum', '4', '0', '0.88', '75%3 of 4', '', 'reference 1 of 1 passedpasted 0 of 1 passed'],
    // One of its five attempts got no verdict: the mean and the rate are over the other four.
    ['merge_intervals', '5', '1', '0.45', '25%1 of 4', '', 'reference 1 of 1 passedpasted 1 no verdict'],
    ['file_manager', '1', '0', '1.00', '100%1 of 1', '', 'reference 1 of 1 passed'],
    // Attempted twice, never judged: a dash for the mean, the rate and the distribution.
    ['api_request', '2', '2', '-', '-', '-', '-'],
    ['valid_parentheses', '0', '0', '-', '-', '-', '-'],
  ]);
});

/** One environment's row with these counts, for the cases the made-up task set does not hold. */
const row = (fields: Partial<TaskResults>): TaskResults => ({
  environment: 'echo',
  totals: { attempts: 0, judged: 0, passed: 0, no_verdict: 0, mean_score: null },
  reference: null,
  pasted: null,
  score_bins: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  bins_hold_solutions: false,
  last_attempt_at: null,
  ...fields,
});

/** The line of a row's solutions that starts with `kind`, in the Solutions column or under the name. */
const solutionLine = (cell: Element, kind: string) =>
  [...cell.querySelectorAll('span')].findLast((line) => line.textContent?.startsWith(kind));

test('a passing reference and a wrong pasted answer are no model attempts: no rate, no red, the reference in green', async () => {
  await render(
    <TasksTable
      tasks={[
        row({
          reference: { attempts: 1, judged: 1, passed: 1, no_verdict: 0, mean_score: 1 },
          pasted: { attempts: 2, judged: 2, passed: 0, no_verdict: 0, mean_score: 0 },
        }),
      ]}
    />,
  );

  const [echo] = rows();
  expect(cells(echo).slice(0, 7)).toEqual([
    'echo',
    '0',
    '0',
    '-',
    '-',
    '-',
    'reference 1 of 1 passedpasted 0 of 2 passed',
  ]);
  expect(cells(echo).slice(1, 6).join(' ')).not.toMatch(ZERO_OR_FAIL);
  expect(echo.querySelector('[role="img"]')).toBeNull();
  const [name, , , , , , solutions] = [...echo.querySelectorAll('[role="rowheader"], [role="gridcell"]')];
  expect(solutionLine(solutions, 'reference')?.className).toContain('text-verdict-pass');
  // A pasted answer may be meant to fail: its line takes no verdict color.
  expect(solutionLine(solutions, 'pasted')?.className).not.toContain('verdict');
  // A table too narrow for the column says the same under the name, so a phone shows the reference passing.
  const narrow = [...name.children].find((child) => child.classList.contains('hidden'));
  expect(narrow?.className).toContain('@max-[56rem]:block');
  expect(narrow?.textContent).toBe('reference 1 of 1 passedpasted 0 of 2 passed');
});

test('the solutions column counts the runs that got no verdict apart, and says when the bars still hold their runs', async () => {
  await render(
    <TasksTable
      tasks={[
        row({ reference: { attempts: 1, judged: 0, passed: 0, no_verdict: 1, mean_score: null } }),
        row({
          environment: 'flaky',
          totals: { attempts: 1, judged: 1, passed: 1, no_verdict: 0, mean_score: 1 },
          reference: { attempts: 3, judged: 2, passed: 1, no_verdict: 1, mean_score: 0.5 },
          score_bins: [1, 0, 0, 0, 0, 0, 0, 0, 0, 2],
          bins_hold_solutions: true,
        }),
        row({
          environment: 'pasted_only',
          pasted: { attempts: 1, judged: 0, passed: 0, no_verdict: 1, mean_score: null },
        }),
      ]}
    />,
  );

  const [unjudged, flaky, pastedOnly] = rows();
  expect(cells(pastedOnly)[6]).toBe('pasted 1 no verdict');
  expect(cells(unjudged)[6]).toBe('reference 1 no verdict');
  expect(cells(unjudged)[5]).toBe('-');
  expect(cells(flaky)[6]).toBe('reference 1 of 2 passed, 1 no verdict');
  // Not every judged run of the reference passed: no pass color.
  expect(solutionLine(flaky, 'reference')?.className).not.toContain('verdict');
  // Its two judged reference runs cannot be told apart from the attempt in the bars, so the bars say so.
  expect(cells(flaky)[5]).toBe('with solutions');
});

test('an environment links to its page, its traces and its runs', async () => {
  await render(<TasksTable tasks={TASK_ROWS} />);

  const links = [...rows()[0].querySelectorAll('a')].map((link) => [
    link.textContent,
    link.getAttribute('href')?.replace('/?', '?'),
  ]);
  expect(links).toEqual([
    ['coin_change', '/environments?env=coin_change'],
    ['Traces', '/traces?environment=coin_change'],
    ['Runs', '/runs?kind=solutions&environment=coin_change'],
  ]);
});

test('the distribution draws bars only for judged attempts; with none judged there is no bar to read as zeros', async () => {
  await render(<TasksTable tasks={TASK_ROWS} />);

  const [coin, , , , unjudged, untouched] = rows();
  // Five judged attempts: the reference's run at 1.00 is not in the bars.
  expect(coin.querySelector('[role="img"]')?.getAttribute('aria-label')).toBe(
    'Scores: 1 at 0.6 to 0.7, 4 at 0.9 to 1.0',
  );
  expect(unjudged.querySelector('[role="img"]')).toBeNull();
  expect(cells(unjudged).join(' ')).not.toMatch(ZERO_OR_FAIL);
  expect(untouched.querySelector('[role="img"]')).toBeNull();
  // Never attempted: no last run either.
  expect(cells(untouched)[7]).toBe('-');
});

test('the bars and the no verdict count take the verdict colors: gray for no verdict, never yellow or red', async () => {
  await render(<TasksTable tasks={TASK_ROWS} />);

  const [coin, , merge, , unjudged] = rows();
  // coin_change: one judged attempt in 0.6 to 0.7 (partial), four in 0.9 to 1.0 (pass); the other tenths are a neutral sliver.
  const bars = [...(coin.querySelector('[role="img"]')?.children ?? [])].map((bar) => bar.className);
  expect(bars[6]).toContain('bg-verdict-partial-solid');
  expect(bars[9]).toContain('bg-verdict-pass-solid');
  expect(bars[0]).toContain('bg-background-tertiary-default');
  // merge_intervals has an attempt at 0.2, a failing score: the only place red shows.
  const failing = merge.querySelector('[role="img"]')?.children[2];
  expect(failing?.className).toContain('bg-verdict-fail-solid');
  // A count of attempts with no verdict is gray; a zero is quieter still.
  const noVerdict = (row: Element) => row.querySelectorAll('[role="gridcell"]')[1].querySelector('span');
  expect(noVerdict(unjudged)?.className).toBe('text-verdict-none');
  expect(noVerdict(coin)?.className).toBe('text-text-tertiary');
  expect(document.querySelector('tbody')?.innerHTML).not.toMatch(/yellow|amber|status-/);
});

test('shows loading until the environments arrive, and one line when the set has none', async () => {
  const { rerender } = await render(<TasksTable tasks={undefined} />);
  expect(document.querySelector('[role="status"]')?.getAttribute('aria-label')).toBe('Loading environments');

  await rerender(<TasksTable tasks={[]} />);
  // What is missing, then the next action, with nothing between them.
  expect(document.querySelector('tbody')?.textContent).toBe(
    'This task set has no environments yetEdit it to add some.',
  );
  expect(document.querySelector('[role="status"]')).toBeNull();
});
