import { afterEach, expect, test } from 'bun:test';
import {
  cellTexts as cells,
  cleanup,
  columnHeaders,
  render,
  bodyRows as rows,
  ZERO_OR_FAIL,
} from '@/test/dom';
import { LEADERBOARD, TASKS } from '@/test/tasksets';
import { TasksTable } from './tasks-table';
import { type TaskResults, withoutReference } from './without-reference';

afterEach(cleanup);

/** The made-up task set's environments, as the page hands them to the table. */
const TASK_ROWS = withoutReference(TASKS.environments, LEADERBOARD);

test('each environment shows its attempts, and rates and means over the judged ones only', async () => {
  await render(<TasksTable tasks={TASK_ROWS} />);

  expect(columnHeaders()).toEqual([
    'Environment',
    'Attempts',
    'No verdict',
    'Mean score',
    'Pass rate',
    'Scores',
    'Reference',
    'Last run',
    'Open',
  ]);
  // The pass rate carries its counts, passed of judged. The reference solution's run is in none of
  // them: it has a column of its own. The two cells after it are how long ago the last run was, and
  // the links.
  expect(rows().map((row) => cells(row).slice(0, 7))).toEqual([
    ['coin_change', '5', '0', '0.92', '80%4 of 5', '', '1 of 1 passed'],
    ['two_sum', '5', '0', '0.80', '60%3 of 5', '', '1 of 1 passed'],
    // Two of its six attempts got no verdict: the mean and the rate are over the other four.
    ['merge_intervals', '6', '2', '0.45', '25%1 of 4', '', '1 of 1 passed'],
    ['file_manager', '1', '0', '1.00', '100%1 of 1', '', '1 of 1 passed'],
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
  score_bins: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  bins_hold_reference: false,
  last_attempt_at: null,
  ...fields,
});

test('a passing reference run beside one wrong answer is no 50% pass rate: the reference stands apart', async () => {
  await render(
    <TasksTable
      tasks={[
        row({
          totals: { attempts: 1, judged: 1, passed: 0, no_verdict: 0, mean_score: 0 },
          reference: { attempts: 1, judged: 1, passed: 1, no_verdict: 0, mean_score: 1 },
          score_bins: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        }),
      ]}
    />,
  );

  expect(cells(rows()[0]).slice(0, 7)).toEqual(['echo', '1', '0', '0.00', '0%0 of 1', '', '1 of 1 passed']);
  expect(rows()[0].querySelector('[role="img"]')?.getAttribute('aria-label')).toBe('Scores: 1 at 0.0 to 0.1');
});

test('the reference column counts the runs that got no verdict apart, and says when the bars still hold its runs', async () => {
  await render(
    <TasksTable
      tasks={[
        row({ reference: { attempts: 1, judged: 0, passed: 0, no_verdict: 1, mean_score: null } }),
        row({
          environment: 'flaky',
          totals: { attempts: 1, judged: 1, passed: 1, no_verdict: 0, mean_score: 1 },
          reference: { attempts: 3, judged: 2, passed: 1, no_verdict: 1, mean_score: 0.5 },
          score_bins: [1, 0, 0, 0, 0, 0, 0, 0, 0, 2],
          bins_hold_reference: true,
        }),
      ]}
    />,
  );

  const [unjudged, flaky] = rows();
  expect(cells(unjudged)[6]).toBe('1 no verdict');
  expect(cells(unjudged)[5]).toBe('-');
  expect(cells(flaky)[6]).toBe('1 of 2 passed, 1 no verdict');
  // Its two judged reference runs cannot be told apart from the attempt in the bars, so the bars say so.
  expect(cells(flaky)[5]).toBe('with reference');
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
    ['Runs', '/runs?environment=coin_change'],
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
