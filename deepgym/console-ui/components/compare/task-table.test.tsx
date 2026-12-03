import { afterEach, expect, mock, test } from 'bun:test';
import type { CompareTask } from '@/lib/types';
import { NOTHING_COMPARED, REPORT } from '@/test/compare';
// A row's cells are read as a table with room for every column shows them: the copy of the solved
// counts that a narrow table puts under the task's name is left out.
import {
  button,
  wideCellTexts as cells,
  cleanup,
  click,
  columnHead,
  isNameLine,
  render,
  bodyRows as rows,
  pageText as text,
  ZERO_OR_FAIL,
} from '@/test/dom';
import type { TaskFilter } from './compare';
import { TaskTable } from './task-table';

afterEach(cleanup);

const row = (key: string) => document.querySelector(`[role="row"][data-key="${key}"]`);
/** The line a narrow table shows under a task's name, in place of its two Solved columns. */
const narrow = (key: string) => row(key)?.querySelector('[role="rowheader"] > .hidden');

interface Shown {
  tasks?: CompareTask[];
  filter?: TaskFilter;
  open?: string | null;
}

/** Draw the table and hand back what it reports to the page. */
async function show({ tasks = REPORT.tasks, filter = 'all', open = null }: Shown = {}) {
  const [onFilter, onOpen] = [mock(), mock()];
  await render(<TaskTable tasks={tasks} filter={filter} onFilter={onFilter} open={open} onOpen={onOpen} />);
  return { onFilter, onOpen };
}

test('lists every task, the ones that moved first, with each side and both deltas', async () => {
  await show();

  expect(rows().map((item) => cells(item)[0])).toEqual([
    'merge_intervals',
    'coin_change',
    'fizzbuzz',
    'climbing_stairs',
    'binary_search',
    'two_sum',
    'valid_parentheses',
    'group_anagrams',
    'house_robber',
    'matrix_spiral',
  ]);
  expect(cells(row('merge_intervals'))).toEqual([
    'merge_intervals',
    '1 of 1',
    '1.00',
    '0 of 1',
    '0.20',
    'regressed',
    '-100 pts',
    '-0.80',
  ]);
  expect(cells(row('fizzbuzz'))).toEqual([
    'fizzbuzz',
    '1 of 2',
    '0.75',
    '2 of 2',
    '1.00',
    'mixed',
    '+50 pts',
    '+0.25',
  ]);
  expect(text()).toContain('Select a task to see its checks. 10 of 10 tasks');
});

test('a table too narrow for the Solved columns says both under the name, no verdict counts included', async () => {
  await show();

  // The line shows where the columns are left out: nothing a wide table says is lost in a narrow one.
  expect(narrow('merge_intervals')?.className.split(' ')).toContain('@max-[40rem]:flex');
  expect(narrow('merge_intervals')?.textContent).toBe('A 1 of 1B 0 of 1');
  expect(narrow('two_sum')?.textContent).toBe('A 1 of 1B 1 of 1, 1 no verdict');
  expect(narrow('house_robber')?.textContent).toBe('A 1 of 1B 1 no verdict');
  expect(narrow('matrix_spiral')?.textContent).toBe('A 1 of 1B -');
  // The name above that line wraps whole there, as every name in a table does.
  expect(isNameLine('merge_intervals')).toBe(true);
  const heads = [...document.querySelectorAll('[role="columnheader"]')];
  const dropped = heads.filter((head) => head.className.includes('@max-[40rem]:hidden'));
  expect(dropped.map((head) => head.textContent)).toEqual(['A solved', 'B solved']);
  // The change, a task's verdict in a comparison, is in view at every width.
  const change = heads.find((head) => head.textContent === 'Change');
  expect(change?.className).not.toContain(':hidden');
});

test('a task that was not compared says why, with a dash for each delta', async () => {
  await show();

  expect(cells(row('group_anagrams'))).toEqual([
    'group_anagrams',
    '1 of 1',
    '1.00',
    '0 of 1',
    '0.30',
    'environment changed',
    '-',
    '-',
  ]);
  expect(cells(row('matrix_spiral'))).toEqual([
    'matrix_spiral',
    '1 of 1',
    '1.00',
    '-',
    '-',
    'only in A',
    '-',
    '-',
  ]);
});

test('attempts with no verdict are counted beside the judged ones, never as a zero or a failure', async () => {
  await show();

  // B's only run of house_robber died in the sandbox: no rate, no score and no delta for it.
  const unjudged = cells(row('house_robber'));
  expect(unjudged).toEqual([
    'house_robber',
    '1 of 1',
    '1.00',
    '1 no verdict',
    '-',
    'no verdict in B',
    '-',
    '-',
  ]);
  expect(unjudged.join(' ')).not.toMatch(ZERO_OR_FAIL);
  // The count is drawn in the neutral no-verdict color, never as a warning or a failure.
  expect(row('house_robber')?.querySelector('.text-verdict-none')?.textContent).toBe('1 no verdict');
  // One of B's two runs of two_sum has no verdict: the judged one still counts, on its own.
  expect(cells(row('two_sum'))).toEqual([
    'two_sum',
    '1 of 1',
    '1.00',
    '1 of 1, 1 no verdict',
    '1.00',
    'both solved',
    'no change',
    'no change',
  ]);

  // Nothing judged on either side.
  cleanup();
  await show({ tasks: NOTHING_COMPARED.tasks });
  const neither = cells(row('house_robber'));
  expect(neither).toEqual([
    'house_robber',
    '1 no verdict',
    '-',
    '1 no verdict',
    '-',
    'no verdict in A and B',
    '-',
    '-',
  ]);
  expect(neither.join(' ')).not.toMatch(ZERO_OR_FAIL);
});

test('sorting by a delta keeps the tasks that were not compared last, both ways', async () => {
  await show();
  const score = columnHead('Score');
  const deltas = () => rows().map((item) => cells(item)[7]);
  const notCompared = ['-', '-', '-'];

  await click(score);
  expect(deltas()).toEqual([
    '-0.80',
    'no change',
    'no change',
    'no change',
    '+0.20',
    '+0.25',
    '+0.75',
    ...notCompared,
  ]);
  // The biggest gain leads; a task with no delta does not, as if it had gained the most.
  await click(score);
  expect(deltas()).toEqual([
    '+0.75',
    '+0.25',
    '+0.20',
    'no change',
    'no change',
    'no change',
    '-0.80',
    ...notCompared,
  ]);
});

test('the filter chips count their tasks, and choosing one reports it', async () => {
  const { onFilter } = await show();

  // Each choice reads as its label, then its count.
  const choices = [...document.querySelectorAll('[aria-label="Tasks shown"] [role="radio"]')];
  expect(choices.map((choice) => choice.textContent)).toEqual([
    'All10',
    'Flipped3',
    'Regressed1',
    'Improved1',
    'Not compared3',
  ]);
  expect(choices.map((choice) => choice.getAttribute('aria-checked'))).toEqual([
    'true',
    'false',
    'false',
    'false',
    'false',
  ]);
  await click(button('Regressed1'));
  expect(onFilter.mock.calls).toEqual([['regressed']]);

  cleanup();
  await show({ filter: 'not-compared' });
  expect(rows().map((item) => cells(item)[0])).toEqual(['group_anagrams', 'house_robber', 'matrix_spiral']);
  expect(text()).toContain('3 of 10 tasks');
});

test('a filter with no task says so in one line', async () => {
  await show({ tasks: NOTHING_COMPARED.tasks, filter: 'regressed' });

  // What is missing, then the next step, as two pieces of the one line.
  expect(rows().map((item) => item.textContent)).toEqual([
    'No task matches this filterChoose All to see every task.',
  ]);
});

test('a row reports its task, and the open row is marked as the current one and reports that it closes', async () => {
  const closed = await show();
  expect(document.querySelector('[data-current]')).toBeNull();
  await click(row('merge_intervals'));
  expect(closed.onOpen.mock.calls).toEqual([['merge_intervals']]);

  cleanup();
  const opened = await show({ open: 'merge_intervals' });
  // The shared table marks the row, and that row alone; the checks beside it name the task.
  expect(row('merge_intervals')?.hasAttribute('data-current')).toBe(true);
  expect(document.querySelectorAll('[data-current]')).toHaveLength(1);
  expect(text()).not.toContain('Select a task');
  await click(row('merge_intervals'));
  expect(opened.onOpen.mock.calls).toEqual([[null]]);
});
