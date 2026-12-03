import { afterEach, expect, test } from 'bun:test';
import { checkCells, cleanup, click, render } from '@/test/dom';
import { check } from '@/test/traces';
import { CheckGrid, CheckRows } from './check-grid';

afterEach(cleanup);

const CASES = [
  check('window_title', true),
  check('row_count', false, {
    input_summary: 'sheet "Budget"',
    expected_summary: '12 rows',
    actual_summary: '11 rows',
    execution_time_ms: 42,
  }),
  check('saved_to_disk', true),
  check('total_cell', false, { score: 0.5, error: 'KeyError: B13' }),
];

const grid = () => document.querySelector('ul[aria-label="Checks"]');
const cell = (id: string) => checkCells().find((item) => item.textContent?.endsWith(id));
const panels = () => [...document.querySelectorAll('section[aria-labelledby]')];

test('every check is a cell that says pass or fail in words, failures first', async () => {
  await render(<CheckGrid cases={CASES} />);
  expect(checkCells().map((item) => item.textContent)).toEqual([
    'failrow_count',
    'failtotal_cell',
    'passwindow_title',
    'passsaved_to_disk',
  ]);
  expect(checkCells().map((item) => item.getAttribute('aria-expanded'))).toEqual([
    'false',
    'false',
    'false',
    'false',
  ]);
  expect(panels()).toHaveLength(0);
});

test('a cell opens its check right under the grid, and a second click closes it', async () => {
  await render(<CheckGrid cases={CASES} />);
  await click(cell('row_count'));

  expect(cell('row_count')?.getAttribute('aria-expanded')).toBe('true');
  const [panel] = panels();
  expect(grid()?.nextElementSibling?.id).toBe(panel.id);
  expect(panel.getAttribute('aria-labelledby')).toBe(cell('row_count')?.id ?? 'no cell');
  expect(cell('row_count')?.getAttribute('aria-controls')).toBe(panel.id);
  expect(panel.textContent).toBe('Inputsheet "Budget"Expected12 rowsActual11 rowsScore0.00Time42ms');

  await click(cell('row_count'));
  expect(panels()).toHaveLength(0);
  expect(cell('row_count')?.getAttribute('aria-expanded')).toBe('false');
});

test('one check is open at a time, with its error', async () => {
  await render(<CheckGrid cases={CASES} />);
  await click(cell('row_count'));
  await click(cell('total_cell'));

  expect(panels()).toHaveLength(1);
  expect(cell('row_count')?.getAttribute('aria-expanded')).toBe('false');
  expect(cell('total_cell')?.getAttribute('aria-expanded')).toBe('true');
  expect(panels()[0].textContent).toContain('ErrorKeyError: B13');
  expect(panels()[0].textContent).toContain('Score0.50');
});

test('what a check did not report says so, and is never a 0', async () => {
  await render(<CheckGrid cases={CASES} />);
  await click(cell('window_title'));
  expect(panels()[0].textContent).toBe(
    'Inputnot reportedExpectednot reportedActualnot reportedScore1.00Timenot reported',
  );
});

test('every check is on the page however many there are, and one with no id is named by its place', async () => {
  const many = Array.from({ length: 500 }, (_, index) => check(index === 2 ? '' : `check_${index}`, true));
  await render(<CheckGrid cases={many} />);
  expect(checkCells()).toHaveLength(500);
  expect(checkCells()[2].textContent).toBe('passcheck 3');
  expect(checkCells()[499].textContent).toBe('passcheck_499');
});

test('the rows of the saved state give each check in words, with expected, actual and error only when reported', async () => {
  await render(<CheckRows cases={CASES} />);
  const rows = [...document.querySelectorAll('ul[aria-label="Checks of the saved state"] li')];
  expect(rows.map((row) => row.textContent)).toEqual([
    'failrow_countexpected 12 rowsactual 11 rows',
    'failtotal_cellKeyError: B13',
    'passwindow_title',
    'passsaved_to_disk',
  ]);
});
