import { afterEach, expect, test } from 'bun:test';
import type { CaseResult } from '@/lib/types';
import { bodyRows, cleanup, click, render, rowCells } from '@/test/dom';
import { CasesTable } from './cases-table';

afterEach(cleanup);

/** A long reason that ends on a path of 100 characters with no space to wrap at. */
const LONG = `expected 3 but got 4 ${'after a long trace of what the solution printed '.repeat(8)}/srv/${'a'.repeat(100)}`;

const cases = (count: number): CaseResult[] =>
  Array.from({ length: count }, (_, index) => ({
    id: `case_${index + 1}`,
    passed: false,
    score: 0,
    input_summary: `[${index}, ${index + 1}]`,
    expected_summary: '3',
    actual_summary: '4',
    error: index === 0 ? LONG : 'wrong answer',
    execution_time_ms: 1,
  }));

const page = () =>
  document.querySelector('[aria-label="Test cases pages"] [aria-current="page"]')?.textContent;
const button = (label: string) => document.querySelector<HTMLElement>(`button[aria-label="${label}"]`);
/** The cells of the first body row. */
const cells = () => rowCells(bodyRows()[0]);

test('a long input or reason is shown whole and wrapped, never cut with an ellipsis', async () => {
  await render(<CasesTable cases={cases(1)} />);

  const [name, , input, details] = cells();
  expect(details.textContent).toBe(LONG);
  for (const cell of [input, details]) {
    const classes = cell.className.split(' ');
    // Broken where the line ends, spaces or none: a cell that only breaks at spaces widens the table.
    expect(classes).toEqual(expect.arrayContaining(['wrap-anywhere', 'whitespace-pre-wrap']));
    expect(classes).not.toContain('truncate');
  }
  // The reason has the spare width, so it wraps as late as the table allows.
  expect(details.className.split(' ')).toContain('w-full');
  // A table too narrow for the Details column says the same reason under the name, whole.
  expect(name.textContent).toBe(`case_1${LONG}`);
});

test('the page of cases is kept when the page around the table renders again', async () => {
  const sixty = cases(60);
  const { rerender } = await render(<CasesTable cases={sixty} />);
  expect(page()).toBe('1');

  await click(button('Next page'));
  expect(page()).toBe('2');

  // The same cases, as when a query parameter of the run page changes: still the second page.
  await rerender(<CasesTable cases={sixty} />);
  expect(page()).toBe('2');
  // Other cases are another table: it starts at its first page.
  await rerender(<CasesTable cases={cases(60)} />);
  expect(page()).toBe('1');
});
