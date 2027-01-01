import { afterEach, expect, jest, test } from 'bun:test';
import { act } from 'react';
import type { RunGroup } from '@/lib/types';
import { COMPARE_PATH, GROUPS_PATH, scene } from '@/test/compare';
import { open, PAIR } from '@/test/compare-page';
import { EVAL_A, EVAL_B, EVAL_BUSY, GROUPS } from '@/test/compare-runs';
import {
  alert,
  bodyRows,
  button,
  cellTexts,
  cleanup,
  click,
  columnHeaders,
  columnsLeftOut,
  fakeFetch,
  pageText,
  render,
  row,
  rowText,
  settle,
} from '@/test/dom';
import { navigation } from '@/test/navigation';

// After the navigation mock, so the page gets the recording router.
const { ComparePage } = await import('./compare-page');

afterEach(cleanup);

/** A third eval, newer than the two that are compared. */
const THIRD: RunGroup = {
  group_id: EVAL_BUSY,
  created_at: '2026-12-02T08:05:00Z',
  run_count: 1,
  environments: ['two_sum'],
};

/** What the server answers when it lists these evals on one page. */
const listing = (groups: RunGroup[]) => ({ ...scene, [GROUPS_PATH]: { groups, total: groups.length } });

/** The tick box of an eval. */
const box = (id: string) => row(id)?.querySelector<HTMLInputElement>('input[type="checkbox"]');

test('without two evals the page lists the evals to choose from, newest first, and compares nothing', async () => {
  const { asked } = await open('');

  expect(asked).toEqual([GROUPS_PATH]);
  expect(columnHeaders()).toEqual(['Eval', 'Environments', 'Runs', 'Started']);
  // Every environment of an eval is named once, however often it ran.
  expect(bodyRows().map((item) => cellTexts(item).slice(0, 3))).toEqual([
    [
      EVAL_B,
      'binary_search, climbing_stairs, coin_change, fizzbuzz, group_anagrams, house_robber, merge_intervals, two_sum, valid_parentheses',
      '11',
    ],
    [
      EVAL_A,
      'binary_search, climbing_stairs, coin_change, fizzbuzz, group_anagrams, house_robber, matrix_spiral, merge_intervals, two_sum, valid_parentheses',
      '11',
    ],
  ]);
  expect(bodyRows().every((item) => / ago$/.test(cellTexts(item)[3] ?? ''))).toBe(true);
  expect(pageText()).toContain('Tick the baseline eval, A, then the candidate, B.');
  expect(button('Compare')?.disabled).toBe(true);
  // What the list holds, and where the traces of a job, which it does not, are ranked.
  expect(pageText()).toContain(
    "Runs started together make an eval. A job's traces are not evals; an environment's Runs tab ranks them.",
  );
});

test('the first eval ticked is the baseline and the second the candidate, and Compare opens the pair as a new page', async () => {
  const { asked } = await open('');

  await click(box(EVAL_A));
  expect(pageText()).toContain(`Baseline A is ${EVAL_A}. Tick the candidate, B.`);
  expect(button('Compare')?.disabled).toBe(true);

  await click(box(EVAL_B));
  expect(pageText()).toContain(`Candidate B ${EVAL_B} against baseline A ${EVAL_A}.`);
  // Each ticked row says which side it is.
  expect(rowText(EVAL_A)).toContain('A, the baseline');
  expect(rowText(EVAL_B)).toContain('B, the candidate');

  await click(button('Compare'));
  expect(navigation.router.push.mock.calls).toEqual([[`/runs/compare/?${PAIR}`]]);
  // Nothing is compared before the button is pressed.
  expect(asked).not.toContain(COMPARE_PATH);
});

test('with two evals ticked no other can be, by its box or by its row', async () => {
  await open('', listing([THIRD, ...GROUPS]));
  await click(box(EVAL_A));
  await click(box(EVAL_B));

  expect(box(EVAL_BUSY)?.disabled).toBe(true);
  await click(row(EVAL_BUSY));
  expect(box(EVAL_BUSY)?.checked).toBe(false);
  // The two that are ticked can still be given up.
  expect([box(EVAL_A)?.disabled, box(EVAL_B)?.disabled]).toEqual([false, false]);
});

test('unticking an eval gives up its side, and the next tick takes that side', async () => {
  await open('', listing([THIRD, ...GROUPS]));
  await click(box(EVAL_A));
  await click(box(EVAL_B));

  await click(box(EVAL_A));
  expect(box(EVAL_BUSY)?.disabled).toBe(false);
  expect(pageText()).toContain(`Candidate B is ${EVAL_B}. Tick the baseline, A.`);
  await click(box(EVAL_BUSY));
  expect(rowText(EVAL_BUSY)).toContain('A, the baseline');

  await click(box(EVAL_B));
  expect(pageText()).toContain(`Baseline A is ${EVAL_BUSY}. Tick the candidate, B.`);
  await click(box(EVAL_A));
  expect(rowText(EVAL_A)).toContain('B, the candidate');

  await click(button('Compare'));
  expect(navigation.router.push.mock.calls).toEqual([[`/runs/compare/?a=${EVAL_BUSY}&b=${EVAL_A}`]]);
});

test('an eval named in the address is ticked as the side the address gives it', async () => {
  // Compare this eval, on the Runs page, names the baseline.
  const one = await open(`a=${EVAL_A}`);
  expect(one.asked).toEqual([GROUPS_PATH]);
  expect(box(EVAL_A)?.checked).toBe(true);
  expect(rowText(EVAL_A)).toContain('A, the baseline');
  expect(box(EVAL_B)?.checked).toBe(false);

  cleanup();
  await open(`b=${EVAL_B}`);
  expect(rowText(EVAL_B)).toContain('B, the candidate');
  expect(pageText()).toContain(`Candidate B is ${EVAL_B}. Tick the baseline, A.`);
});

test('the same eval on both sides of the address is one tick, and nothing is compared', async () => {
  const { asked } = await open(`a=${EVAL_A}&b=${EVAL_A}`);

  expect(asked).toEqual([GROUPS_PATH]);
  expect(pageText()).toContain(`Baseline A is ${EVAL_A}. Tick the candidate, B.`);
});

test('a side the address leaves empty is no tick', async () => {
  await open(`a=&b=${EVAL_B}`);
  expect(pageText()).toContain(`Candidate B is ${EVAL_B}. Tick the baseline, A.`);
  expect(box(EVAL_A)?.disabled).toBe(false);
  expect(button('Compare')?.disabled).toBe(true);

  cleanup();
  await open('a=');
  expect(pageText()).toContain('Tick the baseline eval, A, then the candidate, B.');
  await click(box(EVAL_A));
  expect(rowText(EVAL_A)).toContain('A, the baseline');

  cleanup();
  await open(`a=${EVAL_A}&b=`);
  expect(box(EVAL_B)?.disabled).toBe(false);
  expect(button('Compare')?.disabled).toBe(true);
});

test('the ticks are those of the address, also when the address changes under the list', async () => {
  const { rerender } = await open(`a=${EVAL_A}`);
  await click(box(EVAL_B));
  expect(rowText(EVAL_B)).toContain('B, the candidate');

  // Back or Forward to an address that names another baseline: the same page, shown again.
  navigation.search = new URLSearchParams(`a=${EVAL_B}`);
  await rerender(<ComparePage />);
  await settle();
  expect(rowText(EVAL_B)).toContain('A, the baseline');
  expect(box(EVAL_A)?.checked).toBe(false);
});

test('a press anywhere on a row ticks its eval, and another unticks it', async () => {
  await open('');

  await click(row(EVAL_A));
  expect(box(EVAL_A)?.checked).toBe(true);
  await click(row(EVAL_A));
  expect(box(EVAL_A)?.checked).toBe(false);
});

test('the list is fetched a page at a time, and a tick is kept from one page to the next', async () => {
  const second = '/api/runs/groups?offset=25&limit=25';
  const { asked } = await open('', {
    [GROUPS_PATH]: { groups: [GROUPS[0]], total: 26 },
    [second]: { groups: [GROUPS[1]], total: 26 },
  });
  await click(box(EVAL_B));

  await click(document.querySelector('button[aria-label="Next page"]'));
  expect(asked).toEqual([GROUPS_PATH, second]);
  // The eval ticked on the first page is still the baseline, though its row is not on this one.
  expect(pageText()).toContain(`Baseline A is ${EVAL_B}. Tick the candidate, B.`);
  await click(box(EVAL_A));
  await click(button('Compare'));
  expect(navigation.router.push.mock.calls).toEqual([[`/runs/compare/?a=${EVAL_B}&b=${EVAL_A}`]]);
});

test('before the first eval the list says how to make one, and how to compare in a terminal', async () => {
  await open('', listing([]));

  expect(bodyRows().map((item) => item.textContent)).toEqual([
    'No evals yetRuns started together make an eval. Start them from Runs.' +
      'To compare two reports of deepgym screen, run deepgym compare A.jsonl B.jsonl in a terminal.',
  ]);
  // The hint is one piece of the line: no gap parts the link from the words around it.
  expect(bodyRows()[0].querySelector('a')?.parentElement?.textContent).toBe(
    'Runs started together make an eval. Start them from Runs.',
  );
  // Nothing to tick, so no instruction and nothing to press.
  expect(pageText()).not.toContain('Tick');
  expect(button('Compare')).toBeUndefined();
  // The line says what an eval is: no note under the list says it again.
  expect(pageText()).not.toContain("A job's traces");
});

test('the list says that it is loading, then why it did not load', async () => {
  await open('', {});
  expect(document.querySelector('[role="status"][aria-busy="true"]')?.getAttribute('aria-label')).toBe(
    'Loading evals',
  );
  expect(button('Compare')).toBeUndefined();

  cleanup();
  navigation.reset('/runs/compare/');
  fakeFetch(() => Response.json({ detail: 'Internal Server Error' }, { status: 500 }));
  await render(<ComparePage />);
  await settle();
  // What did not load, then the reason, as two pieces of the table's one line.
  expect(alert()?.textContent).toBe('Could not load evalsInternal Server Error');
  expect(pageText()).not.toContain('Tick');
  expect(button('Compare')).toBeUndefined();
});

test('a refresh that fails says why and keeps the list', async () => {
  jest.useFakeTimers();
  let down = false;
  navigation.reset('/runs/compare/');
  fakeFetch(() =>
    down
      ? Response.json({ detail: 'Internal Server Error' }, { status: 500 })
      : Response.json(scene[GROUPS_PATH]),
  );
  await render(<ComparePage />);
  await settle();
  expect(alert()).toBeNull();

  down = true;
  await act(async () => jest.advanceTimersByTime(10_000));
  await settle();
  expect(alert()?.textContent).toBe(
    'Could not refresh the evals, so the page shows what loaded last: Internal Server Error',
  );
  expect(bodyRows().map((item) => cellTexts(item)[0])).toEqual([EVAL_B, EVAL_A]);
});

test('a table short of room keeps the tick, the eval and when it started', async () => {
  await open('');

  expect(columnsLeftOut()).toEqual([
    ['Eval', false],
    ['Environments', true],
    ['Runs', true],
    ['Started', false],
  ]);
});
