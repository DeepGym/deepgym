import { afterEach, expect, spyOn, test } from 'bun:test';
import {
  bodyRows,
  cellTexts,
  cleanup,
  click,
  columnHead,
  rowCells,
  buttonStartingWith as startsWith,
} from '@/test/dom';
import { cards, checked, close, open } from '@/test/job-traces';
import { MIXED } from '@/test/jobs';
import { navigation } from '@/test/navigation';

afterEach(close);

test('the view toggle is kept in the address, and the list is the table of the same runs', async () => {
  await open(MIXED);
  await click(startsWith('List'));
  expect(navigation.router.replace.mock.calls).toEqual([
    [`/jobs/detail/?id=${MIXED.id}&view=list`, { scroll: false }],
  ]);

  cleanup();
  await open(MIXED, '&view=list');
  expect(checked('View')).toBe('List');
  expect(cards()).toHaveLength(0);
  expect(bodyRows()).toHaveLength(12);
  // The sort and group menu is for the cards; the table sorts by its headers alone.
  expect(startsWith('Environment order')).toBeUndefined();
  // The queued run has not stopped, has no time and no trace: a dash each, never a blank or a zero.
  expect(cellTexts(bodyRows().at(-1))).toEqual(['fizzbuzz', '3', 'queued', '-', '-', '', '-', '-']);
  // A row names its trace by the first 8 characters of the id; the whole id is in the tooltip.
  const traceId = MIXED.episodes[0].trace_id ?? '';
  expect(traceId).toHaveLength(32);
  expect(document.querySelector(`[title="${traceId}"]`)?.textContent).toBe(traceId.slice(0, 8));
  // Where nothing hovers, the button beside the cut id copies the whole of it, and a press on it
  // does not open the trace. A run with no trace has no such button.
  const copied = spyOn(navigator.clipboard, 'writeText').mockResolvedValue();
  const copy = document.querySelectorAll('button[aria-label="Copy trace id"]');
  expect(copy).toHaveLength(MIXED.episodes.filter((episode) => episode.trace_id).length);
  await click(copy[0]);
  expect(copied.mock.calls).toEqual([[traceId]]);
  expect(navigation.router.push).not.toHaveBeenCalled();
  await click(bodyRows()[0]);
  expect(navigation.router.push.mock.calls).toEqual([[`/traces/detail/?id=${MIXED.episodes[0].trace_id}`]]);
});

test('an error with a long path breaks where the line ends, so it never widens the list', async () => {
  const path = `/srv/${'a'.repeat(100)}/verifier.py`;
  const [first, ...rest] = MIXED.episodes;
  await open(
    {
      ...MIXED,
      episodes: [{ ...first, error_type: 'verifier_error', error: `no such file: ${path}` }, ...rest],
    },
    '&view=list',
  );

  const cell = [...document.querySelectorAll('tbody [role="gridcell"]')].find((item) =>
    item.textContent?.includes(path),
  );
  // Shown whole: no ellipsis and no tooltip stands in for it.
  expect(cell?.textContent).toBe(`verifier_error: no such file: ${path}`);
  expect(cell?.className.split(' ')).toEqual(
    expect.arrayContaining(['wrap-anywhere', 'whitespace-pre-wrap']),
  );
  expect(cell?.className).not.toContain('truncate');
});

test('an error is red on a graded run only: a run nothing judged did not fail', async () => {
  const [first, ...rest] = MIXED.episodes;
  await open(
    { ...MIXED, episodes: [{ ...first, error_type: 'timeout', error: 'no answer in 60s' }, ...rest] },
    '&view=list',
  );

  const red = [...document.querySelectorAll('tbody .text-text-error-primary')];
  expect(red.map((error) => error.textContent)).toEqual(['timeout: no answer in 60s']);
  // The two runs nothing judged still say why, in the quiet tone of the column.
  const quiet = [...document.querySelectorAll('tbody [role="gridcell"] > .text-text-secondary')];
  expect(quiet.map((error) => error.textContent)).toEqual([
    'provider_error: 529 overloaded: the model provider had no capacity',
    'sandbox_error: SandboxError: the sandbox exited before the verifier ran',
  ]);
});

test('a card sort left in the address does not reorder the list, which sorts by its headers', async () => {
  await open(MIXED, '&view=list&sort=score');

  const environments = [...document.querySelectorAll('[role="rowheader"]')].map((cell) => cell.textContent);
  expect(environments).toEqual(MIXED.episodes.map((episode) => episode.environment));
});

test('a row of the list draws its score in the color of its verdict, never in another', async () => {
  await open(MIXED, '&view=list');

  /** Each judged row as [badge, score, the fill of its bar]. */
  const judged = bodyRows().flatMap((row) => {
    const cells = rowCells(row);
    const fill = cells[3]
      ?.querySelector('[aria-hidden] > div')
      ?.className.split(' ')
      .find((name) => name.startsWith('bg-'));
    return fill ? [[cells[2]?.textContent, cells[3]?.textContent, fill]] : [];
  });
  expect(new Set(judged.map((row) => row.join(' ')))).toEqual(
    new Set([
      'pass 1.00 bg-verdict-pass-solid',
      // A partial run is amber in its badge and in its bar, though 0.40 is in the lowest band.
      'partial 0.60 bg-verdict-partial-solid',
      'partial 0.40 bg-verdict-partial-solid',
      'fail 0.00 bg-verdict-fail-solid',
    ]),
  );
});

test('sorting the list by a header keeps the runs with nothing to sort by last, both ways', async () => {
  await open(MIXED, '&view=list');
  const score = columnHead('Score');
  /** The Score cell of each row, top to bottom. */
  const scores = () => bodyRows().map((row) => cellTexts(row)[3]);
  // Two runs have no verdict, one is running and one is queued: none of them has a score.
  const missing = Array(4).fill('-');

  await click(score);
  expect(scores()).toEqual(['0.00', '0.40', '0.60', '1.00', '1.00', '1.00', '1.00', '1.00', ...missing]);
  // A run nothing judged does not lead the list as if it had scored least, or trail it as a zero.
  await click(score);
  expect(scores()).toEqual(['1.00', '1.00', '1.00', '1.00', '1.00', '0.60', '0.40', '0.00', ...missing]);
});
