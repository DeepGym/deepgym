import { afterEach, expect, test } from 'bun:test';
import type { RunStats, RunTotals } from '@/lib/types';
import { cleanup, render } from '@/test/dom';
import { KpiTiles } from './run-stats';

afterEach(cleanup);

/** Ten finished runs, `passed` of them passing and `noVerdict` without a verdict. */
const totals = (passed: number, noVerdict: number): RunTotals => ({
  runs: 10,
  finished: 10,
  passed,
  errors: noVerdict,
  mean_score: passed / 10,
  mean_duration_ms: 100,
  judged_count: 10 - noVerdict,
  no_verdict_count: noVerdict,
  judged_mean_score: passed / (10 - noVerdict),
});

const stats = (current: RunTotals, previous: RunTotals | null): RunStats => ({
  hours: 168,
  current,
  previous,
  score_bins: Array<number>(10).fill(0),
  error_types: [],
  environments: [],
});

/** The tile labelled `label`: the element its label sits in. */
const tile = (container: HTMLElement, label: string) =>
  [...container.querySelectorAll('span')].find((item) => item.textContent === label)?.parentElement;

test('the pass rate and the mean score are of the judged runs, as on the Overview, next to deltas too', async () => {
  const { container } = await render(<KpiTiles stats={stats(totals(6, 2), totals(5, 0))} range="7d" />);

  // Two runs broke their verifier: 6 of the 8 judged passed, so 75%, never 6 of 10.
  expect(tile(container, 'Pass rate')?.textContent).toBe('Pass rate75%+25 pts vs prev 7d6 of 8 judged runs');
  expect(tile(container, 'Mean score')?.textContent).toBe('Mean score0.75+0.25 vs prev 7djudged runs only');
  expect(tile(container, 'No verdict')?.textContent).toBe('No verdict2+2 vs prev 7d20% of finished');
  // Two more runs without a verdict is a count, not a failure: its change is not in the fail color.
  expect(tile(container, 'No verdict')?.innerHTML).not.toContain('text-verdict-fail');
  // No figure folds a missing verdict in as a failed run or as a score of 0.
  expect(container.textContent).not.toContain('60%');
  expect(container.textContent).not.toContain('0.60');
});

test('with every finished run judged the tiles say what they count and add no share', async () => {
  const { container } = await render(<KpiTiles stats={stats(totals(6, 0), null)} range={null} />);

  expect(tile(container, 'Pass rate')?.textContent).toBe('Pass rate60%6 of 10 judged runs');
  expect(tile(container, 'No verdict')?.textContent).toBe('No verdict0not scored');
});
