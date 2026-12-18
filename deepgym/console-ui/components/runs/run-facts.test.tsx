import { afterEach, expect, test } from 'bun:test';
import type { RunTotals } from '@/lib/types';
import { cleanup, render } from '@/test/dom';
import { RUN_FACTS, RunFactStat } from './run-facts';

afterEach(cleanup);

/**
 * Ten finished runs, `passed` of them passing and `noVerdict` without a verdict, as the API totals
 * them: the mean score is over the judged runs, null when none was judged.
 */
const totals = (passed: number, noVerdict: number): RunTotals => {
  const judged = 10 - noVerdict;
  return {
    runs: 10,
    finished: 10,
    passed,
    errors: noVerdict,
    mean_score: judged ? passed / judged : null,
    judged_mean_score: judged ? passed / judged : null,
    mean_duration_ms: 100,
    judged_count: judged,
    no_verdict_count: noVerdict,
  };
};

/** Every fact as a card, as the Overview shows them. */
const facts = (current: RunTotals, previous: RunTotals | null = null, range: string | null = null) =>
  render(
    <div>
      {RUN_FACTS.map((fact) => (
        <RunFactStat key={fact.label} fact={fact} current={current} previous={previous} range={range} />
      ))}
    </div>,
  );

/** The card of the stat labelled `label`: the element its label sits in. */
const card = (container: HTMLElement, label: string) =>
  [...container.querySelectorAll('span')].find((item) => item.textContent === label)?.parentElement;

/** What the stat labelled `label` says, label included. */
const tile = (container: HTMLElement, label: string) => card(container, label)?.textContent ?? '';

test('the headline rate and score are over judged runs, each with its change against the window before', async () => {
  const { container } = await facts(totals(6, 2), totals(5, 0), '7d');

  // Two runs broke their verifier: 6 of the 8 judged passed, so 75%, not 6 of 10.
  expect(tile(container, 'Pass rate')).toContain('75%');
  expect(tile(container, 'Pass rate')).toContain('6 of 8 judged solution runs');
  expect(tile(container, 'Pass rate')).toContain('vs prev 7d');
  expect(tile(container, 'Mean score')).toContain('0.75');
  expect(tile(container, 'Mean score')).toContain('judged solution runs only');
  // The figures that fold a missing verdict in as a failure or a 0 are not shown anywhere.
  expect(container.textContent).not.toContain('60%');
  expect(container.textContent).not.toContain('0.60');
});

test('a window where nothing was judged has no rate and no score, never 0% or 0.00', async () => {
  const { container } = await facts(totals(0, 10));

  expect(tile(container, 'Pass rate')).toBe('Pass rate-no solution run judged');
  expect(tile(container, 'Mean score')).toBe('Mean score-no solution run judged');
});

test('a count of one run reads in the singular', async () => {
  const one = (fields: Partial<RunTotals>): RunTotals => ({
    ...totals(1, 0),
    runs: 1,
    finished: 1,
    judged_count: 1,
    mean_score: 1,
    judged_mean_score: 1,
    ...fields,
  });
  const { container } = await facts(one({}));
  expect(tile(container, 'Pass rate')).toBe('Pass rate100%1 of 1 judged solution run');
});

test('the facts are the rate and the score alone: no card counts runs without a verdict', async () => {
  const { container } = await facts(totals(6, 0), totals(5, 0), '7d');

  expect(tile(container, 'Pass rate')).toBe('Pass rate60%+10 pts vs prev 7d6 of 10 judged solution runs');
  // The API leaves a run without a verdict out, so no card counts one, not even as 0.
  expect(RUN_FACTS.map((fact) => fact.label)).toEqual(['Pass rate', 'Mean score']);
  expect(container.textContent).not.toContain('verdict');
  expect(container.querySelector('.bg-hatch')).toBeNull();
});
