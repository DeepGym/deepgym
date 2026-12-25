import { expect, test } from 'bun:test';
import {
  formatBytes,
  formatCost,
  formatDuration,
  formatPercent,
  formatScore,
  formatTokens,
  plural,
  tally,
  totalTokens,
} from './format';

test('a file size is in decimal units, one decimal above bytes, and never reads 1000.0 kB', () => {
  expect([0, 812, 18_842, 999_949, 999_950, 1_300_000].map(formatBytes)).toEqual([
    '0 B',
    '812 B',
    '18.8 kB',
    '999.9 kB',
    '1.0 MB',
    '1.3 MB',
  ]);
});

test('a duration never shows 60 seconds: it carries into the next minute', () => {
  expect(formatDuration(840)).toBe('840ms');
  expect(formatDuration(3_200)).toBe('3.2s');
  expect(formatDuration(245_000)).toBe('4m 05s');
  // 4 minutes 59.7 seconds is five minutes to the second, not "4m 60s".
  expect(formatDuration(299_700)).toBe('5m 00s');
  // 59.96 seconds is a minute to the tenth, not "60.0s".
  expect(formatDuration(59_960)).toBe('1m 00s');
  expect(formatDuration(59_940)).toBe('59.9s');
  // Just under a second is a second to the tenth, not "1000ms".
  expect(formatDuration(999.6)).toBe('1.0s');
  expect(formatDuration(999.4)).toBe('999ms');
  expect(formatDuration(null)).toBe('-');
});

test('a rate that is not quite none or all never rounds to 0% or 100%', () => {
  expect(formatPercent(0.5)).toBe('50%');
  expect(formatPercent(0)).toBe('0%');
  expect(formatPercent(1)).toBe('100%');
  // 199 of 200 passed: "100%" would say that none failed.
  expect(formatPercent(0.995)).toBe('>99%');
  // 1 of 250 without a verdict: "0%" would say there was none.
  expect(formatPercent(0.004)).toBe('<1%');
  expect(formatPercent(null)).toBe('-');
});

test('a score short of full marks never rounds up to 1.00', () => {
  expect(formatScore(1)).toBe('1.00');
  // A failed run at 0.995465: "fail 1.00" would contradict itself.
  expect(formatScore(0.995465)).toBe('0.99');
  expect(formatScore(0.924)).toBe('0.92');
  expect(formatScore(0)).toBe('0.00');
  // Weights that add up to 1 can be a rounding error short of it: 0.9999999999999999.
  expect(formatScore(0.7 + 0.2 + 0.1)).toBe('1.00');
  // A step's reward can lie outside 0 to 1.
  expect([1.5, -0.25].map(formatScore)).toEqual(['1.50', '-0.25']);
  expect(formatScore(null)).toBe('-');
});

test('a count of one takes the singular, and every other count the plural', () => {
  expect(plural(1, 'run')).toBe('1 run');
  expect(plural(0, 'run')).toBe('0 runs');
  expect(plural(12, 'environment')).toBe('12 environments');
  expect(plural(1_420_000, 'token')).toBe('1,420,000 tokens');
});

test('a tally counts each word in the order given and leaves out the ones that did not occur', () => {
  const words = { fail: 'failed', inconclusive: 'inconclusive', skip: 'skipped' };
  expect(tally(['skip', 'fail', 'skip'], words)).toBe('1 failed, 2 skipped');
  expect(tally([], words)).toBe('');
  expect(tally(Array<'skip'>(1200).fill('skip'), words)).toBe('1,200 skipped');
});

test('a cost that was not recorded is a dash, never $0.00', () => {
  expect(formatCost(null)).toBe('-');
  expect(formatCost(undefined)).toBe('-');
  // A recorded zero is a real zero.
  expect(formatCost(0)).toBe('$0.00');
});

test('cost keeps cents, and the digits of a cost below a cent', () => {
  expect(formatCost(1.5)).toBe('$1.50');
  expect(formatCost(1234.567)).toBe('$1,234.57');
  expect(formatCost(0.0042)).toBe('$0.0042');
});

test('tokens are compact, and missing tokens are a dash, never 0', () => {
  expect(formatTokens(null)).toBe('-');
  expect(formatTokens(undefined)).toBe('-');
  expect(formatTokens(0)).toBe('0');
  expect(formatTokens(950)).toBe('950');
  expect(formatTokens(12_345)).toBe('12.3K');
  expect(formatTokens(1_250_000)).toBe('1.3M');
});

test('total tokens add the disjoint categories and leave reasoning inside output', () => {
  const usage = {
    input_tokens: 100,
    output_tokens: 40,
    cache_read_tokens: 10,
    cache_write_tokens: 5,
    reasoning_tokens: 30,
  };
  expect(totalTokens(usage)).toBe(155);
  expect(totalTokens(null)).toBeNull();
  expect(totalTokens(undefined)).toBeNull();
});
