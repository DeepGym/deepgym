import { expect, test } from 'bun:test';
import { formatCost, formatPercent, formatScore } from '@/lib/format';
import { ZERO_OR_FAIL } from './dom';

test('the no verdict matcher finds a zero as the page writes it, and no other figure', () => {
  for (const zero of [formatPercent(0), formatScore(0), formatCost(0), 'fail', 'failed']) {
    expect(zero).toMatch(ZERO_OR_FAIL);
  }
  for (const other of [formatPercent(0.5), formatPercent(1), formatScore(0.5), formatCost(0.04), '-']) {
    expect(other).not.toMatch(ZERO_OR_FAIL);
  }
});
