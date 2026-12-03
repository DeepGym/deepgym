import { expect, test } from 'bun:test';
import { oneOf } from './use-query-param';

test('a choice read from the URL is one of the known ones, else the first of them', () => {
  const FILTERS = ['all', 'regressed', 'not-compared'] as const;
  expect(oneOf(FILTERS, 'regressed')).toBe('regressed');
  expect(oneOf(FILTERS, 'not-compared')).toBe('not-compared');
  expect(oneOf(FILTERS, 'nope')).toBe('all');
  expect(oneOf(FILTERS, null)).toBe('all');
});
