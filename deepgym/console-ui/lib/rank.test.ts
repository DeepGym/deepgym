import { expect, test } from 'bun:test';
import { sharedRanks } from './rank';

test('equal scores share a rank, and the rank after them counts every one above it', () => {
  expect(sharedRanks([1, 1, 0.5, 0.5, 0.2])).toEqual([1, 1, 3, 3, 5]);
});

test('a rank does not depend on the order the scores are listed in', () => {
  expect(sharedRanks([0.5, 1, 0.2, 1])).toEqual([3, 1, 4, 1]);
});

test('without a score there is no rank, and no place is held for it', () => {
  expect(sharedRanks([1, null, 0, null])).toEqual([1, null, 2, null]);
});

test('scores that show the same share a rank, whatever lies past the second decimal', () => {
  // The same three scores added in another order: their means differ in the last bit.
  const [oneWay, otherWay] = [(0.1 + 0.2 + 0.3) / 3, (0.3 + 0.2 + 0.1) / 3];
  expect(oneWay).not.toBe(otherWay);
  expect(sharedRanks([oneWay, otherWay, 0.1])).toEqual([1, 1, 3]);
  // Both read 0.33, so neither is shown above the other.
  expect(sharedRanks([0.334, 0.331, 0.324])).toEqual([1, 1, 3]);
});
