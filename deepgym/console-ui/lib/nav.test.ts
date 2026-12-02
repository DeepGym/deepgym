import { expect, test } from 'bun:test';
import { NAV_GROUPS } from './nav';

test('no sidebar group is named after a page in it', () => {
  for (const group of NAV_GROUPS) {
    expect(group.items.map((item) => item.label)).not.toContain(group.label);
  }
});
