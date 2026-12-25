import { afterEach, expect, test } from 'bun:test';
import { cleanup, render } from '@/test/dom';
import { EmptyState } from './empty-state';

afterEach(cleanup);

test('a path as long as the page is broken to fit it, in a text dark enough to read under its title', async () => {
  // Read by its classes, since a test has no layout: `break-words` leaves a flex item as wide as
  // its longest word, and the light theme's tertiary text has a contrast of 3.4 to 1.
  const { container } = await render(
    <EmptyState title="Could not load traces">~/a/registry.json</EmptyState>,
  );
  const classes = container.firstElementChild?.className.split(' ');

  expect(classes).toContain('wrap-anywhere');
  expect(classes).toContain('text-text-secondary');
  expect(container.querySelector('span')?.className).toBe('text-text-primary');
});
