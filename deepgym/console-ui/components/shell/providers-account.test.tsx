import '@/test/navigation';
import { afterEach, expect, test } from 'bun:test';
import { cleanup, nameAccount, render } from '@/test/dom';
import { Providers } from './providers';

afterEach(cleanup);

test('every page keeps the account off the screen, its tab title included', async () => {
  nameAccount('/Users/ann', 'ann');
  document.title = 'Trace by ann';
  await render(
    <Providers>
      <p>/Users/ann/x by ann</p>
    </Providers>,
  );
  const title = document.title;
  document.title = '';

  expect(document.querySelector('p')?.textContent).toBe('~/x by <user>');
  expect(title).toBe('Trace by <user>');
});
