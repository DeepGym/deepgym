import { afterEach, expect, test } from 'bun:test';
import { accountHider, keepAccountOffPage, pageAccount } from '@/lib/account';
import { cleanup, click, fakeClipboard, nameAccount, render } from '@/test/dom';
import { CopyButton } from './copy-button';

afterEach(cleanup);

test('the page shows the account hidden and a copy button copies the text as recorded', async () => {
  const copied = fakeClipboard();
  nameAccount('/Users/ann', 'ann');
  const hide = accountHider(pageAccount());
  if (!hide) throw new Error('no account named');
  const stop = keepAccountOffPage(document.body, hide);
  await render(
    <>
      <p>/Users/ann/x by ann</p>
      <CopyButton text="/Users/ann/x by ann" label="Copy path" />
    </>,
  );
  await click(document.querySelector('button[aria-label="Copy path"]'));
  stop();

  expect(document.querySelector('p')?.textContent).toBe('~/x by <user>');
  expect(copied.mock.calls.at(-1)?.[0]).toBe('/Users/ann/x by ann');
});
