import { afterEach, expect, test } from 'bun:test';
import { cleanup, nameAccount, render } from '@/test/dom';
import { ChangedFiles } from './changed-files';

afterEach(cleanup);

test('a path hides the account before it is split at its slashes, which the page filter reads apart', async () => {
  // A home folder not named after the login: only the home rule can hide it.
  nameAccount('/home/ann.smith', 'asmith');
  await render(
    <ChangedFiles files={[{ path: '/home/ann.smith/notes.txt', change: 'created', size_bytes: 3 }]} />,
  );

  const row = document.querySelector('li');
  expect(row?.querySelector('span')?.textContent).toBe('~/notes.txt');
  expect(row?.textContent).not.toContain('ann.smith');
});
