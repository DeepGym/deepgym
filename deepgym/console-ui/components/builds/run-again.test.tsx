/** Run again, on the build page: it asks first, starts the build, and says why when it cannot. */

import { afterEach, expect, test } from 'bun:test';
import { button, cleanup, click, fakeFetch, render, settle } from '@/test/dom';
import { navigation } from '@/test/navigation';
import { FAILED, summary } from './fixtures';
import { page } from './test-kit';

// After the navigation mock, so the page gets the recording router.
const { BuildDetailPage } = await import('./build-detail-page');

afterEach(cleanup);

test('run again asks first, then starts the build and opens it', async () => {
  navigation.reset('/builds/detail/', `id=${FAILED.id}`);
  const posts: string[] = [];
  fakeFetch((url, init) => {
    if (init?.method !== 'POST') return Response.json(FAILED);
    posts.push(url);
    return Response.json(summary({ ...FAILED, id: 'next1', status: 'running' }), { status: 202 });
  });
  await render(<BuildDetailPage />);
  await settle();

  await click(button('Run again'));
  expect(posts).toEqual([]);
  expect(page()).toContain('Claude Code writes a new gym from the same source');
  // Starting a build undoes nothing, so its button is not the red one.
  expect(button('Start build')?.dataset.tone).toBe('primary');
  await click(button('Start build'));

  expect(posts).toEqual([`/api/builds/${FAILED.id}/rerun`]);
  expect(navigation.router.push.mock.calls).toEqual([['/builds/detail/?id=next1']]);
});

test('a build that cannot start again says why and stays on the page', async () => {
  navigation.reset('/builds/detail/', `id=${FAILED.id}`);
  fakeFetch((_url, init) =>
    init?.method === 'POST'
      ? Response.json({ detail: 'claude is not on PATH' }, { status: 409 })
      : Response.json(FAILED),
  );
  await render(<BuildDetailPage />);
  await settle();

  await click(button('Run again'));
  await click(button('Start build'));

  // The dialog stays open with the server's reason, said as an alert.
  expect(document.querySelector('[role="alertdialog"] [role="alert"]')?.textContent).toBe(
    'claude is not on PATH',
  );
  expect(navigation.router.push.mock.calls).toEqual([]);
});
