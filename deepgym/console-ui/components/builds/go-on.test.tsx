/** The command that goes on with a build that ended early, on the build page. */

import { afterEach, expect, test } from 'bun:test';
import { button, cleanup, click, fakeClipboard, fakeFetch, render, settle } from '@/test/dom';
import { navigation } from '@/test/navigation';
import { INTERRUPTED, PASSED } from './fixtures';
import { page } from './test-kit';
import type { BuildDetail } from './types';

// After the navigation mock, so the page gets the recording router.
const { BuildDetailPage } = await import('./build-detail-page');

afterEach(cleanup);

/** Open the page of `build` and give back its card of that title, if it has one. */
async function card(title: string, build: BuildDetail) {
  navigation.reset('/builds/detail/', `id=${build.id}`);
  fakeFetch(() => Response.json(build));
  await render(<BuildDetailPage />);
  await settle();
  return [...document.querySelectorAll('h2')].find((head) => head.textContent === title)?.closest('section');
}

test('a build that can go on shows its command to copy above the session, and can still run again', async () => {
  const copied = fakeClipboard();
  const goOn = await card('Go on where it stopped', INTERRUPTED);

  expect(goOn?.querySelector('code')?.textContent).toBe(INTERRUPTED.go_on_command);
  await click(goOn?.querySelector('button[aria-label="Copy command"]'));
  expect(copied.mock.calls.at(-1)?.[0]).toBe(INTERRUPTED.go_on_command);
  // On a phone the page is one column, and a session can be long.
  expect(page().indexOf('Go on where it stopped')).toBeLessThan(page().indexOf('Session started'));
  expect(button('Run again')).toBeDefined();
});

test('a build stopped in the check of its gym shows the command of that check', async () => {
  const go_on_command = `deepgym qa ${PASSED.gym_path} --mutants --mode docker`;
  const stopped: BuildDetail = { ...PASSED, status: 'interrupted', gate: null, go_on_command };

  const check = await card('Check the finished gym', stopped);

  expect(check?.querySelector('code')?.textContent).toBe(go_on_command);
  expect(page()).not.toContain('Go on where it stopped');
});

test('a build without such a command shows neither', async () => {
  expect(await card('Go on where it stopped', { ...INTERRUPTED, go_on_command: null })).toBeUndefined();
  cleanup();
  expect(await card('Check the finished gym', PASSED)).toBeUndefined();
});
