/** The Files tab and a file whose name is not valid UTF-8: a path no address can carry. */

import { afterEach, beforeEach, expect, test } from 'bun:test';
import { cleanup, click, fakeFetch, render, settle } from '@/test/dom';
import { navigation } from '@/test/navigation';
import { PASSED } from './fixtures';
import { page } from './test-kit';

// After the navigation mock, so the panel reads and writes the recorded address.
const { BuildFiles } = await import('./build-files');

/**
 * A name in Latin-1 on a Linux disk. The server reads the byte that is no UTF-8 as half of a
 * surrogate pair, and its ASCII JSON carries that half to the page.
 */
const ODD = 'envs/invoice_total/caf\udce9.txt';
const CANNOT = 'Cannot show this fileIts name is not valid UTF-8, so the page cannot ask for it.';

afterEach(cleanup);
beforeEach(() => navigation.reset('/builds/detail/', `id=${PASSED.id}&tab=files`));

/** Answer every file request with one line of text. Returns the URLs asked for, in order. */
function serve() {
  const requested: string[] = [];
  fakeFetch((url) => {
    requested.push(url);
    return Response.json({ path: 'SOURCE.md', bytes: 5, text: 'hello' });
  });
  return requested;
}

/** The tree row of `path`, found by reading each row's id: a selector cannot carry half a pair. */
const row = (path: string) =>
  [...document.querySelectorAll('[role="treeitem"]')].find((item) => item.getAttribute('data-id') === path);

test('a file whose name is not valid UTF-8 is listed, and the page says why it cannot show it', async () => {
  const requested = serve();
  await render(<BuildFiles build={{ ...PASSED, files: [{ path: ODD, bytes: 3 }] }} />);
  await settle();

  expect(row(ODD)?.textContent).toBe('caf\udce9.txt3 B');
  expect(page()).toContain(CANNOT);
  // An address cannot be written for such a name, so nothing is asked for.
  expect(requested).toEqual([]);
});

test('such a file is picked from the tree like any other, and its link opens it again', async () => {
  const requested = serve();
  const build = { ...PASSED, files: [...PASSED.files, { path: ODD, bytes: 3 }] };
  const { rerender } = await render(<BuildFiles build={build} />);
  await settle();
  expect(page()).not.toContain(CANNOT);

  await click(row(ODD)?.querySelector('[title]'));
  // The address holds the name as text, with the half pair replaced.
  const asked = navigation.router.push.mock.calls.at(-1)?.[0].split('?')[1] ?? '';
  expect(new URLSearchParams(asked).get('file')).toBe('envs/invoice_total/caf�.txt');

  navigation.search = new URLSearchParams(asked);
  await rerender(<BuildFiles build={build} />);
  await settle();
  expect(row(ODD)?.getAttribute('aria-selected')).toBe('true');
  expect(page()).toContain(CANNOT);
  // Only the task, which opened first, was asked for.
  expect(requested).toHaveLength(1);

  // A second press on the picked row adds no history entry.
  await click(row(ODD)?.querySelector('[title]'));
  expect(navigation.router.push.mock.calls).toHaveLength(1);
});

test('a file whose own name holds the replacement mark is found before one that only reads the same', async () => {
  const marked = 'envs/invoice_total/caf�.txt';
  const requested = serve();
  navigation.reset('/builds/detail/', `id=${PASSED.id}&tab=files&file=${encodeURIComponent(marked)}`);
  const files = [
    { path: ODD, bytes: 3 },
    { path: marked, bytes: 5 },
  ];
  await render(<BuildFiles build={{ ...PASSED, files }} />);
  await settle();

  expect(row(marked)?.getAttribute('aria-selected')).toBe('true');
  expect(requested).toEqual([`/api/builds/${PASSED.id}/files/envs/invoice_total/caf%EF%BF%BD.txt`]);
  expect(page()).not.toContain(CANNOT);
});
