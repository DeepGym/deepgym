import { afterEach, beforeEach, expect, jest, test } from 'bun:test';
import { act } from 'react';
import { button, cleanup, click, fakeFetch, render, settle } from '@/test/dom';
import { navigation } from '@/test/navigation';
import { BUILD_FILES, CRASHED, FAILED, PASSED, RUNNING } from './fixtures';
import { page, treeRow } from './test-kit';
import type { BuildDetail, BuildFileContent } from './types';

// After the navigation mock, so the panel reads and writes the recorded address.
const { BuildFiles } = await import('./build-files');

const TASK = 'envs/invoice_total/task.md';
const ADDRESS = `id=${PASSED.id}&tab=files`;

afterEach(cleanup);
beforeEach(() => navigation.reset('/builds/detail/', ADDRESS));

/** Where the page asks for the file `path` of `build`. */
const fileUrl = (build: BuildDetail, path: string) => `/api/builds/${build.id}/files/${path}`;

/**
 * The file route of `build`: each of `texts` by its path (null is a file that is not text), anything
 * else not found. Returns the URLs asked for, in order.
 */
function serve(build: BuildDetail, texts: Record<string, string | null> = BUILD_FILES[build.id]) {
  const requested: string[] = [];
  fakeFetch((url) => {
    requested.push(url);
    const path = decodeURIComponent(url.slice(fileUrl(build, '').length));
    if (!(path in texts))
      return Response.json({ detail: `${path} is not in the workspace` }, { status: 404 });
    const text = texts[path];
    const bytes = text === null ? 2048 : new TextEncoder().encode(text).length;
    return Response.json({ path, bytes, text } satisfies BuildFileContent);
  });
  return requested;
}

/** The name on a file's tree row: what a builder clicks. */
const name = (path: string) => treeRow(path)?.querySelector('[title]');
const selected = () =>
  document.querySelector('[role="treeitem"][aria-selected="true"]')?.getAttribute('data-id');

/** The query of the history entry the page last added: a pick is a step that Back undoes. */
const asked = () => navigation.router.push.mock.calls.at(-1)?.[0].split('?')[1] ?? '';

/**
 * Click the tree row of `path`, then show `build` again at the address the click asked for, as the
 * browser does: the recording router does not move the page by itself.
 */
async function pick(path: string, build: BuildDetail, rerender: (ui: React.ReactNode) => Promise<void>) {
  await click(name(path));
  navigation.search = new URLSearchParams(asked());
  await rerender(<BuildFiles build={build} />);
  await settle();
}

test('the tree lists every file with its size, every folder open', async () => {
  const files = [
    { path: 'SOURCE.md', bytes: 812 },
    { path: 'envs/word_stats/task.md', bytes: 24_400 },
    { path: 'envs/word_stats/data/corpus.txt', bytes: 1_300_000 },
    { path: 'envs/word_stats/data/almost.bin', bytes: 999_950 },
  ];
  const build = { ...PASSED, files };
  serve(build, {});
  await render(<BuildFiles build={build} />);
  await settle();

  expect(files.map((file) => treeRow(file.path)?.textContent)).toEqual([
    'SOURCE.md812 B',
    'task.md24.4 kB',
    'corpus.txt1.3 MB',
    // Never "1000.0 kB".
    'almost.bin1.0 MB',
  ]);
  // A size the tree cuts short in a deep row is still whole on hover.
  expect(treeRow('envs/word_stats/task.md')?.querySelector('[title="24400 B"]')?.textContent).toBe('24.4 kB');
  for (const folder of ['envs/', 'envs/word_stats/', 'envs/word_stats/data/'])
    expect(treeRow(folder)?.getAttribute('aria-expanded')).toBe('true');
});

test('the gym task opens first, fetched by its path with the slashes kept, and is shown whole', async () => {
  const requested = serve(PASSED);
  await render(<BuildFiles build={PASSED} />);
  await settle();

  for (const file of PASSED.files) expect(treeRow(file.path)).not.toBeNull();
  expect(requested).toEqual([fileUrl(PASSED, TASK)]);
  expect(selected()).toBe(TASK);
  const shown = document.querySelector('pre')?.textContent ?? '';
  for (const line of BUILD_FILES[PASSED.id][TASK].split('\n')) expect(shown).toContain(line);
  // Nothing is picked yet, so the tree is on the page at every width and needs no way back.
  expect(button('All files')).toBeUndefined();
});

test('without a task the first file opens, and a name that needs escaping is escaped part by part', async () => {
  const requested = serve(FAILED);
  // The agent stopped before it wrote the task.
  const early = { ...FAILED, files: FAILED.files.filter((file) => !file.path.endsWith('/task.md')) };
  const { rerender } = await render(<BuildFiles build={early} />);
  await settle();
  expect(requested).toEqual([fileUrl(FAILED, 'SOURCE.md')]);

  const odd = { ...FAILED, files: [{ path: 'notes/read me #1.txt', bytes: 5 }] };
  await rerender(<BuildFiles build={odd} />);
  await settle();
  expect(requested.at(-1)).toBe(fileUrl(FAILED, 'notes/read%20me%20%231.txt'));
});

test('a picked file is part of the address, so a pasted link opens the same file', async () => {
  const requested = serve(PASSED);
  const { rerender } = await render(<BuildFiles build={PASSED} />);
  await settle();

  await pick('SOURCE.md', PASSED, rerender);
  // The rest of the address stays as it was, and the entry the tree was on is still there to go back to.
  expect(asked()).toBe(`${ADDRESS}&file=SOURCE.md`);
  expect(navigation.router.replace.mock.calls).toEqual([]);
  expect(selected()).toBe('SOURCE.md');
  expect(requested.at(-1)).toBe(fileUrl(PASSED, 'SOURCE.md'));

  // The link, opened fresh: the picked file and not the task.
  cleanup();
  navigation.reset('/builds/detail/', `${ADDRESS}&file=SOURCE.md`);
  const fresh = serve(PASSED);
  await render(<BuildFiles build={PASSED} />);
  await settle();
  expect(fresh).toEqual([fileUrl(PASSED, 'SOURCE.md')]);
  expect(selected()).toBe('SOURCE.md');
});

test('the way back to the tree takes the file out of the address, and an address for no file opens the task', async () => {
  navigation.reset('/builds/detail/', `${ADDRESS}&file=SOURCE.md`);
  serve(PASSED);
  await render(<BuildFiles build={PASSED} />);
  await settle();

  await click(button('All files'));
  expect(asked()).toBe(ADDRESS);

  // A link to a file that has since been deleted.
  cleanup();
  navigation.reset('/builds/detail/', `${ADDRESS}&file=deleted.md`);
  const requested = serve(PASSED);
  await render(<BuildFiles build={PASSED} />);
  await settle();
  expect(selected()).toBe(TASK);
  expect(requested).toEqual([fileUrl(PASSED, TASK)]);
});

test('where a picked file takes the place of the tree, focus goes to the way back, and from it back to the row', async () => {
  serve(PASSED);
  const { rerender } = await render(<BuildFiles build={PASSED} />);
  await settle();

  await pick('SOURCE.md', PASSED, rerender);
  expect(document.activeElement).toBe(button('All files') ?? null);

  await click(button('All files'));
  navigation.search = new URLSearchParams(asked());
  await rerender(<BuildFiles build={PASSED} />);
  expect(document.activeElement).toBe(treeRow('SOURCE.md'));
});

test('a file that is not text says so with its size instead of a listing', async () => {
  const build = { ...PASSED, files: [{ path: 'envs/invoice_total/cases.bin', bytes: 2048 }] };
  serve(build, { 'envs/invoice_total/cases.bin': null });
  await render(<BuildFiles build={build} />);
  await settle();

  // The words and the size are two parts of one line, set apart by a gap.
  expect(page()).toContain('Not a text file2.0 kB');
  expect(document.querySelector('pre')).toBeNull();
});

test('a file that does not load says why, and the tree still opens another', async () => {
  const { [TASK]: _missing, ...texts } = BUILD_FILES[PASSED.id];
  serve(PASSED, texts);
  const { rerender } = await render(<BuildFiles build={PASSED} />);
  await settle();

  expect(document.querySelector('[role="alert"]')?.textContent).toBe(
    `Could not load ${TASK}: ${TASK} is not in the workspace`,
  );
  for (const file of PASSED.files) expect(treeRow(file.path)).not.toBeNull();

  await pick('SOURCE.md', PASSED, rerender);
  expect(selected()).toBe('SOURCE.md');
  expect(page()).toContain('Repository: /home/demo/ledger-service');
  expect(document.querySelector('[role="alert"]')).toBeNull();
});

test('a workspace without files is one line, and nothing is fetched', async () => {
  const requested = serve(CRASHED);
  const { rerender } = await render(<BuildFiles build={CRASHED} />);
  await settle();
  expect(page()).toBe('The agent left no files in the workspace');

  await rerender(<BuildFiles build={{ ...RUNNING, files: [] }} />);
  await settle();
  expect(page()).toBe('No files yet');
  expect(requested).toEqual([]);
});

test('while the build runs the open file is fetched again, and stays open as files come and go', async () => {
  jest.useFakeTimers();
  const texts: Record<string, string | null> = { ...BUILD_FILES[RUNNING.id] };
  const requested = serve(RUNNING, texts);
  const source = fileUrl(RUNNING, 'SOURCE.md');
  const task = 'envs/csv_dedupe/task.md';
  const without = (path: string) => ({
    ...RUNNING,
    files: RUNNING.files.filter((file) => file.path !== path),
  });

  // Only the evidence is written so far, so it is the file that opens.
  const { rerender } = await render(<BuildFiles build={without(task)} />);
  await settle();
  expect(requested).toEqual([source]);

  texts['SOURCE.md'] = '# Source\n\nRewritten by the agent.';
  await act(async () => jest.advanceTimersByTime(2000));
  await settle();
  expect(requested).toEqual([source, source]);
  expect(page()).toContain('Rewritten by the agent.');

  // The gym arrives in a new folder: its files show at once, and the file being read stays open.
  await rerender(<BuildFiles build={{ ...RUNNING }} />);
  await settle();
  expect(treeRow(task)).not.toBeNull();
  expect(selected()).toBe('SOURCE.md');
  expect(requested).toEqual([source, source]);

  // The open file is deleted: the task opens in its place.
  await rerender(<BuildFiles build={without('SOURCE.md')} />);
  await settle();
  expect(selected()).toBe(task);
  expect(requested.at(-1)).toBe(fileUrl(RUNNING, task));
});

test('a refresh that fails keeps the file on the page and says it could not be refreshed', async () => {
  jest.useFakeTimers();
  let up = true;
  const text = BUILD_FILES[RUNNING.id]['envs/csv_dedupe/task.md'];
  fakeFetch(() =>
    up
      ? Response.json({
          path: 'envs/csv_dedupe/task.md',
          bytes: text.length,
          text,
        } satisfies BuildFileContent)
      : Response.json({ detail: 'the workspace is gone' }, { status: 410 }),
  );
  await render(<BuildFiles build={RUNNING} />);
  await settle();

  up = false;
  await act(async () => jest.advanceTimersByTime(2000));
  await settle();
  expect(document.querySelector('[role="alert"]')?.textContent).toBe(
    'Could not refresh envs/csv_dedupe/task.md, so the page shows what loaded last: the workspace is gone',
  );
  expect(document.querySelector('pre')?.textContent).toContain('dedupe drops the wrong row');
});

test('a finished build fetches its file once', async () => {
  jest.useFakeTimers();
  const requested = serve(PASSED);
  await render(<BuildFiles build={PASSED} />);
  await settle();

  await act(async () => jest.advanceTimersByTime(10_000));
  await settle();
  expect(requested).toEqual([fileUrl(PASSED, TASK)]);
});

test('a folder closes and opens again, and stays closed when the build reports again', async () => {
  serve(PASSED);
  const { rerender } = await render(<BuildFiles build={PASSED} />);
  await settle();
  const controls = 'envs/invoice_total/controls/';
  const open = () => treeRow(controls)?.getAttribute('aria-expanded');

  // A folder's row only closes and opens it: the file picked before stays the one shown.
  await pick('SOURCE.md', PASSED, rerender);
  await click(name(controls));
  expect(open()).toBe('false');
  expect(selected()).toBe('SOURCE.md');
  expect(asked()).toBe(`${ADDRESS}&file=SOURCE.md`);

  await rerender(<BuildFiles build={{ ...PASSED, files: [...PASSED.files] }} />);
  await settle();
  expect(open()).toBe('false');

  await click(name(controls));
  expect(open()).toBe('true');
  expect(selected()).toBe('SOURCE.md');
});
