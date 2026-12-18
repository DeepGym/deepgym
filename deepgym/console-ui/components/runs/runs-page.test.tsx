import { afterEach, beforeEach, expect, test } from 'bun:test';
import { act } from 'react';
import {
  button,
  buttonStartingWith,
  cleanup,
  click,
  fakeFetch,
  phone,
  render,
  rowText,
  settle,
} from '@/test/dom';
import { navigation } from '@/test/navigation';
import { attempt, list, page, serve, solutionRun } from '@/test/runs-page';

// After the navigation mock, so the page gets the recording router. These are the chips and the
// filters; the rows, how the list loads and its pages are in runs-list.test.tsx.
const { RunsPage } = await import('./runs-page');

afterEach(cleanup);
beforeEach(() => navigation.reset('/runs/'));

const chips = () => [...document.querySelectorAll('[role="radio"]')].map((chip) => chip.textContent);

test("opens on model runs, with each chip's count from the server and none before it answers", async () => {
  // Every request is held until the test answers it.
  const held = fakeFetch();
  await render(<RunsPage />);
  await settle();
  // No count is a claim before the list answers.
  expect(chips()).toEqual(['Model runs', 'Solutions', 'All']);

  const [request] = held.filter((each) => each.url.startsWith('/api/attempts?'));
  expect(request.url).toBe('/api/attempts?kind=model&offset=0&limit=25');
  await act(() =>
    request.reply(page([attempt('t1', 'osworld')], 1, { model: 1, reference: 31, pasted: 62 })),
  );
  // The counts hold under every filter but the kind: Solutions is the reference's and the pasted runs.
  expect(chips()).toEqual(['Model runs1', 'Solutions93', 'All94']);
  expect(rowText('osworld')).toContain('demo-model');
});

test('a chip writes the list to the URL, and the API is asked for its kinds; the first leaves the address clean', async () => {
  const requested = list(() => page([]));
  const { rerender } = await render(<RunsPage />);
  await settle();

  await click(buttonStartingWith('Solutions'));
  expect(navigation.router.replace.mock.calls.at(-1)).toEqual(['/runs/?kind=solutions', { scroll: false }]);

  navigation.search = new URLSearchParams('kind=solutions');
  await rerender(<RunsPage />);
  await settle();
  await click(buttonStartingWith('Model runs'));
  expect(navigation.router.replace.mock.calls.at(-1)).toEqual(['/runs/', { scroll: false }]);

  navigation.search = new URLSearchParams('kind=all');
  await rerender(<RunsPage />);
  await settle();
  expect(requested).toEqual([
    '/api/attempts?kind=model&offset=0&limit=25',
    '/api/attempts?kind=reference&kind=pasted&offset=0&limit=25',
    '/api/attempts?offset=0&limit=25',
  ]);
});

/** The option of an open select that reads `text`. */
const option = (text: string) =>
  [...document.querySelectorAll('[role="option"]')].find((item) => item.textContent === text);

test('the status filter offers only the statuses a listed run can have, and asks the API for one', async () => {
  const requested = list(() => page([]));
  const { rerender } = await render(<RunsPage />);
  await settle();

  await click(button('All statuses'));
  // The API leaves out a run that stopped on an error and a trace that never ended: no option for either.
  expect([...document.querySelectorAll('[role="option"]')].map((item) => item.textContent)).toEqual([
    'All statuses',
    'Queued',
    'Running',
    'Completed',
  ]);
  await click(option('Completed'));
  expect(navigation.router.replace.mock.calls.at(-1)).toEqual(['/runs/?status=completed', { scroll: false }]);

  navigation.search = new URLSearchParams('status=completed');
  await rerender(<RunsPage />);
  await settle();
  expect(requested.at(-1)).toBe('/api/attempts?kind=model&status=completed&offset=0&limit=25');
});

test("the Sandboxes page's link lists the solution runs on that provider, and the filter shows the provider", async () => {
  navigation.reset('/runs/', 'kind=solutions&provider=docker');
  const requested = list(() =>
    page([solutionRun('r1', 'echo', { provider: 'docker', status: 'completed' })], 1, {
      model: 0,
      reference: 1,
      pasted: 0,
    }),
  );
  await render(<RunsPage />);
  await settle();

  expect(requested).toEqual(['/api/attempts?kind=reference&kind=pasted&provider=docker&offset=0&limit=25']);
  expect(button('docker')).toBeDefined();
  expect(rowText('echo')).toContain('docker');
  // The chip the link names is the one shown, with the run in its count: not an empty Model runs.
  expect(document.querySelector('[role="radio"][aria-checked="true"]')?.textContent).toBe('Solutions1');
});

test('an eval group lists its solutions, which are all it holds, and clearing it keeps them listed', async () => {
  navigation.reset('/runs/', 'group=g1');
  const requested = list(() => page([solutionRun('r1', 'echo')], 1, { model: 0, reference: 1, pasted: 0 }));
  await render(<RunsPage />);
  await settle();

  expect(requested).toEqual(['/api/attempts?kind=reference&kind=pasted&group_id=g1&offset=0&limit=25']);
  expect(document.querySelector('[role="radio"][aria-checked="true"]')?.textContent).toBe('Solutions1');
  await click(button('eval g1'));
  expect(navigation.router.replace.mock.calls.at(-1)).toEqual(['/runs/?kind=solutions', { scroll: false }]);
});

test('on a phone the top bar keeps New run alone, and the comparison leads the page', async () => {
  const bar = () => document.querySelector('header');
  serve();
  await render(<RunsPage />);
  await settle();
  expect(bar()?.contains(button('Compare evals') ?? null)).toBe(true);

  cleanup();
  phone();
  serve();
  await render(<RunsPage />);
  await settle();
  // Still there, in the page: only its place changed.
  expect(button('Compare evals')).toBeDefined();
  expect(bar()?.contains(button('Compare evals') ?? null)).toBe(false);
  expect(bar()?.contains(button('New run') ?? null)).toBe(true);
});
