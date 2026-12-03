import { afterEach, beforeEach, expect, jest, test } from 'bun:test';
import { act } from 'react';
import {
  alerts,
  bodyRows,
  button,
  cleanup,
  click,
  fakeFetch,
  phone,
  render,
  row,
  rowText,
  settle,
} from '@/test/dom';
import { navigation } from '@/test/navigation';
import { created, page, serve } from '@/test/runs-page';

// After the navigation mock, so the page gets the recording router.
const { RunsPage } = await import('./runs-page');

afterEach(cleanup);
beforeEach(() => navigation.reset('/runs/'));

test('totals that do not load say why, and the list makes no claim before it arrives', async () => {
  navigation.reset('/runs/');
  fakeFetch((url) =>
    url.startsWith('/api/runs/stats')
      ? Response.json({ detail: 'the database is locked' }, { status: 500 })
      : undefined,
  );
  await render(<RunsPage />);
  await settle();

  expect(alerts()).toEqual(['Could not load the run totals: the database is locked']);
  const text = document.body.textContent ?? '';
  // Nothing is drawn for totals that never came, and no count before the runs arrive.
  expect(text).not.toContain('Score distribution');
  expect(text).not.toContain('Error types');
  expect(text).not.toContain('0 runs');
});

test('a list that does not load says why once: in the table at first, in a notice once it has loaded', async () => {
  jest.useFakeTimers();
  navigation.reset('/runs/');
  let down = true;
  fakeFetch((url) => {
    if (!url.startsWith('/api/runs?')) return undefined;
    return down ? Response.json({ detail: 'the database is locked' }, { status: 500 }) : page([], 0);
  });
  await render(<RunsPage />);
  await settle();
  // The table's one line, announced as an error: what is missing, then the reason.
  expect(alerts()).toEqual(['Could not load runsthe database is locked']);

  down = false;
  await act(async () => jest.advanceTimersByTime(2500));
  await settle();
  expect(alerts()).toEqual([]);

  // A list that loaded empty is still empty: only the notice above it says the refresh failed.
  down = true;
  await act(async () => jest.advanceTimersByTime(2500));
  await settle();
  expect(alerts()).toEqual([
    'Could not refresh the runs, so the page shows what loaded last: the database is locked',
  ]);
  expect(document.querySelector('tbody')?.textContent).toStartWith('No runs yet');
});

test('the status filter calls a run that stopped on an error errored, and asks the API for its own word', async () => {
  navigation.reset('/runs/');
  serve();
  await render(<RunsPage />);
  await settle();

  expect(button('failed')).toBeUndefined();
  await click(button('Errored'));
  expect(navigation.router.replace.mock.calls).toEqual([['/runs/?status=failed', { scroll: false }]]);
});

test('every run is reachable: the pager fetches the next page, and a new filter starts at the first', async () => {
  // The list asks again every 2.5 s. The clock is held, so the requests are the ones this test
  // causes, however slow the machine is.
  jest.useFakeTimers();
  navigation.reset('/runs/');
  const newest = Array.from({ length: 25 }, (_, index) => created(`r${index}`, `new${index}`));
  const requested: string[] = [];
  fakeFetch((url) => {
    if (!url.startsWith('/api/runs?')) return undefined;
    requested.push(url);
    return url.includes('offset=25') ? page([created('r25', 'oldest')], 26) : page(newest, 26);
  });
  const { rerender } = await render(<RunsPage />);
  await settle();
  expect(rowText('oldest')).toBeUndefined();

  await click(document.querySelector('button[aria-label="Page 2"]'));
  expect(rowText('oldest')).toContain('oldest');
  expect(rowText('new0')).toBeUndefined();

  navigation.search = new URLSearchParams('status=failed');
  await rerender(<RunsPage />);
  await settle();

  expect(requested).toEqual([
    '/api/runs?offset=0&limit=25',
    '/api/runs?offset=25&limit=25',
    '/api/runs?status=failed&offset=0&limit=25',
  ]);
});

test('on a phone the top bar keeps New run alone, and the period and the comparison lead the page', async () => {
  navigation.reset('/runs/');
  const bar = () => document.querySelector('header');
  const period = () => document.querySelector('[aria-label="Time range"]');
  serve();
  await render(<RunsPage />);
  await settle();
  expect(bar()?.contains(period())).toBe(true);
  expect(bar()?.contains(button('Compare evals') ?? null)).toBe(true);

  cleanup();
  phone();
  serve();
  await render(<RunsPage />);
  await settle();
  // Both are still there, in the page: only their place changed.
  expect(period()).not.toBeNull();
  expect(bar()?.contains(period())).toBe(false);
  expect(button('Compare evals')).toBeDefined();
  expect(bar()?.contains(button('Compare evals') ?? null)).toBe(false);
  expect(bar()?.contains(button('New run') ?? null)).toBe(true);
});

test('a run draws its score in the color of its verdict: red when it failed, whatever it scored', async () => {
  navigation.reset('/runs/');
  const done = { status: 'completed', has_verdict: true, duration_ms: 900 } as const;
  const runs = [
    { ...created('r1', 'most_cases'), ...done, score: 0.6, passed: false },
    { ...created('r2', 'all_cases'), ...done, score: 1, passed: true },
  ];
  fakeFetch((url) => (url.startsWith('/api/runs?') ? page(runs, 2) : undefined));
  await render(<RunsPage />);
  await settle();

  const bar = (environment: string) =>
    row(environment)
      ?.querySelector('[aria-hidden] > div')
      ?.className.split(' ')
      .find((name) => name.startsWith('bg-'));
  // 0.60 is in the middle band, but the run failed: its bar is red, as its badge is.
  expect(rowText('most_cases')).toContain('fail0.60');
  expect(bar('most_cases')).toBe('bg-verdict-fail-solid');
  expect(bar('all_cases')).toBe('bg-verdict-pass-solid');
});

test('a poll that leaves the page shown past the last one moves back to the last page', async () => {
  jest.useFakeTimers();
  navigation.reset('/runs/', 'status=running');
  const running = Array.from({ length: 26 }, (_, index) => created(`r${index}`, `env${index}`));
  const requested: string[] = [];
  fakeFetch((url) => {
    if (!url.startsWith('/api/runs?')) return undefined;
    requested.push(url);
    const offset = Number(new URL(url, 'http://localhost').searchParams.get('offset'));
    return page(running.slice(offset, offset + 25), running.length);
  });
  await render(<RunsPage />);
  await settle();
  await click(document.querySelector('button[aria-label="Page 2"]'));
  expect(rowText('env25')).toContain('env25');

  // One run finishes, so the next poll of page 2 finds it empty, with one page left.
  running.pop();
  await act(async () => jest.advanceTimersByTime(2500));
  await settle();

  expect(requested.slice(-2)).toEqual([
    '/api/runs?status=running&offset=25&limit=25',
    '/api/runs?status=running&offset=0&limit=25',
  ]);
  expect(bodyRows()).toHaveLength(25);
  expect(rowText('env0')).toContain('env0');
});
