import { afterEach, beforeEach, expect, jest, test } from 'bun:test';
import { act } from 'react';
import { cleanup, isNameLine, render, settle } from '@/test/dom';
import { EPISODES, JOB, serve } from '@/test/job-detail';
import { navigation } from '@/test/navigation';

// After the navigation mock, so the page gets the recording router.
const { JobDetailPage } = await import('./job-detail-page');

afterEach(cleanup);
beforeEach(() => navigation.reset('/jobs/detail/', 'id=j1'));

const labels = (selector: string) =>
  [...document.querySelectorAll(`${selector} li`)].map((item) => item.getAttribute('aria-label'));

test('the overview marks coverage per environment and charts the scores of graded runs only', async () => {
  navigation.reset('/jobs/detail/', 'id=j1&tab=overview');
  serve();
  await render(<JobDetailPage />);
  await settle();

  // The headline stays above every tab.
  expect(document.body.textContent).toContain('demo-model-aanthropic-completion, k=2 on local');
  expect(labels('[aria-label="Task coverage"]')).toEqual([
    'sorting: graded, pass@1 50%',
    'two_sum: no verdict, pass@1 -',
    'fizzbuzz: not run, pass@1 -',
  ]);
  // No verdict is the gray hatch, not run is the bare fill, and no mark of coverage takes a
  // verdict color.
  const marks = [...document.querySelectorAll('[aria-label="Task coverage"] li')].map((mark) =>
    mark.className.split(' ').filter((name) => name.startsWith('bg-')),
  );
  expect(marks[1]).toEqual(['bg-hatch']);
  expect(marks[2]).toEqual(['bg-background-tertiary-default']);
  expect(marks.flat().filter((name) => name.startsWith('bg-verdict'))).toEqual([]);
  // Each mark is a square, not a dot.
  expect(document.querySelector('[aria-label="Task coverage"] li')?.className).not.toContain('rounded-full');
  // The scores are charted as on the Runs page. Which runs each bar counts is tested with the bins.
  expect(document.body.textContent).toContain('Score distribution');
  expect(document.body.textContent).not.toContain('No graded runs yet');
  // The headline moved above the tabs, so the overview holds no second copy of it.
  expect(document.body.textContent).toContain('over 2 graded');
  expect(document.body.textContent).not.toContain('Average reward');

  // A job with nothing graded has no score to chart, and says so in place of ten empty bars.
  cleanup();
  navigation.reset('/jobs/detail/', 'id=j1&tab=overview');
  serve({
    ...JOB,
    environments: ['two_sum', 'fizzbuzz'],
    episode_count: 4,
    finished: 2,
    judged: 0,
    passed: 0,
    mean_score: null,
    pass_at_1: null,
    episodes: EPISODES.filter((episode) => episode.environment !== 'sorting'),
    environment_stats: JOB.environment_stats.filter((stats) => stats.environment !== 'sorting'),
  });
  await render(<JobDetailPage />);
  await settle();
  expect(document.body.textContent).toContain('Score distributionNo graded runs yet');
});

test('each result chip links to its trace in the inspector', async () => {
  navigation.reset('/jobs/detail/', 'id=j1&tab=overview');
  serve();
  await render(<JobDetailPage />);
  await settle();

  const links = (cell: string) =>
    [...document.querySelectorAll(`${cell} a[aria-label^="Trace of"]`)].map((link) =>
      link.getAttribute('href'),
    );
  const traces = [
    '/traces/detail?id=sorting-0',
    '/traces/detail?id=sorting-1',
    '/traces/detail?id=two_sum-0',
    '/traces/detail?id=two_sum-1',
    '/traces/detail?id=fizzbuzz-0',
  ];
  expect(links('td')).toEqual(traces);
  // A card too narrow for a column per run lists the same chips under the environment's name.
  expect(links('th[scope="row"]')).toEqual(traces);
});

test('a narrow results grid drops the run columns and the mean, never pass@1 or the no verdict count', async () => {
  navigation.reset('/jobs/detail/', 'id=j1&tab=overview');
  serve();
  await render(<JobDetailPage />);
  await settle();

  const narrow = (hidden: boolean) =>
    [...document.querySelectorAll('thead th')]
      .filter((head) => head.className.split(' ').includes('@max-[40rem]:hidden') === hidden)
      .map((head) => head.textContent);
  expect(narrow(true)).toEqual(['#1', '#2', 'Mean']);
  expect(narrow(false)).toEqual(['Environment', 'pass@1', 'No verdict']);
  // The chips under the name show only there: in a card with the room, each run has its column.
  const under = document.querySelector('tbody th[scope="row"] > span:last-child');
  expect(under?.className.split(' ')).toEqual(expect.arrayContaining(['hidden', '@max-[40rem]:flex']));
  // The name above them wraps whole there, as every name in a table does.
  const name = document.querySelector('tbody th[scope="row"] > [title]')?.getAttribute('title') ?? '';
  expect(isNameLine(name)).toBe(true);
  // Every body cell of a dropped column is dropped with its header.
  const row = [...document.querySelectorAll('tbody tr:first-child > *')].map((cell) =>
    cell.className.split(' ').includes('@max-[40rem]:hidden'),
  );
  expect(row).toEqual([false, true, true, false, true, false]);
});

/** The preview card of a result chip, while it is open. */
const preview = () => document.querySelector('[popover]');

test('focusing a result chip previews the run: verdict, how it stopped, its time and error', async () => {
  jest.useFakeTimers();
  navigation.reset('/jobs/detail/', 'id=j1&tab=overview');
  serve();
  await render(<JobDetailPage />);
  await settle();

  const link = document.querySelector<HTMLElement>('a[href="/traces/detail?id=two_sum-0"]');
  await act(async () => link?.focus());
  // The card waits a moment, so moving along the grid does not flash one preview after another.
  expect(preview()).toBeNull();
  await act(async () => jest.advanceTimersByTime(600));
  const text = preview()?.textContent;
  expect(text).toContain('two_sum #1');
  expect(text).toContain('no verdict');
  expect(text).toContain('stopped: provider_error, 1.2s');
  expect(text).toContain('provider_error: 529 overloaded');
  // The link is named by where it goes, so a screen reader gets the chip as its description.
  expect(document.getElementById(link?.getAttribute('aria-describedby') ?? '')?.textContent).toBe(
    'no verdict',
  );

  await act(async () => link?.blur());
  expect(preview()).toBeNull();
});
