import { afterEach, beforeEach, expect, jest, test } from 'bun:test';
import { act } from 'react';
import { cleanup, isNameLine, render, settle } from '@/test/dom';
import { EPISODES, JOB, run, serve } from '@/test/job-detail';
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
  // A card too narrow for the runs' own cell lists the same chips under the environment's name.
  expect(links('th[scope="row"]')).toEqual(traces);
});

test('a narrow results grid drops the runs column and the mean, never pass@1', async () => {
  navigation.reset('/jobs/detail/', 'id=j1&tab=overview');
  serve();
  await render(<JobDetailPage />);
  await settle();

  const narrow = (hidden: boolean) =>
    [...document.querySelectorAll('thead th')]
      .filter((head) => head.className.split(' ').includes('@max-[40rem]:hidden') === hidden)
      .map((head) => head.textContent);
  expect(narrow(true)).toEqual(['Runs', 'Mean']);
  expect(narrow(false)).toEqual(['Environment', 'pass@1']);
  // The chips under the name show only there: in a card with the room, they have a cell of their own.
  const under = document.querySelector('tbody th[scope="row"] > span:last-child');
  expect(under?.className.split(' ')).toEqual(expect.arrayContaining(['hidden', '@max-[40rem]:flex']));
  // The name above them wraps whole there, as every name in a table does.
  const name = document.querySelector('tbody th[scope="row"] > [title]')?.getAttribute('title') ?? '';
  expect(isNameLine(name)).toBe(true);
  // Every body cell of a dropped column is dropped with its header.
  const row = [...document.querySelectorAll('tbody tr:first-child > *')].map((cell) =>
    cell.className.split(' ').includes('@max-[40rem]:hidden'),
  );
  expect(row).toEqual([false, true, false, true]);
});

test('a row lists the runs the API sends, queued and running too, with no gap or number for one it leaves out', async () => {
  navigation.reset('/jobs/detail/', 'id=j1&tab=overview');
  // The API leaves out two_sum's first run, which has no verdict, and sends its second, graded.
  const second = run('two_sum', 1, { score: 0, passed: false });
  const episodes = EPISODES.filter((episode) => episode.trace_id !== 'two_sum-0');
  serve({
    ...JOB,
    episodes: episodes.map((episode) => (episode.trace_id === 'two_sum-1' ? second : episode)),
  });
  await render(<JobDetailPage />);
  await settle();

  // No column stands for a repeat, so no header numbers the runs a row lacks.
  expect([...document.querySelectorAll('thead th')].map((head) => head.textContent)).toEqual([
    'Environment',
    'Runs',
    'pass@1',
    'Mean',
  ]);
  const rows = [...document.querySelectorAll('tbody tr')];
  // Every cell holds something: chips, a figure or a dash. Compared as text, since a failing
  // match on page elements hangs the run.
  const texts = rows.flatMap((row) => [...row.children].map((cell) => cell.textContent));
  expect(texts.filter((text) => !text)).toEqual([]);
  // Each row's chips, in the order the API sent its runs: two_sum's one run, and fizzbuzz's
  // running run beside its queued one, which has no trace yet.
  const chips = rows.map((row) =>
    [...row.children[1].querySelectorAll(':scope > span > *')].map((chip) => chip.textContent),
  );
  expect(chips).toEqual([['pass1.00', 'partial0.40'], ['fail0.00'], ['running', 'queued']]);
});

test('the coverage title counts the environments its squares show, never one the API left out', async () => {
  navigation.reset('/jobs/detail/', 'id=j1&tab=overview');
  // two_sum ran with no verdict, so the API leaves it out of the job's stats.
  serve({
    ...JOB,
    environment_stats: JOB.environment_stats.filter((stats) => stats.environment !== 'two_sum'),
  });
  await render(<JobDetailPage />);
  await settle();

  expect(labels('[aria-label="Task coverage"]')).toHaveLength(2);
  expect(document.body.textContent).toContain('Task coverage, 2 environments');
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
