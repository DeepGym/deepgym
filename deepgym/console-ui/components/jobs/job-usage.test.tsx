import { afterEach, expect, test } from 'bun:test';
import type { JobDetail } from '@/lib/types';
import { cellTexts, cleanup, click, fakeFetch, render, settle } from '@/test/dom';
import { asSent, DESKTOP, MIXED, UNJUDGED } from '@/test/jobs';
import { navigation } from '@/test/navigation';

// After the navigation mock, so the page gets the recording router.
const { JobDetailPage } = await import('./job-detail-page');

afterEach(cleanup);

/** Open the usage tab of `job`, answered as the server would send it. */
async function open(job: JobDetail) {
  navigation.reset('/jobs/detail/', `id=${job.id}&tab=usage`);
  fakeFetch(() => Response.json(job));
  await render(<JobDetailPage />);
  await settle();
}

/** The cells of each body row of the table labelled `label`. */
const rows = (label: string) =>
  [...document.querySelectorAll(`[aria-label="${label}"] tbody [role="row"]`)].map(cellTexts);

/** The headline cards of the tab, as one line of text. */
const metrics = () => document.querySelector('[role="tabpanel"] .metric-strip')?.textContent;

test('the usage tab totals tokens by category and the cost, and says when they are a lower bound', async () => {
  await open(MIXED);

  // One finished run never reached the model, so it has no usage and the totals miss it.
  expect(document.querySelector('[role="status"]')?.textContent).toContain(
    'Some runs recorded no usage, so the tokens and the cost of this job are a lower bound.',
  );
  // 100 steps over 9 runs, in four cards: reasoning is part of output and is not added again, and
  // the cache tokens stand next to the input they are billed apart from.
  expect(metrics()).toBe(
    'Costat least $3.51All tokensat least 876.9K' +
      'Input tokens185Kplus 640K cache read, 27.9K cache writeOutput tokens24K9K of them reasoning',
  );
  expect(rows('Usage by environment')).toEqual([
    ['coin_change', '3/3', '62.9K', '8.2K', '217.6K', '9.3K', '298K', '$1.19'],
    ['two_sum', '3/3', '48.1K', '6.2K', '166.4K', '6.2K', 'at least 226.9K', 'at least $0.91'],
    ['merge_intervals', '3/3', '66.6K', '8.6K', '230.4K', '9.3K', '314.9K', '$1.26'],
    ['fizzbuzz', '1/3', '7.4K', '960', '25.6K', '3.1K', '37.1K', '$0.15'],
  ]);
});

test('a run with nothing recorded shows dashes that say so, never a zero', async () => {
  await open(MIXED);

  const byRun = rows('Usage by run');
  expect(byRun).toHaveLength(12);
  expect(byRun[0]).toEqual(['coin_change', '1', '9', '16.7K', '2.2K', '57.6K', '3.1K', '79.5K', '$0.32']);
  // The run the provider refused, the one still running and the one still queued. Each dash carries
  // its words, which a screen reader says in its place.
  for (const index of [5, 10, 11]) expect(byRun[index].slice(2)).toEqual(Array(7).fill('-not recorded'));
  const dashes = [...document.querySelectorAll('[aria-label="Usage by run"] [title="not recorded"]')];
  expect(dashes).toHaveLength(21);
  expect(dashes.every((dash) => dash.querySelector('[aria-hidden]')?.textContent === '-')).toBe(true);
  expect(document.body.textContent).not.toContain('$0.00');

  await click(document.querySelectorAll('[aria-label="Usage by run"] [role="row"]')[1]);
  expect(navigation.router.push.mock.calls).toEqual([[`/traces/detail/?id=${MIXED.episodes[0].trace_id}`]]);
});

test('sorting usage by a column keeps the runs with nothing recorded last, both ways', async () => {
  await open(MIXED);
  const cost = [...document.querySelectorAll('[aria-label="Usage by run"] [role="columnheader"]')].find(
    (head) => head.textContent === 'Cost',
  );
  /** The Cost cell of each run, top to bottom: nine recorded a cost, three recorded nothing. */
  const costs = () => rows('Usage by run').map((row) => row[8] ?? '');
  const dollars = () =>
    costs()
      .slice(0, 9)
      .map((text) => Number(text.replace('$', '')));
  const missing = Array(3).fill('-not recorded');

  await click(cost);
  expect(dollars()).toEqual(dollars().toSorted((a, b) => a - b));
  expect(costs().slice(9)).toEqual(missing);
  await click(cost);
  expect(dollars()).toEqual(dollars().toSorted((a, b) => b - a));
  expect(costs().slice(9)).toEqual(missing);
});

test('complete usage is shown as it is, with no lower bound', async () => {
  await open(DESKTOP);

  expect(document.body.textContent).not.toContain('lower bound');
  expect(document.body.textContent).not.toContain('at least');
  expect(metrics()).toBe(
    'Cost$5.17All tokens1.3M' +
      'Input tokens277.5Kplus 960K cache read, 18.6K cache writeOutput tokens36K13.5K of them reasoning',
  );
});

test('a job with no usage recorded has no Usage tab, and its address opens Traces', async () => {
  // As the server sends a job today: no tokens and no cost, for the job or for any of its runs.
  for (const job of [UNJUDGED, asSent(MIXED)]) {
    await open(job);

    const tabs = [...document.querySelectorAll('header [role="tab"]')].map((tab) => tab.textContent);
    expect(tabs).toEqual([`Traces${job.episode_count}`, 'Overview']);
    expect(document.querySelector('[role="tabpanel"]')?.getAttribute('aria-label')).toBe('Traces');
    expect(document.querySelector('[aria-label^="Usage by"]')).toBeNull();
    for (const wrong of ['$0.00', '0 tokens']) expect(document.body.textContent).not.toContain(wrong);
    cleanup();
  }
});

test('the Usage tab is offered once anything is recorded, even one run of the job', async () => {
  const sent = asSent(MIXED);
  const [first, ...rest] = sent.episodes;
  await open({ ...sent, episodes: [{ ...first, usage: MIXED.episodes[0].usage }, ...rest] });

  expect(document.querySelector('[role="tab"][aria-selected="true"]')?.textContent).toBe('Usage');
  // The job has no totals of its own, so there are no headline cards: only what the run recorded.
  expect(metrics()).toBeUndefined();
  expect(rows('Usage by run')[0].slice(0, 2)).toEqual(['coin_change', '1']);
});
