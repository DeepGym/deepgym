import { afterEach, beforeEach, expect, jest, test } from 'bun:test';
import { act } from 'react';
import {
  alert,
  bodyRows,
  breadcrumb,
  buttonStartingWith as button,
  cleanup,
  click,
  fakeFetch,
  render,
  settle,
  type,
} from '@/test/dom';
import { EPISODES, JOB, run, serve } from '@/test/job-detail';
import { follow } from '@/test/job-traces';
import { address, navigation } from '@/test/navigation';

// After the navigation mock, so the page gets the recording router.
const { JobDetailPage } = await import('./job-detail-page');

afterEach(cleanup);
beforeEach(() => navigation.reset('/jobs/detail/', 'id=j1'));

test('the headline counts graded runs only and keeps the ones without a verdict apart', async () => {
  serve();
  await render(<JobDetailPage />);
  await settle();

  const text = document.body.textContent ?? '';
  // The server sent no reasons and no partial count: both are read from the episodes.
  expect(document.querySelector('[role="img"]')?.getAttribute('aria-label')).toBe(
    '1 passed, 1 partial, 2 no verdict (provider_error 1, sandbox_error 1), 2 not finished',
  );
  // What ran is a fact of the headline, not of the top bar, whose line of facts a narrow window cuts.
  expect(text).toContain('Modeldemo-model-aanthropic-completion, k=2 on localVerdicts');
  expect(document.querySelector('header')?.textContent).not.toContain('demo-model-a');
  // While runs are left, how many are done follows the strip. Only the counts that are not zero
  // are named: none of its runs was cancelled.
  expect(text).toContain('Verdicts2 graded, 2 no verdict4/6 runs finished, 1 running, 1 queuedpass@1');
  expect(text).not.toContain('0 cancelled');
  expect(text).toContain('pass@150%1 of 2 gradedMean score');
  expect(text).toContain('Mean score0.70over 2 graded');
  // The tabs sit in the page's top bar, and the open one names the panel it shows.
  // This job recorded no tokens and no cost, so it has no Usage tab.
  expect([...document.querySelectorAll('header [role="tab"]')].map((tab) => tab.textContent)).toEqual([
    'Traces6',
    'Overview',
  ]);
  const open = document.querySelector('[role="tab"][aria-selected="true"]');
  expect(open?.textContent).toBe('Traces6');
  const panel = document.querySelector('[role="tabpanel"]');
  expect(panel?.id).toBe(open?.getAttribute('aria-controls') ?? 'no panel');
  expect(panel?.getAttribute('aria-label')).toBe('Traces');
  // The trail ends in the job's name; its id follows in the bar.
  expect(breadcrumb()?.textContent).toBe('Jobs/nightly');
  expect(document.querySelector('header')?.textContent).toContain('Jobs/nightlyj1');
});

test('a cancelled run is not a finished one, in the headline as in the strip', async () => {
  const cancelled = { status: 'cancelled', score: null, passed: null, has_verdict: null } as const;
  serve({
    ...JOB,
    status: 'cancelled',
    cancelled_at: '2026-10-13T10:01:00Z',
    running: 0,
    queued: 0,
    cancelled: 2,
    episodes: [
      ...EPISODES.filter((episode) => episode.environment !== 'fizzbuzz'),
      run('fizzbuzz', 0, cancelled),
      run('fizzbuzz', 1, cancelled),
    ],
  });
  await render(<JobDetailPage />);
  await settle();

  // Four of the six finished. The two cancelled ones are named, and are not among the finished.
  expect(document.body.textContent).toContain('4/6 runs finished, 2 cancelled');
  expect(document.querySelector('[role="img"]')?.getAttribute('aria-label')).toBe(
    '1 passed, 1 partial, 2 no verdict (provider_error 1, sandbox_error 1), 2 not finished',
  );
  // They are under the filter of the same name, each with its own status.
  expect(button('Not finished')?.textContent).toBe('Not finished2');
});

test('a tab is kept in the address, and the address chooses the panel', async () => {
  serve();
  const { rerender } = await render(<JobDetailPage />);
  await settle();
  await click(button('Overview'));
  expect(navigation.router.replace.mock.calls).toEqual([
    ['/jobs/detail/?id=j1&tab=overview', { scroll: false }],
  ]);

  navigation.search = new URLSearchParams('id=j1&tab=overview');
  await rerender(<JobDetailPage />);
  await settle();
  expect(document.querySelector('[role="tab"][aria-selected="true"]')?.textContent).toBe('Overview');
  expect(document.querySelector('[role="tabpanel"]')?.getAttribute('aria-label')).toBe('Overview');
  // The first tab is the page's own address, with no parameter.
  await click(button('Traces'));
  expect(navigation.router.replace.mock.calls.at(-1)).toEqual(['/jobs/detail/?id=j1', { scroll: false }]);
});

test('a job with a deadline per run says so beside its model', async () => {
  serve({ ...JOB, max_seconds: 600 });
  await render(<JobDetailPage />);
  await settle();
  expect(document.body.textContent).toContain('anthropic-completion, k=2 on local, 600s deadline per run');
});

const rows = () => bodyRows().map((row) => row.textContent);

/** Click a filter, then give the page the address it asked for, as the router would. */
async function choose(page: Awaited<ReturnType<typeof render>>, target: Element | undefined) {
  await click(target);
  await follow(page);
}

test('the traces list filters by verdict, searches, and opens a trace', async () => {
  jest.useFakeTimers();
  navigation.reset('/jobs/detail/', 'id=j1&tab=traces&view=list');
  serve();
  const page = await render(<JobDetailPage />);
  await settle();

  expect(rows()).toHaveLength(6);
  await choose(page, button('No verdict'));
  // The filter is kept in the address, next to the tab and the view.
  expect(address()).toBe('/jobs/detail/?id=j1&tab=traces&view=list&status=no-verdict');
  expect(rows()).toHaveLength(2);
  expect(rows()[0]).toContain('provider_error: 529 overloaded');
  // The one run that did not pass earned part of the score: it is under Partial, and Failed is empty.
  await choose(page, button('Partial'));
  expect(rows()).toHaveLength(1);
  expect(rows()[0]).toContain('partial');
  await choose(page, button('Failed'));
  expect(document.body.textContent).toContain('No runs match');
  await choose(page, button('All'));
  expect(address()).toBe('/jobs/detail/?id=j1&tab=traces&view=list');
  expect(rows()).toHaveLength(6);

  await type(document.querySelector('input[aria-label="Search traces"]'), 'sandbox');
  await settle();
  // The list follows each key; the address takes the text once the typing rests.
  expect(rows()).toHaveLength(1);
  expect(address()).toBe('/jobs/detail/?id=j1&tab=traces&view=list');
  await act(async () => jest.advanceTimersByTime(300));
  expect(address()).toBe('/jobs/detail/?id=j1&tab=traces&view=list&q=sandbox');

  await click(bodyRows()[0]);
  expect(navigation.router.push.mock.calls).toEqual([['/traces/detail/?id=two_sum-1']]);
});

test('an unknown job says why it did not load, with the way back in the breadcrumb', async () => {
  navigation.reset('/jobs/detail/', 'id=x');
  serve();
  await render(<JobDetailPage />);
  await settle();

  expect(alert()?.textContent).toContain('Could not load job x');
  expect(alert()?.textContent).toContain('Job x not found');
  expect(breadcrumb()?.querySelector('a')?.getAttribute('href')).toMatch(/^\/jobs\/?$/);
});

test('without a job id the page says to open one from the list', async () => {
  navigation.reset('/jobs/detail/');
  const held = fakeFetch();
  await render(<JobDetailPage />);
  await settle();

  // One line: what is missing, then the way to it.
  expect(document.body.textContent).toContain('No job selectedOpen one from Jobs.');
  const way = [...document.querySelectorAll('a')].find((link) => !link.closest('nav'));
  expect(way?.textContent).toBe('Jobs');
  expect(way?.getAttribute('href')).toMatch(/^\/jobs\/?$/);
  expect(held).toEqual([]);
});

test('a job shows that it is loading, and a refresh that fails keeps it on screen and says why', async () => {
  jest.useFakeTimers();
  let down = false;
  const held = fakeFetch((url) => {
    if (url !== '/api/jobs/j1') return undefined;
    return down ? Response.json({ detail: 'the server is restarting' }, { status: 503 }) : undefined;
  });
  await render(<JobDetailPage />);
  await settle();
  expect(document.querySelector('[role="status"]')?.getAttribute('aria-label')).toBe('Loading job j1');
  // The way back is there while the job loads.
  expect(breadcrumb()?.textContent).toBe('Jobs/Job');

  await held[0].reply(Response.json(JOB));
  expect(document.body.textContent).toContain('2 graded, 2 no verdict');
  expect(alert()).toBeNull();

  // The job is still running, so the page polls; the next poll fails.
  down = true;
  await act(async () => jest.advanceTimersByTime(2000));
  await settle();
  expect(alert()?.textContent).toContain('Could not refresh this job');
  expect(alert()?.textContent).toContain('the server is restarting');
  expect(document.body.textContent).toContain('2 graded, 2 no verdict');
  expect(document.querySelectorAll('ul[aria-label="Runs"] > li')).toHaveLength(6);
});
