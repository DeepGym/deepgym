import { afterEach, beforeEach, expect, jest, test } from 'bun:test';
import { act, type ReactNode } from 'react';
import type { EpisodeDetail, EpisodePage, EpisodeSummary } from '@/lib/types';
import { button, cleanup, click, fakeFetch, phone, render, settle } from '@/test/dom';
import { navigation } from '@/test/navigation';

// After the navigation mock, so the page reads ?id=, ?environment= and ?verdict= from it.
const { EpisodesPage } = await import('./episodes-page');

const options = () => [...document.querySelectorAll('[role="option"]')].map((option) => option.textContent);

afterEach(cleanup);
beforeEach(() => navigation.reset('/episodes/'));

const episode = (id: string, extra: Partial<EpisodeSummary> = {}): EpisodeSummary => ({
  id,
  environment: `env-${id}`,
  steps: 2,
  total_reward: 0,
  score: 1,
  passed: true,
  has_verdict: true,
  error_type: null,
  created_at: '2026-10-23T10:00:00Z',
  ...extra,
});

/** The provider failed before the verifier judged it: no score, no pass. */
const crashed = episode('crashed', {
  score: null,
  passed: null,
  has_verdict: false,
  error_type: 'provider_error',
});
/** Judged and failed: a real 0. */
const zero = episode('zero', { score: 0, passed: false });

const page = (episodes: EpisodeSummary[], total: number, environments = ['env-a', 'env-b']) =>
  Response.json({ episodes, total, environments } satisfies EpisodePage);

const row = (text: string) =>
  [...document.querySelectorAll('[role="row"]')].find((item) => item.textContent?.includes(text));

const rowText = (text: string) => row(text)?.textContent;

/** A stored episode with nothing to replay: enough for the page around the replay. */
const stored = (summary: EpisodeSummary): EpisodeDetail => ({
  ...summary,
  frames: [],
  result: null,
  trace: null,
});

/** The list for every request but the one for `open`, which gets that episode. Notes each URL asked for. */
function serve(open: EpisodeSummary, list: () => Response, requested: string[] = []) {
  fakeFetch((url) => {
    requested.push(url);
    return url === `/api/episodes/${open.id}` ? Response.json(stored(open)) : list();
  });
  return requested;
}

const heading = () => document.querySelector('h1')?.textContent;

/**
 * The browser's history after the page's navigations so far, newest entry last: a push adds an
 * entry and a replace rewrites the newest. Back leads to the entry before the last.
 */
function history(start: string): string[] {
  const { push, replace } = navigation.router;
  const written = [
    ...push.mock.calls.map(([href], call) => ({ href, adds: true, at: push.mock.invocationCallOrder[call] })),
    ...replace.mock.calls.map(([href], call) => ({
      href,
      adds: false,
      at: replace.mock.invocationCallOrder[call],
    })),
  ].toSorted((a, b) => a.at - b.at);
  const entries = [start];
  for (const { href, adds } of written) {
    if (adds) entries.push(href);
    else entries[entries.length - 1] = href;
  }
  return entries;
}

/** Put `search` in the address and render the page again, as the router does after a navigation. */
async function arrive(rerender: (page: ReactNode) => Promise<void>, search = '') {
  navigation.search = new URLSearchParams(search);
  await rerender(<EpisodesPage />);
  await settle();
}

test('a desktop opens on the newest episode: it goes into the URL and its row is marked', async () => {
  const requested = serve(zero, () => page([zero, crashed], 2));
  await render(<EpisodesPage />);
  await settle();

  expect(navigation.router.replace.mock.calls).toEqual([['/episodes/?id=zero', { scroll: false }]]);
  expect(requested).toContain('/api/episodes/zero');
  expect(heading()).toBe('env-zero');
  const marked = [...document.querySelectorAll('tbody tr[data-current]')].map((row) => row.textContent);
  expect(marked).toEqual([rowText('env-zero')]);
});

test('the first episode recorded while the empty page is open opens by itself', async () => {
  jest.useFakeTimers();
  const recorded: EpisodeSummary[] = [];
  serve(zero, () => page(recorded, recorded.length));
  await render(<EpisodesPage />);
  await settle();
  expect(document.body.textContent).toContain('No episodes recorded yet');
  expect(navigation.router.replace).not.toHaveBeenCalled();

  recorded.push(zero);
  await act(async () => jest.advanceTimersByTime(10_000));
  await settle();

  expect(navigation.router.replace.mock.calls).toEqual([['/episodes/?id=zero', { scroll: false }]]);
  expect(heading()).toBe('env-zero');
});

test('the list stays a list on a phone, with a filter, and after the way back from an episode', async () => {
  const requested = serve(zero, () => page([zero], 1));

  phone();
  await render(<EpisodesPage />);
  await settle();
  expect(heading()).toBe('Episodes');
  cleanup();

  navigation.reset('/episodes/', 'environment=env-zero');
  serve(zero, () => page([zero], 1), requested);
  await render(<EpisodesPage />);
  await settle();
  expect(heading()).toBe('Episodes');
  cleanup();

  // The URL named an episode, then the crumb led back: the same page, now without one.
  navigation.reset('/episodes/', 'id=zero');
  serve(zero, () => page([zero], 1));
  const { rerender } = await render(<EpisodesPage />);
  await settle();
  expect(heading()).toBe('env-zero');
  await arrive(rerender);
  expect(heading()).toBe('Episodes');

  expect(navigation.router.replace).not.toHaveBeenCalled();
  expect(requested).not.toContain('/api/episodes/zero');
});

test('Back from an episode leads to the list it was opened from, filter and all', async () => {
  navigation.reset('/episodes/', 'verdict=failed');
  serve(zero, () => page([zero], 1));
  const { rerender } = await render(<EpisodesPage />);
  await settle();

  await click(row('env-zero'));
  // Opening it added an entry after the list's, so the list is where Back leads.
  expect(history('/episodes/?verdict=failed')).toEqual([
    '/episodes/?verdict=failed',
    '/episodes/?verdict=failed&id=zero',
  ]);
  expect(navigation.router.push.mock.calls).toEqual([
    ['/episodes/?verdict=failed&id=zero', { scroll: false }],
  ]);

  // The episode's entry, then Back: the list again, and nothing opens over it by itself.
  await arrive(rerender, 'verdict=failed&id=zero');
  expect(heading()).toBe('env-zero');
  await arrive(rerender, 'verdict=failed');
  expect(heading()).toBe('Episodes');
  expect(navigation.router.replace).not.toHaveBeenCalled();
});

test('Back leads to the list on a phone too', async () => {
  phone();
  serve(zero, () => page([zero, crashed], 2));
  await render(<EpisodesPage />);
  await settle();

  await click(row('env-zero'));
  expect(history('/episodes/')).toEqual(['/episodes/', '/episodes/?id=zero']);
});

test('Back from an episode picked in the list does not lead to the one the page opened by itself', async () => {
  serve(zero, () => page([zero, crashed], 2));
  const { rerender } = await render(<EpisodesPage />);
  await settle();
  // The page put the newest episode in its own entry: no entry was added for it.
  expect(history('/episodes/')).toEqual(['/episodes/?id=zero']);

  // The crumb leads to the list, and an episode picked there gets an entry after the list's.
  await arrive(rerender, 'id=zero');
  await click(document.querySelector('nav[aria-label="Breadcrumb"] a'));
  await arrive(rerender);
  await click(row('env-crashed'));
  expect(history('/episodes/')).toEqual(['/episodes/?id=zero', '/episodes/', '/episodes/?id=crashed']);
});

test('an episode without a verdict is listed as no verdict with its error, not as a failed 0', async () => {
  // A phone opens on the list, so the list is all this page asks the server for.
  phone();
  fakeFetch(() => page([crashed, zero], 2));
  await render(<EpisodesPage />);
  await settle();

  expect(rowText('env-crashed')).toContain('no verdictprovider_error');
  expect(rowText('env-crashed')).not.toContain('fail');
  expect(rowText('env-zero')).toContain('0.00fail');
});

test('the list says what a row keeps beside a reason, for a narrow table and for a wide one', async () => {
  phone();
  fakeFetch(() => page([crashed], 1));
  await render(<EpisodesPage />);
  await settle();

  // A test has no layout: this reads the classes that have to agree. Each cap on the badge and its
  // reason holds for one range of table widths, and the cell names the row's rest for that range.
  const reason = document.querySelector('[title="provider_error"]');
  const range = (mark: string) => (name: string) => (name.includes(mark) ? [name.split(mark)[0]] : []);
  const caps = [...(reason?.parentElement?.classList ?? [])].flatMap(range(':max-w-'));
  expect(caps).toHaveLength(2);
  expect([...(reason?.closest('td')?.classList ?? [])].flatMap(range(':[--verdict-rest:'))).toEqual(caps);
});

test('replaying an episode without a verdict shows its error and result output, not a failed 0', async () => {
  navigation.reset('/episodes/', 'id=crashed');
  const detail: EpisodeDetail = {
    ...crashed,
    frames: [
      {
        index: 0,
        content: '',
        done: true,
        metadata: null,
        action: null,
        reward: null,
        has_screenshot: false,
      },
    ],
    result: {
      score: 0,
      passed: false,
      output: 'provider unreachable',
      stderr: '',
      exit_code: 1,
      execution_time_ms: 0,
      sandbox_id: 'error',
      reward_components: null,
      error_type: 'provider_error',
      has_verdict: false,
      cases: null,
    },
    trace: null,
  };
  fakeFetch((url) => (url === '/api/episodes/crashed' ? Response.json(detail) : page([crashed], 1)));
  await render(<EpisodesPage />);
  await settle();

  const card = [...document.querySelectorAll('section')].find((section) =>
    section.textContent?.startsWith('Final score'),
  );
  expect(card?.textContent).toBe('Final score-no verdictprovider_errorprovider unreachable');
});

test('an open episode is named in the top bar, and its first crumb leads back to the list with the filters', async () => {
  navigation.reset('/episodes/', 'environment=env-zero&id=zero');
  serve(zero, () => page([zero], 1));
  await render(<EpisodesPage />);
  await settle();

  const crumbs = [...document.querySelectorAll('nav[aria-label="Breadcrumb"] li:not([role="presentation"])')];
  expect(crumbs.map((crumb) => crumb.textContent)).toEqual(['Episodes', 'env-zero']);
  expect(document.querySelector('header .font-mono')?.textContent).toBe('zero');
  expect(document.querySelector('header p')?.textContent).toStartWith('2 steps, recorded ');

  await click(document.querySelector('nav[aria-label="Breadcrumb"] a'));
  expect(navigation.router.push.mock.calls).toEqual([['/episodes/?environment=env-zero']]);
});

test('every episode is reachable: the pager fetches the next page from the server', async () => {
  phone();
  const newest = Array.from({ length: 25 }, (_, index) => episode(`new${index}`));
  const requested: string[] = [];
  fakeFetch((url) => {
    requested.push(url);
    return url.includes('offset=25') ? page([episode('oldest')], 26) : page(newest, 26);
  });
  await render(<EpisodesPage />);
  await settle();
  expect(rowText('env-oldest')).toBeUndefined();

  const next = document.querySelector<HTMLButtonElement>('button[aria-label="Page 2"]');
  if (!next) throw new Error('no pager');
  await act(async () => next.click());
  await settle();

  expect(requested).toEqual(['/api/episodes?offset=0&limit=25', '/api/episodes?offset=25&limit=25']);
  expect(rowText('env-oldest')).toContain('env-oldest');
  expect(rowText('env-new0')).toBeUndefined();
});

test('a poll that leaves the page shown past the last one moves back to the last page', async () => {
  phone();
  jest.useFakeTimers();
  const recorded = Array.from({ length: 26 }, (_, index) => episode(`e${index}`));
  const requested: string[] = [];
  fakeFetch((url) => {
    requested.push(url);
    const offset = Number(new URL(url, 'http://localhost').searchParams.get('offset'));
    return page(recorded.slice(offset, offset + 25), recorded.length);
  });
  await render(<EpisodesPage />);
  await settle();
  const next = document.querySelector<HTMLButtonElement>('button[aria-label="Page 2"]');
  if (!next) throw new Error('no pager');
  await act(async () => next.click());
  await settle();
  expect(rowText('env-e25')).toContain('env-e25');

  // One episode is deleted, so the next poll of page 2 finds it empty, with one page left.
  recorded.pop();
  await act(async () => jest.advanceTimersByTime(10_000));
  await settle();

  expect(requested.slice(-2)).toEqual([
    '/api/episodes?offset=25&limit=25',
    '/api/episodes?offset=0&limit=25',
  ]);
  expect(document.querySelectorAll('[role="row"]')).toHaveLength(26);
  expect(rowText('env-e0')).toContain('env-e0');
});

test('filters by environment and verdict go to the server, and an empty match says so', async () => {
  navigation.reset('/episodes/', 'environment=env-a&verdict=no_verdict');
  const requested: string[] = [];
  fakeFetch((url) => {
    requested.push(url);
    return page([], 0);
  });
  await render(<EpisodesPage />);
  await settle();

  expect(requested).toEqual(['/api/episodes?environment=env-a&verdict=no_verdict&offset=0&limit=25']);
  expect(document.body.textContent).toContain('No episodes match');
  expect(document.body.textContent).not.toContain('No episodes recorded yet');
});

test('the filters offer every recorded environment and every verdict', async () => {
  phone();
  fakeFetch(() => page([zero], 1));
  await render(<EpisodesPage />);
  await settle();

  await click(button('All environments'));
  expect(options()).toEqual(['All environments', 'env-a', 'env-b']);
  await click(
    [...document.querySelectorAll('[role="option"]')].find((option) => option.textContent === 'env-b'),
  );
  expect(navigation.router.replace.mock.calls.at(-1)).toEqual([
    '/episodes/?environment=env-b',
    { scroll: false },
  ]);

  await click(button('All verdicts'));
  expect(options()).toEqual(['All verdicts', 'passed', 'failed', 'no verdict', 'unscored']);
});
