import { afterEach, beforeEach, expect, jest, test } from 'bun:test';
import { act } from 'react';
import type { EpisodeDetail } from '@/lib/types';
import { button, cleanup, click, fakeFetch, isNameLine, phone, render, rowText, settle } from '@/test/dom';
import { crashed, EpisodesPage, episode, page, zero } from '@/test/episodes-page';
import { navigation } from '@/test/navigation';

// Which episode opens and where Back leads are in episodes-navigation.test.tsx.

const options = () => [...document.querySelectorAll('[role="option"]')].map((option) => option.textContent);

afterEach(cleanup);
beforeEach(() => navigation.reset('/episodes/'));

test('an episode without a verdict is listed as no verdict with its error, not as a failed 0', async () => {
  // A phone opens on the list, so the list is all this page asks the server for.
  phone();
  fakeFetch(() => page([crashed, zero], 2));
  await render(<EpisodesPage />);
  await settle();

  expect(rowText('env-crashed')).toContain('no verdictprovider_error');
  expect(rowText('env-crashed')).not.toContain('fail');
  expect(rowText('env-zero')).toContain('0.00fail');
  // On a phone a name wraps whole, as every name in a table does.
  expect(isNameLine('env-crashed')).toBe(true);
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

test('the filters offer every recorded environment and both verdicts', async () => {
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
  // The list holds only judged episodes, so a pass or a fail is all there is to pick.
  expect(options()).toEqual(['All verdicts', 'passed', 'failed']);
});
