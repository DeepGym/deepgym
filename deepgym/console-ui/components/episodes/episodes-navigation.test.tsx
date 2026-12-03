import { afterEach, beforeEach, expect, jest, test } from 'bun:test';
import { act, type ReactNode } from 'react';
import type { EpisodeSummary } from '@/lib/types';
import { cleanup, click, phone, render, row, rowText, settle } from '@/test/dom';
import { crashed, EpisodesPage, heading, page, serve, zero } from '@/test/episodes-page';
import { navigation } from '@/test/navigation';

afterEach(cleanup);
beforeEach(() => navigation.reset('/episodes/'));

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
