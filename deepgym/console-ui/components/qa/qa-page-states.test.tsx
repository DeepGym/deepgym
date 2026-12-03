import { afterEach, beforeEach, expect, jest, test } from 'bun:test';
import { act } from 'react';
import { alerts, bodyRows, cleanup, click, fakeFetch, pageText, render, settle } from '@/test/dom';
import { navigation } from '@/test/navigation';
import { EXPLOITED, PASSING } from '@/test/qa';
import { open, QAPage, rows } from '@/test/qa-page';
import { env } from '@/test/runs-page';

afterEach(cleanup);
beforeEach(() => navigation.reset('/qa/'));

const loading = () => document.querySelector('[role="status"]')?.getAttribute('aria-label');

/** A server whose registry answers and whose reports do not, or the other way round. */
const failing = (path: '/api/qa' | '/api/environments', detail: string) =>
  fakeFetch((url) =>
    url === path
      ? Response.json({ detail }, { status: 500 })
      : Response.json(url === '/api/qa' ? [PASSING] : [env('coin_change')]),
  );

test('with no environment and no report, one line names the command that makes reports', async () => {
  await open([]);

  expect(pageText()).toContain('Whether each environment is fit to train on');
  // What is missing, then the next action, with nothing between them.
  expect(pageText()).toContain('No QA reports yetRun deepgym qa --all to check every environment.');
  // No filter of zeros, no table and no summary of nothing.
  expect(document.querySelector('[role="radiogroup"], table, dl')).toBeNull();
  expect(pageText()).not.toContain('checked');
});

test('a gym approved as its folder and registered as local/NAME is one checked row, not a second unchecked one', async () => {
  await open([{ ...PASSING, environment: 'word_count' }], ['local/word_count']);

  // The row is the report's, under the name its page is found by.
  expect(rows().map(([name]) => name)).toEqual(['word_count']);
  expect(pageText()).toContain('1 of 1 checked');
});

test('shows a loading state until both lists arrive, never a table of unchecked environments', async () => {
  const held = fakeFetch();
  await render(<QAPage />);
  expect(loading()).toContain('Loading QA reports');

  // The registry alone would read as nothing being checked.
  await held
    .find((request) => request.url === '/api/environments')
    ?.reply(Response.json([env('coin_change')]));
  expect(loading()).toContain('Loading QA reports');
  expect(bodyRows()).toHaveLength(0);
  expect(pageText()).not.toContain('checked');

  await held.find((request) => request.url === '/api/qa')?.reply(Response.json([PASSING]));
  expect(loading()).toBeUndefined();
  expect(rows().map(([name, status]) => [name, status])).toEqual([['coin_change', 'pass']]);
});

test('reports that do not load say why, and no environment reads as not checked', async () => {
  failing('/api/qa', 'QA folder is not readable');
  await render(<QAPage />);
  await settle();

  expect(alerts()).toEqual(['Could not load QA reports: QA folder is not readable']);
  expect(bodyRows()).toHaveLength(0);
  expect(pageText()).not.toContain('checked');
  expect(loading()).toBeUndefined();
});

test('a registry that does not load says why, and the page does not count the checked ones alone', async () => {
  failing('/api/environments', 'registry is not readable');
  await render(<QAPage />);
  await settle();

  expect(alerts()).toEqual(['Could not load environments: registry is not readable']);
  expect(bodyRows()).toHaveLength(0);
  expect(pageText()).not.toContain('checked');
  expect(loading()).toBeUndefined();
});

test('a registry that did not load is asked again, and the rows come once it answers', async () => {
  jest.useFakeTimers();
  let down = true;
  fakeFetch((url) =>
    url === '/api/environments' && down
      ? Response.json({ detail: 'registry is not readable' }, { status: 500 })
      : Response.json(url === '/api/qa' ? [PASSING] : [env('coin_change'), env('two_sum')]),
  );
  await render(<QAPage />);
  await settle();
  expect(bodyRows()).toHaveLength(0);

  down = false;
  await act(async () => jest.advanceTimersByTime(15_000));
  await settle();
  expect(alerts()).toEqual([]);
  expect(rows().map(([name, status]) => [name, status])).toEqual([
    ['coin_change', 'pass'],
    ['two_sum', 'not checked'],
  ]);
});

test('a refresh that fails says why and keeps the rows', async () => {
  jest.useFakeTimers();
  let down = false;
  fakeFetch((url) => {
    if (url === '/api/environments') return Response.json([env('coin_change'), env('two_sum')]);
    return down
      ? Response.json({ detail: 'QA folder is not readable' }, { status: 500 })
      : Response.json([PASSING, EXPLOITED]);
  });
  await render(<QAPage />);
  await settle();
  expect(bodyRows()).toHaveLength(2);

  down = true;
  await act(async () => jest.advanceTimersByTime(15_000));
  await settle();

  expect(alerts()).toEqual([
    'Could not refresh QA reports, so the page shows what loaded last: QA folder is not readable',
  ]);
  expect(bodyRows()).toHaveLength(2);
});

test('a refresh that answers the same reports leaves the table on the page it is on', async () => {
  jest.useFakeTimers();
  // Sixty environments, none checked: two pages of the table.
  const registry = Array.from({ length: 60 }, (_, index) => env(`gym_${index}`));
  fakeFetch((url) => Response.json(url === '/api/qa' ? [PASSING] : registry));
  await render(<QAPage />);
  await settle();
  const page = () =>
    document.querySelector('[aria-label="QA status by environment pages"] [aria-current="page"]')
      ?.textContent;
  // Fifty rows a page, then the rest of the 61: the registry's sixty and the one the report names.
  expect(bodyRows()).toHaveLength(50);
  await click(document.querySelector('button[aria-label="Next page"]'));
  expect(page()).toBe('2');
  expect(bodyRows()).toHaveLength(11);

  // The poll answers with the same reports, as new objects.
  await act(async () => jest.advanceTimersByTime(15_000));
  await settle();
  expect(page()).toBe('2');
});

test('a link to /qa/?env=, where a report used to open over the list, lands on the report page', async () => {
  navigation.reset('/qa/', 'env=cyber%2Fweb_path_traversal_toy');
  await open([PASSING]);

  expect(navigation.router.replace.mock.calls).toEqual([['/qa/detail/?env=cyber%2Fweb_path_traversal_toy']]);
});

test('the list alone sends no one anywhere', async () => {
  await open([PASSING]);

  expect(navigation.router.replace).not.toHaveBeenCalled();
});
