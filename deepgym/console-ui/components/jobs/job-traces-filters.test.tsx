import { afterEach, expect, jest, test } from 'bun:test';
import { act } from 'react';
import { cleanup, click, phone, settle, buttonStartingWith as startsWith, type } from '@/test/dom';
import { cards, cardText, checked, close, follow, open, strips } from '@/test/job-traces';
import { MIXED } from '@/test/jobs';
import { address } from '@/test/navigation';

afterEach(close);

/** Click a filter or an option, then follow the address it wrote. */
async function choose(target: Element | null | undefined) {
  await click(target);
  await follow();
}

/** Type `text` into the search field, then let the cards follow it. */
async function search(text: string) {
  await type(document.querySelector('input[aria-label="Search traces"]'), text);
  await settle();
}

/** The item of the open sort and group menu that reads `label`: a sort, or the grouping. */
const option = (label: string) =>
  [...document.querySelectorAll('[role="menuitemradio"], [role="menuitemcheckbox"]')].find(
    (item) => item.textContent === label,
  );
/** The status filter's options, each with its count. */
const statuses = () =>
  [...document.querySelectorAll('[role="radiogroup"][aria-label="Status"] [role="radio"]')].map(
    (item) => item.textContent,
  );

test('the status filter, the sort and the search choose the cards', async () => {
  await open(MIXED);

  // A filter per outcome the API lists. It leaves out a run without a verdict, so there is no
  // filter for one: the two here are under All alone.
  expect(statuses()).toEqual(['All12', 'Passed5', 'Partial2', 'Failed1', 'Not finished2']);
  await choose(startsWith('Passed'));
  expect(cards()).toHaveLength(5);
  // The chosen filter's count is the number of runs listed, so the row has no second count.
  expect(checked('Status')).toBe('Passed5');
  expect(document.body.textContent).not.toContain('of 12 runs');
  // Not finished is the running run and the queued one, not only the one a "Running" would name.
  await choose(startsWith('Not finished'));
  expect(cardText().map((card) => card.slice(0, 11))).toEqual(['fizzbuzz #2', 'fizzbuzz #3']);
  // A partial run is not under Failed: the card calls it partial, and so does its filter.
  await choose(startsWith('Failed'));
  expect(cardText().map((card) => card.slice(0, 18))).toEqual(['two_sum #220 steps']);
  await choose(startsWith('Partial'));
  expect(cards()).toHaveLength(2);

  await click(startsWith('Environment order'));
  await choose(option('Lowest score first'));
  expect(cardText().map((card) => card.slice(0, 18))).toEqual(['merge_intervals #2', 'coin_change #314 s']);

  // The counts follow the search: each is how many of the runs it leaves have that outcome.
  await search('merge');
  expect(statuses()).toEqual(['All3', 'Passed1', 'Partial1', 'Failed0', 'Not finished0']);
  expect(cardText().map((card) => card.slice(0, 18))).toEqual(['merge_intervals #2']);
  await search('no such run');
  expect(cards()).toHaveLength(0);
  // One line: what is missing, then the way out.
  expect(document.body.textContent).toContain('No runs matchChange the status filter or the search.');
});

test('the filter, the sort, the grouping and the search are kept in the address', async () => {
  jest.useFakeTimers();
  await open(MIXED);
  const base = `/jobs/detail/?id=${MIXED.id}`;

  await choose(startsWith('Partial'));
  expect(address()).toBe(`${base}&status=partial`);
  await click(startsWith('Environment order'));
  await choose(option('Lowest score first'));
  expect(address()).toBe(`${base}&status=partial&sort=score`);
  // The grouping is in the same menu as the sorts, on or off with any of them.
  await click(startsWith('Lowest score first'));
  await choose(option('Group by environment'));
  expect(address()).toBe(`${base}&status=partial&sort=score&group=environment`);
  expect(startsWith('Lowest score first')?.textContent).toBe('Lowest score first, grouped');

  // The search waits for the typing to rest, so the address does not change with every key.
  await search('merge');
  expect(cards()).toHaveLength(1);
  expect(address()).toBe(`${base}&status=partial&sort=score&group=environment`);
  await act(async () => jest.advanceTimersByTime(300));
  expect(address()).toBe(`${base}&status=partial&sort=score&group=environment&q=merge`);
  await follow();

  // Each default is the address without its parameter.
  await choose(startsWith('All'));
  expect(address()).toBe(`${base}&sort=score&group=environment&q=merge`);
  await click(startsWith('Lowest score first'));
  await choose(option('Environment order'));
  expect(address()).toBe(`${base}&group=environment&q=merge`);
  await click(startsWith('Environment order'));
  expect(option('Group by environment')?.getAttribute('aria-checked')).toBe('true');
  await choose(option('Group by environment'));
  expect(address()).toBe(`${base}&q=merge`);
  await search('');
  await act(async () => jest.advanceTimersByTime(300));
  expect(address()).toBe(base);
});

test('an address with a filter, a sort and a search opens on that list', async () => {
  await open(MIXED, '&status=partial&sort=score&q=merge');

  // One of the two partial runs matches the search, and the filter counts under it.
  expect(checked('Status')).toBe('Partial1');
  expect(startsWith('Lowest score first')).toBeDefined();
  expect(document.querySelector<HTMLInputElement>('input[aria-label="Search traces"]')?.value).toBe('merge');
  expect(cardText().map((card) => card.slice(0, 18))).toEqual(['merge_intervals #2']);

  // A value the page does not know is the default, never an empty list.
  cleanup();
  await open(MIXED, '&status=lost&sort=sideways');
  expect(checked('Status')).toBe('All12');
  expect(startsWith('Environment order')).toBeDefined();
  expect(cards()).toHaveLength(12);
});

test('on a phone the status filter is one select with every outcome and its count, so no chip is cut off', async () => {
  phone();
  await open(MIXED);

  // Five chips with counts are wider than a phone and would scroll sideways out of view.
  expect(document.querySelector('[role="radiogroup"][aria-label="Status"]')).toBeNull();
  await click(startsWith('All (12)'));
  const outcomes = () => [...document.querySelectorAll('[role="option"]')];
  expect(outcomes().map((item) => item.textContent)).toEqual([
    'All (12)',
    'Passed (5)',
    'Partial (2)',
    'Failed (1)',
    'Not finished (2)',
  ]);
  await choose(outcomes()[4]);
  expect(address()).toBe(`/jobs/detail/?id=${MIXED.id}&status=pending`);
  expect(startsWith('Not finished (2)')).toBeDefined();
  expect(cards()).toHaveLength(2);
});

test('grouping puts each environment under its name and its own verdict strip', async () => {
  await open(MIXED);
  await click(startsWith('Environment order'));
  await choose(option('Group by environment'));

  expect([...document.querySelectorAll('h2')].map((heading) => heading.textContent)).toEqual(
    MIXED.environments,
  );
  // The first strip is the job's, in the headline.
  expect(strips().slice(1)).toEqual([
    '2 passed, 1 partial',
    '1 passed, 1 failed, 1 no verdict (provider_error 1)',
    '1 passed, 1 partial, 1 no verdict (sandbox_error 1)',
    '1 passed, 2 not finished',
  ]);
  expect(document.querySelectorAll('ul[aria-label="Runs of two_sum"] > li')).toHaveLength(3);
  expect(cards()).toHaveLength(12);
});
