import { afterEach, beforeEach, expect, jest, test } from 'bun:test';
import { act } from 'react';
import {
  alerts,
  cleanup,
  click,
  fakeClipboard,
  fakeFetch,
  pageText,
  radio,
  render,
  rowText,
  settle,
} from '@/test/dom';
import { navigation } from '@/test/navigation';
import { card, cards, crashed, link, page, serving, zero } from '@/test/trace-list';
import { row, UNJUDGED } from '@/test/traces';

// After the navigation mock, so the page reads its filters, order and view from it.
const { TracesPage } = await import('./traces-page');

afterEach(cleanup);
beforeEach(() => navigation.reset('/traces/'));

const tableRows = () => document.querySelectorAll('[role="row"][data-key]');
const headings = () => [...document.querySelectorAll('h2')].map((heading) => heading.textContent);
const loading = () => document.querySelector('[aria-label="Loading traces"]');
const pager = () => document.querySelector('[aria-label="Traces pages"]');

test('lists traces as cards with an honest verdict: no verdict, never a failed 0', async () => {
  fakeFetch(serving(() => page([row('passed'), crashed, zero])));
  await render(<TracesPage />);
  await settle();

  expect(cards()).toEqual(['passed', 'crashed', 'zero']);
  expect(card('passed')).toContain('write_notes');
  expect(card('passed')).toContain('Qwen/Qwen3-8B');
  expect(card('passed')).toContain('pass1.00');
  expect(card('crashed')).toContain('no verdict');
  expect(card('crashed')).not.toContain('fail');
  expect(card('crashed')).not.toContain('0.00');
  expect(card('zero')).toContain('0.00');
  expect(pageText()).toContain('3 traces');
  expect(pager()).toBeNull();
  // Each card is as tall as what it holds: one with a screen does not stretch the others of its row.
  expect(document.querySelector('ul.grid')?.className).toContain('items-start');
});

test("the cards wait for the environments' kinds, so no card grows a screen once they arrive", async () => {
  const sheet = row('sheet', { environment: 'expense_sheet', title: 'Browser Expense Sheet' });
  const held = fakeFetch((url) =>
    url.startsWith('/api/traces?') || url === '/api/traces' ? page([sheet]) : undefined,
  );
  await render(<TracesPage />);
  await settle();
  expect(cards()).toEqual([]);
  expect(loading()).not.toBeNull();

  await held
    .find((request) => request.url === '/api/environments')
    ?.reply(Response.json([{ id: 'expense_sheet', name: 'Browser Expense Sheet', kind: 'computer-use' }]));
  expect(loading()).toBeNull();
  expect(card('sheet')).toContain('Browser Expense Sheet');
  // A desktop run: its card holds the box of its screen from the first frame it is drawn.
  expect(link('sheet')?.closest('li')?.querySelector('.aspect-video')).not.toBeNull();
});

test('a row with no name shows the start of its id, and the button beside it copies the whole id', async () => {
  const id = '0b9f6c1e-52f4-4a8e-9d57-1f3c6a2b7e90';
  // An empty name is no name.
  const blank = '7c2d41aa-0000-4000-8000-000000000000';
  navigation.reset('/traces/', 'view=list');
  fakeFetch(() => page([row(id, { environment: null }), row('named'), row(blank, { environment: '' })]));
  await render(<TracesPage />);
  await settle();

  const name = (trace: string) => document.querySelector(`[role="row"][data-key="${trace}"] td`);
  expect(name(id)?.textContent).toBe('0b9f6c1e');
  expect(name(id)?.querySelector('[title]')?.getAttribute('title')).toBe(id);
  expect(name(blank)?.textContent).toBe('7c2d41aa');
  // Where nothing hovers, the button gives the whole id, and pressing it does not open the trace.
  // A row with a name has no such button.
  const copied = fakeClipboard();
  const copy = [...document.querySelectorAll('button[aria-label="Copy trace id"]')];
  expect(copy.map((item) => item.closest('[role="row"]')?.getAttribute('data-key'))).toEqual([id, blank]);
  await click(copy[0]);
  expect(copied.mock.calls).toEqual([[id]]);
  expect(navigation.router.push).not.toHaveBeenCalled();
});

test('a row names its agent in plain words: never the class path, which only the Info tab shows', async () => {
  navigation.reset('/traces/', 'view=list');
  const agents = [
    'deepgym.agents.AnthropicComputerAgent',
    'anthropic-computer',
    'my_pkg.agents.ReactAgent',
    'react-shell',
  ];
  fakeFetch(() => page(agents.map((agent, at) => row(`t${at}`, { agent }))));
  await render(<TracesPage />);
  await settle();

  // The agent column, second in the row: its words, and what a hover shows.
  const agent = (at: number) => document.querySelectorAll(`[role="row"][data-key="t${at}"] td`)[1];
  expect(agents.map((_, at) => agent(at)?.textContent)).toEqual([
    // A library agent reads as the new job dialog names it, whether recorded by class or by kind.
    'Anthropic computer use',
    'Anthropic computer use',
    // Any other class path by its class alone; a plain name as it was recorded.
    'ReactAgent',
    'react-shell',
  ]);
  expect(agents.map((_, at) => agent(at)?.querySelector('[title]')?.getAttribute('title'))).toEqual([
    'Anthropic computer use',
    'Anthropic computer use',
    'ReactAgent',
    'react-shell',
  ]);
});

test('the table keeps the order the Sort control gave it: no header sorts', async () => {
  // Every trace at once, which the table gets with no paging: a paged table never sorts.
  navigation.reset('/traces/', 'view=list&sort=oldest');
  fakeFetch(() => page([row('a'), row('b')]));
  await render(<TracesPage />);
  await settle();

  expect(tableRows()).toHaveLength(2);
  const headers = [...document.querySelectorAll('[role="columnheader"]')];
  expect(headers).toHaveLength(9);
  // A header that sorts says so with aria-sort and draws its arrow. Named by its text: a failed
  // check that prints page elements prints the whole page.
  const sorting = headers.filter((header) => header.hasAttribute('aria-sort') || header.querySelector('svg'));
  expect(sorting.map((header) => header.textContent)).toEqual([]);
  expect(pager()).toBeNull();
});

test('a score order fetches every trace with no limit and ranks them, the unjudged last and apart', async () => {
  navigation.reset('/traces/', 'sort=score-high');
  const requested: string[] = [];
  fakeFetch(
    serving((url) => {
      requested.push(url);
      return page([
        row('low', { verdict: 'fail', passed: false, score: 0.2 }),
        crashed,
        row('high', { score: 0.9 }),
        row('lost', UNJUDGED),
        zero,
      ]);
    }),
  );
  const { rerender } = await render(<TracesPage />);
  await settle();

  // One request, with no limit: the order covers every trace, and no page is fetched beside it.
  expect(requested).toEqual(['/api/traces']);
  expect(cards()).toEqual(['high', 'low', 'zero', 'crashed', 'lost']);
  expect(headings()).toEqual(['No verdict2']);

  navigation.reset('/traces/', 'sort=score-low');
  await rerender(<TracesPage />);
  await settle();
  // Lowest first still ends with the traces nothing judged: they have no score to be lowest.
  expect(cards()).toEqual(['zero', 'low', 'high', 'crashed', 'lost']);

  navigation.reset('/traces/', 'sort=score-high&group=environment');
  await rerender(<TracesPage />);
  await settle();
  // Inside a group too, the unjudged follow the scored under a heading that says so.
  expect(headings()).toEqual(['other, no verdict1', 'write_notes2', 'write_notes, no verdict1', 'zero_env1']);
  expect(cards()).toEqual(['crashed', 'high', 'low', 'lost', 'zero']);
});

test('grouping puts every trace under a heading with its count, as cards or as rows', async () => {
  navigation.reset('/traces/', 'group=environment');
  const many = Array.from({ length: 12 }, (_, index) => row(`n${index}`));
  const requested: string[] = [];
  fakeFetch(
    serving((url) => {
      requested.push(url);
      return page([...many, crashed]);
    }),
  );
  const { rerender } = await render(<TracesPage />);
  await settle();

  expect(requested).toEqual(['/api/traces']);
  expect(headings()).toEqual(['other1', 'write_notes12']);
  expect(cards()).toEqual(['crashed', ...many.map((trace) => trace.id)]);

  navigation.reset('/traces/', 'group=verdict&view=list');
  await rerender(<TracesPage />);
  await settle();
  expect(headings()).toEqual(['Passed12', 'No verdict1']);
  expect(document.querySelectorAll('[role="grid"]')).toHaveLength(2);
  // Every row of every group is on screen: nothing is cut, so there is nothing to page.
  expect(tableRows()).toHaveLength(13);
  expect(pager()).toBeNull();
  expect(rowText('other')).toContain('no verdict');
});

test('a row draws its score in the color of its verdict, not in the band of the score', async () => {
  navigation.reset('/traces/', 'view=list');
  // Failed with most of the score: beside "fail" the bar is red, never the green of a 0.90.
  fakeFetch(() => page([row('near', { verdict: 'fail', passed: false, score: 0.9 }), row('passed')]));
  await render(<TracesPage />);
  await settle();

  const fill = (id: string) =>
    document
      .querySelector(`[role="row"][data-key="${id}"] [aria-hidden] > div`)
      ?.className.split(' ')
      .find((name) => name.startsWith('bg-'));
  expect(fill('near')).toBe('bg-verdict-fail-solid');
  expect(fill('passed')).toBe('bg-verdict-pass-solid');
});

test('loading shows where the traces will be, then a new install says how to record one', async () => {
  const held = fakeFetch();
  await render(<TracesPage />);
  expect(loading()).not.toBeNull();
  expect(radio('All')).toBeDefined();
  // The count is unknown until the list loads, so none is shown.
  expect(pageText()).not.toContain('0 traces');

  await held[0].reply(page([], 0));
  expect(loading()).toBeNull();
  expect(pageText()).toContain('No traces recorded yet');
  expect(pageText()).toContain('dg.trace(');
  // Nothing to filter, order or lay out yet.
  expect(document.querySelector('[role="radiogroup"]')).toBeNull();
});

test('a refresh that fails keeps the cards on screen under the error', async () => {
  jest.useFakeTimers();
  let failing = false;
  fakeFetch(
    serving(() =>
      failing ? Response.json({ detail: 'trace directory unreadable' }, { status: 500 }) : page([row('a')]),
    ),
  );
  await render(<TracesPage />);
  await settle();
  expect(cards()).toEqual(['a']);

  failing = true;
  await act(async () => jest.advanceTimersByTime(5000));
  await settle();

  expect(alerts()).toEqual([
    'Could not refresh the traces, so the page shows what loaded last: trace directory unreadable',
  ]);
  expect(cards()).toEqual(['a']);
});

test('a list that never loaded says why where the traces would be', async () => {
  fakeFetch(() => Response.json({ detail: 'trace directory unreadable' }, { status: 500 }));
  await render(<TracesPage />);
  await settle();

  expect(alerts()).toEqual(['Could not load the traces: trace directory unreadable']);
  expect(loading()).toBeNull();
  expect(cards()).toEqual([]);
});
