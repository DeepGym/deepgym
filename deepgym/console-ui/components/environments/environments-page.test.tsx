import { afterEach, beforeEach, expect, test } from 'bun:test';
import { alerts, button, cleanup, click, pageText, phone, render, rowText, settle, type } from '@/test/dom';
import { rowIds, serve } from '@/test/environments-page';
import { navigation } from '@/test/navigation';

// After the navigation mock, so the page reads ?kind=, ?domain=, ?q= and ?env= from it.
const { EnvironmentsPage } = await import('./environments-page');

afterEach(cleanup);
beforeEach(() => navigation.reset('/environments/'));

const searchField = () => {
  const field = document.querySelector<HTMLInputElement>('[aria-label="Search environments"]');
  if (!field) throw new Error('no search field');
  return field;
};

test('lists environments of every kind, and the kind filter offers all three kinds', async () => {
  serve();
  await render(<EnvironmentsPage />);
  await settle();

  expect(rowIds()).toEqual(['coin_change', 'signup_form', 'todo_list']);
  await click(button('All kinds'));
  const options = [...document.querySelectorAll('[role="option"]')].map((option) => option.textContent);
  expect(options).toEqual(['All kinds', 'single-turn', 'multi-turn', 'computer-use']);
});

test('Add environment is a link to the page with the commands that put a gym of your own here', async () => {
  const add = () =>
    [...document.querySelectorAll('a')].find((link) => link.textContent === 'Add environment');
  serve();
  await render(<EnvironmentsPage />);
  await settle();

  // A link, so it opens in a new tab too. Next drops the trailing slash outside the static build.
  expect(add()?.getAttribute('href')).toMatch(/^\/environments\/add\/?$/);
  expect(document.querySelector('header')?.contains(add() ?? null)).toBe(true);

  // A phone's top bar has room for one short button: there it leads the page instead.
  cleanup();
  phone();
  serve();
  await render(<EnvironmentsPage />);
  await settle();
  expect(add()).toBeDefined();
  expect(document.querySelector('header')?.contains(add() ?? null)).toBe(false);
});

test('filtering by kind or category keeps only those environments', async () => {
  navigation.reset('/environments/', 'kind=computer-use');
  serve();
  await render(<EnvironmentsPage />);
  await settle();
  expect(rowIds()).toEqual(['signup_form', 'todo_list']);

  cleanup();
  navigation.reset('/environments/');
  serve();
  await render(<EnvironmentsPage />);
  await settle();
  await click(button('coding1'));
  expect(navigation.router.replace.mock.calls).toEqual([['/environments/?domain=coding', { scroll: false }]]);
});

test('the categories wrap as buttons with counts, and the one in the URL is the pressed one', async () => {
  navigation.reset('/environments/', 'domain=browser');
  serve();
  await render(<EnvironmentsPage />);
  await settle();

  const group = document.querySelector('fieldset[aria-label="Category"]');
  expect(group?.classList.contains('flex-wrap')).toBe(true);
  const chips = [...(group?.querySelectorAll('button') ?? [])].map((chip) => [
    chip.textContent,
    chip.getAttribute('aria-pressed'),
  ]);
  expect(chips).toEqual([
    ['All3', 'false'],
    ['browser2', 'true'],
    ['coding1', 'false'],
  ]);
  await click(button('All3'));
  expect(navigation.router.replace.mock.calls).toEqual([['/environments/', { scroll: false }]]);
});

test('a failed list keeps the table and says which columns it leaves blank', async () => {
  serve({ '/api/trace-files': () => Response.json({ detail: 'trace dir unreadable' }, { status: 500 }) });
  await render(<EnvironmentsPage />);
  await settle();

  expect(rowIds()).toEqual(['coin_change', 'signup_form', 'todo_list']);
  expect(alerts()).toEqual([
    'Could not load traces and runs (trace dir unreadable), so the last judged run column is blank.',
  ]);
  expect(rowText('todo_list')).not.toContain('not yet run');
});

test('a registry that did not load says why in the table, announced as an error', async () => {
  serve({ '/api/environments': () => Response.json({ detail: 'registry unreadable' }, { status: 500 }) });
  await render(<EnvironmentsPage />);
  await settle();

  // The table's one line: what is missing, then the reason.
  expect(alerts()).toEqual(['Could not load environmentsregistry unreadable']);
});

test('Clear resets the search and every filter in one step', async () => {
  navigation.reset('/environments/', 'kind=multi-turn&difficulty=easy');
  serve();
  await render(<EnvironmentsPage />);
  await settle();

  expect(rowIds()).toEqual([]);
  await click(button('Clear the search and filters'));
  expect(navigation.router.replace.mock.calls).toEqual([['/environments/', { scroll: false }]]);
});

test('the search is part of the URL, so Back from an environment finds the list as it was left', async () => {
  navigation.reset('/environments/', 'q=form');
  serve();
  await render(<EnvironmentsPage />);
  await settle();

  expect(searchField().value).toBe('form');
  expect(rowIds()).toEqual(['signup_form']);

  await type(searchField(), 'todo');
  expect(rowIds()).toEqual(['todo_list']);
  expect(navigation.router.replace.mock.calls).toEqual([['/environments/?q=todo', { scroll: false }]]);
});

test('the search is a filter of the page, in its body, so a phone keeps one top bar', async () => {
  serve();
  await render(<EnvironmentsPage />);
  await settle();

  expect(searchField().closest('header')).toBeNull();
});

test('the search follows the URL when a link changes it, as the link back to the list does', async () => {
  navigation.reset('/environments/', 'q=coin');
  serve();
  const { rerender } = await render(<EnvironmentsPage />);
  await settle();
  expect(rowIds()).toEqual(['coin_change']);

  // The sidebar's link to the list: the same page, without the search.
  navigation.search = new URLSearchParams();
  await rerender(<EnvironmentsPage />);
  expect(searchField().value).toBe('');
  expect(rowIds()).toEqual(['coin_change', 'signup_form', 'todo_list']);

  // The same after the field was typed in and left.
  await type(searchField(), 'todo');
  expect(rowIds()).toEqual(['todo_list']);
  navigation.search = new URLSearchParams('q=form');
  await rerender(<EnvironmentsPage />);
  expect(searchField().value).toBe('form');
  expect(rowIds()).toEqual(['signup_form']);
});

test('a URL that lags behind the typing never takes letters back out of the field', async () => {
  serve();
  const { rerender } = await render(<EnvironmentsPage />);
  await settle();

  searchField().focus();
  await type(searchField(), 't');
  await type(searchField(), 'todo');
  // The URL shows the first letter only now; the field is ahead of it.
  navigation.search = new URLSearchParams('q=t');
  await rerender(<EnvironmentsPage />);
  expect(searchField().value).toBe('todo');
  expect(rowIds()).toEqual(['todo_list']);
});

test('an empty registry says so instead of offering to clear filters', async () => {
  serve({ '/api/environments': () => Response.json([]) });
  await render(<EnvironmentsPage />);
  await settle();

  expect(pageText()).toContain('No environments are registered yet.');
  expect(button('Clear the search and filters')).toBeUndefined();
});

test('an older ?env= link opens the environment page', async () => {
  navigation.reset('/environments/', 'env=cyber/web_path');
  serve();
  await render(<EnvironmentsPage />);
  await settle();

  expect(navigation.router.replace.mock.calls).toEqual([['/environments/detail/?id=cyber%2Fweb_path']]);
});
