import { afterEach, beforeEach, expect, test } from 'bun:test';
import { button, cleanup, click, fakeFetch, pageText, radio, render, rowText, settle } from '@/test/dom';
import { navigation } from '@/test/navigation';
import { cards, page, serving, zero } from '@/test/trace-list';
import { row, tracePage } from '@/test/traces';

// After the navigation mock, so the page reads its filters, order and view from it.
const { TracesPage } = await import('./traces-page');

afterEach(cleanup);
beforeEach(() => navigation.reset('/traces/'));

const option = (label: string) =>
  [...document.querySelectorAll('[role="option"]')].find((item) => item.textContent === label);
/** Where the last change of a filter, order or view sent the URL. */
const replaced = () => navigation.router.replace.mock.calls.at(-1)?.[0];

test('the toggle puts the list view in the URL, where the same traces are rows that open', async () => {
  fakeFetch(serving(() => page([row('passed'), zero])));
  const { rerender } = await render(<TracesPage />);
  await settle();
  expect(radio('Grid')?.getAttribute('aria-checked')).toBe('true');

  await click(radio('List'));
  expect(navigation.router.replace.mock.calls.at(-1)).toEqual(['/traces/?view=list', { scroll: false }]);

  navigation.reset('/traces/', 'view=list');
  await rerender(<TracesPage />);
  await settle();
  expect(cards()).toEqual([]);
  expect(rowText('write_notes')).toContain('react-shell');
  // A long agent or model name is cut to the room the table has; hover shows the whole of it.
  const titled = (id: string) =>
    [...document.querySelectorAll(`[role="row"][data-key="${id}"] [title]`)].map((item) => [
      item.textContent,
      item.getAttribute('title'),
    ]);
  expect(titled('passed')).toContainEqual(['react-shell', 'react-shell']);
  expect(titled('passed')).toContainEqual(['Qwen/Qwen3-8B', 'Qwen/Qwen3-8B']);
  // A judged 0 is a real score, beside its verdict.
  expect(rowText('zero_env')).toContain('fail');
  expect(rowText('zero_env')).toContain('0.00');

  await click(document.querySelector('[role="row"][data-key="zero"]'));
  expect(navigation.router.push.mock.calls).toEqual([['/traces/detail/?id=zero']]);
});

test('filters from the URL go to the API, and the pager fetches the next server page', async () => {
  navigation.reset('/traces/', 'environment=write_notes&verdict=pass&verdict=fail');
  const first = Array.from({ length: 25 }, (_, index) => row(`t${index}`));
  const requested: string[] = [];
  fakeFetch(
    serving((url) => {
      requested.push(url);
      return url.includes('offset=25') ? page([row('oldest')], 26) : page(first, 26);
    }),
  );
  await render(<TracesPage />);
  await settle();
  expect(cards()).toHaveLength(25);
  expect(pageText()).toContain('26 traces');
  // The menu's filter, and a verdict filter too wide for the one-choice control, show as chips.
  expect(pageText()).toContain('environment: write_notes');
  expect(pageText()).toContain('verdict: pass');
  expect(pageText()).toContain('verdict: fail');
  expect(document.querySelector('[role="radio"][aria-checked="true"]')?.textContent).toBe('Grid');

  await click(document.querySelector('button[aria-label="Page 2"]'));

  expect(requested).toEqual([
    '/api/traces?verdict=pass&verdict=fail&environment=write_notes&offset=0&limit=25',
    '/api/traces?verdict=pass&verdict=fail&environment=write_notes&offset=25&limit=25',
  ]);
  expect(cards()).toEqual(['oldest']);
});

test('a verdict the list does not offer, or a status, is dropped from a link, not sent', async () => {
  // A link from before the list left out the runs nothing judged and the incomplete ones.
  navigation.reset(
    '/traces/',
    'verdict=failed&verdict=no_verdict&verdict=fail&status=done&status=incomplete&agent=any-name',
  );
  const requested: string[] = [];
  fakeFetch(
    serving((url) => {
      requested.push(url);
      return page([zero]);
    }),
  );
  await render(<TracesPage />);
  await settle();

  expect(requested).toEqual(['/api/traces?verdict=fail&agent=any-name&offset=0&limit=25']);
  expect(cards()).toEqual(['zero']);
});

test('the grid and the list show no "no verdict" option, chip or status, and count what the API counted', async () => {
  // A link from before the API left out the runs nothing judged and the incomplete ones.
  navigation.reset('/traces/', 'verdict=no_verdict&status=incomplete');
  const failed = { verdict: 'fail', passed: false, score: 0 } as const;
  const first = Array.from({ length: 25 }, (_, index) => row(`t${index}`, index % 2 ? {} : failed));
  const requested: string[] = [];
  fakeFetch(
    serving((url) => {
      requested.push(url);
      return page(first, 31);
    }),
  );
  const { rerender } = await render(<TracesPage />);
  await settle();
  const shown = () => pageText().toLowerCase();

  expect(requested).toEqual(['/api/traces?offset=0&limit=25']);
  expect(cards()).toHaveLength(25);
  expect(pageText()).toContain('31 traces');
  expect(shown()).not.toContain('no verdict');
  await click(button('More filters'));
  const boxes = [...document.querySelectorAll('[role="checkbox"]')].map((item) => item.textContent);
  expect(boxes).toEqual(['other', 'write_notes', 'react-shell']);
  expect(shown()).not.toContain('incomplete');

  navigation.reset('/traces/', 'view=list&verdict=no_verdict&status=incomplete');
  await rerender(<TracesPage />);
  await settle();
  expect(document.querySelectorAll('[role="row"][data-key]')).toHaveLength(25);
  expect(pageText()).toContain('31 traces');
  expect(shown()).not.toContain('no verdict');
  expect(shown()).not.toContain('incomplete');
});

test('the verdict options filter by one verdict, and carry no count: the line beside them has the one that matches', async () => {
  navigation.reset('/traces/', 'verdict=fail');
  fakeFetch(serving(() => page([zero])));
  await render(<TracesPage />);
  await settle();

  expect(radio('Failed')?.getAttribute('aria-checked')).toBe('true');
  const verdicts = document.querySelectorAll('[aria-label="Verdict"] [role="radio"]');
  expect([...verdicts].map((item) => item.textContent)).toEqual(['All', 'Passed', 'Failed']);
  expect(pageText()).toContain('1 trace');
  expect(pageText()).not.toContain('1 traces');

  await click(radio('Passed'));
  expect(replaced()).toBe('/traces/?verdict=pass');
  await click(radio('All'));
  expect(replaced()).toBe('/traces/');
});

test('the sort and group selects write the URL', async () => {
  fakeFetch(serving(() => page([row('a')])));
  await render(<TracesPage />);
  await settle();

  await click(button('Newest first'));
  await click(option('Score, high to low'));
  expect(replaced()).toBe('/traces/?sort=score-high');

  await click(button('No grouping'));
  await click(option('Group by model'));
  expect(replaced()).toBe('/traces/?group=model');
});

test('filters that match nothing say so and offer to clear them, keeping the view', async () => {
  navigation.reset('/traces/', 'model=x&view=list');
  fakeFetch(() => page([], 0));
  await render(<TracesPage />);
  await settle();

  expect(pageText()).toContain('No traces match these filters');
  expect(pageText()).not.toContain('No traces recorded yet');
  expect(pageText()).toContain('0 traces');

  await click(button('Clear filters'));
  expect(replaced()).toBe('/traces/?view=list');
});

test('the menu and its chips name an agent in plain words, and filter by the name the trace recorded', async () => {
  const agent = 'deepgym.agents.AnthropicComputerAgent';
  const facets = { environments: [], agents: [agent, 'react-shell'], models: [] };
  fakeFetch(serving(() => Response.json(tracePage([row('a', { agent })], { facets }))));
  const { rerender } = await render(<TracesPage />);
  await settle();
  const boxes = () => [...document.querySelectorAll('[role="checkbox"]')];

  await click(button('More filters'));
  expect(boxes().map((item) => item.textContent)).toEqual(['Anthropic computer use', 'react-shell']);
  await click(boxes()[0]);
  expect(replaced()).toBe(`/traces/?${new URLSearchParams({ agent })}`);

  navigation.reset('/traces/', `agent=${agent}`);
  await rerender(<TracesPage />);
  await settle();
  expect(pageText()).toContain('agent: Anthropic computer use');
  expect(pageText()).not.toContain('deepgym.agents');
  await click(document.querySelector('button[aria-label="Clear agent: Anthropic computer use"]'));
  expect(replaced()).toBe('/traces/');
});

test('the menu picks an environment, the select a model, and a chip clears a filter', async () => {
  fakeFetch(serving(() => page([row('a')])));
  const { rerender } = await render(<TracesPage />);
  await settle();

  await click(button('More filters'));
  await click(
    [...document.querySelectorAll('[role="checkbox"]')].find((item) => item.textContent === 'write_notes'),
  );
  expect(replaced()).toBe('/traces/?environment=write_notes');

  await click(button('All models'));
  await click(option('Qwen/Qwen3-8B'));
  expect(replaced()).toBe('/traces/?model=Qwen%2FQwen3-8B');

  navigation.reset('/traces/', 'environment=write_notes&model=x');
  await rerender(<TracesPage />);
  await settle();
  await click(document.querySelector('button[aria-label="Clear environment: write_notes"]'));
  expect(replaced()).toBe('/traces/?model=x');
});
