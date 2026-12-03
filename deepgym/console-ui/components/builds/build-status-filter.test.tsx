/** The status filter, in the builds list: what it offers, what it counts and how it changes the address. */

import { afterEach, beforeEach, expect, test } from 'bun:test';
import { buttonStartingWith, cleanup, click, fakeFetch, phone, render, settle } from '@/test/dom';
import { navigation } from '@/test/navigation';
import {
  BUILDS,
  buildPage,
  FAILED,
  INCONCLUSIVE,
  PASSED,
  RUNNING,
  summary,
  UNCOVERED,
  UNRECORDED,
} from './fixtures';
import { buildRow, page, tableBody, tableLoading } from './test-kit';
import type { BuildSummary } from './types';

// After the navigation mock, so the page gets the recording router.
const { BuildsPage } = await import('./builds-page');

afterEach(cleanup);
beforeEach(() => navigation.reset('/builds/'));

/** The options of the status filter. */
const options = () => [
  ...document.querySelectorAll('[role="radiogroup"][aria-label="Status"] [role="radio"]'),
];

/** An option as its label, then its count when it shows one: "Gate passed 2". */
const worded = (option: Element | null | undefined) => option?.textContent?.replace(/(\d+)$/, ' $1');

/** The option of the status filter that starts with `label`. */
const option = (label: string) => options().find((item) => item.textContent?.startsWith(label));

/** The option the status filter has picked. */
const picked = () => worded(options().find((item) => item.getAttribute('aria-checked') === 'true'));

/** The list route over the sample builds: it filters by `?status=` and records each address asked for. */
function serve(builds: BuildSummary[] = BUILDS) {
  const requested: string[] = [];
  fakeFetch((url) => {
    requested.push(url);
    return Response.json(buildPage(builds, new URL(url, 'http://localhost').searchParams.get('status')));
  });
  return requested;
}

test('the status filter offers every build, then each status with how many builds have it', async () => {
  serve();
  await render(<BuildsPage />);
  await settle();

  expect(options().map(worded)).toEqual([
    'All 8',
    'Running 1',
    'Gate passed 2',
    'Gate failed 1',
    'Gate inconclusive 2',
    'Agent crashed 1',
    'Interrupted 1',
  ]);
  expect(picked()).toBe('All 8');
});

test('picking a status puts it in the address, and All takes it out again', async () => {
  serve();
  await render(<BuildsPage />);
  await settle();
  await click(option('Gate inconclusive'));
  expect(navigation.router.replace.mock.calls).toEqual([
    ['/builds/?status=gate_inconclusive', { scroll: false }],
  ]);

  cleanup();
  navigation.reset('/builds/', 'status=gate_inconclusive');
  serve();
  await render(<BuildsPage />);
  await settle();
  await click(option('All'));
  expect(navigation.router.replace.mock.calls).toEqual([['/builds/', { scroll: false }]]);
});

test('a status in the address lists only its builds, and the filter still counts every status', async () => {
  navigation.reset('/builds/', 'status=gate_inconclusive');
  const requested = serve();
  await render(<BuildsPage />);
  await settle();

  expect(requested).toEqual(['/api/builds?status=gate_inconclusive&offset=0&limit=25']);
  expect(picked()).toBe('Gate inconclusive 2');
  expect(buildRow(INCONCLUSIVE.id)).not.toBeNull();
  expect(buildRow(UNCOVERED.id)).not.toBeNull();
  expect(buildRow(PASSED.id)).toBeNull();
  expect(options().map(worded)).toContain('All 8');
  expect(options().map(worded)).toContain('Gate passed 2');
});

test('a status no build has is not offered, unless it is the one picked: then the list says nothing matches', async () => {
  serve([PASSED, FAILED, UNRECORDED]);
  await render(<BuildsPage />);
  await settle();
  expect(options().map(worded)).toEqual(['All 3', 'Gate passed 2', 'Gate failed 1']);

  cleanup();
  navigation.reset('/builds/', 'status=running');
  serve([PASSED, FAILED, UNRECORDED]);
  await render(<BuildsPage />);
  await settle();
  expect(options().map(worded)).toEqual(['All 3', 'Running 0', 'Gate passed 2', 'Gate failed 1']);
  expect(picked()).toBe('Running 0');
  expect(tableBody()).toBe('No builds matchChange the status filter.');
  // Builds exist, so this is not the page that says how to start the first one.
  expect(page()).not.toContain('No builds yet');
});

test('the filter stays as it was while the list for a new status is on its way', async () => {
  const held = fakeFetch();
  const { rerender } = await render(<BuildsPage />);
  await held[0].reply(Response.json(buildPage()));
  const before = options().map(worded);
  expect(before).toHaveLength(7);

  navigation.search = new URLSearchParams('status=running');
  await rerender(<BuildsPage />);

  expect(held[1].url).toBe('/api/builds?status=running&offset=0&limit=25');
  expect(tableLoading()).toBe('Loading builds');
  expect(options().map(worded)).toEqual(before);
  expect(picked()).toBe('Running 1');

  await held[1].reply(Response.json(buildPage(BUILDS, 'running')));
  expect(buildRow(RUNNING.id)).not.toBeNull();
  expect(buildRow(PASSED.id)).toBeNull();
});

test('a status picked on a later page lists from its first build', async () => {
  const many = Array.from({ length: 30 }, (_, index) => ({ ...summary(PASSED), id: `build${index}` }));
  const requested = serve(many);
  const { rerender } = await render(<BuildsPage />);
  await settle();
  await click(document.querySelector('button[aria-label="Page 2"]'));
  expect(requested.at(-1)).toBe('/api/builds?offset=25&limit=25');

  // The address as a pick leaves it.
  navigation.search = new URLSearchParams('status=gate_passed');
  await rerender(<BuildsPage />);
  await settle();
  expect(requested.at(-1)).toBe('/api/builds?status=gate_passed&offset=0&limit=25');
});

test('a status the page does not know is offered as sent, and counted in All', async () => {
  fakeFetch(() =>
    Response.json({ ...buildPage([PASSED]), counts: { gate_passed: 1, gate_queued: 2 }, total: 3 }),
  );
  await render(<BuildsPage />);
  await settle();

  expect(options().map(worded)).toEqual(['All 3', 'Gate passed 1', 'Gate queued 2']);
});

test('a list that sends no counts has no status filter, and lists as before', async () => {
  fakeFetch(() => Response.json({ builds: [summary(PASSED)], total: 1 }));
  await render(<BuildsPage />);
  await settle();

  expect(options().map(worded)).toEqual([]);
  expect(buildRow(PASSED.id)).not.toBeNull();
});

test('a status whose list cannot load can still be taken out of the address', async () => {
  navigation.reset('/builds/', 'status=nonsense');
  // What the list route answers for a status it does not know.
  const refusal =
    "Input should be 'running', 'gate_passed', 'gate_failed', 'gate_inconclusive', 'agent_crashed' or 'interrupted'";
  const detail = [{ type: 'literal_error', loc: ['query', 'status'], msg: refusal, input: 'nonsense' }];
  fakeFetch(() => Response.json({ detail }, { status: 422 }));
  await render(<BuildsPage />);
  await settle();

  expect(tableBody()).toBe(`Could not load builds${refusal}`);
  expect(options().map(worded)).toEqual(['All', 'Nonsense']);
  await click(option('All'));
  expect(navigation.router.replace.mock.calls).toEqual([['/builds/', { scroll: false }]]);
});

test('a known status in the address in another case is not offered beside it, and nothing reads as picked', async () => {
  navigation.reset('/builds/', 'status=Running');
  serve();
  await render(<BuildsPage />);
  await settle();

  expect(options().map(worded)).toEqual([
    'All 8',
    'Running 1',
    'Gate passed 2',
    'Gate failed 1',
    'Gate inconclusive 2',
    'Agent crashed 1',
    'Interrupted 1',
  ]);
  expect(picked()).toBeUndefined();
  await click(option('Running'));
  expect(navigation.router.replace.mock.calls).toEqual([['/builds/?status=running', { scroll: false }]]);
});

test('a status in the address that names what every object has is offered as sent, with no count', async () => {
  // Read as a key of the counts, neither is a number: the first would be an object, the second a function.
  for (const [status, label] of [
    ['__proto__', 'proto'],
    ['constructor', 'Constructor'],
  ]) {
    navigation.reset('/builds/', `status=${status}`);
    serve();
    await render(<BuildsPage />);
    await settle();

    expect(picked()?.trim()).toBe(label);
    expect(options().map(worded)).toContain('All 8');
    expect(tableBody()).toBe('No builds matchChange the status filter.');
    cleanup();
  }
});

test('a phone gets one select with the same options, and a pick there changes the address the same way', async () => {
  phone();
  serve();
  await render(<BuildsPage />);
  await settle();

  // Seven chips with counts are wider than a phone and would scroll sideways out of view.
  expect(options().map(worded)).toEqual([]);
  await click(buttonStartingWith('All (8)'));
  const choices = () => [...document.querySelectorAll('[role="option"]')];
  expect(choices().map((item) => item.textContent)).toEqual([
    'All (8)',
    'Running (1)',
    'Gate passed (2)',
    'Gate failed (1)',
    'Gate inconclusive (2)',
    'Agent crashed (1)',
    'Interrupted (1)',
  ]);
  await click(choices()[3]);
  expect(navigation.router.replace.mock.calls).toEqual([['/builds/?status=gate_failed', { scroll: false }]]);
});

test('on a phone a count the list did not send is left out, never shown as 0', async () => {
  phone();
  navigation.reset('/builds/', 'status=nonsense');
  fakeFetch(() => Response.json({ detail: 'refused' }, { status: 422 }));
  await render(<BuildsPage />);
  await settle();

  await click(buttonStartingWith('Nonsense'));
  expect([...document.querySelectorAll('[role="option"]')].map((item) => item.textContent)).toEqual([
    'All',
    'Nonsense',
  ]);
});

test('a list with no builds has no status filter', async () => {
  fakeFetch(() => Response.json(buildPage([])));
  await render(<BuildsPage />);
  await settle();

  expect(options().map(worded)).toEqual([]);
});
