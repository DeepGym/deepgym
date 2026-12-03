import { afterEach, beforeEach, expect, test } from 'bun:test';
import { act } from 'react';
import type { TracePage, TraceRow } from '@/lib/types';
import { cleanup, fakeFetch, render, settle } from '@/test/dom';
import { navigation } from '@/test/navigation';
import { row, UNJUDGED } from '@/test/traces';

// After the navigation mock, so the page reads its filters from it.
const { TracesPage } = await import('./traces-page');

afterEach(cleanup);
beforeEach(() => navigation.reset('/traces/'));

const FACETS = { environments: ['other', 'write_notes'], agents: ['react-shell'], models: ['Qwen/Qwen3-8B'] };

const page = (traces: TraceRow[], total = traces.length, unreadable = 0) =>
  Response.json({ traces, total, facets: FACETS, unreadable } satisfies TracePage);

const rowText = (text: string) =>
  [...document.querySelectorAll('[role="row"]')].find((item) => item.textContent?.includes(text))
    ?.textContent;

test('lists traces with an honest verdict: no verdict and its error, never a failed 0', async () => {
  fakeFetch(() =>
    page([
      row('passed'),
      row('crashed', { ...UNJUDGED, environment: 'other' }),
      row('zero', { verdict: 'fail', passed: false, score: 0, environment: 'zero_env' }),
    ]),
  );
  await render(<TracesPage />);
  await settle();

  expect(rowText('write_notes')).toContain('react-shell');
  expect(rowText('write_notes')).toContain('Qwen/Qwen3-8B');
  expect(rowText('write_notes')).toContain('pass');
  expect(rowText('other')).toContain('no verdictprovider_error');
  expect(rowText('other')).not.toContain('fail');
  expect(rowText('other')).not.toContain('0.00');
  expect(rowText('zero_env')).toContain('fail');
  expect(rowText('zero_env')).toContain('0.00');
  expect(document.body.textContent).toContain('3 traces');
});

test('counts one trace in the singular', async () => {
  fakeFetch(() => page([row('only')]));
  await render(<TracesPage />);
  await settle();

  expect(document.body.textContent).toContain('1 trace');
  expect(document.body.textContent).not.toContain('1 traces');
});

test('filters from the URL go to the API, and the pager fetches the next server page', async () => {
  navigation.reset('/traces/', 'environment=write_notes&verdict=pass&verdict=no_verdict');
  const first = Array.from({ length: 25 }, (_, index) => row(`t${index}`));
  const requested: string[] = [];
  fakeFetch((url) => {
    requested.push(url);
    return url.includes('offset=25')
      ? page([row('oldest', { environment: 'oldest_env' })], 26)
      : page(first, 26);
  });
  await render(<TracesPage />);
  await settle();
  expect(document.body.textContent).toContain('environment: write_notes');
  expect(document.body.textContent).toContain('verdict: no verdict');

  const next = document.querySelector<HTMLButtonElement>('button[aria-label="Page 2"]');
  if (!next) throw new Error('no pager');
  await act(async () => next.click());
  await settle();

  expect(requested).toEqual([
    '/api/trace-files?verdict=pass&verdict=no_verdict&environment=write_notes&offset=0&limit=25',
    '/api/trace-files?verdict=pass&verdict=no_verdict&environment=write_notes&offset=25&limit=25',
  ]);
  expect(rowText('oldest_env')).toContain('oldest_env');
});

test('clearing a filter chip drops it from the URL', async () => {
  navigation.reset('/traces/', 'environment=write_notes&model=x');
  fakeFetch(() => page([row('a')]));
  await render(<TracesPage />);
  await settle();

  const clear = document.querySelector<HTMLButtonElement>(
    'button[aria-label="Clear environment: write_notes"]',
  );
  if (!clear) throw new Error('no chip');
  await act(async () => clear.click());

  expect(navigation.router.replace.mock.calls.at(-1)?.[0]).toBe('/traces/?model=x');
});

test('unreadable trace files are reported, and an empty directory shows how to record one', async () => {
  fakeFetch(() => page([row('a')], 1, 2));
  await render(<TracesPage />);
  await settle();
  expect(document.body.textContent).toContain('2 trace files could not be read and are not listed');

  cleanup();
  fakeFetch(() => page([], 0));
  await render(<TracesPage />);
  await settle();
  expect(document.body.textContent).toContain('No traces recorded yet');
  expect(document.body.textContent).toContain('dg.trace(');
});
