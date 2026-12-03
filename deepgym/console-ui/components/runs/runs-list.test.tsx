import { afterEach, beforeEach, expect, jest, test } from 'bun:test';
import { act } from 'react';
import type { TraceConflict } from '@/lib/types';
import { alerts, bodyRows, cleanup, click, fakeFetch, render, row, rowText, settle } from '@/test/dom';
import { navigation } from '@/test/navigation';
import { attempt, list, page, solutionRun } from '@/test/runs-page';

// After the navigation mock, so the page gets the recording router. The chips and filters are in
// runs-page.test.tsx; these are the rows, how the list loads, and its pages.
const { RunsPage } = await import('./runs-page');

afterEach(cleanup);
beforeEach(() => navigation.reset('/runs/'));

test("a row opens its own page: a model's run its trace, a solution's run its run", async () => {
  navigation.reset('/runs/', 'kind=all');
  list(() => page([attempt('trace 1', 'osworld'), solutionRun('r2', 'echo')]));
  await render(<RunsPage />);
  await settle();

  await click(row('osworld'));
  await click(row('echo'));
  expect(navigation.router.push.mock.calls).toEqual([
    ['/traces/detail/?id=trace%201'],
    ['/runs/detail/?id=r2'],
  ]);
});

test('a row is named as its trace is elsewhere: by its title, and never by an id the title falls back to', async () => {
  navigation.reset('/runs/', 'kind=all');
  const id = '4de54231-e4b5-49e3-b2ba-61a0bec721c0';
  list(() =>
    page([
      attempt('trace-a', id, { title: 'Fill a ramp and join values' }),
      // The server's title falls back to the recorded name, here an id.
      attempt('3f9a1c07d2e84b6c9a5d0e17f4b2c681', id, { title: id }),
      solutionRun('r1', 'oss_python_fixes/zip_broadcast', { title: 'Zip broadcast' }),
    ]),
  );
  await render(<RunsPage />);
  await settle();

  const names = bodyRows().map((each) => each.querySelector('[role="rowheader"], [role="gridcell"]'));
  expect(names.map((cell) => cell?.textContent)).toEqual([
    'Fill a ramp and join values',
    '3f9a1c07',
    'Zip broadcast',
  ]);
  // The trace named by its id keeps the whole id one press away.
  expect(names[1]?.querySelector('button[aria-label="Copy trace id"]')).not.toBeNull();
});

test('a solution run says which solution ran and whether it is still queued; a model run says its model', async () => {
  navigation.reset('/runs/', 'kind=all');
  const pasted = { kind: 'pasted', agent: null, model: null, id: 'pasted' } as const;
  list(() =>
    page([
      attempt('t1', 'osworld', { steps: 44 }),
      solutionRun('r1', 'echo'),
      solutionRun('r2', 'reverse', { solver: pasted, status: 'running' }),
    ]),
  );
  await render(<RunsPage />);
  await settle();

  expect(rowText('osworld')).toContain('demo-model');
  expect(rowText('osworld')).toContain('44');
  // Queued and running are lifecycle words: no run in flight reads as "no verdict".
  expect(rowText('echo')).toContain('reference solution');
  expect(rowText('echo')).toContain('queued');
  expect(rowText('echo')).not.toContain('no verdict');
  expect(rowText('reverse')).toContain('pasted solution');
  expect(rowText('reverse')).toContain('running');
});

test('a list that does not load says why once: in the table at first, in a notice once it has loaded', async () => {
  // The list asks again every 5 s. The clock is held, so the requests are the ones this test causes.
  jest.useFakeTimers();
  let down = true;
  list(() => (down ? Response.json({ detail: 'the database is locked' }, { status: 500 }) : page([])));
  await render(<RunsPage />);
  await settle();
  // The table's one line, announced as an error: what is missing, then the reason.
  expect(alerts()).toEqual(['Could not load runsthe database is locked']);

  down = false;
  await act(async () => jest.advanceTimersByTime(5000));
  await settle();
  expect(alerts()).toEqual([]);
  expect(document.querySelector('tbody')?.textContent).toStartWith('No model runs yet');

  // A list that loaded empty is still empty: only the notice above it says the refresh failed.
  down = true;
  await act(async () => jest.advanceTimersByTime(5000));
  await settle();
  expect(alerts()).toEqual([
    'Could not refresh the runs, so the page shows what loaded last: the database is locked',
  ]);
});

test('a list any filter leaves empty says so, and the stored traces it leaves out are said as the Traces list says them', async () => {
  const conflict: TraceConflict = {
    trace_id: 't9',
    reason: 'copies_disagree',
    episodes: ['ep2'],
    detail: 'trace t9 has two copies that disagree.',
  };
  // A status or a provider is as much a filter as an environment or an eval group.
  for (const filter of ['environment=echo', 'status=failed', 'provider=docker', 'group=g1']) {
    cleanup();
    navigation.reset('/runs/', filter);
    fakeFetch((url) =>
      url.startsWith('/api/attempts?')
        ? Response.json({
            attempts: [],
            total: 0,
            counts: { model: 0, reference: 0, pasted: 0 },
            conflicts: [conflict],
            unreadable: ['ep1'],
            unreadable_files: 2,
          })
        : undefined,
    );
    await render(<RunsPage />);
    await settle();
    expect(document.querySelector('tbody')?.textContent).toBe(
      'No runs matchClear a filter above to see more.',
    );
  }
  expect([...document.querySelectorAll('.block')].map((line) => line.textContent)).toEqual([
    '2 trace files could not be read and are not listed; the DeepGym server log names each one.',
    '1 stored episode holds a trace that could not be read: ep1. It is listed only if another copy of it reads.',
    'Not listed: trace t9 has two copies that disagree.',
  ]);
});

test('every run is reachable: the pager fetches the next page, and a new filter starts at the first', async () => {
  jest.useFakeTimers();
  const newest = Array.from({ length: 25 }, (_, index) => attempt(`t${index}`, `new${index}`));
  const requested = list((url) =>
    url.includes('offset=25') ? page([attempt('t25', 'oldest')], 26) : page(newest, 26),
  );
  const { rerender } = await render(<RunsPage />);
  await settle();
  expect(rowText('oldest')).toBeUndefined();

  await click(document.querySelector('button[aria-label="Page 2"]'));
  expect(rowText('oldest')).toContain('oldest');
  expect(rowText('new0')).toBeUndefined();

  navigation.search = new URLSearchParams('kind=all');
  await rerender(<RunsPage />);
  await settle();

  expect(requested).toEqual([
    '/api/attempts?kind=model&offset=0&limit=25',
    '/api/attempts?kind=model&offset=25&limit=25',
    '/api/attempts?offset=0&limit=25',
  ]);
});

test('a poll that leaves the page shown past the last one moves back to the last page', async () => {
  jest.useFakeTimers();
  const running = Array.from({ length: 26 }, (_, index) => attempt(`t${index}`, `env${index}`));
  const requested = list((url) => {
    const offset = Number(new URL(url, 'http://localhost').searchParams.get('offset'));
    return page(running.slice(offset, offset + 25), running.length);
  });
  await render(<RunsPage />);
  await settle();
  await click(document.querySelector('button[aria-label="Page 2"]'));
  expect(rowText('env25')).toContain('env25');

  // One trace goes away, so the next poll of page 2 finds it empty, with one page left.
  running.pop();
  await act(async () => jest.advanceTimersByTime(5000));
  await settle();

  expect(requested.slice(-2)).toEqual([
    '/api/attempts?kind=model&offset=25&limit=25',
    '/api/attempts?kind=model&offset=0&limit=25',
  ]);
  expect(bodyRows()).toHaveLength(25);
  expect(rowText('env0')).toContain('env0');
});

test('a run draws its score in the color of its verdict: red when it failed, whatever it scored', async () => {
  list(() =>
    page([
      attempt('t1', 'most_cases', { verdict: 'fail', score: 0.6, passed: false }),
      attempt('t2', 'all_cases'),
    ]),
  );
  await render(<RunsPage />);
  await settle();

  const bar = (environment: string) =>
    row(environment)
      ?.querySelector('[aria-hidden] > div')
      ?.className.split(' ')
      .find((name) => name.startsWith('bg-'));
  // 0.60 is in the middle band, but the run failed: its bar is red, as its badge is.
  expect(rowText('most_cases')).toContain('fail0.60');
  expect(bar('most_cases')).toBe('bg-verdict-fail-solid');
  expect(bar('all_cases')).toBe('bg-verdict-pass-solid');
});
