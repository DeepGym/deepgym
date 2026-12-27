/** The build page asking for news: only until the build ends, and what it says when a refresh fails. */

import { afterEach, expect, jest, test } from 'bun:test';
import { act } from 'react';
import { button, cleanup, fakeFetch, render, settle } from '@/test/dom';
import { navigation } from '@/test/navigation';
import { INTERRUPTED, PASSED, RUNNING } from './fixtures';
import { fact, page } from './test-kit';
import type { BuildDetail } from './types';

// After the navigation mock, so the page gets the recording router.
const { BuildDetailPage } = await import('./build-detail-page');

afterEach(cleanup);

test('a stopped build has ended: it says interrupted, is not asked about again and can be run again', async () => {
  jest.useFakeTimers();
  navigation.reset('/builds/detail/', `id=${INTERRUPTED.id}`);
  let requests = 0;
  fakeFetch(() => {
    requests += 1;
    return Response.json(INTERRUPTED);
  });
  await render(<BuildDetailPage />);
  await settle();

  expect(document.querySelector('[role="status"]')?.textContent).toBe('interrupted');
  expect(document.querySelector('h1')?.textContent).toBe('No gym to check');
  // Ctrl-C leaves no error line: the status is what says the build was stopped.
  expect(document.querySelector('[role="alert"]')).toBeNull();
  expect(fact('Exit code')).toBe('130');
  expect(fact('Took')).toBe('1m 24s');
  // The gate may have been cut off part way, so the card says only that it left no report.
  expect(page()).toContain('No gate report');
  expect(page()).not.toContain('No gate report yet');
  expect(page()).not.toContain('The gate did not run');
  // The call the stop cut off reads as one that will get no answer, not as one still running.
  expect(page()).toContain('The session ended before this call returned.');
  expect(button('Run again')).toBeDefined();
  const asked = requests;
  await act(async () => jest.advanceTimersByTime(2000));
  await settle();
  expect(requests).toBe(asked);
});

test('a status the page does not know is shown as sent, asked about again, and cannot be run again', async () => {
  jest.useFakeTimers();
  navigation.reset('/builds/detail/', `id=${PASSED.id}`);
  let requests = 0;
  fakeFetch(() => {
    requests += 1;
    return Response.json({ ...PASSED, status: 'gate_queued' });
  });
  await render(<BuildDetailPage />);
  await settle();

  expect(document.querySelector('[role="status"]')?.textContent).toBe('gate queued');
  expect(button('Run again')).toBeUndefined();
  const asked = requests;
  await act(async () => jest.advanceTimersByTime(2000));
  await settle();
  expect(requests).toBe(asked + 1);
});

test('a running build asks for news until it ends, and only then can run again', async () => {
  jest.useFakeTimers();
  navigation.reset('/builds/detail/', `id=${RUNNING.id}`);
  let current: BuildDetail = RUNNING;
  let requests = 0;
  fakeFetch(() => {
    requests += 1;
    return Response.json(current);
  });
  await render(<BuildDetailPage />);
  await settle();
  expect(fact('Running for')).toBeDefined();
  expect(fact('Took')).toBeUndefined();
  expect(button('Run again')).toBeUndefined();
  // The status is a region of its own, so a screen reader hears it change.
  expect(document.querySelector('[role="status"]')?.textContent).toBe('running');

  current = { ...RUNNING, status: 'gate_inconclusive', finished_at: '2026-12-02T12:40:10Z' };
  await act(async () => jest.advanceTimersByTime(2000));
  await settle();
  expect(document.querySelector('[role="status"]')?.textContent).toBe('gate inconclusive');
  expect(fact('Took')).toBe('12m 00s');
  expect(button('Run again')).toBeDefined();

  const asked = requests;
  await act(async () => jest.advanceTimersByTime(10_000));
  await settle();
  expect(requests).toBe(asked);
});

test('a failed refresh keeps the build on the page and says the state may be old', async () => {
  jest.useFakeTimers();
  navigation.reset('/builds/detail/', `id=${RUNNING.id}`);
  let up = true;
  fakeFetch(() =>
    up ? Response.json(RUNNING) : Response.json({ detail: 'the build store is locked' }, { status: 503 }),
  );
  await render(<BuildDetailPage />);
  await settle();

  up = false;
  await act(async () => jest.advanceTimersByTime(2000));
  await settle();
  expect(page()).toContain(
    'Could not refresh this build, so the page shows what loaded last: the build store is locked',
  );
  expect(document.querySelector('h1')?.textContent).toBe('No gym yet');
});
