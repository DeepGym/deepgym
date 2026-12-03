import { afterEach, beforeEach, expect, jest, spyOn, test } from 'bun:test';
import { act } from 'react';
import { alert, buttonStartingWith as button, cleanup, click, fakeFetch, render, settle } from '@/test/dom';
import { JOB, serve } from '@/test/job-detail';
import { navigation } from '@/test/navigation';

// After the navigation mock, so the page gets the recording router.
const { JobDetailPage } = await import('./job-detail-page');

afterEach(cleanup);
beforeEach(() => navigation.reset('/jobs/detail/', 'id=j1'));

test('cancel posts once and shows the job cancelling', async () => {
  const cancels = serve();
  await render(<JobDetailPage />);
  await settle();
  await click(button('Cancel job'));

  expect(cancels).toEqual(['/api/jobs/j1/cancel']);
  expect(document.body.textContent).toContain(
    'Cancelled: queued runs are skipped; runs that already started finish and keep their results.',
  );
  expect(button('Cancel job')).toBeUndefined();
});

test('a cancel that fails says why under the page bar, and the job can be cancelled again', async () => {
  fakeFetch((_url, init) =>
    init?.method === 'POST'
      ? Response.json({ detail: 'the job store is locked' }, { status: 503 })
      : Response.json(JOB),
  );
  await render(<JobDetailPage />);
  await settle();
  await click(button('Cancel job'));
  await settle();

  expect(alert()?.textContent).toContain('Could not cancel');
  expect(alert()?.textContent).toContain('the job store is locked');
  // The page bar holds the controls; the reason is in the page, where a long one has room.
  expect(alert()?.closest('header')).toBeNull();
  expect(button('Cancel job')?.disabled).toBe(false);
});

test('a cancel that failed is no longer reported once the job has nothing left to cancel', async () => {
  jest.useFakeTimers();
  let current = JOB;
  fakeFetch((_url, init) =>
    init?.method === 'POST'
      ? Response.json({ detail: 'the job store is locked' }, { status: 503 })
      : Response.json(current),
  );
  await render(<JobDetailPage />);
  await settle();
  await click(button('Cancel job'));
  await settle();
  expect(alert()?.textContent).toContain('Could not cancel');

  // The job finishes on its own: the next poll shows it completed, with no cancel left to have failed.
  current = { ...JOB, status: 'completed', finished: 6, running: 0, queued: 0 };
  await act(async () => jest.advanceTimersByTime(2000));
  await settle();
  expect(document.body.textContent).toContain('completed');
  expect(alert()).toBeNull();
  expect(button('Cancel job')).toBeUndefined();
});

test('the job exports as its full JSON', async () => {
  serve();
  const copied: string[] = [];
  spyOn(navigator.clipboard, 'writeText').mockImplementation(async (text: string) => {
    copied.push(text);
  });
  const created = spyOn(URL, 'createObjectURL').mockImplementation(() => 'blob:job');
  spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
  await render(<JobDetailPage />);
  await settle();

  await click(button('Copy JSON'));
  await click(button('Download JSON'));

  expect(JSON.parse(copied[0])).toEqual(JOB);
  expect(document.body.textContent).toContain('Copied');
  expect(created).toHaveBeenCalledTimes(1);
});

test('"Copied" goes after a moment, and a copy that failed keeps its reason', async () => {
  jest.useFakeTimers();
  serve();
  const write = spyOn(navigator.clipboard, 'writeText').mockImplementation(async () => {});
  await render(<JobDetailPage />);
  await settle();
  const note = () => document.querySelector('header [role="status"]')?.textContent;

  await click(button('Copy JSON'));
  expect(note()).toBe('Copied');
  await act(async () => jest.advanceTimersByTime(1500));
  expect(note()).toBeUndefined();

  write.mockImplementation(async () => {
    throw new Error('the page is not served over https');
  });
  await click(button('Copy JSON'));
  await act(async () => jest.advanceTimersByTime(5000));
  expect(note()).toBe('Could not copy: the page is not served over https');
});
